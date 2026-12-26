#!/usr/bin/env python3
"""pod_driver: the fresh-input structural replication as a sequence of idempotent, self-checking stages.

    python3 pod_driver.py --repo B --root F --stage STAGE [options]

Stages (run in this order; `all` runs env..pack):
  env        versions (torch 2.13.0, transformers 4.57.6, huggingface-hub 0.36.2), CUDA, GPU, TF32, disk, HF cache
             redirection (/workspace/hf -> $VOL/hf), HF token file present (never printed).          [--pod: hard]
  refs       extract the gate reference rows (archived per-window rows of the gate sequence) from the archived
             results into F/gate_ref/<analyzer>/<model>.jsonl  (make_bundle.sh runs it locally; on the pod the
             refs come with the bundle).
  control    P3: re-capture the archived test sequence niah_4 (Llama, Qwen) with runpod_capture_r3m and compare
             it with the archived captures (s28_pod_check compare: layer 0 bit-equal or <= 1 ulp; b4: <= 2 % or
             <= 5e-4).  GPU only.
  capture    every collection x model whose wl dir exists (absent -> skipped and logged): disk guard, then
             runpod_capture_r3m --items ... [--synthetic-only]; afterwards hard checks of plan, files, receipts,
             done markers, verify_rel_err.  Resumable (the capturer resumes per layer and refuses changed plans).
  geometry   fit the frozen geometry of every model listed in pipeline.json geometry.fit from its training
             collection (fit_geometry_fresh.py, structure_h2.fit_geometry arithmetic), merge it into the archived
             base npz (base arrays verified bitwise unchanged) -> F/geometry/geometry_fresh.npz.
  gate       P6: every enabled analyzer with a reference is re-run on the archived gate captures with its own
             device/dtype and compared window by window with the archived rows (tolerances in pipeline.json);
             analyzers without a reference are smoke-run (rows present and finite).
  sweep      every enabled analyzer x collection x model (captures complete and geometry present), capsweep with
             --resume; a GPU lane and a CPU lane run concurrently; each finished sweep is checked at once.
  check      re-count every sweep output: windows, duplicates, clusters, windows per cluster, items, tasks,
             finite primary keys, skips -> F/reports/check.json; exit 1 on any mismatch.
  pack       sha256-verified tarballs in F/pack/: summaries (jsonl, run_info, reports, gate, geometry meta,
             capture metadata), npz, logs; plus captures.SHA256SUMS (from the capture receipts) so that the
             captures can be rsync'ed and verified separately.  No .pt file goes into a tarball.

Every stage writes F/logs/<stage>*.log (child process output), F/reports/<stage>*.json and a marker
F/state/<stage>*.json; re-running a stage re-verifies what exists and continues where it stopped (captures resume
per layer, capsweep resumes per window).
Local dry run: --local (no CUDA required, devices forced to cpu by --device-override cpu, --max-workers 6), with
pipeline.dryrun.json, whose collections point read-only at archived captures (verify: "files").
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import glob
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import time

HERE = Path(__file__).resolve().parent
CONFIG = HERE / "pipeline.json"
CAPTURE_RE = re.compile(r"(.+)_(\d+)\.L(\d+)\.pt")
FAIL_TOL = 5e-2          # capture.FAIL_TOL (archived)
WARN_TOL = 5e-3


# ------------------------------------------------------------------------------------------------ utilities
def now():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


class Ctx:
    def __init__(self, a):
        self.a = a
        self.repo = Path(a.repo).resolve()
        self.root = Path(a.root).resolve()
        self.cfg = json.loads(Path(a.config).read_text())
        self.cfg_sha = sha256_file(a.config)
        pr = HERE / "prereg.json"
        self.prereg_sha = sha256_file(pr) if pr.exists() else None
        for d in ("logs", "reports", "state"):
            (self.root / d).mkdir(parents=True, exist_ok=True)
        self.py = a.python or sys.executable

    # ---- paths
    def rp(self, rel):
        p = Path(rel)
        return p if p.is_absolute() else self.repo / p

    def fp(self, rel):
        p = Path(rel)
        return p if p.is_absolute() else self.root / p

    # ---- logging
    def log(self, msg):
        line = f"{now()} {msg}"
        print(line, flush=True)
        with open(self.root / "logs" / "driver.log", "a") as fh:
            fh.write(line + "\n")

    def report(self, name, obj):
        path = self.root / "reports" / f"{name}.json"
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(obj, indent=1, sort_keys=False, default=str) + "\n")
        os.replace(tmp, path)
        return path

    def mark(self, name, **kw):
        path = self.root / "state" / f"{name}.json"
        path.write_text(json.dumps(dict(stage=name, utc=now(), config_sha256=self.cfg_sha, prereg_sha256=self.prereg_sha,
                                        **kw), indent=1) + "\n")

    def marked(self, name):
        p = self.root / "state" / f"{name}.json"
        return json.loads(p.read_text()) if p.exists() else None

    # ---- child environment
    def child_env(self, omp=1):
        env = dict(os.environ)
        pp = [self.repo / "code" / "anchor", self.repo / "code" / "main_campaign" / "code",
              self.repo / "code" / "round1" / "S28", HERE]
        stub = self.root / "nokernels"
        if self.a.pod:
            pp.insert(0, stub)
        env["PYTHONPATH"] = ":".join(str(p) for p in pp) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env.update(PYTHONDONTWRITEBYTECODE="1", FD_CODE_DIR=str(self.repo / "code" / "main_campaign" / "code"),
                   ICLR_RANK_ROOT=str(self.repo), OMP_NUM_THREADS=str(omp), MKL_NUM_THREADS=str(omp),
                   OPENBLAS_NUM_THREADS=str(omp), NVIDIA_TF32_OVERRIDE="0", TOKENIZERS_PARALLELISM="false",
                   HF_HUB_OFFLINE="1")
        if self.a.pod:
            env["HF_HOME"] = "/workspace/hf"
        return env

    def run(self, cmd, log_name, omp=1, cwd=None, extra_env=None):
        log_path = self.root / "logs" / f"{log_name}.log"
        full = (["nice", "-n", str(self.a.nice)] if self.a.nice else []) + [str(c) for c in cmd]
        self.log(f"run [{log_name}]: {' '.join(full)}")
        t0 = time.time()
        with open(log_path, "a") as fh:
            fh.write(f"\n===== {now()} {' '.join(full)}\n")
            fh.flush()
            env = self.child_env(omp)
            if extra_env:
                env.update({k: str(v) for k, v in extra_env.items()})
                fh.write(f"      env: {json.dumps(extra_env)}\n")
            r = subprocess.run(full, stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=str(cwd or self.root))
        dtm = time.time() - t0
        self.log(f"done [{log_name}] rc={r.returncode} {dtm:.0f}s (log {log_path})")
        return r.returncode, dtm

    # ---- config helpers
    def collections(self, role=None, only=None):
        out = []
        for name, c in self.cfg["collections"].items():
            if role and c["role"] != role:
                continue
            if only and name not in only:
                continue
            out.append((name, c))
        return out

    def present_models(self, coll):
        """Models of a collection whose wl dir exists (absent -> skipped)."""
        pres, absent = [], []
        for m, wl in coll["wl"].items():
            (pres if self.rp(wl).is_dir() else absent).append(m)
        return pres, absent

    def analyzers(self):
        out = []
        for an in self.cfg["analyzers"]:
            cond = an.get("if_exists")
            if cond and not self.rp(cond).exists():
                continue
            if self.a.analyzer and an["name"] not in self.a.analyzer:
                continue
            out.append(an)
        return out

    def device(self, an):
        return self.a.device_override or an["device"]

    def workers(self, an):
        if an.get("workers"):
            w = int(an["workers"])
        else:
            w = max(1, (os.cpu_count() or 2) - self.a.cpu_reserve)
        if self.a.max_workers:
            w = min(w, self.a.max_workers)
        return max(1, w)


def layers_of(ctx, model):
    return int(ctx.cfg["models"][model]["layers"])


def wl_rows(wl_dir):
    rows = {}
    for name in ("meta.json", "meta_lb.json"):
        p = Path(wl_dir) / name
        if p.exists():
            for r in json.loads(p.read_text()):
                rows[r["seq_id"]] = r
    return rows


def selected_ids(coll, items=None, tasks=None):
    items = coll["items"] if items is None else items
    tasks = coll["tasks"] if tasks is None else tasks
    return [f"{t}_{i}" for i in items for t in tasks]


# ------------------------------------------------------------------------------------------------ env
def stage_env(ctx):
    rep = dict(stage="env", utc=now(), host=platform.node(), python=platform.python_version(), problems=[], warnings=[])
    try:
        import torch
        import transformers
        import huggingface_hub
        import numpy
        import scipy
        rep.update(torch=torch.__version__, transformers=transformers.__version__,
                   huggingface_hub=huggingface_hub.__version__, numpy=numpy.__version__, scipy=scipy.__version__,
                   cuda_available=torch.cuda.is_available(), torch_cuda=torch.version.cuda,
                   tf32=dict(matmul=bool(torch.backends.cuda.matmul.allow_tf32), cudnn=bool(torch.backends.cudnn.allow_tf32),
                             float32_matmul_precision=torch.get_float32_matmul_precision()))
        if torch.cuda.is_available():
            rep["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        pins = dict(torch=("2.13.0", torch.__version__.split("+")[0]), transformers=("4.57.6", transformers.__version__),
                    huggingface_hub=("0.36.2", huggingface_hub.__version__))
        for k, (want, got) in pins.items():
            if want != got:
                (rep["problems"] if ctx.a.pod else rep["warnings"]).append(f"{k} {got} != pinned {want}")
        if numpy.__version__ != "2.5.2":
            rep["warnings"].append(f"numpy {numpy.__version__} (archived pods: 2.5.2)")
        if rep["tf32"]["matmul"]:
            rep["problems"].append("torch.backends.cuda.matmul.allow_tf32 is True")
        if ctx.a.pod and not torch.cuda.is_available():
            rep["problems"].append("CUDA not available")
        if ctx.a.pod and torch.cuda.is_available():
            names = " ".join(rep["gpus"])
            if "H100" not in names and "H200" not in names:
                rep["warnings"].append(f"GPU {names} is neither H100 nor H200 (bit identity of captures not established)")
    except Exception as exc:  # noqa: BLE001
        rep["problems"].append(f"import failed: {exc!r}")
    rep["nproc"] = os.cpu_count()
    try:
        rep["mem_gb"] = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1)
    except (ValueError, OSError):
        pass
    du = shutil.disk_usage(ctx.root)
    rep["disk_root"] = dict(path=str(ctx.root), free_gb=round(du.free / 1e9, 1), total_gb=round(du.total / 1e9, 1))
    try:
        rep["nvidia_smi"] = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                                            "--format=csv,noheader"], capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        rep["nvidia_smi"] = None
    if ctx.a.pod:
        vol = Path(ctx.a.vol)
        hf = Path("/workspace/hf")
        rep["hf"] = dict(workspace_hf=str(hf), resolves_to=str(hf.resolve()) if hf.exists() else None,
                         expected=str((vol / "hf").resolve()), token_file_present=(vol / "hf" / "token").is_file()
                         and (vol / "hf" / "token").stat().st_size > 0)
        if str(vol) != "/workspace" and (not hf.is_symlink() or hf.resolve() != (vol / "hf").resolve()):
            rep["problems"].append("/workspace/hf is not a symlink to $VOL/hf (run pod/p2_setup.sh)")
        if not rep["hf"]["token_file_present"]:
            rep["warnings"].append("no HF token file at $VOL/hf/token (needed only for the gated Mistral download)")
        stub = ctx.root / "nokernels" / "kernels" / "__init__.py"
        stub.parent.mkdir(parents=True, exist_ok=True)
        if not stub.exists():
            stub.write_text('raise ImportError("kernels disabled for the fresh_struct runs (S36/S56 workaround)")\n')
        manif = {}
        for m, spec in ctx.cfg["models"].items():
            snap = Path("/workspace/hf/hub") / f"models--{spec['hf'].replace('/', '--')}" / "snapshots" / spec["revision"]
            manif[m] = dict(snapshot=str(snap), present=snap.is_dir(),
                            safetensors=len(list(snap.glob("*.safetensors"))) if snap.is_dir() else 0)
        rep["model_snapshots"] = manif
        for m, v in manif.items():
            if not v["present"] or v["safetensors"] == 0:
                rep["problems"].append(f"model snapshot missing: {m} ({v['snapshot']})")
    rep["ok"] = not rep["problems"]
    ctx.report("env", rep)
    ctx.log(f"env: ok={rep['ok']} problems={rep['problems']} warnings={rep['warnings']}")
    if rep["ok"]:
        ctx.mark("env", ok=True)
    return 0 if rep["ok"] else 1


# ------------------------------------------------------------------------------------------------ refs
def stage_refs(ctx):
    """Archived reference rows of the gate sequences (read-only on the archive)."""
    g = ctx.cfg["gate"]
    want = {f".{t}_{s}." for t in g["tasks"] for s in g["seqs"]}
    src_repo = Path(ctx.a.refs_from).resolve() if ctx.a.refs_from else ctx.repo
    out_root = ctx.fp(g["refs"])
    rep = dict(stage="refs", src=str(src_repo), refs={})
    for an in ctx.cfg["analyzers"]:
        gate = an.get("gate")
        if not gate or not gate.get("ref"):
            continue
        for m in g["models"]:
            rows = {}
            for path in sorted(glob.glob(str(src_repo / gate["ref"].format(model=m)))):
                with open(path) as fh:
                    for line in fh:
                        if not any(w in line for w in want):
                            continue
                        r = json.loads(line)
                        if r.get("model") == m and any(w in "." + r["unit"].split(".", 1)[1] for w in want):
                            rows[(r["unit"], r["window"])] = r
            out = out_root / an["name"] / f"{m}.jsonl"
            out.parent.mkdir(parents=True, exist_ok=True)
            with open(out, "w") as fh:
                for k in sorted(rows):
                    fh.write(json.dumps(rows[k]) + "\n")
            rep["refs"][f"{an['name']}.{m}"] = dict(rows=len(rows), out=str(out), sha256=sha256_file(out))
            exp = layers_of(ctx, m) * len(ctx.cfg["heads"]) * 2 * len(g["tasks"]) * len(g["seqs"])
            if len(rows) != exp:
                ctx.log(f"refs: {an['name']}.{m}: {len(rows)} rows, expected {exp}")
                rep.setdefault("problems", []).append(f"{an['name']}.{m}: {len(rows)} != {exp}")
    ctx.report("refs", rep)
    ok = not rep.get("problems")
    ctx.log(f"refs: ok={ok} {json.dumps({k: v['rows'] for k, v in rep['refs'].items()})}")
    return 0 if ok else 1


# ------------------------------------------------------------------------------------------------ capture
def capture_bytes(wl_dir, ids, layers, heads=2):
    rows = wl_rows(wl_dir)
    return sum(int(rows[s]["N"]) for s in ids) * 3 * heads * 128 * 2 * layers


def verify_capture_dir(ctx, cap_dir, coll, model, ids):
    """Hard checks of one capture directory; returns (ok, info)."""
    info, problems = dict(dir=str(cap_dir)), []
    L = layers_of(ctx, model)
    hq = int(ctx.cfg["models"][model]["hq"])
    if coll.get("verify") == "files":           # archived captures used read-only (dry run): files only
        missing = [f"{s}.L{li}.pt" for s in ids for li in range(L) if not (cap_dir / f"{s}.L{li}.pt").exists()]
        return not missing, dict(info, mode="files", missing=missing[:5], problems=[f"{len(missing)} missing"] if missing else [])
    plan_p = cap_dir / "capture_plan.json"
    if not plan_p.exists():
        return False, dict(info, problems=["no capture_plan.json"])
    plan = json.loads(plan_p.read_text())
    state = json.loads((cap_dir / "capture_state.json").read_text()) if (cap_dir / "capture_state.json").exists() else {}
    info.update(plan_items=plan.get("items"), selected=len(plan.get("selected_sequences", [])), state=state.get("status"),
                model_family=plan.get("model_family"), heads=plan.get("original_head_ids"),
                gpu=plan.get("software", {}).get("gpu_name"), protocol_hash=plan.get("protocol_hash"))
    if plan.get("items") != coll["items"]:
        problems.append(f"plan items {plan.get('items')} != {coll['items']}")
    if sorted(plan.get("selected_sequences", [])) != sorted(ids):
        problems.append("selected sequences differ from the collection")
    if plan.get("model_family") != model:
        problems.append(f"model_family {plan.get('model_family')} != {model}")
    if plan.get("original_head_ids") != [0, hq // 2]:
        problems.append(f"heads {plan.get('original_head_ids')} != [0, {hq // 2}]")
    if state.get("status") != "complete":
        problems.append(f"capture_state {state.get('status')}")
    pts = {p.name for p in cap_dir.glob("*.pt")}
    expect = {f"{s}.L{li}.pt" for s in ids for li in range(L)}
    info.update(files=len(pts), expected_files=len(expect))
    if pts != expect:
        problems.append(f"{len(expect - pts)} missing, {len(pts - expect)} unexpected .pt files")
    oks = {p.name for p in cap_dir.glob("*.ok.json")}
    if {n[:-3] + ".ok.json" for n in expect} - oks:
        problems.append("missing .ok.json receipts")
    dones = {p.name for p in cap_dir.glob("*.done.json")}
    if {f"{s}.done.json" for s in ids} - dones:
        problems.append("missing done markers")
    fails = [p.name for p in cap_dir.glob("*.failure.json")
             if json.loads(p.read_text()).get("status") != "recovered"]
    if fails:
        problems.append(f"failure markers: {fails[:5]}")
    # verify_rel_err from the manifest receipts would need the blobs; take it from the per-sequence logs instead:
    # the capturer refuses to save a layer with verify_rel_err >= FAIL_TOL, so presence of the file is the check.
    info["problems"] = problems
    return not problems, info


def stage_capture(ctx):
    rc_all, summary = 0, {}
    only = set(ctx.a.collection) if ctx.a.collection else None
    for cname, coll in ctx.collections(only=only):
        pres, absent = ctx.present_models(coll)
        if ctx.a.model:
            pres = [m for m in pres if m in ctx.a.model]
        if absent:
            ctx.log(f"capture {cname}: wl dir absent for {absent} -> skipped" + (" (REQUIRED collection!)" if coll.get("required") else ""))
            if coll.get("required"):
                rc_all = 1
        for m in pres:
            key = f"capture.{cname}.{m}"
            ids = selected_ids(coll)
            wl = ctx.rp(coll["wl"][m])
            cap_dir = ctx.fp(coll["captures"]) / m
            # manifest sanity: layers
            mm = json.loads((wl / "model_manifest.json").read_text())
            if int(mm["config"]["num_hidden_layers"]) != layers_of(ctx, m):
                ctx.log(f"{key}: layer count mismatch")
                return 1
            if mm["model_revision"] != ctx.cfg["models"][m]["revision"]:
                ctx.log(f"{key}: model revision {mm['model_revision']} != pipeline.json")
                return 1
            ok, info = verify_capture_dir(ctx, cap_dir, coll, m, ids) if cap_dir.exists() else (False, {})
            if ok:
                ctx.log(f"{key}: already complete ({info.get('files', info.get('mode'))} files)")
                summary[key] = info
                ctx.mark(key, ok=True, info=info)
                continue
            if ctx.a.local or coll.get("verify") == "files":
                ctx.log(f"{key}: incomplete and capturing is disabled here (--local or archived collection): {info.get('problems')}")
                return 1
            need = capture_bytes(wl, ids, layers_of(ctx, m))
            have = sum(p.stat().st_size for p in cap_dir.glob("*.pt")) if cap_dir.exists() else 0
            cap_dir.parent.mkdir(parents=True, exist_ok=True)
            free = shutil.disk_usage(cap_dir.parent).free
            reserve = float(ctx.cfg.get("reserve_gb", 30)) * 1e9
            ctx.log(f"{key}: need {need / 1e9:.1f} GB ({have / 1e9:.1f} GB present), free {free / 1e9:.1f} GB, reserve {reserve / 1e9:.0f} GB")
            if free - reserve < need - have:
                ctx.log(f"{key}: DISK GUARD: not enough space -> stop")
                ctx.report(key, dict(problem="disk", need_gb=need / 1e9, free_gb=free / 1e9))
                return 1
            cmd = [ctx.py, HERE / "runpod_capture_r3m.py", "--wl-dir", wl, "--out-dir", cap_dir,
                   "--items", ",".join(map(str, coll["items"])), "--budget-hours", str(ctx.a.budget_hours),
                   "--device", "cuda"]
            if coll.get("synthetic_only"):
                cmd.append("--synthetic-only")
            default_tasks = ["niah", "vt", "fwe"] if coll.get("synthetic_only") else ["niah", "vt", "fwe", "lb_hotpotqa", "lb_2wikimqa"]
            if list(coll["tasks"]) != default_tasks:
                cmd += ["--tasks", ",".join(coll["tasks"])]
            if ctx.a.stop_file:
                cmd += ["--stop-file", ctx.a.stop_file]
            rc, secs = ctx.run(cmd, key, omp=4)
            ok, info = verify_capture_dir(ctx, cap_dir, coll, m, ids)
            info.update(rc=rc, seconds=round(secs, 1), bytes=sum(p.stat().st_size for p in cap_dir.glob("*.pt")))
            errs = [float(x) for x in re.findall(r"核验=([0-9.eE+-]+)", (ctx.root / "logs" / f"{key}.log").read_text())]
            if errs:
                info["verify_rel_err"] = {"layers_logged": len(errs), "max": max(errs), "n_ge_warn_5e-3": sum(e >= WARN_TOL for e in errs)}
                if max(errs) >= FAIL_TOL:
                    ok = False
                    info["problems"].append(f"verify_rel_err {max(errs)} >= {FAIL_TOL}")
            done_el = [json.loads(p.read_text()).get("elapsed_s", math.nan) for p in cap_dir.glob("*.done.json")]
            if done_el:
                info["per_sequence_s"] = dict(median=float(sorted(done_el)[len(done_el) // 2]), max=float(max(done_el)),
                                              sum=float(sum(done_el)))
            summary[key] = info
            ctx.report(key, info)
            if rc != 0 or not ok:
                ctx.log(f"{key}: FAILED rc={rc} problems={info.get('problems')}")
                return 1
            ctx.mark(key, ok=True, info=info)
    ctx.report("capture", summary)
    return rc_all


# ------------------------------------------------------------------------------------------------ control
def stage_control(ctx):
    if not ctx.a.pod:
        ctx.log("control: GPU stage, skipped outside --pod")
        return 0
    c = ctx.cfg["control"]
    s28 = ctx.repo / "code" / "round1" / "S28" / "s28_pod_check.py"
    rep = {}
    for m, wl in c["wl"].items():
        out = ctx.root / "control" / m
        cmd = [ctx.py, HERE / "runpod_capture_r3m.py", "--wl-dir", ctx.rp(wl), "--out-dir", out, "--tasks", c["task"],
               "--items", str(c["item"]), "--budget-hours", "0.5", "--device", "cuda"]
        rc0, _ = ctx.run(cmd, f"control.capture.{m}", omp=4)
        ra = ctx.root / "reports" / f"control.compare.{m}.json"
        rc1, _ = ctx.run([ctx.py, s28, "compare", "--new", out, "--archive", ctx.rp(c["archive"]) / m, "--seq", c["seq"],
                          "--wl", ctx.rp(wl), "--out", ra], f"control.compare.{m}", omp=4)
        rb = ctx.root / "reports" / f"control.b4.{m}.json"
        rc2, _ = ctx.run([ctx.py, s28, "b4", "--new", out, "--model", m, "--seq", c["seq"],
                          "--b4-summary", (ctx.fp(ctx.cfg["gate"]["refs"]) if ctx.fp(ctx.cfg["gate"]["refs"]).exists()
                                           else ctx.rp(ctx.cfg["gate"]["refs"])) / "b4" / f"{m}.jsonl",
                          "--geometry", ctx.rp(ctx.cfg["gate"]["geometry"]), "--device", "cuda", "--out", rb],
                         f"control.b4.{m}", omp=4)
        rep[m] = dict(capture_rc=rc0, compare_rc=rc1, b4_rc=rc2, compare_report=str(ra), b4_report=str(rb))
    ok = all(v["capture_rc"] == 0 and v["compare_rc"] == 0 and v["b4_rc"] == 0 for v in rep.values())
    rep["ok"] = ok
    ctx.report("control", rep)
    ctx.log(f"control: ok={ok}")
    if ok:
        ctx.mark("control", ok=True)
    return 0 if ok else 1


# ------------------------------------------------------------------------------------------------ geometry
def stage_geometry(ctx):
    g = ctx.cfg["geometry"]
    base = ctx.rp(g["base"])
    out = ctx.fp(g["out"])
    out.parent.mkdir(parents=True, exist_ok=True)
    fit = HERE / "fit_geometry_fresh.py"
    added, rep = [], dict(base=str(base), base_sha256=sha256_file(base), fitted={})
    for model, cname in g["fit"].items():
        coll = ctx.cfg["collections"][cname]
        cap_root = ctx.fp(coll["captures"])
        ok, info = verify_capture_dir(ctx, cap_root / model, coll, model, selected_ids(coll)) if (cap_root / model).exists() else (False, {})
        if not ok:
            ctx.log(f"geometry: training captures of {model} ({cname}) incomplete -> {model} not fitted; its sweeps will be skipped")
            rep["fitted"][model] = dict(status="skipped", reason=info.get("problems", "absent"))
            continue
        gnpz = out.parent / f"{model}.npz"
        rc, _ = ctx.run([ctx.py, fit, "fit", "--captures", cap_root, "--models", model,
                         "--items", ",".join(map(str, coll["items"])), "--tasks", ",".join(coll["tasks"]),
                         "--out", gnpz, "--workers", str(min(6, ctx.workers(dict())))], f"geometry.fit.{model}", omp=1)
        if rc != 0:
            return 1
        meta = json.loads(gnpz.with_suffix(".meta.json").read_text())
        wins = {u: v["training_windows"] for u, v in meta["unit_meta"].items()}
        exp_units = 2 * layers_of(ctx, model)
        if len(wins) != exp_units or set(wins.values()) != {2 * len(coll["items"]) * len(coll["tasks"])}:
            ctx.log(f"geometry: {model} units/windows wrong: {len(wins)} units, windows {set(wins.values())}")
            return 1
        import numpy as np
        z = np.load(gnpz)
        bad = [n for n in z.files if not np.all(np.isfinite(z[n]))]
        spec_ok = all(np.all(np.diff(z[n]) <= 1e-12) and np.all(z[n] >= 0) for n in z.files if n.endswith("global_spectrum"))
        inv_res = max(float(np.max(np.abs(z[f"{u}.root"] @ z[f"{u}.invroot"] - np.eye(z[f"{u}.root"].shape[0]))))
                      for u in {n.rsplit(".", 1)[0] for n in z.files})
        rep["fitted"][model] = dict(status="fitted", npz=str(gnpz), sha256=sha256_file(gnpz), units=len(wins),
                                    windows_per_unit=sorted(set(wins.values())), nonfinite=bad,
                                    spectrum_sorted_nonneg=bool(spec_ok), max_root_invroot_residual=inv_res)
        if bad or not spec_ok or inv_res > 1e-6:
            ctx.log(f"geometry: {model} sanity failed {rep['fitted'][model]}")
            return 1
        added.append(gnpz)
    if added:
        cur = base
        for i, gnpz in enumerate(added):
            tgt = out if i == len(added) - 1 else out.parent / f"merge_step{i}.npz"
            rc, _ = ctx.run([ctx.py, fit, "merge", "--base", cur, "--add", gnpz, "--out", tgt,
                             "--meta", out.parent / f"merge_step{i}.json"], f"geometry.merge.{i}", omp=1)
            if rc != 0:
                return 1
            cur = tgt
    else:
        shutil.copyfile(base, out)
    rc, _ = ctx.run([ctx.py, fit, "compare", out, base, "--models", ",".join(sorted({u.split('.')[0] for u in _units(base)})),
                     "--require-bitwise", "--out", ctx.root / "reports" / "geometry.base_unchanged.json"],
                    "geometry.compare_base", omp=1)
    rep.update(out=str(out), out_sha256=sha256_file(out), base_units_unchanged=(rc == 0), units=sorted({u.split(".")[0] for u in _units(out)}))
    ctx.report("geometry", rep)
    ctx.log(f"geometry: models in {out.name}: {rep['units']} base unchanged={rc == 0}")
    if rc != 0:
        return 1
    ctx.mark("geometry", ok=True, out_sha256=rep["out_sha256"])
    return 0


def _units(npz):
    import numpy as np
    return {n.rsplit(".", 1)[0] for n in np.load(npz).files}


# ------------------------------------------------------------------------------------------------ capsweep runs
GROUP_KEYS = ("lane", "device", "dtype", "windows", "save_npz", "collections", "items", "tasks", "workers", "omp_per_worker")


def groups(ctx):
    """Enabled analyzers as capsweep passes: analyzers sharing a 'group' run in ONE pass over the captures
    (capsweep shares the capture loading between --analyzer flags); their settings must be identical."""
    out, by = [], {}
    for an in ctx.analyzers():
        gname = an.get("group")
        if not gname:
            out.append([an])
            continue
        if gname not in by:
            by[gname] = []
            out.append(by[gname])
        by[gname].append(an)
    for grp in out:
        for an in grp[1:]:
            diff = [k for k in GROUP_KEYS if an.get(k) != grp[0].get(k)]
            if diff:
                raise SystemExit(f"group {grp[0].get('group')}: {an['name']} differs from {grp[0]['name']} in {diff}")
    return out


def grp_name(grp):
    return grp[0].get("group") or grp[0]["name"]


def an_out(base, an):
    """Output directory of one analyzer: base/<name> (single) or base/<group>/<name> (capsweep layout with
    several analyzers)."""
    return Path(base) / an["group"] / an["name"] if an.get("group") else Path(base) / an["name"]


def meta_spec(ctx, wl_map, models):
    """QROW_META-style spec 'model=<wl>/meta.json,...' for the models of a collection (or of the gate)."""
    return ",".join(f"{m}={ctx.rp(wl_map[m]) / 'meta.json'}" for m in models if m in wl_map)


def fill(template, **kw):
    if isinstance(template, str):
        out = template
        for k, v in kw.items():
            out = out.replace("{" + k + "}", str(v))
        return out
    return [fill(t, **kw) for t in template]


def analyzer_env(ctx, grp, wl_map, models):
    env = {}
    for an in grp:
        for k, v in (an.get("env") or {}).items():
            env[k] = fill(v, meta_spec=meta_spec(ctx, wl_map, models))
    return env


def run_preflight(ctx, grp, key, captures, wl_map, models, seqs, tasks, out, env):
    """Optional per-analyzer preflight (pipeline.json "preflight": argv template); rc != 0 stops the sweep."""
    for an in grp:
        tpl = an.get("preflight")
        if not tpl:
            continue
        Path(out).mkdir(parents=True, exist_ok=True)
        cmd = fill(tpl, py=ctx.py, repo=ctx.repo, captures=captures, meta_spec=meta_spec(ctx, wl_map, models),
                   models=",".join(models), seqs=",".join(map(str, seqs)), tasks=",".join(tasks), out=out)
        rc, _ = ctx.run(cmd, f"{key}.preflight.{an['name']}", omp=1, extra_env=env)
        if rc != 0:
            ctx.log(f"{key}: preflight of {an['name']} FAILED (see logs/{key}.preflight.{an['name']}.log)")
            return False
    return True


def sweep_cmd(ctx, grp, captures, geometry, models, seqs, tasks, out):
    an = grp[0]
    dev = ctx.device(an)
    w = ctx.workers(an)
    omp = int(an.get("omp_per_worker", 1))
    cmd = [ctx.py, ctx.repo / "code" / "anchor" / "capsweep.py", "sweep"]
    for a_ in grp:
        spec = a_["spec"]
        if spec not in ("b4", "h2lab"):
            mod, _, fn = spec.partition(":")
            spec = f"{ctx.rp(mod)}:{fn}"
        cmd += ["--analyzer", f"{a_['name']}={spec}"]
    if an.get("geometry") == "none":
        geometry = "none"
    cmd += ["--captures", captures, "--geometry", geometry, "--models", ",".join(models),
            "--seqs", ",".join(map(str, seqs)), "--tasks", ",".join(tasks), "--heads", ",".join(map(str, ctx.cfg["heads"])),
            "--windows", an.get("windows", "quarter,late"), "--device", dev, "--dtype", an["dtype"],
            "--threads", str(w * omp), "--workers", str(w), "--resume", "--progress", "20", "--out", out]
    if an.get("save_npz"):
        cmd.append("--save-npz")
    return cmd, omp


def load_rows(path):
    rows, lines = {}, 0
    if not Path(path).exists():
        return rows, 0
    with open(path) as fh:
        for line in fh:
            if line.strip():
                lines += 1
                r = json.loads(line)
                rows[(r["unit"], r["window"])] = r
    return rows, lines


def windows_per_unit(an):
    return len([w for w in an.get("windows", "quarter,late").split(",") if w.strip()])


def check_sweep(ctx, an, cname, coll, model, out_dir):
    items = an.get("items") or coll["items"]
    tasks = [t for t in coll["tasks"] if t in (an.get("tasks") or coll["tasks"])]
    L = layers_of(ctx, model)
    H = len(ctx.cfg["heads"])
    wpu = windows_per_unit(an)
    rows, lines = load_rows(out_dir / model / "summary.jsonl")
    exp = len(items) * len(tasks) * L * H * wpu
    clusters = {}
    nonfinite = []
    for (unit, win), r in rows.items():
        clusters[r["cluster"]] = clusters.get(r["cluster"], 0) + 1
        for k in an.get("primary_keys", []):
            v = r["err_mean"].get(k)
            if v is None or not math.isfinite(v):
                nonfinite.append((unit, win, k))
    exp_clusters = {f"{t}:{i}" for t in tasks for i in items}
    ri = out_dir / "run_info.json" if (out_dir / "run_info.json").exists() else out_dir.parent / "run_info.json"
    run_info = json.loads(ri.read_text()) if ri.exists() and (an.get("group") or ri.parent == out_dir) else {}
    skipped = run_info.get("skipped", {})
    problems = []
    if an.get("allow_skips"):
        if len(rows) == 0:
            problems.append("no rows")
        if len(rows) > exp:
            problems.append(f"{len(rows)} rows > {exp} possible")
    else:
        if len(rows) != exp:
            problems.append(f"{len(rows)} windows != expected {exp}")
        if set(clusters) != exp_clusters:
            problems.append(f"clusters {len(clusters)} != expected {len(exp_clusters)}")
        bad_c = {c: n for c, n in clusters.items() if n != L * H * wpu}
        if bad_c:
            problems.append(f"{len(bad_c)} clusters with != {L * H * wpu} windows")
        if skipped:
            problems.append(f"skipped windows: {skipped}")
    if lines != len(rows):
        problems.append(f"{lines - len(rows)} duplicate rows")
    if {r["model"] for r in rows.values()} - {model}:
        problems.append("foreign model rows")
    if not {r["seq_index"] for r in rows.values()} <= set(items):
        problems.append("rows of items outside the collection")
    if nonfinite:
        problems.append(f"{len(nonfinite)} non-finite primary values, e.g. {nonfinite[:3]}")
    return dict(analyzer=an["name"], collection=cname, model=model, windows=len(rows), expected=exp, lines=lines,
                clusters=len(clusters), expected_clusters=len(exp_clusters), skipped=skipped, problems=problems,
                ok=not problems)


def eligible_models(ctx, an, cname, coll, geometry):
    """Models of the collection with complete captures and geometry keys for every layer/head."""
    gunits = _units(geometry) if Path(geometry).exists() else set()
    out, skipped = [], {}
    pres, absent = ctx.present_models(coll)
    for m in absent:
        skipped[m] = "wl dir absent"
    for m in pres:
        if ctx.a.model and m not in ctx.a.model:
            continue
        ok, info = verify_capture_dir(ctx, ctx.fp(coll["captures"]) / m, coll, m, selected_ids(coll))
        if not ok:
            skipped[m] = f"captures incomplete: {info.get('problems')}"
            continue
        need = {f"{m}.L{li}.h{h}" for li in range(layers_of(ctx, m)) for h in ctx.cfg["heads"]}
        if not need <= gunits:
            skipped[m] = "geometry has no keys for this model"
            continue
        out.append(m)
    return out, skipped


def stage_sweep(ctx):
    geometry = ctx.fp(ctx.cfg["geometry"]["out"])
    if not geometry.exists():
        ctx.log("sweep: no geometry (run the geometry stage first)")
        return 1
    free = shutil.disk_usage(ctx.root).free / 1e9
    if free < 20:
        ctx.log(f"sweep: DISK GUARD free {free:.1f} GB < 20 GB")
        return 1
    only = set(ctx.a.collection) if ctx.a.collection else None
    jobs = {"gpu": [], "cpu": []}
    missing = []
    for grp in groups(ctx):
        an = grp[0]
        for cname in an["collections"]:
            if only and cname not in only:
                continue
            coll = ctx.cfg["collections"][cname]
            models, skipped = eligible_models(ctx, an, cname, coll, geometry)
            for m, why in skipped.items():
                ctx.log(f"sweep {grp_name(grp)}.{cname}.{m}: skipped ({why})")
                if why != "wl dir absent":
                    missing.append(f"{grp_name(grp)}.{cname}.{m}: {why}")
            if not models:
                continue
            items = an.get("items") or coll["items"]
            tasks = [t for t in coll["tasks"] if t in (an.get("tasks") or coll["tasks"])]
            out = ctx.fp(f"out/{cname}/{grp_name(grp)}")
            cmd, omp = sweep_cmd(ctx, grp, ctx.fp(coll["captures"]), geometry, models, items, tasks, out)
            lane = an.get("lane", "cpu")          # scheduling lane; --serial runs the lanes one after the other
            env = analyzer_env(ctx, grp, coll["wl"], models)
            pre = (ctx.fp(coll["captures"]), coll["wl"], models, items, tasks, out, env)
            jobs[lane].append((grp, cname, coll, models, cmd, omp, pre))

    def run_lane(lane):
        res = []
        for grp, cname, coll, models, cmd, omp, pre in jobs[lane]:
            key = f"sweep.{cname}.{grp_name(grp)}"
            if not run_preflight(ctx, grp, key, *pre):
                res.append(False)
                if not ctx.a.keep_going:
                    break
                continue
            rc, secs = ctx.run(cmd, key, omp=omp, extra_env=pre[-1])
            base = ctx.fp(f"out/{cname}")
            checks = [check_sweep(ctx, an, cname, coll, m, an_out(base, an)) for an in grp for m in models]
            rep = dict(key=key, rc=rc, seconds=round(secs, 1), models=models, checks=checks, cmd=[str(c) for c in cmd])
            ctx.report(key, rep)
            ok = rc == 0 and all(c["ok"] for c in checks)
            ctx.log(f"{key}: rc={rc} ok={ok} " + "; ".join(f"{c['analyzer']}.{c['model']} {c['windows']}/{c['expected']}" for c in checks))
            if ok:
                ctx.mark(key, ok=True, windows={f"{c['analyzer']}.{c['model']}": c["windows"] for c in checks})
            res.append(ok)
            if not ok and not ctx.a.keep_going:
                break
        return res

    if missing and not ctx.a.allow_missing:
        ctx.log(f"sweep: {len(missing)} analyzer x collection x model combinations cannot run (captures or geometry "
                f"missing); fix them, restrict with --collection/--model, or pass --allow-missing: {missing[:6]}")
        return 1
    if ctx.a.serial:
        results = run_lane("gpu") + run_lane("cpu")
    else:
        with cf.ThreadPoolExecutor(2) as ex:
            futs = [ex.submit(run_lane, lane) for lane in ("gpu", "cpu")]
            results = [x for f in futs for x in f.result()]
    return 0 if all(results) else 1


def stage_check(ctx):
    allrep, ok = [], True
    for an in ctx.analyzers():
        for cname in an["collections"]:
            coll = ctx.cfg["collections"][cname]
            out = an_out(ctx.fp(f"out/{cname}"), an)
            pres, absent = ctx.present_models(coll)
            for m in pres:
                if not (out / m / "summary.jsonl").exists():
                    allrep.append(dict(analyzer=an["name"], collection=cname, model=m, ok=False, problems=["no output"]))
                    ok = False
                    continue
                c = check_sweep(ctx, an, cname, coll, m, out)
                allrep.append(c)
                ok &= c["ok"]
            for m in absent:
                allrep.append(dict(analyzer=an["name"], collection=cname, model=m, ok=None, problems=["wl dir absent: skipped"]))
    ctx.report("check", dict(ok=ok, sweeps=allrep))
    for c in allrep:
        ctx.log(f"check {c['analyzer']}.{c['collection']}.{c['model']}: ok={c['ok']} "
                f"{c.get('windows', '-')}/{c.get('expected', '-')} clusters {c.get('clusters', '-')}/{c.get('expected_clusters', '-')} {c['problems']}")
    return 0 if ok else 1


# ------------------------------------------------------------------------------------------------ gate
def compare_rows(new, ref, abs_tol, rel_tol=None):
    keys_new, keys_ref = set(new), set(ref)
    problems = []
    if keys_new != keys_ref:
        problems.append(f"window sets differ: {len(keys_new - keys_ref)} new-only, {len(keys_ref - keys_new)} ref-only")
    worst_abs, worst_rel, n_le1e6, n_cmp, exceed, missing_keys = 0.0, 0.0, 0, 0, [], set()
    sc_worst = 0.0
    for k in sorted(keys_new & keys_ref):
        a, b = new[k]["err_mean"], ref[k]["err_mean"]
        missing_keys |= set(b) - set(a)
        wmax_abs, wmax_rel = 0.0, 0.0
        for key in set(a) & set(b):
            x, y = a[key], b[key]
            if x is None or y is None or not (math.isfinite(x) and math.isfinite(y)):
                if not (x is None and y is None) and not (isinstance(x, float) and isinstance(y, float) and math.isnan(x) and math.isnan(y)):
                    exceed.append((k, key, x, y))
                continue
            d = abs(x - y)
            wmax_abs = max(wmax_abs, d)
            wmax_rel = max(wmax_rel, d / max(abs(y), 1e-30))
        n_cmp += 1
        n_le1e6 += wmax_abs <= 1e-6
        worst_abs, worst_rel = max(worst_abs, wmax_abs), max(worst_rel, wmax_rel)
        within = wmax_abs <= abs_tol or (rel_tol is not None and wmax_rel <= rel_tol)
        if not within:
            exceed.append((k, "max", wmax_abs, wmax_rel))
        sa, sb = new[k].get("scalars", {}), ref[k].get("scalars", {})
        for key in set(sa) & set(sb):
            if key == "wall" or not isinstance(sa[key], (int, float)) or not isinstance(sb[key], (int, float)):
                continue
            if math.isfinite(sa[key]) and math.isfinite(sb[key]):
                sc_worst = max(sc_worst, abs(sa[key] - sb[key]) / max(1.0, abs(sb[key])))
    if missing_keys:
        problems.append(f"keys present in the reference but not in the new rows: {sorted(missing_keys)[:10]}")
    if exceed:
        problems.append(f"{len(exceed)} windows/keys outside tolerance, e.g. {exceed[:3]}")
    return dict(windows=n_cmp, worst_abs=worst_abs, worst_rel=worst_rel, frac_windows_le_1e6=(n_le1e6 / n_cmp) if n_cmp else None,
                scalars_worst_rel=sc_worst, abs_tol=abs_tol, rel_tol=rel_tol, problems=problems, ok=not problems)


def stage_gate(ctx):
    g = ctx.cfg["gate"]
    caps = Path(ctx.a.gate_captures).resolve() if ctx.a.gate_captures else ctx.rp(g["captures"])
    geo = ctx.rp(g["geometry"])
    refs = ctx.fp(g["refs"]) if ctx.fp(g["refs"]).exists() else ctx.rp(g["refs"])
    rep, ok = dict(captures=str(caps), geometry=str(geo), refs=str(refs), analyzers={}), True
    for grp in groups(ctx):
        an0 = grp[0]
        gtasks = [t for t in g["tasks"] if t in (an0.get("tasks") or g["tasks"])]
        gout = ctx.fp(f"gate/{grp_name(grp)}")
        cmd, omp = sweep_cmd(ctx, grp, caps, geo, g["models"], g["seqs"], gtasks, gout)
        genv = analyzer_env(ctx, grp, g.get("wl", {}), g["models"])
        if not run_preflight(ctx, grp, f"gate.{grp_name(grp)}", caps, g.get("wl", {}), g["models"], g["seqs"], gtasks,
                             gout, genv):
            ok = False
            rep["analyzers"][grp_name(grp)] = dict(preflight="failed")
            continue
        rc, secs = ctx.run(cmd, f"gate.{grp_name(grp)}", omp=omp, extra_env=genv)
        for an in grp:
            out = an_out(ctx.fp("gate"), an)
            r = dict(rc=rc, seconds=round(secs, 1), group=an.get("group"), device=ctx.device(an), dtype=an["dtype"],
                     workers=ctx.workers(an), models={})
            gate = an.get("gate")
            for m in g["models"]:
                new, lines = load_rows(out / m / "summary.jsonl")
                if gate and gate.get("ref"):
                    ref, _ = load_rows(refs / an["name"] / f"{m}.jsonl")
                    tol = gate["abs_tol"]
                    if ctx.device(an) == "cpu" and "abs_tol_cpu" in gate:
                        tol = gate["abs_tol_cpu"]
                    cmpres = compare_rows(new, ref, tol, gate.get("rel_tol"))
                    if lines != len(new):
                        cmpres["problems"].append("duplicate rows")
                        cmpres["ok"] = False
                    if not ref:
                        cmpres["problems"].append("no reference rows")
                        cmpres["ok"] = False
                else:
                    vals = [v for r_ in new.values() for v in r_["err_mean"].values()]
                    cmpres = dict(windows=len(new), smoke=True, nonfinite=sum(1 for v in vals if v is None or not math.isfinite(v)),
                                  ok=bool(new) and all(v is not None and math.isfinite(v) for v in vals))
                cmpres["wall_mean_s"] = (sum(r_.get("wall", 0) for r_ in new.values()) / len(new)) if new else None
                r["models"][m] = cmpres
                ok &= rc == 0 and cmpres["ok"]
            rep["analyzers"][an["name"]] = r
            ctx.log(f"gate {an['name']}: rc={rc} " + "; ".join(
                f"{m}: n={v.get('windows')} max|d|={v.get('worst_abs', float('nan')):.3g} ok={v['ok']}" for m, v in r["models"].items()))
    rep["ok"] = ok
    ctx.report("gate", rep)
    if ok:
        ctx.mark("gate", ok=True)
    return 0 if ok else 1


# ------------------------------------------------------------------------------------------------ pack
def stage_pack(ctx):
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    pack = ctx.root / "pack"
    pack.mkdir(exist_ok=True)
    root = ctx.root
    summ, npz, logs = [], [], []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root)
        top = rel.parts[0]
        if top in ("pack", "nokernels", "repo") or p.suffix == ".pt" or ".tmp" in p.name:
            continue
        if top == "logs":
            logs.append(rel)
        elif p.suffix == ".npz":
            npz.append(rel)
        elif top in ("out", "gate", "gate_ref", "reports", "state", "geometry", "control", "captures"):
            if top in ("captures", "control") and not (p.name.endswith(".json")):
                continue
            summ.append(rel)
    need = sum((root / r).stat().st_size for r in summ + npz + logs)
    free = shutil.disk_usage(pack).free
    if free < 1.2 * need + 2e9:
        ctx.log(f"pack: DISK GUARD need {need / 1e9:.1f} GB free {free / 1e9:.1f} GB")
        return 1
    made = {}
    for name, files, mode in ((f"summaries_{stamp}.tar.gz", summ, "w:gz"), (f"npz_{stamp}.tar", npz, "w"),
                              (f"logs_{stamp}.tar.gz", logs, "w:gz")):
        if not files:
            continue
        tpath = pack / name
        kw = dict(compresslevel=3) if mode == "w:gz" else {}
        with tarfile.open(tpath, mode, **kw) as tf:
            for rel in files:
                tf.add(root / rel, arcname=str(rel))
        with tarfile.open(tpath, "r:*") as tf:
            names = set(tf.getnames())
        if names != {str(r) for r in files}:
            ctx.log(f"pack: {name} member list mismatch")
            return 1
        made[name] = dict(files=len(files), bytes=tpath.stat().st_size, sha256=sha256_file(tpath))
    # captures: sha256 manifest from the receipts (no re-read of the .pt files)
    cap_lines = []
    for p in sorted(root.glob("captures/*/*/*.ok.json")):
        sha = json.loads(p.read_text()).get("artifact_sha256")
        cap_lines.append(f"{sha}  {p.with_suffix('').with_suffix('.pt').relative_to(root)}")
    (pack / "captures.SHA256SUMS").write_text("\n".join(cap_lines) + ("\n" if cap_lines else ""))
    with open(pack / "SHA256SUMS", "w") as fh:
        for name, v in made.items():
            fh.write(f"{v['sha256']}  {name}\n")
    ctx.report("pack", dict(stamp=stamp, tarballs=made, captures_files=len(cap_lines),
                            captures_bytes=sum((root / l.split("  ", 1)[1]).stat().st_size for l in cap_lines)))
    ctx.log(f"pack: {json.dumps({k: v['files'] for k, v in made.items()})}, captures listed: {len(cap_lines)}")
    ctx.mark("pack", ok=True, stamp=stamp)
    return 0


STAGES = dict(env=stage_env, refs=stage_refs, control=stage_control, capture=stage_capture, geometry=stage_geometry,
              gate=stage_gate, sweep=stage_sweep, check=stage_check, pack=stage_pack)
ALL = ("env", "control", "capture", "geometry", "gate", "sweep", "check", "pack")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--repo", required=True, help="repository copy (bundle root on the pod)")
    ap.add_argument("--root", required=True, help="work root F (captures, out, logs, reports, state, pack)")
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--stage", required=True, choices=sorted(STAGES) + ["all"])
    ap.add_argument("--pod", action="store_true", help="hard pod checks (CUDA, pins, HF cache)")
    ap.add_argument("--local", action="store_true", help="local dry run (no CUDA needed)")
    ap.add_argument("--vol", default=os.environ.get("VOL", "/runpod-volume"))
    ap.add_argument("--collection", action="append")
    ap.add_argument("--model", action="append")
    ap.add_argument("--analyzer", action="append")
    ap.add_argument("--device-override", default="")
    ap.add_argument("--max-workers", type=int, default=0)
    ap.add_argument("--cpu-reserve", type=int, default=4, help="cores left free when workers are 'auto'")
    ap.add_argument("--nice", type=int, default=10)
    ap.add_argument("--budget-hours", type=float, default=3.0)
    ap.add_argument("--stop-file", default="")
    ap.add_argument("--gate-captures", default="", help="override gate.captures (local dry run: iclr.rank/data/captures)")
    ap.add_argument("--refs-from", default="", help="repository whose archived results the refs stage reads")
    ap.add_argument("--python", default="")
    ap.add_argument("--serial", action="store_true", help="run the GPU and CPU lanes one after the other")
    ap.add_argument("--keep-going", action="store_true")
    ap.add_argument("--allow-missing", action="store_true", help="sweep: run what is possible when captures/geometry of some models are missing")
    a = ap.parse_args(argv)
    if a.local and a.pod:
        ap.error("--local and --pod are exclusive")
    ctx = Ctx(a)
    ctx.log(f"=== pod_driver stage={a.stage} repo={ctx.repo} root={ctx.root} config_sha256={ctx.cfg_sha[:12]} "
            f"prereg_sha256={(ctx.prereg_sha or 'none')[:12]} pod={a.pod} local={a.local}")
    if a.local and not a.serial:
        a.serial = True                      # local runs: never two lanes at once (shared server, <= 6 workers)
    stages = ALL if a.stage == "all" else (a.stage,)
    for s in stages:
        t0 = time.time()
        rc = STAGES[s](ctx)
        ctx.log(f"--- stage {s}: rc={rc} ({time.time() - t0:.0f}s)")
        if rc != 0:
            return rc
    return 0


if __name__ == "__main__":
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    raise SystemExit(main())
