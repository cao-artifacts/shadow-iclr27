"""capsweep: one shared driver for operator-level sweeps over the post-RoPE Q/K/V captures (plan step S07).

Every capture analysis in the paper walks the same grid, (model, split, task, seq, layer, head, window),
reads the captures with ``h2lab.load_capture`` and the frozen whitening with ``b0_sweep.load_geometry``,
and writes one ``summary.jsonl`` row per window with the b4 fields. This module does that walk once;
an analysis is a function ``analyze(ctx) -> {"errors", "scalars", "vectors"}`` registered on the
command line (several analyzers can share one pass over the captures).

Grid
  models   llama, qwen                     (data/captures/<model>/<task>_<seq>.L<layer>.pt)
  split    dev = seqs 0-3, test = seqs 4-7, all = 0-7 (or an explicit --seqs list)
  heads    captured tensor heads 0, 1      (original q-heads Llama 0/12, Qwen 0/16)
  windows  --windows is a comma list of window specs (see WindowSpec):
             quarter | late                 the two 32-query windows of h2lab.window_spec (b0/b4)
             quarter:L | late:L             block length L at the same anchor point (b1 uses quarter:L)
             start=N | start=N:L            a custom absolute start N (default L = 32)
           A window that does not fit (no history, or start + L > sequence length) is skipped and
           counted in run_info.json; an analyzer can also skip a window by raising SkipWindow.

Analyzers (--analyzer, repeatable)
  b4               b4_confirm.analyze (the preregistered b4 candidate set; used by repro-b4)
  h2lab            h2lab.analyze_window (the b0 candidate set)
  module:function  any function taking a Ctx; ``name=module:function`` sets the output name.
  ctx.dense() returns the dense reference (logits, reference output, p, L2/Vmax denominator) computed
  exactly as in b4_confirm, cached per window; ctx.err(out) gives the per-row L2/Vmax error.

Output
  --out ROOT: with one analyzer rows go to ROOT/<model>/summary.jsonl, with several to
  ROOT/<analyzer>/<model>/summary.jsonl. Row fields are those of results/b4_*/summary.jsonl
  (unit, model, task, seq_index, cluster, layer, head, window, q_start, scalars, err_mean,
  err_median, err_le03, err_le01, vec_mean, vec_max) plus q_len, head_index, split, wall.
  --save-npz also writes the per-row arrays (<unit>.<window>.npz, keys err.* and vec.* as in b4).
  ROOT/run_info.json records arguments, versions, code sha256, counts and wall time.

Other switches
  --device cpu|cuda (default cpu), --dtype float32 (default) | float64, --threads (default 8),
  --workers N (optional process pool over capture files; default 1 = single process),
  --f64-spotcheck K (re-run K random windows in float64 and record the fp32-fp64 differences),
  --geometry-builder module:function (compute geometry per head instead of reading --geometry),
  --resume (skip windows already present in the summary files).

Subcommands
  sweep       the driver above (default when the first argument is an option)
  repro-b4    re-run b4_confirm through this driver and compare with the archived results/b4_test
              (all 5120 windows) or a 48-window sample of results/b4_dev2; see repro_b4 below.

Captures are opened read-only; nothing is written outside --out. Set PYTHONDONTWRITEBYTECODE=1
(code/env.sh does).
"""
from __future__ import annotations

import os

if __name__ == "__main__":  # thread caps must be set before numpy/torch load their BLAS
    for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(_var, "8")
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import argparse
import glob
import hashlib
import importlib
import json
import platform
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

import h2lab
from b0_sweep import load_geometry

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DEFAULT_CAPTURES = REPO / "data" / "captures"
DEFAULT_GEOMETRY = REPO / "data" / "geometry_compact.npz"
SPLITS = {"dev": (0, 1, 2, 3), "test": (4, 5, 6, 7), "all": tuple(range(8))}
MODELS = ("llama", "qwen")
CAPTURE_RE = re.compile(r"(.+)_(\d+)\.L(\d+)\.pt")
ROW_FIELDS_B4 = ("unit", "model", "task", "seq_index", "cluster", "layer", "head", "window", "q_start",
                 "scalars", "err_mean", "err_median", "err_le03", "err_le01", "vec_mean", "vec_max")


class SkipWindow(Exception):
    """Raised by an analyzer that cannot handle a window (counted, not an error)."""


# ------------------------------------------------------------------ windows
@dataclass(frozen=True)
class WindowSpec:
    kind: str            # "quarter", "late" or "start"
    length: int = 32
    start: int | None = None

    @property
    def name(self):
        if self.kind == "start":
            return f"s{self.start}.L{self.length}"
        return self.kind if self.length == 32 else f"{self.kind}.L{self.length}"

    def resolve(self, n):
        """(name, start, length) for a sequence of n tokens, or None if the window does not fit."""
        if self.kind == "quarter":          # h2lab.window_spec / b1_block: (n // 4 // 32) * 32
            start = (n // 4 // 32) * 32
        elif self.kind == "late":           # ends where the 32-query late window ends: (n // 32) * 32
            start = (n // 32) * 32 - self.length
        else:
            start = self.start
        if start is None or start < 1 or start + self.length > n:
            return None
        return self.name, int(start), int(self.length)


def parse_windows(text):
    specs = []
    for item in [s.strip() for s in text.split(",") if s.strip()]:
        head, _, length = item.partition(":")
        length = int(length) if length else 32
        if length < 1:
            raise ValueError(f"window {item!r}: length must be >= 1")
        if head in ("quarter", "late"):
            specs.append(WindowSpec(head, length))
        elif head.startswith("start="):
            specs.append(WindowSpec("start", length, int(head.split("=", 1)[1])))
        else:
            raise ValueError(f"unknown window spec {item!r} (quarter[:L], late[:L], start=N[:L])")
    if len({s.name for s in specs}) != len(specs):
        raise ValueError(f"duplicate window specs in {text!r}")
    return specs


def _check_window_spec_matches_h2lab():
    """quarter/late with L = 32 must equal h2lab.window_spec (the b0/b2/b4 windows)."""
    for n in (4097, 7200, 9999, 16384):
        ref = h2lab.window_spec(n)
        got = [WindowSpec("quarter").resolve(n), WindowSpec("late").resolve(n)]
        assert [tuple(r) for r in ref] == got, (n, ref, got)


# ------------------------------------------------------------------ context
class Ctx:
    """Everything an analyzer sees for one (unit, window)."""

    def __init__(self, q, k, v, scale, start, length, geom, identity, info):
        self.q, self.k, self.v, self.scale = q, k, v, scale
        self.start, self.length, self.stop = start, length, start + length
        self.geom, self.identity = geom, identity
        self.info = info                     # model, task, seq_index, layer, head_index, head, window, unit, meta
        self.device, self.dtype = q.device, q.dtype
        self.cache = {}

    def __getattr__(self, name):             # ctx.model, ctx.layer, ... read through to info
        info = self.__dict__.get("info", {})
        if name in info:
            return info[name]
        raise AttributeError(name)

    def dense(self):
        """Dense reference exactly as b4_confirm.analyze computes it (cached)."""
        if "dense" not in self.cache:
            q, k, v, s, start, stop, length = self.q, self.k, self.v, self.scale, self.start, self.stop, self.length
            qw, kh, vh, kc, vc = q[start:stop], k[:start], v[:start], k[start:stop], v[start:stop]
            lh = s * qw @ kh.T
            lc = s * qw @ kc.T
            legal = torch.tril(torch.ones(length, length, dtype=torch.bool, device=self.device))
            lc = torch.where(legal, lc, torch.full_like(lc, float("-inf")))
            ref, p_ref = h2lab.softmax_output(lh, lc, vh, vc)
            vmax = torch.cummax(torch.linalg.norm(v[:stop], dim=1), dim=0).values[start:stop]
            self.cache["dense"] = dict(qw=qw, kh=kh, vh=vh, kc=kc, vc=vc, lh=lh, lc=lc, ref=ref, p_ref=p_ref,
                                       vmax=vmax, denom=torch.clamp(vmax, min=1e-30), nh=kh.shape[0])
        return self.cache["dense"]

    def err(self, out):
        d = self.dense()
        return (torch.linalg.norm(out - d["ref"], dim=1) / d["denom"]).double().cpu().numpy()


# ------------------------------------------------------------------ analyzers
def _b4_analyzer(ctx):
    import b4_confirm
    return b4_confirm.analyze(ctx.q, ctx.k, ctx.v, ctx.scale, ctx.start, ctx.length, ctx.geom, ctx.identity)


def _h2lab_analyzer(ctx):
    return h2lab.analyze_window(ctx.q, ctx.k, ctx.v, ctx.scale, ctx.start, ctx.length, ctx.geom, ctx.identity)


BUILTIN_ANALYZERS = {"b4": _b4_analyzer, "h2lab": _h2lab_analyzer}


def resolve_callable(spec):
    """'module:function' -> callable (module imported from PYTHONPATH or by file path)."""
    mod_name, _, fn_name = spec.partition(":")
    if not fn_name:
        raise ValueError(f"{spec!r}: expected module:function")
    if mod_name.endswith(".py"):
        path = Path(mod_name).resolve()
        sys.path.insert(0, str(path.parent))
        mod_name = path.stem
    return getattr(importlib.import_module(mod_name), fn_name)


def resolve_analyzers(specs):
    out = []
    for spec in specs:
        name, eq, rest = spec.partition("=")
        target = rest if eq else spec
        if target in BUILTIN_ANALYZERS:
            fn = BUILTIN_ANALYZERS[target]
            name = name if eq else target
        else:
            fn = resolve_callable(target)
            name = name if eq else f"{fn.__module__}.{fn.__name__}"
        out.append((name, fn))
    if len({n for n, _ in out}) != len(out):
        raise ValueError("analyzer names must be unique")
    return out


def summary_row(info, start, length, res, wall, split):
    errors, scalars, vectors = res.get("errors", {}), res.get("scalars", {}), res.get("vectors", {})
    row = dict(unit=info["unit"], model=info["model"], task=info["task"], seq_index=info["seq_index"],
               cluster=f"{info['task']}:{info['seq_index']}", layer=info["layer"], head=info["head"],
               window=info["window"], q_start=start, scalars=scalars,
               err_mean={n: float(np.mean(a)) for n, a in errors.items()},
               err_median={n: float(np.median(a)) for n, a in errors.items()},
               err_le03={n: float(np.mean(np.asarray(a) <= 0.03)) for n, a in errors.items()},
               err_le01={n: float(np.mean(np.asarray(a) <= 0.01)) for n, a in errors.items()},
               vec_mean={n: float(np.mean(a)) for n, a in vectors.items()},
               vec_max={n: float(np.max(a)) for n, a in vectors.items()},
               q_len=length, head_index=info["head_index"], split=split, wall=wall)
    return row


# ------------------------------------------------------------------ enumeration
def split_of(seq):
    return "dev" if seq in SPLITS["dev"] else "test" if seq in SPLITS["test"] else "other"


def list_capture_files(captures, models, seqs, tasks=None, layers=None):
    """Capture files in the b4 order: per model, sorted file names."""
    files = []
    for model in models:
        for path in sorted(glob.glob(os.path.join(str(captures), model, "*.pt"))):
            mt = CAPTURE_RE.fullmatch(os.path.basename(path))
            if not mt:
                continue
            task, seq, layer = mt.group(1), int(mt.group(2)), int(mt.group(3))
            if seq not in seqs or (tasks and task not in tasks) or (layers is not None and layer not in layers):
                continue
            files.append(dict(model=model, path=path, task=task, seq_index=seq, layer=layer))
    return files


def enumerate_jobs(files, heads, windows):
    """Flat list of (file_index, head_index, window_spec) in sweep order."""
    return [(fi, h, w) for fi in range(len(files)) for h in heads for w in windows]


# ------------------------------------------------------------------ core
class Sweeper:
    def __init__(self, analyzers, geometry, geometry_builder, device, dtype, save_npz_roots=None,
                 spot_jobs=frozenset(), done=frozenset()):
        self.analyzers = analyzers
        self.geoms = geometry
        self.geometry_builder = geometry_builder
        self.device, self.dtype = device, dtype
        self.save_npz_roots = save_npz_roots
        self.spot_jobs = spot_jobs
        self.done = done                     # (analyzer, unit, window) already written (--resume)

    def run_file(self, file_index, f, jobs):
        """jobs: list of (job_index, head_index, WindowSpec). Returns rows, skips, spot records."""
        rows, skips, spots = [], Counter(), []
        by_head = defaultdict(list)
        for j, h, w in jobs:
            by_head[h].append((j, w))
        for head_index in sorted(by_head):
            q, k, v, scale, meta = h2lab.load_capture(f["path"], head_index, self.device, self.dtype)
            identity = f"{f['model']}.L{f['layer']}.h{head_index}"   # geometry key = tensor head index
            unit = f"{f['model']}.{f['task']}_{f['seq_index']}.L{f['layer']}.h{meta['original_head_id']}"
            if self.geometry_builder is not None:
                geom = self.geometry_builder(dict(q=q, k=k, v=v, scale=scale, meta=meta, identity=identity,
                                                  model=f["model"], layer=f["layer"], head_index=head_index))
            else:
                geom = self.geoms.get(identity) if self.geoms is not None else None
            n = q.shape[0]
            for j, w in by_head[head_index]:
                resolved = w.resolve(n)
                if resolved is None:
                    skips[f"{w.name}:out_of_bounds"] += 1
                    continue
                wname, start, length = resolved
                info = dict(model=f["model"], task=f["task"], seq_index=f["seq_index"], layer=f["layer"],
                            head_index=head_index, head=meta["original_head_id"], window=wname, unit=unit,
                            meta=meta, n=n)
                ctx = Ctx(q, k, v, scale, start, length, geom, identity, info)
                results = {}
                for aname, fn in self.analyzers:
                    if (aname, unit, wname) in self.done:
                        continue
                    t1 = time.time()
                    try:
                        res = fn(ctx)
                    except SkipWindow as exc:
                        skips[f"{aname}:{wname}:skip:{exc}"] += 1
                        continue
                    wall = time.time() - t1
                    results[aname] = res
                    rows.append((aname, f["model"], summary_row(info, start, length, res, wall, split_of(f["seq_index"]))))
                    if self.save_npz_roots is not None:
                        target = os.path.join(self.save_npz_roots[aname], f["model"], f"{unit}.{wname}.npz")
                        arrays = {f"err.{nm}": a for nm, a in res.get("errors", {}).items()}
                        arrays.update({f"vec.{nm}": a for nm, a in res.get("vectors", {}).items()})
                        np.savez_compressed(target + ".tmp.npz", **arrays)
                        os.replace(target + ".tmp.npz", target)
                if j in self.spot_jobs and results:
                    spots.append(self.f64_spotcheck(q, k, v, scale, start, length, geom, identity, info, results))
            del q, k, v
        return rows, skips, spots

    def f64_spotcheck(self, q, k, v, scale, start, length, geom, identity, info, results32):
        rec = dict(unit=info["unit"], window=info["window"], q_start=start, analyzers={})
        ctx64 = Ctx(q.double(), k.double(), v.double(), scale, start, length, geom, identity, info)
        for aname, fn in self.analyzers:
            if aname not in results32:
                continue
            res64 = fn(ctx64)
            e32, e64 = results32[aname]["errors"], res64["errors"]
            per_key = {nm: dict(mean_abs=float(abs(np.mean(e32[nm]) - np.mean(e64[nm]))),
                                row_max_abs=float(np.max(np.abs(np.asarray(e32[nm]) - np.asarray(e64[nm])))))
                       for nm in e32 if nm in e64}
            rec["analyzers"][aname] = dict(
                max_mean_abs=max((d["mean_abs"] for d in per_key.values()), default=0.0),
                max_row_abs=max((d["row_max_abs"] for d in per_key.values()), default=0.0),
                per_key=per_key)
        return rec


_WORKER = {}


def _worker_init(state):
    torch.set_num_threads(state["threads"])
    _WORKER["sweeper"] = build_sweeper(state)


def _worker_run(payload):
    fi, f, jobs = payload
    return fi, _WORKER["sweeper"].run_file(fi, f, jobs)


def build_sweeper(state):
    analyzers = resolve_analyzers(state["analyzers"])
    geoms = load_geometry(state["geometry"]) if state["geometry"] and state["geometry"] != "none" else None
    builder = resolve_callable(state["geometry_builder"]) if state["geometry_builder"] else None
    return Sweeper(analyzers, geoms, builder, state["device"], getattr(torch, state["dtype"]),
                   state["npz_roots"], frozenset(state["spot_jobs"]), {tuple(d) for d in state.get("done", ())})


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_sweep(args):
    t0 = time.time()
    _check_window_spec_matches_h2lab()
    torch.set_num_threads(args.threads)
    models = [m for m in args.models.split(",") if m]
    seqs = set(int(s) for s in args.seqs.split(",")) if args.seqs else set(SPLITS[args.split])
    tasks = set(args.tasks.split(",")) if args.tasks else None
    layers = set(int(s) for s in args.layers.split(",")) if args.layers else None
    heads = [int(h) for h in args.heads.split(",")]
    windows = parse_windows(args.windows)
    analyzer_specs = args.analyzer or ["b4"]
    analyzers = resolve_analyzers(analyzer_specs)       # validate early (and fail before any work)
    names = [n for n, _ in analyzers]
    roots = {n: args.out if len(names) == 1 else os.path.join(args.out, n) for n in names}
    files = list_capture_files(args.captures, models, seqs, tasks, layers)
    if args.limit_files:
        files = files[: args.limit_files]
    jobs = enumerate_jobs(files, heads, windows)
    if args.sample_windows:
        rng = np.random.default_rng(args.sample_seed)
        by_model = defaultdict(list)
        for j, (fi, h, w) in enumerate(jobs):
            by_model[files[fi]["model"]].append(j)
        keep = set()
        per_model = args.sample_windows // max(1, len(by_model))
        for model, idx in sorted(by_model.items()):
            keep.update(int(i) for i in rng.choice(idx, size=min(per_model, len(idx)), replace=False))
        jobs = [jobs[j] for j in sorted(keep)]
    # resume: drop windows already present
    done = set()
    for n in names:
        for model in models:
            path = os.path.join(roots[n], model, "summary.jsonl")
            if os.path.exists(path) and os.path.getsize(path) > 0:
                if not args.resume:
                    raise SystemExit(f"{path} exists; use --resume or a new --out")
                with open(path) as fh:
                    for line in fh:
                        r = json.loads(line)
                        done.add((n, r["unit"], r["window"]))
    spot_rng = np.random.default_rng(args.sample_seed + 1)
    spot_jobs = set(int(i) for i in spot_rng.choice(len(jobs), size=min(args.f64_spotcheck, len(jobs)), replace=False)) if args.f64_spotcheck else set()
    for n in names:
        for model in models:
            os.makedirs(os.path.join(roots[n], model), exist_ok=True)
    state = dict(analyzers=analyzer_specs, geometry=str(args.geometry), geometry_builder=args.geometry_builder,
                 device=args.device, dtype=args.dtype, npz_roots=roots if args.save_npz else None,
                 spot_jobs=sorted(spot_jobs), threads=max(1, args.threads // max(1, args.workers)),
                 done=sorted(done))
    per_file = defaultdict(list)
    for j, (fi, h, w) in enumerate(jobs):
        per_file[fi].append((j, h, w))
    payloads = [(fi, files[fi], per_file[fi]) for fi in sorted(per_file)]
    handles = {(n, m): open(os.path.join(roots[n], m, "summary.jsonl"), "a") for n in names for m in models}
    spot_handle = open(os.path.join(args.out, "f64_spotcheck.jsonl"), "a") if spot_jobs else None
    skips, written, dup = Counter(), Counter(), 0

    def consume(result):
        nonlocal dup
        rows, sk, spots = result
        skips.update(sk)
        for aname, model, row in rows:
            if (aname, row["unit"], row["window"]) in done:
                dup += 1
                continue
            handles[(aname, model)].write(json.dumps(row) + "\n")
            written[(aname, model)] += 1
        for rec in spots:
            spot_handle.write(json.dumps(rec) + "\n")
        for h in handles.values():
            h.flush()

    def progress(i):
        if args.progress and (i % args.progress == 0 or i == len(payloads)):
            print(json.dumps(dict(files_done=i, files_total=len(payloads), rows=sum(written.values()),
                                  elapsed=round(time.time() - t0, 1))), flush=True)

    try:
        if args.workers <= 1:
            sweeper = build_sweeper(state)
            for i, (fi, f, js) in enumerate(payloads, 1):
                consume(sweeper.run_file(fi, f, js))
                progress(i)
        else:
            import multiprocessing as mp
            from concurrent.futures import ProcessPoolExecutor
            with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn"),
                                     initializer=_worker_init, initargs=(state,)) as ex:
                for i, (fi, result) in enumerate(ex.map(_worker_run, payloads), 1):
                    consume(result)
                    progress(i)
    finally:
        for h in handles.values():
            h.close()
        if spot_handle:
            spot_handle.close()
    elapsed = time.time() - t0
    code = {p.name: sha256_file(p) for p in (HERE / "capsweep.py", HERE / "h2lab.py", HERE / "b0_sweep.py", HERE / "b4_confirm.py")}
    info = dict(args=vars(args), analyzers=names, windows=[w.name for w in windows], files=len(files),
                jobs=len(jobs), rows_written={f"{a}.{m}": c for (a, m), c in sorted(written.items())},
                skipped=dict(skips), duplicates_skipped=dup, f64_spotcheck_windows=len(spot_jobs),
                elapsed_s=round(elapsed, 1), threads=args.threads, workers=args.workers,
                torch=torch.__version__, numpy=np.__version__, python=platform.python_version(),
                host_cpu=platform.processor() or platform.machine(), code_sha256=code)
    with open(os.path.join(args.out, "run_info.json"), "w") as fh:
        json.dump(info, fh, indent=1, default=str)
    print(json.dumps(dict(finished=True, rows=sum(written.values()), skipped=sum(skips.values()), elapsed=round(elapsed, 1))), flush=True)
    return info


# ------------------------------------------------------------------ repro_b4
REPRO_TOL_STRICT, REPRO_TOL_LOOSE = 1e-6, 1e-4
FRACS = (1 / 128, 1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4)


def load_rows(root):
    rows = []
    for path in sorted(glob.glob(os.path.join(str(root), "*", "summary.jsonl"))):
        with open(path) as fh:
            rows.extend(json.loads(line) for line in fh)
    return rows


def compare_rows(new_rows, ref_rows, field="err_mean"):
    ref = {(r["unit"], r["window"]): r for r in ref_rows}
    out, missing = [], []
    for r in new_rows:
        o = ref.get((r["unit"], r["window"]))
        if o is None:
            missing.append((r["unit"], r["window"]))
            continue
        if o["q_start"] != r["q_start"]:
            raise AssertionError(f"q_start differs for {r['unit']} {r['window']}: {o['q_start']} vs {r['q_start']}")
        keys = sorted(set(o[field]) | set(r[field]))
        diffs = {k: (abs(r[field][k] - o[field][k]) if k in r[field] and k in o[field] else float("inf")) for k in keys}
        worst = max(diffs, key=diffs.get)
        out.append(dict(unit=r["unit"], window=r["window"], model=r["model"], max_abs=diffs[worst], worst_key=worst,
                        n_keys_over_strict=sum(d > REPRO_TOL_STRICT for d in diffs.values()),
                        keys_over_strict={k: d for k, d in diffs.items() if d > REPRO_TOL_STRICT}))
    return out, missing


def b4_tie_diagnostics(q, k, v, scale, start, length, geom, dtype=torch.float32):
    """Why a window can differ between two fp32 runs of b4_confirm: near-ties at the top-m boundary
    of the anchor mass or of a query's own logits, and small eigengaps of the local / restricted basis."""
    stop = start + length
    qw, kh = q[start:stop], k[:start]
    nh = kh.shape[0]
    lh = scale * qw @ kh.T
    a = qw[0]
    sa = scale * (kh @ a)
    wa = torch.softmax(sa, dim=0)
    kbar = wa @ kh
    kc_ = kh - kbar
    root = torch.as_tensor(geom["root"], dtype=dtype)
    out = dict(history=nh)
    sw = torch.sort(wa.double(), descending=True).values
    sl = torch.sort(lh.double(), dim=1, descending=True).values
    for frac in FRACS:
        m = max(1, int(round(frac * nh)))
        tag = f"f{frac:.6f}"
        if m < nh:
            gap_w = float(sw[m - 1] - sw[m])
            out[f"{tag}.anchor_gap_rel"] = gap_w / max(float(sw[m - 1]), 1e-300)
            gl = (sl[:, m - 1] - sl[:, m])
            out[f"{tag}.own_logit_gap_min"] = float(gl.min())
    ck = (kc_ * wa[:, None]).T @ kc_
    joint = scale**2 * root @ ck @ root
    ev = torch.linalg.eigvalsh(((joint + joint.T) / 2).double()).flip(0)
    out["local.eig8"], out["local.eig9"] = float(ev[7]), float(ev[8])
    out["local.eigengap8_rel"] = float((ev[7] - ev[8]) / max(float(ev[0]), 1e-300))
    m = max(1, int(round(nh / 128)))
    mask = h2lab.topk_mask(wa, m)
    wtop = wa * mask
    ct = (kc_ * wtop[:, None]).T @ kc_
    jt = scale**2 * root @ ct @ root
    evt = torch.linalg.eigvalsh(((jt + jt.T) / 2).double()).flip(0)
    out["restricted.eigengap8_rel"] = float((evt[7] - evt[8]) / max(float(evt[0]), 1e-300))
    return out


def capagg_check(new_rows, ref_aggregate):
    """Cluster means / CIs of the repro rows (capagg) against the archived b4_test aggregate levels."""
    import capagg
    ref_levels = {(r[0], r[1]): r for r in json.load(open(ref_aggregate))["levels"]}
    out = []
    for (model, key), ref in sorted(ref_levels.items()):
        rs = [r for r in new_rows if r["model"] == model and r["seq_index"] in SPLITS["test"]]
        st = capagg.level_cluster_stat(rs, key)
        le = capagg.level_cluster_stat(rs, key, "err_le03")
        mean = f"{st['estimate']:.4f}"
        ci = f"[{st['ci95'][0]:.4f},{st['ci95'][1]:.4f}]" if st["ci95"] else "-"
        out.append(dict(model=model, key=key, mean=mean, ci95=ci, le3=f"{le['estimate']:.3f}",
                        ref_mean=ref[2], ref_ci95=ref[3], ref_le3=ref[4],
                        same=(mean, ci, f"{le['estimate']:.3f}") == (ref[2], ref[3], ref[4]),
                        estimate_raw=st["estimate"], ci95_raw=st["ci95"], clusters=st["clusters"]))
    return out


def run_repro_b4(args):
    split = args.split
    ref_root = Path(args.ref_root) if args.ref_root else REPO / "results" / ("b4_test" if split == "test" else "b4_dev2")
    out = Path(args.out)
    sweep_out = out / f"sweep_{split}"
    os.makedirs(out, exist_ok=True)
    sweep_args = argparse.Namespace(
        captures=args.captures, geometry=args.geometry, geometry_builder=None, out=str(sweep_out),
        models=args.models, split=split, seqs="", tasks="", layers="", heads="0,1", windows="quarter,late",
        analyzer=["b4"], device=args.device, dtype="float32", threads=args.threads, workers=args.workers,
        limit_files=args.limit_files, sample_windows=args.sample,
        sample_seed=args.sample_seed, f64_spotcheck=args.f64_spotcheck, save_npz=False, resume=args.resume,
        progress=args.progress)
    os.makedirs(sweep_out, exist_ok=True)
    info = run_sweep(sweep_args) if not args.compare_only else json.load(open(sweep_out / "run_info.json"))
    new_rows = load_rows(sweep_out)
    ref_rows = load_rows(ref_root)
    cmp_err, missing = compare_rows(new_rows, ref_rows)
    cmp_other = {fld: compare_rows(new_rows, ref_rows, fld)[0] for fld in ("err_median", "err_le03", "err_le01", "scalars", "vec_mean", "vec_max")}
    n = len(cmp_err)
    strict = sum(c["max_abs"] <= REPRO_TOL_STRICT for c in cmp_err)
    loose = sum(c["max_abs"] <= REPRO_TOL_LOOSE for c in cmp_err)
    per_model = {}
    for model in sorted({c["model"] for c in cmp_err}):
        cs = [c for c in cmp_err if c["model"] == model]
        per_model[model] = dict(windows=len(cs), le_1e6=sum(c["max_abs"] <= REPRO_TOL_STRICT for c in cs),
                                le_1e4=sum(c["max_abs"] <= REPRO_TOL_LOOSE for c in cs),
                                max_abs=max(c["max_abs"] for c in cs))
    key_max = defaultdict(float)
    for c in cmp_err:
        for kname, d in c["keys_over_strict"].items():
            key_max[kname] = max(key_max[kname], d)
    all_max = max((c["max_abs"] for c in cmp_err), default=float("nan"))
    exceed = sorted([c for c in cmp_err if c["max_abs"] > REPRO_TOL_STRICT], key=lambda c: -c["max_abs"])
    # diagnostics for every window above the strict tolerance
    if exceed and not args.no_diagnostics:
        geoms = load_geometry(args.geometry)
        by_unit = {(r["unit"], r["window"]): r for r in new_rows}
        cap_files = {}
        for c in exceed:
            r = by_unit[(c["unit"], c["window"])]
            head_index = r["head_index"]
            path = os.path.join(str(args.captures), r["model"], f"{r['task']}_{r['seq_index']}.L{r['layer']}.pt")
            if (path, head_index) not in cap_files:
                cap_files = {(path, head_index): h2lab.load_capture(path, head_index, "cpu", torch.float32)}
            q, k, v, scale, _ = cap_files[(path, head_index)]
            identity = f"{r['model']}.L{r['layer']}.h{head_index}"
            c["diagnostics"] = b4_tie_diagnostics(q, k, v, scale, r["q_start"], r["q_len"], geoms[identity])
    other_summary = {}
    for fld, cs in cmp_other.items():
        vals = [c["max_abs"] for c in cs]
        other_summary[fld] = dict(max_abs=max(vals) if vals else None,
                                  le_1e6=sum(v <= REPRO_TOL_STRICT for v in vals), windows=len(vals))
    report = dict(split=split, ref_root=str(ref_root.relative_to(REPO)) if REPO in ref_root.parents else str(ref_root),
                  windows_compared=n, windows_missing_in_ref=len(missing), ref_windows=len(ref_rows),
                  err_mean=dict(le_1e6=strict, frac_le_1e6=strict / n if n else None, le_1e4=loose,
                                frac_le_1e4=loose / n if n else None, max_abs=all_max, per_model=per_model,
                                per_key_max_over_1e6=dict(sorted(key_max.items(), key=lambda kv: -kv[1]))),
                  other_fields=other_summary, exceed_1e6=exceed,
                  acceptance_a=dict(frac_le_1e6_ge_0999=(strict / n >= 0.999) if n else None,
                                    all_le_1e4=(loose == n) if n else None,
                                    full_coverage=(n == len(ref_rows)) if split == "test" else None),
                  sweep_elapsed_s=info.get("elapsed_s"), sweep_threads=info.get("threads"),
                  sweep_workers=info.get("workers"))
    if split == "test" and not args.no_capagg:
        agg = capagg_check(new_rows, ref_root / "aggregate.json")
        report["capagg_levels"] = agg
        report["capagg_all_same"] = all(a["same"] for a in agg)
    with open(out / f"repro_b4_{split}.json", "w") as fh:
        json.dump(report, fh, indent=1)
    print(json.dumps({k: report[k] for k in ("split", "windows_compared", "err_mean", "acceptance_a")}, indent=1)[:3000])
    return report


# ------------------------------------------------------------------ CLI
def add_sweep_args(ap):
    ap.add_argument("--captures", default=str(DEFAULT_CAPTURES))
    ap.add_argument("--geometry", default=str(DEFAULT_GEOMETRY), help="geometry npz, or 'none'")
    ap.add_argument("--geometry-builder", default=None, help="module:function computing geometry per head")
    ap.add_argument("--models", default="llama,qwen")
    ap.add_argument("--split", default="test", choices=sorted(SPLITS))
    ap.add_argument("--seqs", default="", help="explicit sequence indices (overrides --split)")
    ap.add_argument("--tasks", default="")
    ap.add_argument("--layers", default="")
    ap.add_argument("--heads", default="0,1")
    ap.add_argument("--windows", default="quarter,late")
    ap.add_argument("--analyzer", action="append", help="b4 | h2lab | [name=]module:function (repeatable)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float32", choices=("float32", "float64"))
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--limit-files", type=int, default=0)
    ap.add_argument("--sample-windows", type=int, default=0, help="random windows, split evenly across models")
    ap.add_argument("--sample-seed", type=int, default=20260925)
    ap.add_argument("--f64-spotcheck", type=int, default=0)
    ap.add_argument("--save-npz", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--progress", type=int, default=20, help="print progress every N capture files (0 = off)")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd = argv.pop(0) if argv and not argv[0].startswith("-") else "sweep"
    if cmd == "sweep":
        ap = argparse.ArgumentParser(prog="capsweep.py sweep")
        add_sweep_args(ap)
        ap.add_argument("--out", required=True)
        args = ap.parse_args(argv)
        os.makedirs(args.out, exist_ok=True)
        run_sweep(args)
    elif cmd == "repro-b4":
        ap = argparse.ArgumentParser(prog="capsweep.py repro-b4")
        ap.add_argument("--captures", default=str(DEFAULT_CAPTURES))
        ap.add_argument("--geometry", default=str(DEFAULT_GEOMETRY))
        ap.add_argument("--models", default="llama,qwen")
        ap.add_argument("--split", default="test", choices=("test", "dev"))
        ap.add_argument("--sample", type=int, default=0, help="windows to sample (dev: 48)")
        ap.add_argument("--sample-seed", type=int, default=20260925)
        ap.add_argument("--ref-root", default="")
        ap.add_argument("--device", default="cpu")
        ap.add_argument("--threads", type=int, default=8)
        ap.add_argument("--workers", type=int, default=1)
        ap.add_argument("--limit-files", type=int, default=0)
        ap.add_argument("--f64-spotcheck", type=int, default=0)
        ap.add_argument("--resume", action="store_true")
        ap.add_argument("--compare-only", action="store_true", help="skip the sweep, compare an existing one")
        ap.add_argument("--no-diagnostics", action="store_true")
        ap.add_argument("--no-capagg", action="store_true")
        ap.add_argument("--progress", type=int, default=20)
        ap.add_argument("--out", required=True)
        args = ap.parse_args(argv)
        run_repro_b4(args)
    else:
        raise SystemExit(f"unknown command {cmd!r} (sweep | repro-b4)")


if __name__ == "__main__":
    main()
