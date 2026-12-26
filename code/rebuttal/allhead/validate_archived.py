#!/usr/bin/env python3
"""Validation (a) of the extended all-head analyser on the ARCHIVED two-head captures (heads 0 and Hq/2).

For every capture file iclr.rank/data/captures/<model>/<task>_<item>.L<layer>.pt of the selected items and both
windows (quarter, late), allhead_ext.analyze_batch_ext runs on the two stored heads at once (geometry_compact, the
geometry of T6/S22/b4) and is compared with the archived window rows:

  S36   results/round1/S36/allhead/<model>/summary.jsonl  (GPU float32, S36 refit geometry): every numeric err_mean /
        scalars key the S36 part shares with the row, except gqa.* (the union over a KV group needs all its heads),
        in three groups with the archived S36 rules:
          S36_core      errors, energies, masses, ESS, entropy, S25 means/medians, sink: max(1e-4, 1% rel) per value
                        (= S36 acceptance (1)(b)); a window passes when all its values pass; >= 99% of windows;
          S36_angles    principal-angle keys f<tag>.sinF, f<tag>.maxang, f0.007812.cos (float32 J and J_H, eigenvectors
                        sensitive to small eigen-gaps): the tests_s36.py rule (3), |d sinF|, |d cos| <= 2e-3 and
                        |d maxang| <= 0.5 deg; >= 99% of windows;
          S36_discrete  S25 shares of rows (s25.*_ge08, multiples of 1/32): |d| <= 1/32 (one row of 32); >= 99%.
        The uniform 1% rule is reported as S36_uniform (all keys of the three groups) for transparency.
  T6a   results/round2/T6/t6a/<model>/summary.jsonl (CPU float64): err_mean p2, diag, gate128_zero, gate128_p2,
        gate128_exactexp, gate128_p2_projexact vs t6a.*; scalars ess, mass_H, mass_S, gate128.m;
        tolerance |d| <= 1e-9 max(1, |ref|) (same float64 arithmetic, batched over heads).
  T6b   results/round2/T6/t6b/<model>/summary.jsonl (float32 path + float64 spectra): scalars f<tag>.r8.cap,
        .r8.E, .r8.maxang, .r8.sinF, .M, .m, J_trace, J_gap8_rel, ess, mass_S vs t6b.*; tolerance 1e-9 max(1,|ref|)
        (angles: degrees, same rule); and the restricted-basis ERROR f0.007812.restricted.r8 (float64 basis) vs the S36
        part's local.r8.exactexp.restricted_f128 (float32 basis) with the S36 tolerance (informative: two precision paths).
  S22   results/round1/S22/b6_subspace/test/<model>/summary.jsonl: scalars f0.007812.r8.{cap,E,maxang,sinF} (1e-9 rule)
        and err_mean local.r8.exactexp, global.r8.exactexp (S36 tolerance; S22 float32 vs S36 float32 batched).

    source code/env.sh
    OMP_NUM_THREADS=2 nice -n 10 python3 code/rebuttal/allhead/validate_archived.py --workers 4 \
        --out results/rebuttal/allhead/dryrun/validation_archived.json
Options: --models, --items (default 4,5,6,7 = the archived test split), --tasks, --layers, --device (cuda on the pod).
Exit 0 = every comparison passes its rule (S36: >= 99% of windows; T6a/T6b/S22 float64 rules: 100%).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "2")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import argparse
from collections import defaultdict
import glob
import json
import math
from multiprocessing import get_context
from pathlib import Path
import re
import sys
import time

_HERE = Path(__file__).resolve().parent
REPO = _HERE.parents[2]
for _p in (_HERE, REPO / "code" / "round1" / "S36", REPO / "code" / "anchor", REPO / "code" / "main_campaign" / "code"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
import torch

R = REPO / "iclr.rank"
FILE_RE = re.compile(r"(.+)_(\d+)\.L(\d+)\.pt")
S36_TOL_REL, S36_TOL_ABS = 0.01, 1e-4
F64_TOL = 1e-9
T6A_ERR = {"p2": "t6a.p2", "diag": "t6a.diag", "gate128_zero": "t6a.gate128_zero", "gate128_p2": "t6a.gate128_p2",
           "gate128_exactexp": "t6a.gate128_exactexp", "gate128_p2_projexact": "t6a.gate128_p2_projexact"}
T6A_SC = {"ess": "t6a.ess", "mass_H": "t6a.mass_H", "mass_S": "t6a.mass_S", "gate128.m": "t6a.m128"}
T6B_SC = {"J_trace": "t6b.J_trace", "J_gap8_rel": "t6b.J_gap8_rel", "ess": "t6b.ess", "mass_S": "t6b.mass_S"}
for _t in ("f0.007812", "f0.015625"):
    T6B_SC.update({f"{_t}.r8.cap": f"t6b.{_t}.r8.cap", f"{_t}.r8.E": f"t6b.{_t}.r8.E", f"{_t}.r8.maxang": f"t6b.{_t}.r8.maxang",
                   f"{_t}.r8.sinF": f"t6b.{_t}.r8.sinF", f"{_t}.M": f"t6b.{_t}.M", f"{_t}.m": f"t6b.{_t}.m"})
S22_SC = {f"f0.007812.r8.{k}": f"t6b.f0.007812.r8.{k}" for k in ("cap", "E", "maxang", "sinF")}
S22_ERR = {"local.r8.exactexp": "local.r8.exactexp", "global.r8.exactexp": "global.r8.exactexp",
           "f0.007812.restricted.r8": "local.r8.exactexp.restricted_f128"}
SOURCES = {
    "S36": "results/round1/S36/allhead/{m}/summary.jsonl",
    "T6a": "results/round2/T6/t6a/{m}/summary.jsonl",
    "T6b": "results/round2/T6/t6b/{m}/summary.jsonl",
    "S22": "results/round1/S22/b6_subspace/test/{m}/summary.jsonl",
}


def ok_s36(new, old):
    d = abs(new - old)
    return d <= max(S36_TOL_ABS, S36_TOL_REL * abs(old)), d


def ok_f64(new, old):
    d = abs(new - old)
    return d <= F64_TOL * max(1.0, abs(old)), d


def load_index(path, keyfn, want):
    """Rows of one archived jsonl whose key is in `want` (streamed; the S36 files are 0.3 GB)."""
    out = {}
    with open(path) as fh:
        for line in fh:
            r = json.loads(line)
            k = keyfn(r)
            if k in want:
                out[k] = r
    return out


# ------------------------------------------------------------------------------------------ worker
_W = {}


def _init(state):
    torch.set_num_threads(state["threads"])
    import allhead_ext as AX
    from b0_sweep import load_geometry
    _W.update(AX=AX, geoms=load_geometry(state["geometry"]), device=torch.device(state["device"]))


def run_file(job):
    """job = (model, path) -> list of per-(head, window) dicts with every value the comparisons use."""
    import h2lab
    model, path = job
    AX, geoms, device = _W["AX"], _W["geoms"], _W["device"]
    obj = torch.load(path, map_location="cpu", weights_only=False)
    task, item, layer = FILE_RE.fullmatch(Path(path).name).groups()
    item, layer = int(item), int(layer)
    q, k, v = (obj[x].to(device) for x in ("Q", "K", "V"))
    heads = [int(h) for h in obj["original_head_ids"]]
    geo = AX.geometry_tensors(geoms, [f"{model}.L{layer}.h{j}" for j in range(len(heads))], device)
    out = []
    t0 = time.time()
    for wname, start, length in h2lab.window_spec(q.shape[1]):
        res = AX.analyze_batch_ext(q, k, v, float(obj["scale"]), start, length, geo, kv_ids=list(obj["original_kv_ids"]))
        for j, h in enumerate(heads):
            u = AX.unpack(res, j)
            out.append(dict(model=model, task=task, seq_index=item, layer=layer, head=h, head_index=j, window=wname,
                            q_start=start, err_mean=u["err_mean"], scalars=u["scalars"], pred=u["pred"]))
    return dict(rows=out, wall=time.time() - t0, file=str(path))


# ------------------------------------------------------------------------------------------ compare
def flat_numeric(d):
    """{key: float or list of floats} restricted to numeric entries."""
    out = {}
    for k, v in d.items():
        if isinstance(v, bool):
            continue
        if isinstance(v, (int, float)):
            out[k] = [float(v)]
        elif isinstance(v, list) and v and all(isinstance(x, (int, float)) for x in v):
            out[k] = [float(x) for x in v]
    return out


class Tally:
    def __init__(self, rule):
        self.rule = rule
        self.windows = self.pass_windows = 0
        self.per_key = defaultdict(lambda: dict(n=0, fail=0, max_abs=0.0, max_rel=0.0))
        self.fail = []
        self.missing = 0

    def add(self, label, pairs, check):
        okw = True
        for key, new, old in pairs:
            for a, b in zip(new, old):
                if not (math.isfinite(a) and math.isfinite(b)):
                    good, d = (a == b) or (math.isnan(a) and math.isnan(b)), 0.0
                else:
                    good, d = check(a, b)
                pk = self.per_key[key]
                pk["n"] += 1
                pk["max_abs"] = max(pk["max_abs"], d)
                if abs(b) >= 1e-3:
                    pk["max_rel"] = max(pk["max_rel"], d / abs(b))
                if not good:
                    pk["fail"] += 1
                    okw = False
        self.windows += 1
        self.pass_windows += okw
        if not okw and len(self.fail) < 30:
            self.fail.append(label)

    def report(self, need):
        share = self.pass_windows / self.windows if self.windows else 0.0
        keys = {k: dict(v, max_abs=float(f"{v['max_abs']:.3g}"), max_rel=float(f"{v['max_rel']:.3g}"))
                for k, v in sorted(self.per_key.items())}
        worst = sorted(keys.items(), key=lambda kv: -kv[1]["max_abs"])[:8]
        return dict(rule=self.rule, windows=self.windows, windows_pass=self.pass_windows, share_pass=round(share, 6),
                    required_share=need, pass_=bool(self.windows > 0 and share >= need), missing_rows=self.missing,
                    values=sum(v["n"] for v in keys.values()), failing_values=sum(v["fail"] for v in keys.values()),
                    max_abs=max((v["max_abs"] for v in keys.values()), default=0.0),
                    max_rel_where_ref_ge_1e3=max((v["max_rel"] for v in keys.values()), default=0.0),
                    worst_keys=dict(worst), failures=self.fail, per_key=keys)


ANGLE_KEYS = ("sinF", "maxang", "cos")


def s36_group(key):
    if key.startswith("s25.") and key.endswith("_ge08"):
        return "S36_discrete"
    if key.startswith("f0.") and key.rsplit(".", 1)[-1] in ANGLE_KEYS:
        return "S36_angles"
    return "S36_core"


def ok_angle(key):
    lim = 0.5 if key.endswith("maxang") else 2e-3

    def check(new, old):
        d = abs(new - old)
        return d <= lim, d
    return check


def ok_discrete(new, old):
    d = abs(new - old)
    return d <= 1 / 32 + 1e-9, d


def compare_model(model, rows, archive):
    hq = {"llama": 24, "qwen": 32}[model]
    T = dict(S36_uniform=Tally("all S36 keys: per value max(1e-4, 1% rel); window passes if all values pass; reported only"),
             S36_core=Tally("errors/energy/mass/ESS/S25 means: per value max(1e-4, 1% rel); >= 99% windows"),
             S36_angles=Tally("principal angles: |d sinF|,|d cos| <= 2e-3, |d maxang| <= 0.5 deg (tests_s36 rule 3); >= 99% windows"),
             S36_discrete=Tally("S25 row shares: |d| <= 1/32; >= 99% windows"),
             T6a=Tally(f"per value |d| <= {F64_TOL} max(1, |ref|); 100% windows"),
             T6b=Tally(f"per value |d| <= {F64_TOL} max(1, |ref|); 100% windows"),
             T6b_restricted_error=Tally("t6b f0.007812.restricted.r8 (float64 basis) vs S36 restricted_f128 (float32 basis): S36 tolerance; >= 99% windows"),
             S22=Tally(f"capture/E/angles: |d| <= {F64_TOL} max(1, |ref|); 100% windows"),
             S22_errors=Tally("local/global/restricted r8 errors: S36 tolerance; >= 99% windows"))
    for r in rows:
        label = f"{r['task']}_{r['seq_index']} L{r['layer']} h{r['head']} {r['window']}"
        unit = f"{model}.{r['task']}_{r['seq_index']}.L{r['layer']}.h{r['head']}"
        a = archive["S36"].get((r["task"], r["seq_index"], r["layer"], r["head"], r["window"]))
        if a is None:
            T["S36_uniform"].missing += 1
        else:
            pairs = []
            for src_new, src_old in ((r["err_mean"], a["err_mean"]), (r["scalars"], a["scalars"])):
                fo, fn = flat_numeric(src_old), flat_numeric(src_new)
                pairs += [(k, fn[k], fo[k]) for k in fo if k in fn and not k.startswith("gqa.")]
            T["S36_uniform"].add(label, pairs, ok_s36)
            T["S36_core"].add(label, [x for x in pairs if s36_group(x[0]) == "S36_core"], ok_s36)
            T["S36_discrete"].add(label, [x for x in pairs if s36_group(x[0]) == "S36_discrete"], ok_discrete)
            ang = [x for x in pairs if s36_group(x[0]) == "S36_angles"]
            okw = True
            for key, new, old in ang:          # per-key tolerance
                sub = Tally("")
                sub.add(label, [(key, new, old)], ok_angle(key))
                okw &= sub.pass_windows == 1
                pk = T["S36_angles"].per_key[key]
                spk = sub.per_key[key]
                pk["n"] += spk["n"]
                pk["fail"] += spk["fail"]
                pk["max_abs"] = max(pk["max_abs"], spk["max_abs"])
                pk["max_rel"] = max(pk["max_rel"], spk["max_rel"])
            T["S36_angles"].windows += 1
            T["S36_angles"].pass_windows += okw
            if not okw and len(T["S36_angles"].fail) < 30:
                T["S36_angles"].fail.append(label)
        for src, emap, smap in (("T6a", T6A_ERR, T6A_SC), ("T6b", {}, T6B_SC)):
            a = archive[src].get((unit, r["window"]))
            if a is None:
                T[src].missing += 1
                continue
            pairs = [(k, [r["err_mean"][kn]], [a["err_mean"][k]]) for k, kn in emap.items()]
            pairs += [(k, [r["scalars"][kn]], [float(a["scalars"][k])]) for k, kn in smap.items()]
            T[src].add(label, pairs, ok_f64)
            if src == "T6b":
                T["T6b_restricted_error"].add(label, [("restricted.r8", [r["err_mean"]["local.r8.exactexp.restricted_f128"]],
                                                       [a["err_mean"]["f0.007812.restricted.r8"]])], ok_s36)
        a = archive["S22"].get((unit, r["window"]))
        if a is None:
            T["S22"].missing += 1
        else:
            T["S22"].add(label, [(k, [r["scalars"][kn]], [a["scalars"][k]]) for k, kn in S22_SC.items()], ok_f64)
            T["S22_errors"].add(label, [(k, [r["err_mean"][kn]], [a["err_mean"][k]]) for k, kn in S22_ERR.items()], ok_s36)
    need = dict(S36_uniform=0.0, S36_core=0.99, S36_angles=0.99, S36_discrete=0.99, T6a=1.0, T6b=1.0, T6b_restricted_error=0.99, S22=1.0, S22_errors=0.99)
    rep = {k: t.report(need[k]) for k, t in T.items()}
    rep["rows"] = len(rows)
    rep["heads"] = sorted({r["head"] for r in rows})
    rep["check_heads_expected"] = [0, hq // 2]
    return rep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default="llama,qwen")
    ap.add_argument("--items", default="4,5,6,7")
    ap.add_argument("--tasks", default="niah,vt,fwe,lb_hotpotqa,lb_2wikimqa")
    ap.add_argument("--layers", default=None, help="comma list (default all)")
    ap.add_argument("--captures", default=str(R / "data" / "captures"))
    ap.add_argument("--geometry", default=str(R / "data" / "geometry_compact.npz"))
    ap.add_argument("--archive-root", default=str(REPO), help="root holding results/round1/S36 etc. (bundle root on the pod)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--rows-out", default=None, help="optional jsonl of the new rows")
    ap.add_argument("--from-rows", default=None, help="skip the analysis: compare rows saved by --rows-out (prefix)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.workers > 4:
        raise SystemExit("shared server: at most 4 worker processes")
    items, tasks = {int(x) for x in a.items.split(",")}, set(a.tasks.split(","))
    layers = None if a.layers is None else {int(x) for x in a.layers.split(",")}
    t0 = time.time()
    jobs = []
    for m in a.models.split(","):
        for p in sorted(glob.glob(os.path.join(a.captures, m, "*.pt"))):
            mt = FILE_RE.fullmatch(os.path.basename(p))
            if mt and int(mt.group(2)) in items and mt.group(1) in tasks and (layers is None or int(mt.group(3)) in layers):
                jobs.append((m, p))
    state = dict(threads=a.threads, geometry=a.geometry, device=a.device)
    rows = defaultdict(list)
    walls = []
    if a.from_rows:
        jobs_done = []
        for m in a.models.split(","):
            p = Path(a.from_rows).with_suffix(f".{m}.jsonl")
            rows[m] = [json.loads(x) for x in p.read_text().splitlines()]
        results = []
    elif a.workers <= 1 or a.device != "cpu":
        _init(state)
        results = map(run_file, jobs)
    else:
        pool = get_context("spawn").Pool(a.workers, initializer=_init, initargs=(state,))
        results = pool.imap(run_file, jobs, chunksize=1)
    for i, res in enumerate(results):
        m = res["rows"][0]["model"]
        rows[m].extend(res["rows"])
        walls.append(res["wall"])
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(jobs)} files, {time.time() - t0:.0f}s", flush=True)
    report = dict(script=str(Path(__file__).relative_to(REPO)), geometry=a.geometry, device=a.device,
                  torch=torch.__version__, items=sorted(items), tasks=sorted(tasks), layers=None if layers is None else sorted(layers),
                  files=len(jobs), analysis_wall_s_sum=round(sum(walls), 1), models={})
    for m, rs in rows.items():
        want_s36 = {(r["task"], r["seq_index"], r["layer"], r["head"], r["window"]) for r in rs}
        want_unit = {(f"{m}.{r['task']}_{r['seq_index']}.L{r['layer']}.h{r['head']}", r["window"]) for r in rs}
        arch = {}
        for src, tmpl in SOURCES.items():
            path = Path(a.archive_root) / tmpl.format(m=m)
            if src == "S36":
                arch[src] = load_index(path, lambda r: (r["task"], r["seq_index"], r["layer"], r["head"], r["window"]), want_s36)
            else:
                arch[src] = load_index(path, lambda r: (r["unit"], r["window"]), want_unit)
        report["models"][m] = compare_model(m, rs, arch)
        if a.rows_out:
            Path(a.rows_out).parent.mkdir(parents=True, exist_ok=True)      # pod gate: $OUT/gate may not exist yet
            with open(Path(a.rows_out).with_suffix(f".{m}.jsonl"), "w") as fh:
                for r in rs:
                    fh.write(json.dumps(r, separators=(",", ":")) + "\n")
    report["wall_s"] = round(time.time() - t0, 1)
    checks = [v["pass_"] for mr in report["models"].values() for k, v in mr.items() if isinstance(v, dict) and "pass_" in v]
    report["pass_"] = bool(checks and all(checks))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    summ = {m: {k: (v["share_pass"], v["max_abs"], v["missing_rows"]) for k, v in mr.items() if isinstance(v, dict) and "share_pass" in v}
            for m, mr in report["models"].items()}
    print(json.dumps(dict(pass_=report["pass_"], files=len(jobs), wall_s=report["wall_s"], summary=summ), indent=1))
    return 0 if report["pass_"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
