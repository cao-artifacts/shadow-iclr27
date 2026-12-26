#!/usr/bin/env python3
"""CPU validation of the Experiment-2 analysis on the ARCHIVED 16K two-head captures (iclr.rank/data/captures).

Windows: the 16K control plan of longctx_config.json (items 4-7 of niah / vt / fwe; S27/S37 windows
{1024, 2048, 4096, 8192, 12288, 16320} and the question block, embedded in 128-query blocks), heads 0 and Hq/2,
every layer.  Each block runs longctx_analyzer.analyze (offline fastcfg.analyze, float64 CPU) exactly as in the pod
driver's sink.

(1) L = 32 against the archived values: for every 32-query sub-block that is an S27/S37 window, the per-sub-block means
    t32.sb<b>.<sel>.<rem>.<metric>.mean (sel first / max4, rem zero / drop, metric rel / l2v) at every budget that is
    in the archived m grid and not exact, and for the question block the question-row means t32.q.* against rel_q /
    l2v_q, are compared with results/round1/S27/per_window.jsonl (CPU float64) and with the S37 16K control rows
    (results/round1/S37/pod_out/<model>_16k_ctrl, H200 float64).  Archived values carry 7 significant digits:
    rule |new - ref| <= 1e-6 |ref| + 1e-12 per value; PASS if every value passes.
(2) L = 128 path: (a) rows 0-31 of a 128-query block with the block-first anchor equal the 32-query block at the same
    start (same history, anchor, exact set, tilt and in-block keys), zero and drop, every budget: |d| <= 1e-12;
    (b) a direct masked softmax (exact logits on the selected keys, s_a(j) + c_i or -inf elsewhere, causal block exact)
    for first and max4 (anchor rows 0, 42, 85, 127) at every budget: |d| <= 1e-10 on every row error; (c) m >= N blocks
    are exact (error 0).  (a)-(c) run on every --check-every-th file.

    source code/env.sh
    OMP_NUM_THREADS=2 nice -n 10 python3 code/rebuttal/longctx/validate_16k.py --workers 4 \
        --out results/rebuttal/longctx/dryrun/validation_16k.json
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
for _p in (_HERE, REPO / "code" / "rebuttal" / "offline", REPO / "code" / "anchor", REPO / "code" / "main_campaign" / "code"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
import torch

R = REPO / "iclr.rank"
FILE_RE = re.compile(r"(.+)_(\d+)\.L(\d+)\.pt")
RUN = {"llama": "llama_16k_ctrl", "qwen": "qwen_16k_ctrl"}
WL = {"llama": R / "data/wl/fd_llama3b_16k", "qwen": R / "data/wl/fd_qwen8b_16k"}
SELS, REMS, METS = ("first", "max4"), ("zero", "drop"), ("rel", "l2v")
REL_TOL, ABS_TOL = 1e-6, 1e-12

_W = {}


def _init(state):
    torch.set_num_threads(state["threads"])
    import longctx_analyzer as LA
    LA.configure()
    meta = ",".join(f"{m}={WL[m] / 'meta.json'}" for m in WL)
    os.environ["QROW_META"] = meta
    qs = {}
    for m in WL:
        qs[m] = {r["seq_id"]: int(r["question_start"]) for r in json.loads((WL[m] / "meta.json").read_text())}
    _W.update(LA=LA, qs=qs, check_every=state["check_every"], device=torch.device(state["device"]))


def brute_errors(q, k, v, scale, start, L, m, sel, anchors):
    """Direct masked softmax of the gate (zero / drop) for one block -> {rem: (rel [L], l2v [L])}."""
    import h2lab
    stop = start + L
    qw, kh, vh, kc, vc = q[start:stop], k[:start], v[:start], k[start:stop], v[start:stop]
    lh = scale * qw @ kh.T
    lc = scale * qw @ kc.T
    legal = torch.tril(torch.ones(L, L, dtype=torch.bool))
    lc = torch.where(legal, lc, torch.full_like(lc, float("-inf")))
    ref, _ = h2lab.softmax_output(lh, lc, vh, vc)
    vmax = torch.cummax(torch.linalg.norm(v[:stop], dim=1), dim=0).values[start:stop].clamp_min(1e-30)
    a = qw[0]
    sa = scale * (kh @ a)
    wa = torch.softmax(sa, dim=0)
    kbar = wa @ kh
    c = scale * ((qw - a) @ kbar)
    score = wa.clone()
    if sel == "max4":
        for ai in anchors[1:]:
            score = torch.maximum(score, torch.softmax(scale * (kh @ qw[ai]), dim=0))
    order = torch.argsort(score, descending=True, stable=True)[:m]
    H = torch.zeros(kh.shape[0], dtype=torch.bool)
    H[order] = True
    onorm = torch.linalg.norm(ref, dim=1).clamp_min(1e-30)
    out = {}
    for rem, other in (("zero", sa[None, :] + c[:, None]), ("drop", torch.full_like(lh, float("-inf")))):
        o, _ = h2lab.softmax_output(torch.where(H[None, :], lh, other), lc, vh, vc)
        diff = torch.linalg.norm(o - ref, dim=1)
        out[rem] = (diff / onorm, diff / vmax)
    return out


def run_file(job):
    import capsweep
    import fastcfg as FC
    import common
    model, path, fi = job
    LA = _W["LA"]
    task, item, layer = FILE_RE.fullmatch(Path(path).name).groups()
    item, layer = int(item), int(layer)
    obj = torch.load(path, map_location="cpu", weights_only=False)
    n = int(obj["input_tokens"])
    sid = f"{task}_{item}"
    qs = _W["qs"][model][sid]
    windows = LA.windows_for(RUN[model], n, qs)
    rows, checks = [], dict(identity=0.0, brute=0.0, exact=0.0, n_identity=0, n_brute=0, n_exact=0)
    t0 = time.time()
    for ti, head in enumerate(int(h) for h in obj["original_head_ids"]):
        q, k, v = (obj[x][ti].to(torch.float64) for x in ("Q", "K", "V"))
        scale = float(obj["scale"])
        for kind, start, s37 in windows:
            info = dict(model=model, task=task, seq_index=item, layer=layer, head_index=ti, head=head,
                        window=f"s{start}.L128", unit=f"{model}.{sid}.L{layer}.h{head}", meta={}, n=n)
            ctx = capsweep.Ctx(q, k, v, scale, start, 128, None, f"{model}.L{layer}.h{ti}", info)
            sc = LA.analyze(ctx)["scalars"]
            rows.append(dict(model=model, task=task, seq=item, layer=layer, head=head, kind=kind, q_start=start,
                             s37_starts=s37, unit=info["unit"], scalars=sc))
            if fi % _W["check_every"] == 0:
                r128, m128 = FC.block_errors(q, k, v, scale, start, 128)
                r32, m32 = FC.block_errors(q, k, v, scale, start, 32)
                for rem in REMS:
                    for met in METS:
                        d = (r128[("first", rem)][met][:, :32] - r32[("first", rem)][met]).abs().max().item()
                        checks["identity"] = max(checks["identity"], d)
                        checks["n_identity"] += 1
                anchors = common.anchor_rows(128)
                for li, (m_eff, ex) in enumerate(zip(m128["eff"], m128["exact"])):
                    if ex:
                        z = max(r128[(s, rm)][mt][li].abs().max().item() for s in SELS for rm in REMS for mt in METS)
                        checks["exact"] = max(checks["exact"], z)
                        checks["n_exact"] += 1
                        continue
                    for sel in SELS:
                        bf = brute_errors(q, k, v, scale, start, 128, m_eff, sel, anchors)
                        for rem in REMS:
                            for j, met in enumerate(METS):
                                d = (r128[(sel, rem)][met][li] - bf[rem][j]).abs().max().item()
                                checks["brute"] = max(checks["brute"], d)
                                checks["n_brute"] += 1
            del ctx
    return dict(rows=rows, checks=checks, wall=time.time() - t0, model=model)


def load_archived(model):
    s27 = {}
    with open(REPO / "results/round1/S27/per_window.jsonl") as fh:
        for line in fh:
            r = json.loads(line)
            if r["model"] == model and r["seq"] in (4, 5, 6, 7) and r["task"] in ("niah", "vt", "fwe"):
                s27[(r["unit"], r["window"])] = r
    s37 = {}
    for p in glob.glob(str(REPO / f"results/round1/S37/pod_out/{RUN[model]}/rows/*.jsonl")):
        if p.endswith(".fingerprint.jsonl"):
            continue
        for line in open(p):
            r = json.loads(line)
            s37[(r["unit"], r["window"])] = dict(r["scalars"], unit=r["unit"])
    return s27, s37


def compare(rows, arch, name):
    labels = None
    n_val = n_fail = n_win = n_missing = 0
    worst = 0.0
    fails = []
    per_kind = defaultdict(int)
    for r in rows:
        sc = r["scalars"]
        labels = sc["labels"]
        for b, N in enumerate(r["s37_starts"]):
            if N is None:
                continue
            a = arch.get((r["unit"], f"s{N}.L32"))
            if a is None:
                n_missing += 1
                continue
            n_win += 1
            per_kind[r["kind"]] += 1
            m_eff = sc[f"t32.sb{b}.m_eff"]
            idx = {m: i for i, m in enumerate(a["m"])}
            for sel in SELS:
                for rem in REMS:
                    for met in METS:
                        pairs = [(sc[f"t32.sb{b}.{sel}.{rem}.{met}.mean"], a[f"err.{sel}.{rem}.{met}"])]
                        if r["kind"] == "question":
                            pairs.append((sc[f"t32.q.{sel}.{rem}.{met}.mean"], a[f"err.{sel}.{rem}.{met}_q"]))
                        for new, old in pairs:
                            for li, m in enumerate(m_eff):
                                if m not in idx or m >= int(a["N"]):
                                    continue
                                x, y = float(new[li]), float(old[idx[m]])
                                d = abs(x - y)
                                n_val += 1
                                worst = max(worst, d / max(abs(y), 1e-300))
                                if d > REL_TOL * abs(y) + ABS_TOL:
                                    n_fail += 1
                                    if len(fails) < 20:
                                        fails.append(dict(unit=r["unit"], N=N, sel=sel, rem=rem, met=met, m=m, new=x, ref=y))
    return dict(reference=name, windows_compared=n_win, by_kind=dict(per_kind), missing=n_missing, values=n_val,
                failing=n_fail, max_rel_diff=float(f"{worst:.3g}"), rule=f"|d| <= {REL_TOL} |ref| + {ABS_TOL}",
                pass_=bool(n_win > 0 and n_fail == 0), failures=fails, labels=labels)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default="llama,qwen")
    ap.add_argument("--items", default="4,5,6,7")
    ap.add_argument("--layers", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--check-every", type=int, default=10, help="run the L=128 path checks on every k-th file")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--rows-out", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.workers > 4:
        raise SystemExit("shared server: at most 4 worker processes")
    items = {int(x) for x in a.items.split(",")}
    layers = None if a.layers is None else {int(x) for x in a.layers.split(",")}
    jobs = []
    for m in a.models.split(","):
        for p in sorted(glob.glob(str(R / "data" / "captures" / m / "*.pt"))):
            mt = FILE_RE.fullmatch(os.path.basename(p))
            if mt and mt.group(1) in ("niah", "vt", "fwe") and int(mt.group(2)) in items and (layers is None or int(mt.group(3)) in layers):
                jobs.append((m, p, len(jobs)))
    t0 = time.time()
    state = dict(threads=a.threads, check_every=a.check_every, device=a.device)
    if a.workers <= 1:
        _init(state)
        results = map(run_file, jobs)
    else:
        pool = get_context("spawn").Pool(a.workers, initializer=_init, initargs=(state,))
        results = pool.imap(run_file, jobs, chunksize=1)
    rows = defaultdict(list)
    checks = defaultdict(lambda: dict(identity=0.0, brute=0.0, exact=0.0, n_identity=0, n_brute=0, n_exact=0))
    walls = defaultdict(float)
    for i, res in enumerate(results):
        m = res["model"]
        rows[m].extend(res["rows"])
        walls[m] += res["wall"]
        c = checks[m]
        for k in ("identity", "brute", "exact"):
            c[k] = max(c[k], res["checks"][k])
            c[f"n_{k}"] += res["checks"][f"n_{k}"]
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(jobs)} files, {time.time() - t0:.0f}s", flush=True)
    import longctx_analyzer as LA
    rep = dict(script=str(Path(__file__).relative_to(REPO)), analyser_sha256=LA.source_digests(), torch=torch.__version__,
               files=len(jobs), wall_s=None, models={})
    for m, rs in rows.items():
        s27, s37 = load_archived(m)
        c = checks[m]
        l128 = dict(identity_rows0_31_max_abs=c["identity"], identity_checks=c["n_identity"],
                    brute_force_max_abs=c["brute"], brute_checks=c["n_brute"], exact_block_max_err=c["exact"],
                    exact_checks=c["n_exact"],
                    pass_=bool(c["identity"] <= 1e-12 and c["brute"] <= 1e-10 and c["exact"] == 0.0
                               and c["n_identity"] > 0 and c["n_brute"] > 0))
        rep["models"][m] = dict(blocks=len(rs), vs_s27=compare(rs, s27, "results/round1/S27/per_window.jsonl"),
                                vs_s37=compare(rs, s37, f"results/round1/S37/pod_out/{RUN[m]}"), l128_path=l128,
                                cpu_wall_s_per_block=round(walls[m] / max(1, len(rs)), 4),
                                cpu_threads_per_worker=a.threads)
        if a.rows_out:
            Path(a.rows_out).parent.mkdir(parents=True, exist_ok=True)
            with open(Path(a.rows_out).with_suffix(f".{m}.jsonl"), "w") as fh:
                for r in rs:
                    fh.write(json.dumps(r, separators=(",", ":")) + "\n")
    rep["wall_s"] = round(time.time() - t0, 1)
    rep["pass_"] = bool(rep["models"] and all(v["vs_s27"]["pass_"] and v["vs_s37"]["pass_"] and v["l128_path"]["pass_"]
                                               for v in rep["models"].values()))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1, sort_keys=True) + "\n")
    print(json.dumps({m: dict(s27=(v["vs_s27"]["windows_compared"], v["vs_s27"]["failing"], v["vs_s27"]["max_rel_diff"]),
                              s37=(v["vs_s37"]["windows_compared"], v["vs_s37"]["failing"], v["vs_s37"]["max_rel_diff"]),
                              l128=v["l128_path"]) for m, v in rep["models"].items()} | dict(pass_=rep["pass_"]), indent=1))
    return 0 if rep["pass_"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
