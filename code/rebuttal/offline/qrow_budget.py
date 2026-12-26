"""qrow_budget: capsweep analyzer for YQb5 W1 -- question-row error of the gate against the exact budget m, on the
final block of a synthetic input (the block that holds the question), with the budget grid extended to m = N.

Derived from code/round1/S27/b6_budget_scaling.py (archived, unchanged): same selectors, remainders, metrics and
sorted-prefix computation (gatecore.gate_outputs). Changes:
  * the budget grid of a block with N history keys is
        {16, 32, 64, ...} powers of two below N  U  {round(f N): f in 1/128, 1/64, 1/32, 1/16, 1/8, 1/4}
        U  {round(f N): f in 3/8, 1/2, 5/8, 3/4, 7/8}  U  {N}
    (S27 stopped at max(4096, N/4) and excluded m = N; the S27 grid is a subset). m = N is exact attention, so its
    error must vanish up to rounding: the analyzer records it (sanity.max_err_at_N) and raises if it exceeds 1e-9;
  * question_start comes from the meta file(s) named by the environment variable QROW_META
    ("model=/path/meta.json[,model=/path/meta.json]"), never from a development-set default; the record must have
    the capture's length (checked). preflight() (python3 qrow_budget.py preflight ...) also compares the
    meta's input_sha256 with the captures before a sweep;
  * any block length L: the four anchor rows are common.anchor_rows(L) = round(k (L-1) / 3), k = 0..3
    ((0, 10, 21, 31) at L = 32, the rows of the paper).
Only windows that contain question rows are analysed (others raise SkipWindow, counted by capsweep). For the
synthetic 16K inputs the question block is the `late` window [16352, 16384) (= S27 start=16352).

Selectors  first  top m by the block-first anchor's softmax weight p_a
           max4   top m by the elementwise max of p_a over the four anchor rows
           own    each query's own top m logits (per-query top-k reference)
Remainders zero   zero-order tilted mean (logit s_a(j) + scale (q_i - q_a).kbar outside the exact set)
           drop   keys outside the exact set are dropped
Metrics    l2v = ||o_hat_i - o_i|| / Vmax_i, rel = ||o_hat_i - o_i|| / ||o_i||: mean over all rows (l2v, rel), mean
           over the question rows (l2v_q, rel_q) and median over the question rows (rel_q_med).
Summary row: scalars kind, N, n_seq, m (the grid), question_start, n_qrows, onorm/vmax means, and per
selector.remainder.metric a list over the grid ("err.<sel>.<rem>.<metric>"); errors is empty (as S27).

    source code/env.sh
    export QROW_META=llama=$R/data/wl/fd_llama3b_16k/meta.json,qwen=$R/data/wl/fd_qwen8b_16k/meta.json
    PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python3 code/anchor/capsweep.py sweep \
        --analyzer qrow=code/rebuttal/offline/qrow_budget.py:analyze --captures <root> --geometry none \
        --models llama,qwen --seqs 0,1,2,3,4,5,6,7 --tasks fwe,niah,vt --windows late \
        --dtype float64 --threads 6 --workers 6 --out <new dir>
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common                                       # noqa: E402
import gatecore                                     # noqa: E402

try:
    import capsweep
    SkipWindow = capsweep.SkipWindow
except Exception:  # pragma: no cover - unit tests import without the driver
    class SkipWindow(Exception):
        pass

FRACS_S27 = (1 / 128, 1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4)
FRACS_EXT = (3 / 8, 1 / 2, 5 / 8, 3 / 4, 7 / 8)
SELECTORS = ("first", "max4", "own")
REMAINDERS = ("zero", "drop")
SIG = 10
EXACT_TOL = 1e-9


def frac_m(n_hist, f):
    return max(1, int(round(f * n_hist)))


def m_grid_ext(n_hist):
    ms = {2 ** p for p in range(4, 64) if 2 ** p < n_hist}
    ms |= {frac_m(n_hist, f) for f in FRACS_S27 + FRACS_EXT}
    ms.add(n_hist)
    return sorted(m for m in ms if m <= n_hist)


def _r(x):
    return [float(f"{v:.{SIG}g}") for v in np.asarray(x, dtype=np.float64).ravel()]


def analyze(ctx):
    n = int(ctx.info["n"])
    qs, qrows = common.question_rows(ctx.model, ctx.task, ctx.seq_index, n, ctx.start, ctx.length)
    if qrows is None:
        raise SkipWindow("no_question_rows" if qs is not None else "no_question_meta")
    if ctx.dtype != torch.float64:
        raise ValueError("qrow_budget needs --dtype float64 (tail sums are total minus prefix)")
    dn = ctx.dense()
    qw, kh, vh, kc, vc, lh, lc = (dn[k] for k in ("qw", "kh", "vh", "kc", "vc", "lh", "lc"))
    ref, p_ref, denom = dn["ref"], dn["p_ref"], dn["denom"]
    nh = int(dn["nh"])
    L = qw.shape[0]
    grid = m_grid_ext(nh)
    anchors = common.anchor_rows(L)
    outs, info = gatecore.gate_outputs(qw, kh, vh, kc, vc, lh, lc, ctx.scale, grid, SELECTORS, anchors)
    onorm = torch.linalg.norm(ref, dim=1)
    qi = torch.as_tensor(qrows, dtype=torch.long, device=ref.device)
    sc = dict(kind="question", N=nh, n_seq=n, L=L, anchor_rows=list(anchors), m=list(grid),
              question_start=int(qs), n_qrows=int(len(qrows)), covers_end=bool(ctx.stop == n),
              vmax_mean=float(denom.mean()), onorm_mean=float(onorm.mean()), onorm_min=float(onorm.min()),
              onorm_q_mean=float(onorm[qi].mean()), vmax_q_mean=float(denom[qi].mean()),
              ref_mass_history=float(p_ref[:, :nh].sum(dim=1).mean()))
    worst_exact = 0.0
    for (sel, rem), o in outs.items():
        diff = torch.linalg.norm(o - ref[None], dim=2)                                  # [G, L]
        l2v = diff / denom[None]
        rel = diff / onorm.clamp_min(1e-30)[None]
        key = f"{sel}.{rem}"
        sc[f"err.{key}.l2v"] = _r(l2v.mean(dim=1).cpu().numpy())
        sc[f"err.{key}.rel"] = _r(rel.mean(dim=1).cpu().numpy())
        sc[f"err.{key}.l2v_q"] = _r(l2v[:, qi].mean(dim=1).cpu().numpy())
        sc[f"err.{key}.rel_q"] = _r(rel[:, qi].mean(dim=1).cpu().numpy())
        sc[f"err.{key}.rel_q_med"] = _r(torch.quantile(rel[:, qi], 0.5, dim=1).cpu().numpy())
        worst_exact = max(worst_exact, float(rel[-1].max()))
    sc["sanity.max_rel_at_N"] = worst_exact
    if worst_exact > EXACT_TOL:
        raise AssertionError(f"{ctx.unit} {ctx.window}: m = N is not exact (max rel {worst_exact:.3e})")
    # anchor tail masses on the grid (as S27)
    wa = info["wa"]
    gidx = torch.as_tensor(grid, dtype=torch.long, device=wa.device) - 1
    for sel in ("first", "max4"):
        cw = torch.cumsum(wa[info[f"order_{sel}"]], dim=0)
        sc[f"T.{sel}"] = _r((1.0 - cw[gidx]).clamp_min(0).cpu().numpy())
    return dict(errors={}, scalars=sc, vectors={})


# ------------------------------------------------------------------ preflight
def _sha_file(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def preflight(captures, meta_spec, models, seqs, tasks):
    """Check, before a sweep, that the QROW_META records belong to these captures. Two hash conventions exist:
    the meta's input_sha256 is the sha256 of the token array bytes, the capture's input_sha256 that of the .npy file.
    With <meta dir>/<seq_id>.npy present both links are checked (capture -> .npy file -> token bytes -> meta);
    otherwise only the lengths are compared and the record says sha_checked = false."""
    spec = common.parse_meta_spec(meta_spec)
    report = dict(checked=0, missing_meta=[], mismatches=[], ok=[])
    for model in models:
        for path in sorted(glob.glob(os.path.join(captures, model, "*.L0.pt"))):
            base = os.path.basename(path)[:-len(".L0.pt")]
            task, _, seq = base.rpartition("_")
            if tasks and task not in tasks or (seqs and int(seq) not in seqs):
                continue
            obj = torch.load(path, map_location="cpu", weights_only=False)
            rec = common.question_record(model, base, meta_spec)
            report["checked"] += 1
            if rec is None:
                report["missing_meta"].append(f"{model}:{base}")
                continue
            n_cap = int(obj["Q"].shape[1])
            ok = int(rec.get("seq_len", rec.get("N"))) == n_cap
            sha_checked = False
            npy = None
            for mp in spec.get(model, ()):
                cand = os.path.join(os.path.dirname(mp), f"{base}.npy")
                if os.path.exists(cand):
                    npy = cand
                    break
            if npy is not None:
                tok = np.load(npy)
                import hashlib
                ok = ok and _sha_file(npy) == obj.get("input_sha256") and \
                    hashlib.sha256(tok.tobytes()).hexdigest() == rec.get("input_sha256") and len(tok) == n_cap
                sha_checked = True
            (report["ok"] if ok else report["mismatches"]).append(
                dict(seq=f"{model}:{base}", sha_checked=sha_checked, npy=npy, meta_sha=rec.get("input_sha256"),
                     capture_sha=obj.get("input_sha256"), meta_len=rec.get("seq_len", rec.get("N")), capture_len=n_cap,
                     question_start=rec["question_start"]))
    report["meta"] = spec
    report["passed"] = not report["mismatches"] and report["checked"] > 0
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description="qrow_budget preflight: meta records vs captures")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("preflight")
    p.add_argument("--captures", required=True)
    p.add_argument("--meta", default=os.environ.get("QROW_META", ""))
    p.add_argument("--models", default="llama,qwen")
    p.add_argument("--seqs", default="")
    p.add_argument("--tasks", default="fwe,niah,vt")
    p.add_argument("--out", default="")
    args = ap.parse_args(argv)
    rep = preflight(args.captures, args.meta, [m for m in args.models.split(",") if m],
                    {int(s) for s in args.seqs.split(",") if s}, {t for t in args.tasks.split(",") if t})
    text = json.dumps(rep, indent=1)
    if args.out:
        with open(args.out, "w") as fh:
            fh.write(text + "\n")
    print(json.dumps({k: rep[k] for k in ("checked", "passed")} | {"mismatches": len(rep["mismatches"]),
                                                                  "missing_meta": len(rep["missing_meta"])}))
    if not rep["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
