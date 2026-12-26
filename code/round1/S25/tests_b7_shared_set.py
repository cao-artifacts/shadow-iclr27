"""Checks for b7_shared_set (S25). CPU, single thread, about 1-2 minutes.

1. Fast path (rank-1 zero-order remainder, thresholded own sets) against an explicit b1_block-style
   implementation (mixed logits + h2lab.softmax_output, torch.softmax, h2lab.topk_mask) on real windows of
   every position (quarter / late / pre-question, L = 32 and 256, a LongBench unit with N not a multiple
   of 32): every error, history-conditional error, mass, overlap, contribution; max |diff| <= 1e-5.
2. Persistence and the intersection / union fractions against a brute-force per-key loop.
3. Archived GPU arrays: results/pod_results/b1 (dev, quarter, L = 32..256; first/prev zero-order and drop,
   own drop, overlap) and results/pod_results/b4_test (test, late L = 32; gate.anchor_mass N/64 zero-order,
   drop and own drop): max |diff| <= 1e-5 (CPU fp32 vs GPU fp32).
4. Window bookkeeping: pre-question block ends at floor(qs/32)*32 - 32 = 16320 for every captured synthetic
   item; LongBench / misplaced custom windows raise SkipWindow; question rows are flagged.
Exit code 0 when all checks pass.
"""
from __future__ import annotations

import json
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import torch

torch.set_num_threads(1)
import capsweep
import h2lab
import b7_shared_set as b7

REPO = b7.REPO
FAILS = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        FAILS.append(name)


def make_ctx(model, task, seq, layer, head_index, spec):
    path = REPO / "data" / "captures" / model / f"{task}_{seq}.L{layer}.pt"
    q, k, v, scale, meta = h2lab.load_capture(str(path), head_index, "cpu", torch.float32)
    w = capsweep.parse_windows(spec)[0]
    r = w.resolve(q.shape[0])
    if r is None:
        return None
    name, start, L = r
    info = dict(model=model, task=task, seq_index=seq, layer=layer, head_index=head_index,
                head=meta["original_head_id"], window=name, unit=f"{model}.{task}_{seq}.L{layer}.h{meta['original_head_id']}",
                meta=meta, n=q.shape[0])
    return capsweep.Ctx(q, k, v, scale, start, L, None, "x", info)


def explicit(ctx):
    """b1_block-style reference for the main per-(anchor, m) quantities."""
    d = ctx.dense()
    q, scale, start, L = ctx.q, ctx.scale, ctx.start, ctx.length
    qw, kh, vh, vc, lh, lc, ref, p_ref, denom = (d[x] for x in ("qw", "kh", "vh", "vc", "lh", "lc", "ref", "p_ref", "denom"))
    nh = kh.shape[0]
    P = p_ref[:, :nh]
    h = P.sum(dim=1)
    pi = torch.softmax(lh, dim=1)
    o_hist = pi @ vh
    ninf = torch.full_like(lh, float("-inf"))

    def anc(a):
        sa = scale * (kh @ a)
        wa = torch.softmax(sa, dim=0)
        kbar = wa @ kh
        return sa, wa, sa[None, :] + scale * ((qw - a) @ kbar)[:, None]

    sa0, wa0, base0 = anc(qw[0])
    sap, wap, basep = anc(q[start - 1])
    m4 = wa0.clone()
    for r in b7.max4_rows(L)[1:]:
        m4 = torch.maximum(m4, anc(qw[r])[1])
    specs = {"first": (wa0, base0), "prev": (wap, basep), "max4": (m4, base0)}
    out = {}
    for an in b7.ANCHORS:
        score, base = specs[an]
        for frac in b7.ANCHOR_FRACS[an]:
            m = b7.mcount(frac, nh)
            H = h2lab.topk_mask(score, m)
            own = h2lab.topk_mask(lh, m)
            res = {}
            for rem, alt in (("zo", base), ("drop", ninf)):
                mixed = torch.where(H[None, :], lh, alt)
                full, _ = h2lab.softmax_output(mixed, lc, vh, vc)
                res[f"e_{rem}"] = (torch.linalg.norm(full - ref, dim=1) / denom).double().numpy()
                oh = torch.softmax(mixed, dim=1) @ vh
                res[f"hist_{rem}"] = (torch.linalg.norm(oh - o_hist, dim=1) / denom).double().numpy()
            res["pi_out"] = (pi * (~H)).sum(dim=1).double().numpy()
            res["pi_in_nosink"] = (pi * (H & (torch.arange(nh) >= b7.SINK))).sum(dim=1).double().numpy()
            res["p_out"] = (P * (~H)).sum(dim=1).double().numpy()
            res["overlap"] = ((own & H[None, :]).sum(dim=1).double() / m).numpy()
            res["contrib"] = (torch.linalg.norm((P * (H[None, :].float() - own.float())) @ vh, dim=1) / denom).double().numpy()
            out[(an, frac)] = res
    owns = {}
    for frac in sorted(set(f for a in b7.ANCHORS for f in b7.ANCHOR_FRACS[a])):
        m = b7.mcount(frac, nh)
        own = h2lab.topk_mask(lh, m)
        full, _ = h2lab.softmax_output(torch.where(own, lh, ninf), lc, vh, vc)
        oh = torch.softmax(torch.where(own, lh, ninf), dim=1) @ vh
        inter = own.all(dim=0)
        owns[frac] = dict(e=(torch.linalg.norm(full - ref, dim=1) / denom).double().numpy(),
                          hist=(torch.linalg.norm(oh - o_hist, dim=1) / denom).double().numpy(),
                          pi_in=(pi * own).sum(dim=1).double().numpy(),
                          pi_inter=(pi * inter).sum(dim=1).double().numpy(),
                          inter_frac=float(inter.sum()) / m, union_frac=float(own.any(dim=0).sum()) / m,
                          own=own)
    return out, owns, dict(h=h.double().numpy(), wa={"first": wa0, "prev": wap, "max4": m4})


def brute_persistence(score, own_m, own_2m, m, sink_removed):
    sc = score.clone()
    if sink_removed:
        sc[:b7.SINK] = float("-inf")
    idx = torch.topk(sc, m).indices.tolist()
    per_m = [float(own_m[:, j].float().mean()) for j in idx]
    per_2m = [float(own_2m[:, j].float().mean()) for j in idx]
    w = [float(score[j]) for j in idx]
    res = {}
    for s, (lo, hi) in enumerate(b7.STRATA):
        hi = m if hi is None else min(hi, m)
        if hi <= lo:
            continue
        for kk, per in enumerate((per_m, per_2m)):
            x, ww = np.array(per[lo:hi]), np.array(w[lo:hi])
            res[(kk, 0, s)] = x.mean()
            res[(kk, 1, s)] = (x * ww).sum() / ww.sum()
    return res


def compare_window(ctx, label):
    res = b7.analyze(ctx)
    ex, owns, extra = explicit(ctx)
    worst = 0.0
    for (an, frac), r in ex.items():
        t = b7.tag(frac)
        rows = res["vectors"][f"rows.{an}.{t}"].astype(np.float64)
        F = b7.ANCHOR_FIELDS
        pairs = [(res["errors"][f"{an}.{t}.zo"], r["e_zo"]), (res["errors"][f"{an}.{t}.drop"], r["e_drop"]),
                 (rows[F.index("hist_zo")], r["hist_zo"]), (rows[F.index("hist_drop")], r["hist_drop"]),
                 (rows[F.index("pi_out")], r["pi_out"]), (rows[F.index("pi_in_nosink")], r["pi_in_nosink"]),
                 (rows[F.index("p_out")], r["p_out"]), (rows[F.index("overlap")], r["overlap"]),
                 (rows[F.index("contrib")], r["contrib"])]
        for a_, b_ in pairs:
            worst = max(worst, float(np.abs(np.asarray(a_, np.float64) - b_).max()))
    for frac, o in owns.items():
        t = b7.tag(frac)
        rows = res["vectors"][f"rows.own.{t}"].astype(np.float64)
        F = b7.OWN_FIELDS
        for a_, b_ in ((res["errors"][f"own.{t}.drop"], o["e"]), (rows[F.index("hist_drop")], o["hist"]),
                       (rows[F.index("pi_in")], o["pi_in"]), (rows[F.index("pi_inter")], o["pi_inter"])):
            worst = max(worst, float(np.abs(np.asarray(a_, np.float64) - b_).max()))
        worst = max(worst, abs(res["scalars"][f"own.{t}.inter_frac"] - o["inter_frac"]),
                    abs(res["scalars"][f"own.{t}.union_frac"] - o["union_frac"]))
    worst = max(worst, float(np.abs(res["vectors"]["rows.base"][0] - extra["h"]).max()))
    check(f"fast path == explicit ({label})", worst <= 1e-5, f"max|diff|={worst:.2e}")
    # persistence
    d = ctx.dense()
    nh = d["nh"]
    pw = 0.0
    for an in b7.ANCHORS:
        for frac in b7.ANCHOR_FRACS[an]:
            m = b7.mcount(frac, nh)
            own_m = h2lab.topk_mask(d["lh"], m)
            own_2m = h2lab.topk_mask(d["lh"], 2 * m)
            got = res["vectors"][f"pers.{an}.{b7.tag(frac)}"].astype(np.float64)
            for sr in (0, 1):
                bf = brute_persistence(extra["wa"][an], own_m, own_2m, m, bool(sr))
                for (kk, ww, s), val in bf.items():
                    pw = max(pw, abs(got[sr, kk, ww, s] - val))
    check(f"persistence == brute force ({label})", pw <= 1e-5, f"max|diff|={pw:.2e}")
    return res


def main():
    torch.manual_seed(0)
    # 1-2: fast path vs explicit, every position
    cases = [("llama", "fwe", 0, 14, 0, "quarter:32"), ("llama", "niah", 1, 3, 1, "late:32"),
             ("qwen", "vt", 2, 20, 0, "start=16288:32"), ("qwen", "lb_hotpotqa", 3, 30, 1, "late:32"),
             ("llama", "lb_2wikimqa", 5, 8, 0, "quarter:64"), ("qwen", "fwe", 6, 9, 1, "start=16064:256")]
    for c in cases:
        ctx = make_ctx(*c)
        res = compare_window(ctx, ".".join(map(str, c)))
        if ctx.length == 256:
            s = res["scalars"]
            vmax = max(s[k] for k in s if k.startswith("vi_check_"))
            check("(vi) D=224/prev/row0 == main first/prev rows", vmax <= 1e-5, f"max|diff|={vmax:.2e}")
            check("(vi) anchor-row identities (pi_out = T, e^hist_zo = e_zo = 0)",
                  s["vi_arow_max_pi_minus_T"] <= 1e-5 and s["vi_arow_max_ehist_zo"] <= 1e-5 and s["vi_arow_max_efull_zo"] <= 1e-5,
                  f"{s['vi_arow_max_pi_minus_T']:.1e} {s['vi_arow_max_ehist_zo']:.1e} {s['vi_arow_max_efull_zo']:.1e}")
        check(f"row-0 identity pi_out = T ({c[1]} {c[5]})", res["scalars"]["anchor_row0_identity"] <= 1e-5,
              f"{res['scalars']['anchor_row0_identity']:.1e}")
    # 3a: archived b1 (dev quarter, all L)
    worst = 0.0
    for model, task, seq, layer, hidx, hname in (("llama", "fwe", 0, 14, 0, 0), ("qwen", "lb_2wikimqa", 2, 30, 1, 16)):
        for L in (32, 64, 128, 256):
            ctx = make_ctx(model, task, seq, layer, hidx, f"quarter:{L}")
            res = b7.analyze(ctx)
            z = np.load(REPO / "results" / "pod_results" / "b1" / model / f"{model}.{task}_{seq}.L{layer}.h{hname}.L{L}.npz")
            for frac in b7.FRACS_MAIN:
                t = b7.tag(frac)
                for an in ("first", "prev"):
                    worst = max(worst, float(np.abs(res["errors"][f"{an}.{t}.zo"] - z[f"err.{an}.{t}.anchor_only"]).max()),
                                float(np.abs(res["errors"][f"{an}.{t}.drop"] - z[f"err.{an}.{t}.drop"]).max()),
                                float(np.abs(res["vectors"][f"rows.{an}.{t}"][b7.ANCHOR_FIELDS.index("overlap")]
                                             - z[f"vec.{an}.{t}.overlap_with_own"]).max()),
                                float(np.abs(res["vectors"][f"rows.{an}.{t}"][b7.ANCHOR_FIELDS.index("p_out")]
                                             - z[f"vec.{an}.{t}.outside_mass"]).max()))
                worst = max(worst, float(np.abs(res["errors"][f"own.{t}.drop"] - z[f"err.own.{t}.drop"]).max()))
            for ai, an in enumerate(b7.B1_ANCHORS):
                for fi, frac in enumerate(b7.B1_FRACS):
                    worst = max(worst, float(np.abs(res["vectors"]["b1ov"][ai, fi] - z[f"vec.{an}.{b7.tag(frac)}.overlap_with_own"]).max()))
    check("archived b1 npz (GPU) reproduced", worst <= 1e-5, f"max|diff|={worst:.2e}")
    # 3b: archived b4_test late L=32
    worst = 0.0
    for model, task, seq, layer, hidx, hname in (("llama", "niah", 4, 20, 1, 12), ("qwen", "fwe", 7, 12, 0, 0)):
        ctx = make_ctx(model, task, seq, layer, hidx, "late:32")
        res = b7.analyze(ctx)
        z = np.load(REPO / "results" / "pod_results" / "b4_test" / model / f"{model}.{task}_{seq}.L{layer}.h{hname}.late.npz")
        t = b7.tag(1 / 64)
        worst = max(worst, float(np.abs(res["errors"][f"first.{t}.zo"] - z[f"err.gate.anchor_mass.{t}.anchor_only"]).max()),
                    float(np.abs(res["errors"][f"first.{t}.drop"] - z[f"err.gate.anchor_mass.{t}.drop"]).max()),
                    float(np.abs(res["errors"][f"own.{t}.drop"] - z[f"err.gate.query_own_topk.{t}.drop"]).max()),
                    float(np.abs(res["vectors"][f"rows.first.{t}"][b7.ANCHOR_FIELDS.index("pi_out")]
                                 - z[f"vec.{t}.outside_share_true"]).max()))
        for frac in (1 / 128, 1 / 4):
            t = b7.tag(frac)
            worst = max(worst, float(np.abs(res["errors"][f"first.{t}.zo"] - z[f"err.gate.anchor_mass.{t}.anchor_only"]).max()))
    check("archived b4_test late npz (GPU) reproduced", worst <= 1e-5, f"max|diff|={worst:.2e}")
    # 4: window bookkeeping
    for model in ("llama", "qwen"):
        qs = b7.question_starts(model)
        ends = {b7.prequestion_end(v) for kk, v in qs.items() if int(kk.split("_")[-1]) < 8}
        check(f"pre-question end = 16320 for all captured synthetic items ({model})", ends == {16320}, str(ends))
    ctx = make_ctx("llama", "lb_hotpotqa", 0, 3, 0, "start=4000:32")
    try:
        b7.position_of(ctx)
        check("LongBench custom window skipped", False)
    except capsweep.SkipWindow:
        check("LongBench custom window skipped", True)
    ctx = make_ctx("llama", "niah", 0, 3, 0, "start=16000:32")
    try:
        b7.position_of(ctx)
        check("misplaced custom window skipped", False)
    except capsweep.SkipWindow:
        check("misplaced custom window skipped", True)
    ctx = make_ctx("llama", "fwe", 0, 3, 0, "late:256")
    res = b7.analyze(ctx)
    qs = b7.question_starts("llama")["fwe_0"]
    qrow = res["vectors"]["rows.base"][b7.BASE_FIELDS.index("qrow")]
    check("question rows flagged in the late L=256 block", int(qrow.sum()) == 16384 - qs and qrow[qs - ctx.start] == 1
          and qrow[qs - ctx.start - 1] == 0, f"{int(qrow.sum())} rows from block row {qs - ctx.start}")
    print(json.dumps(dict(fails=FAILS)))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
