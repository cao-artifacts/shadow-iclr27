"""S37: the S27 budget-scaling analyser (b6_budget_scaling) for long histories, run inside a capture sink.

For one (layer, head, 32-query block at history length N) it returns the S27 row fields: errors on the
m grid for every selector x remainder x metric (question rows separately for the question block), the
anchor tail masses T(m), the true outside shares, and the 64-point log-rank mass grid.  The numerics are
S27's: capsweep.Ctx.dense() for the reference and b6_budget_scaling.gate_outputs for the gate; only the
window rules (N list per run, question block at the late window) and the budget grid differ.

m grid (results/round1/S37/prereg.json): {16, ..., 16384} U {round(f N): f = 1/128 ... 1/4}, m < N.
With grid=b6.m_grid (S27's) the output is S27's analyze() row (tested on archived captures).

Also: window plans per run, bf16 fingerprints, and Q/K/V comparison against an archived capture.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

_HERE = Path(__file__).resolve().parent
for _p in (_HERE.parents[1] / "anchor", _HERE.parents[1] / "main_campaign" / "code", _HERE.parent / "S27",
           _HERE.parent / "S28"):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.append(str(_p))

import numpy as np
import torch

import b6_budget_scaling as b6
import capsweep

M_ABS37 = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384)
FRACS = b6.FRACS
FIXED_M = (64, 128, 256, 512, 1024, 4096, 16384)
S27_FILLER = (1024, 2048, 4096, 8192, 12288, 16320)
SYNTH = ("fwe", "niah", "vt")
SYNTH_ORDER = ("niah", "vt", "fwe")  # capture order (archived interleaving)

# run -> window plan (filler history lengths; question block always included unless late_only is False)
PLANS = {
    "llama_128k": dict(wl="fd_llama3b_128k", model="llama", items=list(range(8)),
                       filler_primary=[4096, 8192, 16384, 32768, 65536, 130944], filler_secondary=[1024, 2048]),
    "qwen_32k": dict(wl="fd_qwen8b_32k", model="qwen", items=list(range(8)),
                     filler_primary=[4096, 8192, 16384, 32640], filler_secondary=[1024, 2048]),
    "llama_64k_late": dict(wl="fd_llama3b_64k", model="llama", items=list(range(8)), filler_primary=[], filler_secondary=[]),
    "llama_32k_late": dict(wl="fd_llama3b_32k", model="llama", items=list(range(8)), filler_primary=[], filler_secondary=[]),
    "llama_8k_late": dict(wl="fd_llama3b_8k", model="llama", items=list(range(8)), filler_primary=[], filler_secondary=[]),
    "llama_4k_late": dict(wl="fd_llama3b_4k", model="llama", items=list(range(8)), filler_primary=[], filler_secondary=[]),
    "qwen_8k_late": dict(wl="fd_qwen8b_8k", model="qwen", items=list(range(8)), filler_primary=[], filler_secondary=[]),
    "qwen_4k_late": dict(wl="fd_qwen8b_4k", model="qwen", items=list(range(8)), filler_primary=[], filler_secondary=[]),
    "llama_16k_ctrl": dict(wl="fd_llama3b_16k", model="llama", items=[4, 5, 6, 7], filler_primary=list(S27_FILLER),
                           filler_secondary=[], s27_grid=True),
    "qwen_16k_ctrl": dict(wl="fd_qwen8b_16k", model="qwen", items=[4, 5, 6, 7], filler_primary=list(S27_FILLER),
                          filler_secondary=[], s27_grid=True),
    "llama_16k_late03": dict(wl="fd_llama3b_16k", model="llama", items=[0, 1, 2, 3], filler_primary=[], filler_secondary=[]),
    "qwen_16k_late03": dict(wl="fd_qwen8b_16k", model="qwen", items=[0, 1, 2, 3], filler_primary=[], filler_secondary=[]),
    # added after the control runs had started: the control runs use S27's grid (for the comparison), so the
    # 16K question point is recomputed on the S37 grid for items 4-7 as well (question block only)
    "llama_16k_late47": dict(wl="fd_llama3b_16k", model="llama", items=[4, 5, 6, 7], filler_primary=[], filler_secondary=[]),
    "qwen_16k_late47": dict(wl="fd_qwen8b_16k", model="qwen", items=[4, 5, 6, 7], filler_primary=[], filler_secondary=[]),
}


def m_grid37(n_hist):
    ms = set(M_ABS37) | {b6.frac_m(n_hist, f) for f in FRACS}
    return sorted(m for m in ms if m < n_hist)


def late_start(n):
    return (n // 32) * 32 - 32


def windows_for(plan, n, qs):
    """[(kind, start, is_primary)] for a sequence of n tokens with question_start qs (asserts the rules)."""
    out = []
    for N, prim in [(N, True) for N in plan["filler_primary"]] + [(N, False) for N in plan["filler_secondary"]]:
        if not (0 < N and N + 32 <= qs):
            raise AssertionError(f"filler window N={N} overlaps question rows (qs={qs}, n={n})")
        out.append(("filler", N, prim))
    ls = late_start(n)
    if not (ls < qs < ls + 32 == n):
        raise AssertionError(f"question block start={ls} qs={qs} n={n}")
    out.append(("question", ls, True))
    return sorted(out, key=lambda x: x[1])


def analyze_window(ctx, kind, qs, grid):
    """S27 analyze() body with the window kind and the m grid supplied (identical numerics)."""
    dn = ctx.dense()
    qw, kh, vh, kc, vc, lh, lc = (dn[k] for k in ("qw", "kh", "vh", "kc", "vc", "lh", "lc"))
    ref, p_ref, denom = dn["ref"], dn["p_ref"], dn["denom"]
    nh = int(dn["nh"])
    if nh != ctx.start:
        raise AssertionError("history length != window start")
    outs, info = b6.gate_outputs(qw, kh, vh, kc, vc, lh, lc, ctx.scale, grid)
    onorm = torch.linalg.norm(ref, dim=1)
    L = qw.shape[0]
    qrows = torch.arange(qs - ctx.start, L, device=qw.device) if kind == "question" else None
    _r = b6._r
    sc = dict(kind=kind, N=nh, n_seq=int(ctx.info["n"]), m=list(grid),
              vmax_mean=float(denom.mean()), onorm_mean=float(onorm.mean()),
              onorm_min=float(onorm.min()), ref_mass_history=float(p_ref[:, :nh].sum(dim=1).mean()))
    if qrows is not None:
        sc.update(question_start=int(qs), n_qrows=int(len(qrows)), onorm_q_mean=float(onorm[qrows].mean()),
                  vmax_q_mean=float(denom[qrows].mean()))
    for (sel, rem), o in outs.items():
        diff = torch.linalg.norm(o - ref[None], dim=2)
        l2v = diff / denom[None]
        rel = diff / onorm.clamp_min(1e-30)[None]
        key = f"{sel}.{rem}"
        sc[f"err.{key}.l2v"] = _r(l2v.mean(dim=1).cpu().numpy())
        sc[f"err.{key}.rel"] = _r(rel.mean(dim=1).cpu().numpy())
        if qrows is not None:
            sc[f"err.{key}.l2v_q"] = _r(l2v[:, qrows].mean(dim=1).cpu().numpy())
            sc[f"err.{key}.rel_q"] = _r(rel[:, qrows].mean(dim=1).cpu().numpy())
    wa = info["wa"]
    ph = p_ref[:, :nh]
    hist_mass = ph.sum(dim=1).clamp_min(1e-300)
    gidx = torch.as_tensor(grid, dtype=torch.long, device=qw.device) - 1
    for sel in ("first", "max4"):
        order = info[f"order_{sel}"]
        cw = torch.cumsum(wa[order], dim=0)
        sc[f"T.{sel}"] = _r((1.0 - cw[gidx]).clamp_min(0).cpu().numpy())
        cp = torch.cumsum(ph[:, order], dim=1)
        share = (1.0 - cp[:, gidx] / hist_mass[:, None]).clamp_min(0)
        sc[f"share.{sel}"] = _r(share.mean(dim=0).cpu().numpy())
        if qrows is not None:
            sc[f"share_q.{sel}"] = _r(share[qrows].mean(dim=0).cpu().numpy())
        del cp, share
    ps = torch.sort(ph, dim=1, descending=True).values
    cps = torch.cumsum(ps, dim=1)
    share_own = (1.0 - cps[:, gidx] / hist_mass[:, None]).clamp_min(0)
    sc["share.own"] = _r(share_own.mean(dim=0).cpu().numpy())
    if qrows is not None:
        sc["share_q.own"] = _r(share_own[qrows].mean(dim=0).cpu().numpy())
    del ps, cps
    r = b6.log_grid(nh)
    ridx = torch.as_tensor(r - 1, dtype=torch.long, device=qw.device)
    order_f = info["order_first"]
    wsorted = wa[order_f]
    cw = torch.cumsum(wsorted, dim=0)
    cwu = torch.cumsum(wa[info["order_max4"]], dim=0)
    cpf = torch.cumsum(ph[:, order_f], dim=1)
    sc["lg.r"] = [int(x) for x in r]
    sc["lg.T_first"] = _r((1.0 - cw[ridx]).clamp_min(0).cpu().numpy())
    sc["lg.T_max4"] = _r((1.0 - cwu[ridx]).clamp_min(0).cpu().numpy())
    sc["lg.p_first"] = _r(wsorted[ridx].cpu().numpy())
    sc["lg.share_first"] = _r((1.0 - cpf[:, ridx] / hist_mass[:, None]).clamp_min(0).mean(dim=0).cpu().numpy())
    sc["ess"] = float(1.0 / (wa * wa).sum())
    return sc


def run_windows(q, k, v, scale, windows, info, grid_fn, dtype=torch.float64):
    """q/k/v [n, d] (any dtype/device) -> list of (window tuple, scalars)."""
    qd, kd, vd = (t.to(dtype=dtype) for t in (q, k, v))
    out = []
    for kind, start, prim in windows:
        ctx = capsweep.Ctx(qd, kd, vd, scale, start, 32, None, info["identity"], info)
        sc = analyze_window(ctx, kind, info["qs"], grid_fn(start))
        sc["primary"] = bool(prim)
        out.append(((kind, start, prim), sc))
        del ctx
    return out


def bf16_sha(t):
    """sha256 of the raw bf16 bytes of a tensor (any device)."""
    x = t.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
    return hashlib.sha256(x.view(torch.int16).numpy().tobytes()).hexdigest()


def compare_tensors(new, old):
    """Relative Frobenius error and bit/ulp statistics of two bf16 tensors of equal shape."""
    new = new.detach().to("cpu")
    old = old.detach().to("cpu")
    if new.shape != old.shape:
        raise ValueError(f"shape {tuple(new.shape)} != {tuple(old.shape)}")
    a, b = new.view(torch.int16).to(torch.int32), old.view(torch.int16).to(torch.int32)
    # bf16 ulp distance via sign-magnitude -> ordered integers
    oa = torch.where(a < 0, -32768 - a, a)
    ob = torch.where(b < 0, -32768 - b, b)
    ulp = (oa - ob).abs()
    diff = new.double() - old.double()
    ref = float(torch.linalg.norm(old.double()))
    return dict(bit_equal=bool(torch.equal(a, b)), max_ulp=int(ulp.max()), n_diff=int((ulp > 0).sum()),
                n=int(ulp.numel()), rel_frob=float(torch.linalg.norm(diff)) / max(ref, 1e-300),
                max_abs=float(diff.abs().max()))


def row_record(run, model, row, layer, head_index, head, qs, n, window, sc, verify_rel_err):
    kind, start, prim = window
    task, seq = row["seq_id"].rsplit("_", 1)
    return dict(run=run, model=model, task=task, seq=int(seq), cluster=f"{task}:{int(seq)}", layer=int(layer),
                head=int(head), head_index=int(head_index), unit=f"{model}.{row['seq_id']}.L{layer}.h{head}",
                window=f"s{start}.L32", q_start=int(start), n_seq=int(n), question_start=int(qs),
                verify_rel_err=float(verify_rel_err), scalars=sc)


def dump_jsonl(rows, path):
    with open(path, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
