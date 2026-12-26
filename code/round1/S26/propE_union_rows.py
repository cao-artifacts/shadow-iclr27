"""Multi-block union-gather rows for Proposition E (plan step S26 -> S30/S46), using S30's cost model unchanged.

S30 (code/tools/cost_propE.py) models G consecutive gated blocks that share one pass-1 stream of the history while
every block gathers its own exact set (u_b = m_b rows per block; `union` there is the GQA union over the g heads of a
KV head). S26 measured how large the union of the G blocks' own sets is: |U_G| = rho_G * sum_b m_b over the history
before the group start (the in-group keys are the group's own K/V tile, which S30 already counts as kv_inblock).
A kernel that gathers that union once per group reads B (d + d_v) |U_G| bytes instead of B (d + d_v) sum_b m_b. In S30's
closed form this is `prefill_counts(..., union={s_b: u_b})` with u_b = round(rho_G m_b): only kv_gather changes; MACs,
selection traffic, scores, indices and states stay those of the per-block operator (each block still attends to its
own m_b keys inside the gathered union; a kernel that instead used the union as every row's exact set would need
|U_G| / mean m_b times the exact-set MACs, reported by set_overlap as union_exact_mac_factor).

Rows: N = 16384 (the measured range), L = 32, g = 1 (the captures hold one head per KV group, so a cross-head union is
not measured), n_a = 1 <-> selector `first`, n_a = 4 <-> `max4`, m in {N/4, N/8, 1024}, G in {1, 4, 8, 16}, P in {2, 4}.
rho_G = test-split median over windows (positions pooled) from results/round1/S26/set_overlap_test.json, with the
q25 / q75 values as a sensitivity band (P = 2). Output: results/round1/S26/propE_union_rows.{json,md}.
Deterministic.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "code" / "tools"))
import cost_propE as pe  # noqa: E402

R = REPO / "results" / "round1" / "S26"
N = 16384
GS = (1, 4, 8, 16)
MS = ("N/4", "N/8", "1024")
SEL = {1: "first", 4: "max4"}


def rho_of(test, model, sel, mspec, G, q="median"):
    if G == 1:
        return 1.0
    return test["cells"][f"{model}|pooled|{sel}|m{mspec}|G{G}"]["rho"][q]


def row(n_a, P, mspec, G, rho):
    c = pe.Cfg(L=32, n_a=n_a, g=1, P=P)
    kw = pe.M_SPECS[mspec]
    _, gated = pe.prefill_blocks(N, 32, **kw)
    base = pe.prefill_counts(N, c, G=G, union="lo", **kw)
    un = {s: max(1, int(round(rho * m))) for s, m in gated}
    var = pe.prefill_counts(N, c, G=G, union=un, **kw)
    dense = pe.roofline(pe.dense_reference(N, c), N, c)
    out = {}
    for name, tot in (("per_block_gather", base), ("union_gather", var)):
        rl = pe.roofline(tot, N, c)
        out[name] = dict(bytes_ratio_no_l2=rl["no_l2_reuse"]["hbm_bytes"] / dense["no_l2_reuse"]["hbm_bytes"],
                         time_ratio_no_l2=rl["no_l2_reuse"]["t_bound"] / dense["no_l2_reuse"]["t_bound"],
                         gather_share_of_bytes=tot["bytes_kv"]["kv_gather"] / rl["no_l2_reuse"]["hbm_bytes"],
                         kv_stream_share_of_bytes=tot["bytes_kv"]["kv_stream"] / rl["no_l2_reuse"]["hbm_bytes"],
                         selection_and_scores_share=sum(tot["bytes_other"][k] for k in (
                             "scores_write", "sel_combine_read", "sel_combine_write", "sel_pass_read", "index_write",
                             "index_read")) / rl["no_l2_reuse"]["hbm_bytes"],
                         mac_ledger=tot["mac_ledger"], binding=rl["no_l2_reuse"]["binding"])
    return out


def main(out_dir=None):
    out_dir = Path(out_dir) if out_dir else R
    test = json.load(open(R / "set_overlap_test.json"))
    rows, md = [], []
    for model in ("llama", "qwen"):
        for n_a in (1, 4):
            sel = SEL[n_a]
            for mspec in MS:
                for G in GS:
                    for P in (2, 4):
                        rho = rho_of(test, model, sel, mspec, G)
                        r = dict(model=model, selector=sel, n_a=n_a, m=mspec, G=G, P=P, N=N, L=32, g=1,
                                 rho_median=rho, **row(n_a, P, mspec, G, rho))
                        if P == 2 and G > 1:
                            r["union_gather_rho_q25"] = row(n_a, P, mspec, G, rho_of(test, model, sel, mspec, G, "q25"))["union_gather"]
                            r["union_gather_rho_q75"] = row(n_a, P, mspec, G, rho_of(test, model, sel, mspec, G, "q75"))["union_gather"]
                        rows.append(r)
    out = dict(step="S26", uses="code/tools/cost_propE.py (S30) unchanged; rho from results/round1/S26/set_overlap_test.json",
               note=("bytes/time ratios are whole-prefill ratios to the nominal dense kernel (Br = 128), no L2 reuse, one "
                     "query head (g = 1), N = 16384; union_gather keeps the per-block MACs (each block uses its own set "
                     "inside the gathered union)"), rows=rows)
    with open(out_dir / "propE_union_rows.json", "w") as fh:
        json.dump(out, fh, indent=1)
    md = ["# Prop E multi-block rows with the measured union (S26; S30 cost model, N = 16384, L = 32, g = 1, no L2 reuse)", "",
          "Whole-prefill HBM bytes and roofline time relative to the nominal dense kernel (Br = 128). per-block = G blocks "
          "share the pass-1 stream, each gathers its own m keys (S30); union = the group gathers the union of its blocks' "
          "sets once (u_b = rho_G m_b, rho_G = test median; [q25, q75] band for P = 2). MACs are the same in both.", "",
          "| model | selector (n_a) | m | G | rho_G | bytes per-block, P=2 | bytes union, P=2 [band] | bytes per-block, P=4 | bytes union, P=4 | gather share of union bytes, P=2 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    idx = {(r["model"], r["n_a"], r["m"], r["G"], r["P"]): r for r in rows}
    for model in ("llama", "qwen"):
        for n_a in (1, 4):
            for mspec in MS:
                for G in GS:
                    a, b = idx[(model, n_a, mspec, G, 2)], idx[(model, n_a, mspec, G, 4)]
                    band = (f" [{a['union_gather_rho_q75']['bytes_ratio_no_l2']:.2f}, {a['union_gather_rho_q25']['bytes_ratio_no_l2']:.2f}]"
                            if G > 1 else "")
                    md.append(f"| {model} | {SEL[n_a]} ({n_a}) | {mspec} | {G} | {a['rho_median']:.3f} | "
                              f"{a['per_block_gather']['bytes_ratio_no_l2']:.2f} | {a['union_gather']['bytes_ratio_no_l2']:.2f}{band} | "
                              f"{b['per_block_gather']['bytes_ratio_no_l2']:.2f} | {b['union_gather']['bytes_ratio_no_l2']:.2f} | "
                              f"{a['union_gather']['gather_share_of_bytes']:.2f} |")
    md.append("")
    md.append("Time ratios equal the byte ratios in every row (all rows are memory-bound without L2 reuse); see the JSON.")
    with open(out_dir / "propE_union_rows.md", "w") as fh:
        fh.write("\n".join(md) + "\n")
    print(json.dumps(dict(rows=len(rows), written=[str(out_dir / "propE_union_rows.json"), str(out_dir / "propE_union_rows.md")])))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
