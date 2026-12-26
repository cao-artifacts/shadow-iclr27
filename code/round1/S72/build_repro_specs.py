#!/usr/bin/env python3
"""S72: machine-readable reproduction specification of the baselines (companion of
docs/planning/baseline_specs.md section 11).  Code facts are read from code_probe.json and the
FlexPrefill probe; budget formulas point to budget_map.py functions.  Writes
results/round1/S72/repro_specs.json."""
from __future__ import annotations

import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
RES = os.path.join(REPO, "results", "round1", "S72")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(RES, "repro_specs.json"))
    args = ap.parse_args()
    probe = json.load(open(os.path.join(RES, "code_probe.json")))
    interp = json.load(open(os.path.join(RES, "flexprefill_interp_probe.json")))
    bm = json.load(open(os.path.join(RES, "budget_map.json")))
    rp = probe["repos"]

    def code(name, status):
        r = rp[name]
        out = dict(url=r["url"], head=r["head"], head_date=r["head_date"], license=(r.get("license") or {}).get("spdx"),
                   status=status)
        if "frozen_commit" in r:
            out.update(frozen_commit=r["frozen_commit"], frozen_commit_date=r["frozen_commit_date"],
                       commits_after_frozen=r["commits_after_frozen"])
        return out

    none = lambda why: dict(url=None, status="no official code", evidence=why)
    methods = {
        "quoka": dict(
            bib="quoka2026", arxiv="2602.08722v1",
            official_code=none("v1 Reproducibility Statement: 'we have not included source code'; GitHub search 0 hits (2026-09-25)"),
            label="our reimplementation of QuoKA-style selection, adapted to prefill blocks",
            s47=dict(verdict="port", rules=[
                "block L=32 (B_CP), n_a in {1,4} representative rows (N_Q; 4/32 = 16/128), m_b = max(1, round(f s_b)) (B_SA; QuoKA's own 25% setting = f 1/4)",
                "representative rows (a) pure QuoKA: n_a queries with the lowest cosine to the block mean; (b) block-first q_0 + (n_a-1) lowest-cosine among the other 31",
                "score = cosine between normalized rows and normalized history keys (main); score = dot only for the degeneration test; max over rows",
                "per query head (captures hold one query head per KV group); GQA group pre-aggregation optional flag for S57 only",
                "remainder: drop (= QuoKA) or our zero-order remainder tilted at q_0"],
                unit_tests=["one-query block: rows = {q_0}; score=dot gives the anchor-1 set exactly; score=cos equals it when all key norms are equal"]),
            s57_s60=dict(rows="[0] + 3 lowest-cosine among rows 1..31, per (head, block)", remainder="identical to fixed_mean@a4 (tilt at q_0)",
                         reason="a separate q_0 row for the remainder would add 8.0% (f=1/4) / 11.7% (f=1/8) key-pair cost, violating S60's 1% rule",
                         cost=bm["prefill"]["quoka_vs_fixed_mean_1/4@a4"]),
            budget=dict(budget_map_method="quoka_style", key_pair="n_a s + [rho s] + L m + L(L+1)/2 + 48.5 + n_a/2 (L=32); GQA group variant: n_a s / G")),
        "snapkv": dict(
            bib="li2024snapkv", arxiv="2404.14469v2", official_code=code("SnapKV", "official code, not used"),
            s47=dict(verdict="incompatible", reason="prefill is exact (cost 1.0); compression acts on the decode cache; the observation window lies after every block but the last"),
            budget=dict(budget_map_method=None, key_pair="prefill N(N+1)/2 + L_obs N selection")),
        "momentkv": dict(
            bib="momentkv2026", arxiv="2606.01563v1",
            official_code=none("no link in v1; GitHub search 0 hits (2026-09-25)"),
            label="MomentKV-style first-order remainder, adapted to prefill blocks",
            s47=dict(verdict="port (remainder only)", rules=[
                "selector stays ours; E = O = history minus H; eviction score alpha*||r|| not ported",
                "untilted statistics: n=|O|, mean key, mean value, S~ = sum v (k - kbar_u)^T; f_E = vbar + beta S~ q / n; Z_E = n exp(beta q.kbar_u); one normalization with the exact part",
                "end to end: running prefix sums of all history minus the H members ((L+m) d d_v MACs per block)",
                "no second order (decided by S72)",
                "S24 variant (4) (anchor-tilted M1 at kbar_O) is our extension, labelled separately, not MomentKV-style"],
                unit_tests=["|O|=1 exact", "all q_i orthogonal to {k_j - kbar_u} -> exact", "halving the logit spread divides the error by about 4"]),
            budget=dict(budget_map_method=["momentkv_prefix", "momentkv_tilted"],
                        key_pair="prefix: n_a s + 64(L+m) + 64 + 64.5 L + L m + L(L+1)/2 -> m' = 3m + 130.5; tilted: >= 32 s for every m (equal-cost drop arm = exact)")),
        "reskv": dict(
            bib="reskv2026", arxiv="2607.29591v1",
            official_code=dict(url=None, status="no official code",
                               evidence="no link in v1; GitHub search: only a same-named repository",
                               same_named_repo=dict(url=rp["reskv_candidate"]["url"], head=rp["reskv_candidate"]["head"],
                                                    verdict=rp["reskv_candidate"]["facts"]["verdict"])),
            label="ResKV-style residual cluster entries, adapted to prefill blocks",
            s47=dict(verdict="port (remainder only)", rules=[
                "E = O; k-means on O keys, 4 Lloyd iterations, init = the r keys of O with the highest selector score",
                "entry logit beta q.kbar_c + log c_c + log g(q); gate tau=.25, alpha=12, g_min=0 over H and the in-block causal part; also report gate off",
                "r in {16, 4} fixed; the validation proxy for r is not ported",
                "end to end: centroids fitted once per head on a prefix, new keys assigned, per-cluster running sums minus H; fitting on all keys is not causal"],
                unit_tests=["r=|O|, one key per cluster, gate off -> exact attention"]),
            budget=dict(budget_map_method=["reskv_scratch", "reskv_prefix"],
                        key_pair="scratch: n_a s + I r (s-m)/2 + L r + L m + L(L+1)/2 (I=4): r=16 never below dense; prefix: see budget_map")),
        "cobs": dict(
            bib="cobs2026", arxiv="2607.09052v1",
            official_code=none("no link in v1; GitHub search 0 hits (2026-09-25); trained NSA architecture"),
            label="COBS-style block ranking, adapted to prefill blocks (optional)",
            s47=dict(verdict="port (optional; selector only)", rules=[
                "aligned 32-key history blocks; descriptors = mean post-RoPE key + top-4 eigenpairs of the block covariance (full space, no subspace, no FP4, no NoPE)",
                "per anchor row: l_b = beta q.kbar_b + beta^2/2 sum_i (q.xi_i)^2, softmax over blocks, summed over rows (COBS GQA formula with rows for heads)",
                "top ceil(m/32) blocks exact; remainder drop or our zero-order (needs the exact q_0 row)"],
                unit_tests=["r=0 -> mean-pool scoring", "identical keys in a block -> exact block-mass ranking", "block size 1, n_a=1 -> anchor-row top-m"],
                not_comparable_to="COBS paper numbers (trained NSA, NoPE selection branch)"),
            budget=dict(budget_map_method="cobs_style",
                        key_pair="(Lk^2 + r Lk)/2 + n_a ceil(s/Lk)(1+r)/2 + L Lk ceil(m/Lk) + L(L+1)/2 [+ s + rho s for zero-order]")),
        "muse": dict(bib="muse2025", arxiv="2509.10406v4",
                     official_code=dict(url=None, status="OpenReview supplementary only (v4 App. I)"),
                     s47=dict(verdict="incompatible", reason="training-time attention; clustering over the whole sequence (not causal at token level); remainder form = our zero-order state with one key cluster"),
                     budget=dict(budget_map_method=None, key_pair="per query: m ~ B/2 + k1 k2 B/C exact keys + (C-k1)(N/B) tilted monopoles; clustering ~ I_c N C d MACs per forward; default N=64k, B=8k, C=128, k1=8, k2=1 -> m ~ 4608 (.14 of N/2)")),
        "clusterattention": dict(bib="clusterattention2026", arxiv="2608.26965v1",
                                 official_code=code("ClusterAttention", "official code (MHA, SM90, bidirectional)"),
                                 s47=dict(verdict="incompatible", reason="bidirectional attention only; MHA only"),
                                 budget=dict(budget_map_method=None, key_pair="top-k of 128 key clusters per 64-query cluster: exact fraction ~ k/128 of a bidirectional N^2 reference; not convertible to the causal N(N+1)/2 ledger")),
        "flexprefill": dict(
            bib="lai2025flexprefill", arxiv="2502.20766v1", official_code=code("FlexPrefill", "official code, frozen"),
            facts=rp["FlexPrefill"]["facts"],
            integration="op-level AttentionInterface backend (upstream_gate.py): flex_prefill_attention on [1,N,Hq,d]/[1,N,Hkv,d] without repeat; decode via SDPA; no patch_model",
            s47=dict(verdict="not in S47 (official end-to-end run in S35)",
                     fallback="if the S35 build fails: pure-PyTorch copy of get_active_blocks on the full capture Q/K, error on the window rows (S35 fallback sentence)"),
            cpu_interpreter_probe=dict(all_checks_pass=interp["all_checks_pass"],
                                       rel_err_vs_pattern_reference=[c.get("rel_err_vs_pattern_reference") for c in interp["cases"] if c.get("status") == "ok"],
                                       interpreter_bf16_dot=interp["interpreter_bf16_dot_selftest"],
                                       dense_short_path=interp.get("dense_short_path_status"),
                                       not_verified=["NVIDIA backend code generation under triton 3.7", "speed"]),
            s35=dict(runnable_llama32_3b=True, runnable_qwen3_8b=True, how="op level, not patch_model",
                     scope_change=["no flash-attn and no compiled extension: build timebox 0.5 H100-h", "min_budget=1024 (paper)",
                                   "report cost per N bucket", "state that the selector reads the last 128 prompt queries (question-aware)"],
                     gpu_h_estimate=dict(setup_and_smoke=0.3, audit_unit=0.2, exact_rerun=0.07, runs_3_gammas_2_models="0.4-1.0", total="1-1.6")),
            budget=dict(budget_map_method="flexprefill_*", selector="min(128,N) N + ceil(N/128) + a ceil(N/128)^2",
                        cost_floor=bm["official"]["flexprefill"]["cost_floor_from_min_budget"])),
        "minference": dict(
            bib="jiang2024minference", arxiv="2407.02490v2", official_code=code("MInference", "official code, frozen"),
            facts=rp["MInference"]["facts"],
            integration="per-head op call (official index estimation + vertical_slash_sparse_attention) with KV repeated to Hq; decode via SDPA",
            s47=dict(verdict="not in S47 (optional official run in S35 (6))"),
            s35=dict(runnable_llama32_3b=False, runnable_qwen3_8b=False,
                     blockers=["minference.cuda must be compiled with nvcc against torch 2.13 (wheels only for torch <= 2.6)",
                               "no pattern config for either model (MODEL2PATH assert): offline search (~15 min A100 per model, v2 App. C.2) or uniform VS config"],
                     uniform_config_suggestion="(3500,100) and (500,700) from the official candidate grid bracket .393 at N=16384 by the upper bound",
                     gpu_h_estimate="1-2 (build 0.2-0.5, optional search 2 x 0.25, runs 0.3-0.6)", status_in_S35="optional, 1 H100-h gate"),
            budget=dict(budget_map_method="minference_vs_*", kept_upper="(max(v,30)+max(s,50)) N", selector="64 N")),
    }
    out = dict(step="S72", date="2026-09-25", doc="docs/planning/baseline_specs.md section 11",
               decisions=dict(momentkv_second_order="not done", s24_variant4_label="tilted first-order moment (ours), not MomentKV-style",
                              quoka_e2e_rows="q_0 + 3 lowest-cosine rows"),
               methods=methods)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
        f.write("\n")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
