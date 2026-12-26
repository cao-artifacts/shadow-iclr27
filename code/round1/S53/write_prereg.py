#!/usr/bin/env python3
"""Plan step S53: write the decision rule (results/round1/S53/prereg.json) before s53_verdict.py evaluates it.

The thresholds are copied verbatim from the S53 section of reviews/round1_steps.md (the plan file whose sha256
S02 registered at 2026-09-25 01:22 UTC, results/round1/S02/title_rules_registration.json -> source_plan_sha256;
its mtime 2026-09-25 00:32:45 UTC predates the S36 pre-registration, 04:59:55 UTC, and the S36 aggregate,
05:52:39 UTC). This script adds only the operationalisation (which statistics, which intervals, how the three
criteria combine) and the sensitivity variants that are reported but never decide.

Refuses to overwrite an existing prereg.json (use --verify to re-check its sha256 against the registration).
    python3 code/round1/S53/write_prereg.py [--verify]
"""
import argparse
import datetime
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
OUT = os.path.join(REPO, "results", "round1", "S53")
PLAN = os.path.join(REPO, "reviews", "round1_steps.md")
PLAN_SHA_S02 = "4233d43667072040639697b79b0e48a9dfc627daed7fc217d775cd8fda375fe7"


def sha(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def spec_section():
    lines = open(PLAN, encoding="utf-8").read().split("\n")
    i = next(k for k, s in enumerate(lines) if s.startswith("### S53 "))
    j = next(k for k in range(i + 1, len(lines)) if lines[k].startswith("### "))
    return "\n".join(lines[i:j]).rstrip("\n")


PREREG = {
    "step": "S53",
    "title": "Is the all-head distribution (S36, all 1,824 query-head x layer pairs) represented by the two fixed heads?",
    "spec": "reviews/round1_steps.md '### S53' (round-1 text as audited; the section has no review2 supplement). "
            "Author decisions: docs/planning/decisions_round1.md sec. 0 item 11 / 3.5 (all 1,824 pairs), confirmed by the "
            "author delegation of 2026-09-25.",
    "spec_rule_verbatim": [
        "(1) 全 head 的中位数落在固定 head 的 cluster-bootstrap 区间内，或相差在 ±0.05（能量占比）/±.001（误差差）以内；",
        "(2) \"受限基−全历史基 ≤.003\"的对所占比例 ≥ 固定 head 的比例 − 0.10（现有两 head 为 75%/69%）；",
        "(3) \"受限基−global < 0\"的对所占比例 ≥ 固定 head 的比例 − 0.05（现有为 96%/99%）。",
        "三条都满足时，把 setup.tex、mechanism.tex 和 abstract/intro 中的两 head 范围改为全部 head，并引用分布；否则按 ESS 分层报告机制成立的 head 比例，并使用备用措辞。负结果同样作为范围边界报告。",
    ],
    "what_was_known_when_this_file_was_written": (
        "The S53 executor had already seen the S36 summary numbers (relayed in the task text and in "
        "docs/planning/round1/S36.md, including S36's own mechanical reading of the S53 thresholds) before writing this "
        "file. The thresholds above are therefore not chosen here: they are the plan's, fixed before S36 ran (plan sha256 "
        "equal to the one S02 registered). What this file fixes is the operationalisation, which follows the inputs that "
        "S36 exported for S53 (aggregate.json models.<m>.s53_inputs); the sensitivity variants below show whether the "
        "verdict depends on that choice. They are reported and never override the primary reading."),
    "data": {
        "pairs": "results/round1/S36/allhead/{llama,qwen}/pairs.jsonl (one row per query-head x layer pair; 672 + 1,152)",
        "windows": "results/round1/S36/allhead/{llama,qwen}/summary.jsonl (test window rows; used for window-level checks)",
        "intervals": "results/round1/S36/aggregate.json models.<m>.s53_inputs (cluster bootstrap, clusters resampled "
                     "within task, 2000 resamples, seed 202609102, one resample applied to every pair)",
        "split": "test (items 4-7, 20 clusters per model); m = N/128 for the restricted basis and the shares",
        "fixed_heads": "heads 0 and Hq/2 of every layer (Llama 0/12, Qwen 0/16) in the SAME all-head run "
                       "(56 and 72 pairs; bit-identical inputs to the archived captures, S36 acceptance (1)(a))",
    },
    "statistics": {
        "d_rf": "per pair: restricted basis (top N/128 keys) minus full-history local basis, exact-exponential r=8 "
                "diagnostic error, window mean -> cluster mean -> tasks equally weighted (S12 weighting)",
        "d_rg": "per pair: restricted basis minus global basis, same weighting",
        "E": "per pair: energy share of the top N/128 keys (f0.007812.energy), S12-weighted mean over windows (Ew1/128)",
        "M": "per pair: anchor-mass share of the same keys (f0.007812.mass), S12-weighted (Mw1/128)",
        "A": "share of pairs with d_rf <= +.003",
        "B": "share of pairs with d_rg < 0",
    },
    "rule": {
        "unit": "each model separately (the plan quotes the fixed-head shares per model: 75%/69%, 96%/99%)",
        "criterion_1": "for each of median(d_rf), median(d_rg) over pairs: the all-pair median lies inside the 95% "
                       "cluster-bootstrap interval of the fixed-head median, or |all - fixed| <= .001; for each of "
                       "median(E), median(M): inside that interval or |all - fixed| <= .05. The spec names the energy "
                       "share; the mass share is added under the same tolerance as a stricter reading (all four must "
                       "hold).",
        "criterion_2": "A_all >= A_fixed - .10",
        "criterion_3": "B_all >= B_fixed - .05",
        "verdict": "'representative' if criteria 1-3 all hold in both models; otherwise 'fallback' for every model in "
                   "which one of them fails",
        "wording_representative": "change the two-head scope in setup.tex, mechanism.tex, abstract, intro (and the "
                                  "conclusion's scope sentence) to all heads for the statistics the audit covers (restricted "
                                  "basis, energy and mass shares, pairing of the gate and diagnostic errors), cite "
                                  "\\cref{app:allhead}, and write 'The same statistics over all 1{,}824 head-layer pairs "
                                  "have medians within Z of those of the two fixed heads (\\cref{app:allhead}).' with Z the "
                                  "largest |all - fixed| over the two models (error differences and shares reported "
                                  "separately). Results the audit does not cover (Sections 4, 5.3, 5.4, 6 and the "
                                  "appendix sweeps) keep the two-head scope.",
        "wording_fallback": "'Across all heads, the restricted basis stays within .003 of the full-history basis in X\\% "
                            "of head-layer pairs, against Y\\% for the two fixed heads; the pairs where it does not are "
                            "those with diffuse anchor distributions, where both the diagnostic and the gate errors are "
                            "high (\\cref{app:allhead}).' with the share of pairs meeting the mechanism by ESS stratum; "
                            "the S01 two-head scope sentences stay",
        "negative_results": "in either branch the pairs that fail (d_rf > .003 or d_rg >= 0) are reported as a scope "
                            "boundary: their number, layers with >= 50% failing pairs, the ESS of failing vs passing "
                            "pairs, and the diagnostic and gate errors by ESS stratum ([1,2), [2,4), [4,8), [8,16), "
                            "[16,32), [32,inf); S36 prereg)",
        "diffuse_claim_support": "a sentence that ties the failures to diffuse anchor distributions is written only if "
                                 "(i) the median ESS of failing pairs exceeds that of passing pairs in both models and "
                                 "(ii) the share of pairs meeting both conditions in the lowest ESS stratum exceeds that "
                                 "in the [8,16) stratum in both models; 'both errors high' additionally needs the "
                                 "median diagnostic and gate errors of the [8,16) stratum to exceed those of [1,2)",
    },
    "sensitivity_reported_not_deciding": [
        "S1: E and M as per-pair medians over windows (E1/128, M1/128) instead of the S12-weighted means (tolerance "
        "criterion only; no fixed-head bootstrap interval exists for these)",
        "S2: pooled over the two models (fixed-head shares and medians pooled over the 128 fixed pairs; tolerance only)",
        "S3: development split (items 0-3; auxiliary): A and B of all pairs against the fixed pairs on the same split",
    ],
    "also_reported_for_downstream": [
        "S62 T4 input: share of pairs whose per-pair T3 statistic (median relative capture ratio, with sink, m = N/128) "
        "is >= .8 (fixed heads: T3 holds); T2 is not computable over all heads (S22's mass-matched random control "
        "was not run on the GPU, S36 review2 rule)",
        "window-level Spearman between the gate error (N/64, zero-order) and the local r = 8 diagnostic over all "
        "test windows vs the fixed heads; share of windows with largest principal angle < 30 deg (all vs fixed); "
        "energy share above mass share (pairs); captured-mass shares and sink mass; GQA union",
    ],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    path = os.path.join(OUT, "prereg.json")
    reg = os.path.join(OUT, "prereg_registration.json")
    if a.verify:
        r = json.load(open(reg))
        ok = sha(path) == r["prereg_sha256"]
        print("prereg sha256 %s registration (%s)" % ("matches" if ok else "DIFFERS from", r["written_utc"]))
        sys.exit(0 if ok else 1)
    if os.path.exists(path):
        sys.exit("prereg.json exists; refusing to overwrite (use --verify)")
    assert sha(PLAN) == PLAN_SHA_S02, "plan changed since S02 registered it"
    os.makedirs(OUT, exist_ok=True)
    doc = dict(PREREG)
    doc["spec_section_verbatim"] = spec_section()
    doc["spec_section_sha256"] = hashlib.sha256(doc["spec_section_verbatim"].encode("utf-8")).hexdigest()
    doc["plan_sha256"] = sha(PLAN)
    doc["plan_mtime_utc"] = datetime.datetime.utcfromtimestamp(os.path.getmtime(PLAN)).strftime("%Y-%m-%dT%H:%M:%SZ")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=1, ensure_ascii=False)
        fh.write("\n")
    now = datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
    verdict = os.path.join(OUT, "verdict.json")
    with open(reg, "w") as fh:
        json.dump(dict(prereg="results/round1/S53/prereg.json", prereg_sha256=sha(path), written_utc=now,
                       verdict_json_existed=os.path.exists(verdict), plan_sha256=doc["plan_sha256"],
                       plan_sha256_registered_by_S02=PLAN_SHA_S02), fh, indent=1)
        fh.write("\n")
    print("wrote", path, "sha256", sha(path), "at", now)


if __name__ == "__main__":
    main()
