"""Assemble results/e2e_r3/causality_tests.json (round-1 plan step S15, spec (a) + (b)).

Inputs: the JSON outputs of one run of code/round1/S15/run_s15_tests.sh per transformers version
(<run_dir>/<tag>/{gate_checks,fd_checks,caus,s68_r3}.json).  Output: one JSON with
  - source_sha256 of every file involved (r3 modules and tests, the r2 originals they are compared to),
  - per transformers version: torch/transformers versions, pass counts of every suite,
  - single_layer: the gate_layer causality matrix of spec (a) (tests_anchor_gate_r3.py section E),
  - model_level: every (model, p, arm) record of spec (b) with the max |d| per (layer, position) of the
    K/V cache and per position of the logits (tests_fd_anchor_run_r3.py, test_model_prefix),
  - verdicts and a per-arm summary, and whether both transformers versions gave identical records.
No number is computed here except the summaries of the recorded max |d| values.

Usage:
  python3 code/round1/S15/build_causality_tests.py --run-dir DIR --tags tf513,tf4576 \
      --out results/e2e_r3/causality_tests.json --summary results/round1/S15/test_summary.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
FILES = ["code/anchor/anchor_gate_r3.py", "code/anchor/fd_anchor_run_r3.py",
         "code/anchor/tests_anchor_gate_r3.py", "code/anchor/tests_fd_anchor_run_r3.py",
         "code/anchor/anchor_gate.py", "code/anchor/fd_anchor_run.py", "code/anchor/tests_anchor_gate.py",
         "code/anchor/tests_theory_identities.py", "code/tools/cost_ledger.py",
         "code/main_campaign/code/fulldepth.py", "code/round1/S15/build_causality_tests.py",
         "code/round1/S15/run_s15_tests.sh"]
CHANGED, FLOAT = 1e-5, 1e-6


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def arm_summary(records):
    out = {}
    for r in records:
        a = out.setdefault(r["arm"], dict(kind=r["kind"], cases=0, all_logits_torch_equal=True,
                                          all_kv_torch_equal=True, min_changed=None, max_layer0_kv=0.0,
                                          block_first_kv_max_layers_ge1=0.0, block_first_logit_max=0.0,
                                          per_case=[]))
        a["cases"] += 1
        a["all_logits_torch_equal"] &= bool(r["logits_torch_equal"])
        a["all_kv_torch_equal"] &= bool(r["kv_torch_equal_all_layers"])
        a["min_changed"] = r["n_changed_gt_1e5"] if a["min_changed"] is None else min(a["min_changed"], r["n_changed_gt_1e5"])
        a["max_layer0_kv"] = max(a["max_layer0_kv"], r["layer0_kv_max"])
        bf = max(r["block_first_kv_max_per_layer"][1:]) if len(r["block_first_kv_max_per_layer"]) > 1 else 0.0
        a["block_first_kv_max_layers_ge1"] = max(a["block_first_kv_max_layers_ge1"], bf)
        a["block_first_logit_max"] = max(a["block_first_logit_max"], r["block_first_logit_max"])
        a["per_case"].append(dict(model=r["model"], p=r["p"], n_changed_gt_1e5=r["n_changed_gt_1e5"],
                                  n_float_level_le_1e6=r["n_float_level_le_1e6"], n_between=r["n_between"],
                                  layer0_kv_max=r["layer0_kv_max"],
                                  block_first_kv_max_per_layer=r["block_first_kv_max_per_layer"],
                                  block_first_logit_max=r["block_first_logit_max"]))
    for a in out.values():
        if a["kind"] == "lookahead":
            bf = a["block_first_kv_max_layers_ge1"]
            a["block_first_position"] = ("float-level (<= 1e-6)" if bf <= FLOAT else
                                         "changed (> 1e-5)" if bf > CHANGED else "between 1e-6 and 1e-5")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--tags", default="tf513,tf4576")
    ap.add_argument("--out", required=True)
    ap.add_argument("--summary", help="also write a compact pass/fail summary here")
    args = ap.parse_args(argv)
    tags = args.tags.split(",")
    runs, gate, fd, caus, s68 = {}, {}, {}, {}, {}
    for t in tags:
        d = os.path.join(args.run_dir, t)
        gate[t], fd[t] = load(os.path.join(d, "gate_checks.json")), load(os.path.join(d, "fd_checks.json"))
        caus[t], s68[t] = load(os.path.join(d, "caus.json")), load(os.path.join(d, "s68_r3.json"))
        g4 = [x for x in s68[t]["tests"] if x["name"].startswith("gate")]
        runs[t] = dict(torch=gate[t]["torch"], transformers=gate[t]["transformers"],
                       tests_anchor_gate_r3=f"{gate[t]['passed']}/{gate[t]['total']}", quick=gate[t]["quick"],
                       tests_fd_anchor_run_r3=f"{fd[t]['passed']}/{fd[t]['total']}", fd_ok=fd[t]["ok"],
                       tests_theory_identities_with_anchor_gate_r3=dict(
                           summary=s68[t]["summary"], gate_group=f"{sum(x['pass'] for x in g4)}/{len(g4)}",
                           known_defects=[k["id"] for k in s68[t]["known_defects"]]),
                       new_fields_max_dev=fd[t]["new_fields_max_dev"],
                       teacher_forcing_max_dev=fd[t]["teacher_forcing_max_dev"])
    t0 = tags[0]
    same_model = all(caus[t]["records"] == caus[t0]["records"] for t in tags)
    same_single = all(gate[t]["causality_matrix"] == gate[t0]["causality_matrix"] for t in tags)
    recs = caus[t0]["records"]
    by_arm = arm_summary(recs)
    causal = {a: s for a, s in by_arm.items() if s["kind"] in ("exact", "causal")}
    look = {a: s for a, s in by_arm.items() if s["kind"] == "lookahead"}
    verdicts = dict(
        exact_calibration_torch_equal=all(s["all_logits_torch_equal"] and s["all_kv_torch_equal"]
                                          for a, s in causal.items() if s["kind"] == "exact"),
        causal_arms_torch_equal=all(s["all_logits_torch_equal"] and s["all_kv_torch_equal"]
                                    for a, s in causal.items() if s["kind"] == "causal"),
        lookahead_every_case_changed=all(s["min_changed"] >= 1 for s in look.values()),
        lookahead_layer0_kv_unchanged=all(s["max_layer0_kv"] == 0.0 for s in look.values()),
        block_first_position=({a: s["block_first_position"] for a, s in look.items()}),
        single_layer_causal_rows_before_t_torch_equal=all(
            v["all_rows_before_t_torch_equal"] for v in gate[t0]["causality_matrix"].values() if v["kind"] == "causal"),
        single_layer_lookahead_detected=all(
            v["detected"] >= 1 for v in gate[t0]["causality_matrix"].values() if v["kind"] == "lookahead"),
        single_layer_non_anchor_row15_torch_equal=all(
            v["rows_before_15_torch_equal"] for v in gate[t0]["causality_matrix"].values()
            if v["kind"] == "lookahead_non_anchor"),
        identical_records_across_transformers_versions=same_model,
        identical_single_layer_matrix_across_transformers_versions=same_single,
        all_suites_pass=all(gate[t]["passed"] == gate[t]["total"] and fd[t]["ok"] and s68[t]["summary"]["all_pass"]
                            for t in tags))
    out = dict(
        step="S15", created_utc=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        what=("Causality evidence for the anchor-gate arms (App F, written by S51).  single_layer: gate_layer "
              "on random [2,256,16] inputs, perturbing (q,k,v) at in-block position t of the block starting at "
              "160; model_level: tiny random Llama / Qwen3 (3 layers, hidden 64, 4 query / 2 KV heads, head_dim "
              "16, fp32, CPU), 138 tokens, tokens changed only in (64+p, 95] (block start 64), p in {5, 12}; "
              "every layer's K/V cache and the logits at positions <= 64+p compared.  Thresholds: > 1e-5 "
              "'changed', <= 1e-6 'float-level'."),
        arms=dict(
            model_level={a: s["kind"] for a, s in by_arm.items()},
            anchors={"@a4": [0, 10, 21, 31], "@prev4": [0, -1, -11, -22],
                     "@prog4": "sub-blocks [0,10),[10,21),[21,31),[31,32)", "@b8": "block 8, anchors [0]",
                     "_ctr": "center=remainder (kbar_O, fallback kbar below T 1e-6)",
                     "fixed_abs_8": "m = min(8, s_b)", "tail_mean_0.9@a1": "tail selector, anchor [0]"}),
        source_sha256={f: sha(os.path.join(REPO, f)) for f in FILES if os.path.exists(os.path.join(REPO, f))},
        runs=runs, verdicts=verdicts,
        single_layer=dict(source="tests_anchor_gate_r3.py section E (%s)" % t0,
                          matrix=gate[t0]["causality_matrix"]),
        model_level=dict(source="tests_fd_anchor_run_r3.py test_model_prefix (%s)" % t0,
                         meta=caus[t0]["meta"], by_arm=by_arm, records=recs),
        tiny_T=gate[t0].get("tiny_T"), cost_frac_16384=gate[t0].get("cost_frac_16384"))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    if args.summary:
        with open(args.summary, "w", encoding="utf-8") as f:
            json.dump(dict(step="S15", created_utc=out["created_utc"], runs=runs, verdicts=verdicts,
                           cost_frac_16384=out["cost_frac_16384"], tiny_T=out["tiny_T"],
                           source_sha256=out["source_sha256"],
                           model_level_by_arm={a: {k: v for k, v in s.items() if k != "per_case"}
                                               for a, s in by_arm.items()},
                           single_layer_by_arm={a: {k: v for k, v in s.items() if k != "per_case"}
                                                for a, s in gate[t0]["causality_matrix"].items()}),
                      f, indent=1)
    print(json.dumps(verdicts, indent=1))
    return 0 if all(v for k, v in verdicts.items() if isinstance(v, bool)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
