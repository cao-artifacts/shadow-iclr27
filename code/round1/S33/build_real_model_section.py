#!/usr/bin/env python3
"""S33 0b: compact `real_model` section of results/e2e_r3/causality_tests.json (for S51, App F), built
from the full records results/round1/S33/prefix_real/<run>.json written on the pod by
code/anchor/prefix_invariance_real.py --real.

  python3 code/round1/S33/build_real_model_section.py [--merge]

Writes results/round1/S33/real_model_section.json; with --merge also adds/replaces the key `real_model` in
results/e2e_r3/causality_tests.json (all other keys unchanged; the file before the merge is kept as
results/round1/S33/causality_tests.pre_s33.json).
"""
import argparse, datetime as dt, hashlib, json, os, shutil

import numpy as np

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
RUNS = {"fd_llama3b_16k": "Llama-3.2-3B", "fd_qwen8b_16k": "Qwen3-8B-Base"}
CAUSAL = ("exact", "fixed_mean_1/4", "fixed_mean_1/4@prev4", "fixed_mean_1/4@prog4")
A4 = "fixed_mean_1/4@a4"
ROWS_1_21 = list(range(1, 22))


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--out", default=os.path.join(REPO, "results/round1/S33/real_model_section.json"))
    ap.add_argument("--no-timestamp", action="store_true", help="created_utc = null (repro hook comparison)")
    a = ap.parse_args()
    src = {}
    out = dict(step="S33 (0b)", created_utc=(None if a.no_timestamp else
                                             dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")),
               what=("Token-level prefix-invariance test in the real models (bf16, H100): in one 32-row block of "
                     "niah_0 and niah_1 (the block containing the body midpoint, moved to the next block when it "
                     "overlaps a definition span), the prompt tokens at in-block positions 22-31 are replaced by "
                     "the tokens at the same offsets of a fixed filler block; one prefill per arm on the original "
                     "prompt (twice: run-to-run noise) and on the perturbed prompt; in every layer (0-based) the "
                     "attention output (o_proj input) and the post-RoPE key/value of the block's rows are compared. "
                     "rel = ||x' - x|| / ||x|| per head, max over heads.  |H delta H'|/m: symmetric difference of the "
                     "perturbed block's selected set (recomputed from the captured q/k), per head."),
               code=dict(script="code/anchor/prefix_invariance_real.py",
                         sha256=sha(os.path.join(REPO, "code/anchor/prefix_invariance_real.py"))),
               models={}, verdicts={})
    all_causal, x_l0, y_kv, nonzero_a4 = True, [], [], []
    for run, lab in RUNS.items():
        p = os.path.join(REPO, "results/round1/S33/prefix_real", run + ".json")
        d = json.load(open(p))
        src[run] = dict(file=os.path.relpath(p, REPO), sha256=sha(p))
        m = dict(gpu=d["meta"]["gpu"], precision=d["meta"]["precision"], torch=d["meta"]["torch"],
                 transformers=d["meta"]["transformers"], source_sha256=d["meta"]["source_sha256"], inputs={})
        for sid, inp in d["inputs"].items():
            b = inp["block"]
            ent = dict(perturbed_block=b["perturbed_block"], moved_blocks=b["moved_blocks"],
                       donor_block=b["donor_block"], input_sha256=b["input_sha256"], arms={})
            for arm, r in inp["arms"].items():
                v = r["verdict"]
                if arm in CAUSAL:
                    ent["arms"][arm] = dict(
                        kind="causal", rows_0_21_and_previous_block_bit_identical_all_layers={
                            n: v["per_tensor"][n]["bit_identical"] for n in ("attn", "k", "v")},
                        max_rel={n: v["per_tensor"][n]["max_rel"] for n in ("attn", "k", "v")},
                        early_sets_unchanged=v["early_sets_unchanged"],
                        run_to_run_noise_zero=r["noise_bit_identical"], passed=v["passed"])
                    all_causal = all_causal and v["passed"]
                else:
                    pl = r["per_layer_perturbed"]
                    med_l0 = float(np.median([pl[0]["attn"]["target_rel"][i] for i in ROWS_1_21]))
                    kv_from1 = [max(pl[l]["k"]["target_rel"][i], pl[l]["v"]["target_rel"][i])
                                for l in range(1, len(pl)) for i in ROWS_1_21]
                    ent["arms"][arm] = dict(
                        kind="lookahead",
                        layer0_attn_rows_1_21_rel_max=v["layer0_attn_rows_1_21_rel_max"],
                        layer0_attn_rows_1_21_rel_median=med_l0,
                        layer0_attn_nonanchor_1_9_11_20_rel_max=v["layer0_attn_nonanchor_rel_max"],
                        layer0_attn_anchor_10_21_rel_max=v["layer0_attn_anchor_10_21_rel_max"],
                        layer0_kv_rows_1_21_bit_identical=v["kv_unchanged_layer0"],
                        kv_rows_1_21_rel_max_from_layer1=v["kv_rows_1_21_rel_max_from_layer1"],
                        kv_rows_1_21_rel_median_from_layer1=float(np.median(kv_from1)),
                        kv_changed_in_every_layer_from_1=v["kv_changed_from_layer1"],
                        attn_rows_1_21_rel_max_per_layer=v["attn_rows_1_21_rel_max_per_layer"],
                        kv_rows_1_21_rel_max_per_layer=v["kv_rows_1_21_rel_max_per_layer"],
                        row0_layer0_attn_max_bf16_ulps=v["row0_layer0_attn_max_bf16_ulps"],
                        row0_attn_rel_per_layer=v["row0_attn_rel_per_layer"],
                        row0_kv_rel_per_layer=v["row0_kv_rel_per_layer"],
                        set_change_per_layer=v["set_change_per_layer"],
                        set_change_layer0_mean=v["set_change_per_layer"][0]["mean"],
                        set_change_mean_over_layers=float(np.mean([s["mean"] for s in v["set_change_per_layer"]])),
                        run_to_run_noise_zero=r["noise_bit_identical"], detected=v["detected"])
                    x_l0.append(v["layer0_attn_rows_1_21_rel_max"])
                    y_kv.append(v["kv_rows_1_21_rel_max_from_layer1"])
                    nonzero_a4.append(v["layer0_attn_rows_1_21_rel_max"] > 0)
            m["inputs"][sid] = ent
        out["models"][lab] = m
    out["source_records"] = src
    out["verdicts"] = dict(
        acceptance_b_causal_arms_bit_identical=all_causal,
        acceptance_c_lookahead_changes=dict(layer0_attn_rows_1_21_rel_max_over_cases=max(x_l0),
                                            kv_rows_1_21_rel_max_from_layer1_over_cases=max(y_kv),
                                            per_case_layer0=x_l0, per_case_kv_from_layer1=y_kv,
                                            all_cases_nonzero=all(nonzero_a4)),
        negative_branch_a4_zero_on_both_inputs=not any(nonzero_a4),
        note=("row 0 of the block is exact under the zero-order remainder whatever set is selected; its layer-0 "
              "change is at most 1 bf16 ulp per element; from layer 1 on it carries the propagated rounding "
              "difference (row0_attn_rel_per_layer)"))
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out["verdicts"], indent=1))
    if a.merge:
        cpath = os.path.join(REPO, "results/e2e_r3/causality_tests.json")
        keep = os.path.join(REPO, "results/round1/S33/causality_tests.pre_s33.json")
        c = json.load(open(cpath))
        if "real_model" not in c and not os.path.exists(keep):
            shutil.copy2(cpath, keep)
        c["real_model"] = out
        tmp = cpath + ".tmp"
        with open(tmp, "w") as f:
            json.dump(c, f, indent=1)
        os.replace(tmp, cpath)
        print("merged into", os.path.relpath(cpath, REPO), sha(cpath))


if __name__ == "__main__":
    main()
