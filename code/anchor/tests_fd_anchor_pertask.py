"""CPU unit tests for fd_anchor_pertask.py (plan step S08). Synthetic data only; no model, no GPU.

Covers:
  - the task-averaged total and its interval equal fd_anchor_stats.paired_bootstrap bit for bit
    (same RNG convention: one default_rng(20260726), tasks in sorted order)
  - interval flags: excludes_zero / endpoint_zero, non-inferiority margins = -(lower bounds)
  - Holm adjustment, exact McNemar (b = 6, c = 0 gives p = 0.03125), Clopper-Pearson endpoints
  - pair(): refuses inputs whose input_sha256 differ and seq_id sets that differ
  - interaction_2x2(): additive effects give exactly 0; a planted interaction is recovered exactly
    and lies inside its interval; refuses mismatched input_sha256
  - pertask() on a synthetic run directory: floor-task row, overlap split, bitwise summary check
  - qrows gated/exact split of the question rows; NIAH failure classification and number search

Run: python3 code/anchor/tests_fd_anchor_pertask.py   (exit 0 = all tests passed)
"""
from __future__ import annotations

import json
import math
import os
import sys
import tempfile

import numpy as np

SELF_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SELF_DIR)

import fd_anchor_pertask as P  # noqa: E402
import fd_anchor_stats as S    # noqa: E402

TASKS = ["fwe", "lb_2wikimqa", "lb_hotpotqa", "niah", "vt"]


def synth_rows(rng, n=40, shift=0.0, sha_tag="x"):
    rows = {}
    for t in TASKS:
        for i in range(n):
            sid = f"{t}_{i}"
            if S.PRIMARY[t] == "correct":
                sc = float(rng.random() < 0.6 + shift)
            else:
                sc = float(np.clip(rng.random() + shift, 0, 1))
            rows[sid] = dict(workload=t, score=sc, input_sha256=f"{sha_tag}{sid}", gen_text=str(sc),
                             rel_q=None, gate_sha8="deadbeef")
    return rows


def test_bitwise_total():
    rng = np.random.default_rng(1)
    a, e = synth_rows(rng, shift=-0.05), synth_rows(rng)
    res = P.compare(a, e)
    pb = S.paired_bootstrap(a, e)
    for k in ("diff", "lo", "hi"):
        assert res["total"][k] == pb[k], (k, res["total"][k], pb[k])
    t = res["total"]
    assert t["lb_one_sided_97_5"] == t["lo"]
    assert t["lb_one_sided_95"] >= t["lo"]
    assert t["ni_margin_min_alpha_2_5"] == max(0.0, -t["lo"])
    assert t["ni_margin_min_alpha_5"] == max(0.0, -t["lb_one_sided_95"])
    assert set(res["per_task"]) == set(TASKS)
    assert t["n"] == 200 and t["n_worse"] + t["n_better"] + t["n_tie"] == 200
    for r in res["per_task"].values():
        assert 0 < r["p_boot"] <= 1 and r["p_boot_holm"] >= r["p_boot"]


def test_flags():
    boot = np.array([0.0] * 60 + [0.1] * 1940)
    r = P.interval(0.1, boot)
    assert r["endpoint_zero"] and not r["excludes_zero"]
    r = P.interval(-0.2, np.linspace(-0.3, -0.1, 2000))
    assert r["excludes_zero"] and not r["endpoint_zero"]
    assert r["ni_margin_min_alpha_2_5"] > r["ni_margin_min_alpha_5"] > 0


def test_holm_mcnemar_cp():
    adj = P.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert math.isclose(adj["a"], 0.03) and math.isclose(adj["c"], 0.06) and math.isclose(adj["b"], 0.06)
    assert P.binom_two_sided_half(6, 6) == 0.03125
    assert P.binom_two_sided_half(0, 6) == 0.03125
    assert P.binom_two_sided_half(0, 0) == 1.0
    lo, hi = P.clopper_pearson(0, 40)
    assert lo == 0.0 and math.isclose(hi, 1 - 0.025 ** (1 / 40), rel_tol=1e-9)
    lo, hi = P.clopper_pearson(40, 40)
    assert hi == 1.0 and math.isclose(lo, 0.025 ** (1 / 40), rel_tol=1e-9)
    ref = {f"niah_{i}": dict(workload="niah", correct=True) for i in range(40)}
    arm = {f"niah_{i}": dict(workload="niah", correct=i >= 6) for i in range(40)}
    m = P.mcnemar_block(arm, ref, "niah")
    assert (m["b_ref_only"], m["c_arm_only"], m["p_exact"]) == (6, 0, 0.03125)


def test_pair_refuses():
    rng = np.random.default_rng(2)
    a = synth_rows(rng, sha_tag="x")
    b = synth_rows(rng, sha_tag="x")
    res = P.pair(a, b, "a", "b")
    assert res["n"] == 200 and 0 <= res["same_gen_text"] <= 1
    b_bad = dict(b)
    b_bad["niah_3"] = dict(b["niah_3"], input_sha256="other")
    for bad in (b_bad, {k: v for k, v in b.items() if k != "vt_0"}):
        try:
            P.pair(a, bad, "a", "b")
        except ValueError:
            continue
        raise AssertionError("pair() accepted mismatched inputs")


def test_interaction():
    rng = np.random.default_rng(3)
    base = synth_rows(rng)
    eff_a, eff_b, inter = 0.10, -0.05, 0.03

    def arm(fa, fb, ab=inter):
        return {s: dict(r, score=r["score"] + fa * eff_a + fb * eff_b + fa * fb * ab)
                for s, r in base.items()}
    # a11 = (1,1), a10 = (1,0), a01 = (0,1), a00 = (0,0): contrast = planted interaction
    planted = P.interaction_2x2(arm(1, 1), arm(1, 0), arm(0, 1), arm(0, 0))
    assert abs(planted["total"]["diff"] - inter) < 1e-12, planted["total"]["diff"]
    # additive effects only: contrast 0 up to float rounding of the 4-way difference
    add = P.interaction_2x2(arm(1, 1, 0.0), arm(1, 0, 0.0), arm(0, 1, 0.0), arm(0, 0, 0.0))
    assert abs(add["total"]["diff"]) < 1e-12 and add["total"]["hi"] - add["total"]["lo"] < 1e-12
    no_int = {s: dict(r, score=r["score"] + 0.1) for s, r in base.items()}
    z = P.interaction_2x2(no_int, base, no_int, base)
    assert z["total"]["diff"] == 0.0 and z["total"]["lo"] == 0.0 and z["total"]["hi"] == 0.0
    # noisy planted interaction: point estimate is the mean per-input contrast, CI covers it
    noise = {s: rng.normal(0, 0.05) for s in base}
    a11 = {s: dict(r, score=r["score"] + inter + noise[s]) for s, r in base.items()}
    res = P.interaction_2x2(a11, base, base, base)
    per_input = np.mean([np.mean([inter + noise[s] for s in base if base[s]["workload"] == t]) for t in TASKS])
    assert abs(res["total"]["diff"] - per_input) < 1e-12
    assert res["total"]["lo"] <= res["total"]["diff"] <= res["total"]["hi"]
    bad = dict(base)
    bad["fwe_0"] = dict(base["fwe_0"], input_sha256="zzz")
    try:
        P.interaction_2x2(a11, base, bad, base)
    except ValueError:
        pass
    else:
        raise AssertionError("interaction_2x2 accepted a mismatched input_sha256")


def write_run(tmp, arms, rng, n=10):
    os.makedirs(tmp, exist_ok=True)
    for arm, shift in arms.items():
        for t in TASKS:
            for i in range(n):
                sid = f"{t}_{i}"
                if S.PRIMARY[t] == "correct":
                    ok = bool(rng.random() < (0.02 if t == "vt" else 0.7 + shift))
                    row = dict(correct=ok, partial=float(ok))
                else:
                    f1 = float(np.clip(rng.random() + shift, 0, 1))
                    row = dict(correct=False, partial=f1)
                row.update(seq_id=sid, workload=t, arm=arm, gen_text=str(row["partial"]),
                           pred="", gold="", provenance=dict(input_sha256="sha" + sid,
                                                             source_sha256={"anchor_gate.py": "ab" * 32}))
                with open(os.path.join(tmp, f"{sid}.{P.arm_file_tag(arm)}.json"), "w") as fh:
                    json.dump(row, fh)


def test_pertask_run_dir():
    rng = np.random.default_rng(4)
    with tempfile.TemporaryDirectory() as tmp:
        write_run(tmp, {"exact": 0.0, "fixed_mean_1/4@a4": -0.1}, rng)
        data, meta = S.load_results(tmp)
        table = S.build_table(data, meta)
        with open(os.path.join(tmp, "summary.json"), "w") as fh:
            json.dump(table, fh)
        res = P.pertask(tmp, overlap_items=P.parse_items("0-3"))
        chk = res["checks"][0]
        assert chk["fd_anchor_stats_bitwise"] and chk["summary_json_bitwise"], chk
        row = res["arms"]["fixed_mean_1/4@a4"]
        if res["floor_tasks"]:
            assert "floor_sensitivity" in row and set(row["floor_sensitivity"]["dropped"]) == set(res["floor_tasks"])
        ov = row["overlap_split"]
        assert ov["inside"]["total"]["n"] == 4 * 5 and ov["outside"]["total"]["n"] == 6 * 5
        assert set(row["mcnemar"]) == {"fwe", "niah", "vt"}
        md = P.render_pertask_md({"synthetic": res})
        assert "total without" in md or not res["floor_tasks"]


def test_question_row_split():
    # LongBench-like: N = 4130 (N mod 32 = 2), last 48 rows -> 2 exact rows, 46 gated
    u = dict(question_rows=[4130 - 48, 4130], block=32)
    assert P.question_row_split(u) == (48, 2, 46)
    # synthetic: N = 16384, question from 16370 -> all 14 rows gated
    assert P.question_row_split(dict(question_rows=[16370, 16384], block=32)) == (14, 0, 14)
    # a question that starts in the first block: those rows (and the partial tail block) are exact
    assert P.question_row_split(dict(question_rows=[20, 100], block=32)) == (80, 16, 64)


def test_niah_classification_and_search():
    meta = dict(answer=3269232, needles={"glacier": 3269232, "apple": 7282259})
    assert P.classify_niah("3269232", meta) == "correct"
    assert P.classify_niah("7282259", meta) == "other_needle"
    assert P.classify_niah("1234567", meta) == "1234567"
    assert P.classify_niah("3269", meta) == "other"
    # stub tokenizer: one token per character code
    enc = lambda s: [ord(c) for c in s]  # noqa: E731
    dec = lambda ids: "".join(chr(i) for i in ids)  # noqa: E731
    ids = np.array(enc("the number is 7282259. and 12345678 too"))
    r = P.number_in_input(ids, "7282259", enc, dec)
    assert r["in_tokens"] and r["in_text"]
    r = P.number_in_input(ids, "1234567", enc, dec)
    assert r["in_tokens"] and not r["in_text"]      # inside 12345678: token hit, no digit-boundary hit
    r = P.number_in_input(ids, "999", enc, dec)
    assert not r["in_tokens"] and not r["in_text"]
    assert P.contains_subseq([1, 2, 3, 4], [2, 3]) and not P.contains_subseq([1, 2, 3], [3, 4])


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"{t.__name__}: ok")
    print(f"{len(tests)} tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
