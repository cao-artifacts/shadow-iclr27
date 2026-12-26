#!/usr/bin/env python3
"""Tests of code/round1/S18/prereg_analysis.py (registered analysis of 17a/17b/17c).

1. On the archived e2e_r2 units the registered endpoint reproduces the S08 numbers bit for bit
   (fixed_mean_1/4@a4 - exact: five-task total = S08 `total`, four-task = S08 `floor_sensitivity`).
2. The registered task sets of the development inputs follow from the exact arm.
3. Decision functions on synthetic inputs (Holm, S32 rules, TOST branches, S33, S34, S56, S60, S71).
4. Pairing refuses mismatched input_sha256 / seq_id sets.
Run: source code/env.sh; python3 code/round1/S18/tests_prereg_analysis.py   (exit 0 = all pass)
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import prereg_analysis as P  # noqa: E402

REPO = P.REPO
FAIL = []


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  [{info}]" if info else ""))
    if not cond:
        FAIL.append(name)


def ep(diff, lo, hi, lo90=None, hi90=None, p_ni=0.5):
    lo90 = lo if lo90 is None else lo90
    hi90 = hi if hi90 is None else hi90
    ex = "pos" if lo > 0 else ("neg" if hi < 0 else "zero")
    return dict(diff=diff, ci95=[lo, hi], lb97_5=lo, ci90=[lo90, hi90], p_ni=p_ni, excludes_zero=ex)


def test_real():
    ps = json.load(open(os.path.join(REPO, "results", "round1", "S08", "pertask_stats.json")))
    for run in ("fd_llama3b_16k", "fd_qwen8b_16k"):
        rd = os.path.join(REPO, "results", "e2e_r2", run)
        ex = P.load_arm(rd, "exact")
        a4 = P.load_arm(rd, "fixed_mean_1/4@a4")
        s08 = ps[run]["arms"]["fixed_mean_1/4@a4"]
        e5 = P.endpoint(a4, ex, sorted(P.task_sets(ex)["exact_accuracy"]))
        check(f"{run} E5 diff/lo/hi == S08 total (bitwise)",
              (e5["diff"], e5["ci95"][0], e5["ci95"][1]) == (s08["total"]["diff"], s08["total"]["lo"], s08["total"]["hi"]),
              f"{e5['diff']:.6f} [{e5['ci95'][0]:.6f}, {e5['ci95'][1]:.6f}]")
        e4 = P.endpoint(a4, ex, P.PRIMARY_TASKS_DEV[run])
        fs = s08["floor_sensitivity"]
        check(f"{run} E4 diff/lo/hi == S08 floor_sensitivity (bitwise)",
              (e4["diff"], e4["ci95"][0], e4["ci95"][1]) == (fs["diff"], fs["lo"], fs["hi"]),
              f"{e4['diff']:.6f} [{e4['ci95'][0]:.6f}, {e4['ci95'][1]:.6f}]")
        check(f"{run} E4 is not non-inferior at 5 points (registered statement about existing data)",
              not e4["ni_unadjusted"], f"lb97.5={e4['lb97_5']:.4f}")
        ts = P.task_sets(ex)
        check(f"{run} registered primary task set", ts["primary"] == P.PRIMARY_TASKS_DEV[run], str(ts["primary"]))
        check(f"{run} registered ceiling task set", ts["ceiling"] == P.CEILING_TASKS_DEV[run], str(ts["ceiling"]))
        check(f"{run} floor = vt", ts["floor"] == ["vt"], str(ts["floor"]))
        # pairing refuses a changed input hash
        k = sorted(a4)[0]
        bad = dict(a4)
        bad[k] = dict(a4[k], input_sha256="0" * 64)
        try:
            P.endpoint(bad, ex, P.PRIMARY_TASKS_DEV[run])
            check(f"{run} pairing refuses sha mismatch", False)
        except ValueError:
            check(f"{run} pairing refuses sha mismatch", True)
        short = {s: r for s, r in a4.items() if s != k}
        try:
            P.endpoint(short, ex, P.PRIMARY_TASKS_DEV[run])
            check(f"{run} pairing refuses different seq_id sets", False)
        except ValueError:
            check(f"{run} pairing refuses different seq_id sets", True)


def test_holm():
    r = P.ni_holm({"A": dict(p_ni=0.010, lb97_5=0), "B": dict(p_ni=0.020, lb97_5=0)})
    check("holm both pass (.010<=.0125, .020<=.025)", r["A"]["passes"] and r["B"]["passes"])
    r = P.ni_holm({"A": dict(p_ni=0.013, lb97_5=0), "B": dict(p_ni=0.020, lb97_5=0)})
    check("holm step-down stops at first failure", not r["A"]["passes"] and not r["B"]["passes"])
    r = P.ni_holm({"A": dict(p_ni=0.001, lb97_5=0), "B": dict(p_ni=0.030, lb97_5=0)})
    check("holm first passes, second fails", r["A"]["passes"] and not r["B"]["passes"])


def test_s32():
    j = P.s32_judgment({"L": ep(.03, .01, .05), "Q": ep(.02, .005, .04)}, {"L": ep(.03, .01, .05), "Q": ep(.02, .01, .03)})
    check("s32 R1 both positive", [x["rule"] for x in j["rules"]] == ["R1_positive_both"])
    j = P.s32_judgment({"L": ep(.03, .01, .05), "Q": ep(0, -.02, .02)}, {"L": ep(.03, .01, .05), "Q": ep(0, -.02, .02)})
    check("s32 R2 disagree", [x["rule"] for x in j["rules"]] == ["R2_disagree"])
    j = P.s32_judgment({"L": ep(0, -.02, .02), "Q": ep(0, -.03, .02)}, {"L": ep(.03, .01, .05), "Q": ep(0, -.02, .02)})
    check("s32 R3 contains zero + R5 same-m-only on L", [x["rule"] for x in j["rules"]] == ["R3_contains_zero", "R5_same_m_only"])
    j = P.s32_judgment({"L": ep(-.03, -.05, -.01), "Q": ep(.03, .01, .05)}, {"L": ep(0, -.02, .02), "Q": ep(.03, .01, .05)})
    check("s32 R4 negative + R2", [x["rule"] for x in j["rules"]] == ["R4_negative", "R2_disagree"])


def test_tost():
    check("tost equivalent", P.tost_branch(ep(0.0, -.04, .04, -.03, .03))["branch"] == "a_equivalent")
    check("tost inconclusive", P.tost_branch(ep(0.0, -.07, .07, -.06, .06))["branch"] == "b_inconclusive")
    check("tost ours better", P.tost_branch(ep(.05, .01, .09, .02, .08))["branch"] == "c_ours_better")
    check("tost baseline better", P.tost_branch(ep(-.05, -.09, -.01))["branch"] == "d_baseline_better")


def test_s33_s34_s56():
    pe = {"L": dict(ep(-.01, -.04, .02), p_ni=.001), "Q": dict(ep(-.02, -.045, .01), p_ni=.01)}
    pa = {"L": ep(.0, -.03, .03), "Q": ep(-.01, -.04, .02)}
    ni = {"L": dict(prog=.95, a4=.975, a1=.55), "Q": dict(prog=.9, a4=.85, a1=.2)}
    j = P.s33_judgment(pe, pa, ni)
    check("s33 causal headline", j["causal_arm_is_headline"] and not j["arm_d_triggered_if_budget_allows"])
    ni2 = {"L": dict(prog=.6, a4=.975, a1=.55), "Q": dict(prog=.9, a4=.85, a1=.2)}
    j2 = P.s33_judgment(pe, pa, ni2)
    check("s33 NIAH near single anchor -> look-ahead dependence", not j2["causal_arm_is_headline"])
    m = P.s56_main_arm(j, {"fixed_mean_1/4@prog4": .5, "fixed_mean_1/4@prev4": .52, "fixed_mean_11/32": .4})
    check("s56 main = prog4 when causal headline", m["main"] == "fixed_mean_1/4@prog4" and m["best_causal"] == "fixed_mean_1/4@prev4")
    m2 = P.s56_main_arm(j2, {"fixed_mean_1/4@prog4": .5, "fixed_mean_1/4@prev4": .5, "fixed_mean_11/32": .4})
    check("s56 main = a4, tie -> prog4 secondary", m2["main"] == "fixed_mean_1/4@a4" and m2["secondary"] == "fixed_mean_1/4@prog4")
    r = P.s34_rule(ep(-.01, -.04, .02), [-.01, -.002])
    check("s34 table-2 row", r["table2_row"])
    r = P.s34_rule(ep(-.03, -.06, .0), [-.01, -.002])
    check("s34 fails NI -> App F", not r["table2_row"])


def test_s60_s71():
    rows = {"moment1": {"L": dict(rel_improvement=.15, ci95_diff=[-.01, -.002], cost_frac=.40),
                        "Q": dict(rel_improvement=.12, ci95_diff=[-.01, -.001], cost_frac=.40)},
            "kbar_O": {"L": dict(rel_improvement=.3, ci95_diff=[-.01, -.002], cost_frac=.39),
                       "Q": dict(rel_improvement=.3, ci95_diff=[-.01, -.002], cost_frac=.39)},
            "cluster_r16": {"L": dict(rel_improvement=.5, ci95_diff=[-.02, -.01], cost_frac=1.05),
                            "Q": dict(rel_improvement=.5, ci95_diff=[-.02, -.01], cost_frac=1.05)}}
    t = P.s60_best_remainder_trigger(rows, 0.392)
    check("s60 arm (3) trigger picks moment1 (kbar_O excluded, r16 too costly)", t["run_arm_3"] and t["remainder"] == "moment1")
    j = P.s71_judgment({"L": ep(-.05, -.15, .05), "Q": ep(-.05, -.2, .0)},
                       {"L": ep(-.025, -.1, .05), "Q": ep(-.15, -.275, -.05)},
                       {"L": ep(-.3, -.45, -.15), "Q": ep(-.1, -.2, .0)},
                       {("L", "off0", "niah"): 0.0, ("Q", "off0", "niah"): 0.0})
    check("s71 (i) both models and (ii) on L", j["sentences"] == ["i", "ii"] and j["ii_per_model"] == {"L": True, "Q": False})
    j = P.s71_judgment({"L": ep(-.5, -.6, -.4), "Q": ep(-.05, -.2, .0)},
                       {"L": ep(-.025, -.1, .05), "Q": ep(-.15, -.275, -.05)},
                       {"L": ep(-.05, -.12, .02), "Q": ep(-.1, -.2, .0)}, {})
    check("s71 (iii) otherwise", j["sentences"] == ["iii"])


if __name__ == "__main__":
    test_real()
    test_holm()
    test_s32()
    test_tost()
    test_s33_s34_s56()
    test_s60_s71()
    print(f"\n{'ALL PASS' if not FAIL else 'FAILED: ' + ', '.join(FAIL)}")
    sys.exit(1 if FAIL else 0)
