#!/usr/bin/env python3
"""CPU tests for code/round1/S32/contrast.py (S32 linear-contrast mode of the S08 tool).
Synthetic data only.  Run: python3 code/round1/S32/tests_contrast.py  (exit 0 = all passed)

  1. weights {A: +1, B: -1} over a task subset reproduce prereg_analysis.endpoint(A, B, tasks) exactly
     (point, ci95, lb97_5, p_ni, per-task) and fd_anchor_pertask.pair()'s total when tasks = all
  2. weights (+1, -1, -1, +1) reproduce fd_anchor_pertask.interaction_2x2 (to 1e-12: float summation order)
  3. additive effects (no interaction) give a contrast of exactly 0 with a degenerate interval
  4. a planted interaction is recovered exactly
  5. mismatched input_sha256 / seq_id sets / workloads are refused
  6. the rel_q contrast equals the S08 pair() rel_q difference for two arms
"""
import os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import contrast as K  # noqa: E402
T, P = K.T, K.P

TASKS = ["fwe", "lb_2wikimqa", "lb_hotpotqa", "niah", "vt"]
E4 = ["fwe", "lb_2wikimqa", "lb_hotpotqa", "niah"]


def arm(rng, base=None, shift=0.0, n=40, tag="x", relq=True):
    rows = {}
    for t in TASKS:
        for i in range(n):
            sid = f"{t}_{i}"
            if t.startswith("lb_"):
                sc = float(np.clip(rng.random() + shift, 0, 1))
            else:
                sc = float(rng.random() < 0.6 + shift)
            rows[sid] = dict(seq_id=sid, workload=t, score=sc, input_sha256=f"{tag}{sid}",
                             gen_text=str(sc), rel_q=(float(rng.random()) if relq else None),
                             cost_frac=0.3, gate_sha8=None)
    return rows


def close(a, b):
    return abs(a - b) <= 1e-12


def test_two_arm():
    rng = np.random.default_rng(1)
    A, B = arm(rng), arm(rng, shift=-0.1)
    r = K.contrast({"A": A, "B": B}, {"A": 1, "B": -1}, E4)
    e = P.endpoint(A, B, E4)
    for k in ("diff", "lb97_5", "p_ni", "lb98_75"):
        assert r["endpoint"][k] == e[k], (k, r["endpoint"][k], e[k])
    assert r["endpoint"]["ci95"] == e["ci95"]
    for t in E4:
        assert r["endpoint"]["per_task"][t] == e["per_task"][t]
    r5 = K.contrast({"A": A, "B": B}, {"A": 1, "B": -1}, None)
    p = T.pair(A, B)
    assert r5["s08"]["total"]["diff"] == p["total"]["diff"]
    assert r5["s08"]["total"]["lo"] == p["total"]["lo"] and r5["s08"]["total"]["hi"] == p["total"]["hi"]
    assert close(r5["rel_q"]["diff"], p["rel_q"]["diff"]) and close(r5["rel_q"]["lo"], p["rel_q"]["lo"])
    print("PASS two-arm contrast == prereg endpoint and S08 pair")


def test_interaction():
    rng = np.random.default_rng(2)
    a11, a10, a01, a00 = (arm(rng, shift=s) for s in (0.0, -0.2, -0.05, -0.3))
    r = K.contrast({"a11": a11, "a10": a10, "a01": a01, "a00": a00},
                   {"a11": 1, "a10": -1, "a01": -1, "a00": 1}, None)
    it = T.interaction_2x2(a11, a10, a01, a00)
    # (a11 - a10) - (a01 - a00) vs a11 - a10 - a01 + a00: equal up to float summation order
    for k in ("diff", "lo", "hi", "lb_one_sided_95"):
        assert close(r["s08"]["total"][k], it["total"][k]), (k, r["s08"]["total"][k], it["total"][k])
    assert close(r["endpoint"]["ci95"][0], it["total"]["lo"]) and close(r["endpoint"]["ci95"][1], it["total"]["hi"])
    print("PASS 2x2 contrast == fd_anchor_pertask.interaction_2x2")


def test_additive_and_planted():
    rng = np.random.default_rng(3)
    # dyadic scores and shifts: every sum below is exact in binary floating point
    base = {s: dict(r, score=round(r["score"] * 64) / 64) for s, r in arm(rng).items()}
    def shifted(d):
        return {s: dict(r, score=r["score"] + d) for s, r in base.items()}
    a11, a10, a01, a00 = shifted(0.375), shifted(0.125), shifted(0.25), shifted(0.0)
    r = K.contrast({"a11": a11, "a10": a10, "a01": a01, "a00": a00},
                   {"a11": 1, "a10": -1, "a01": -1, "a00": 1}, E4)
    assert abs(r["endpoint"]["diff"]) < 1e-12 and abs(r["endpoint"]["ci95"][0]) < 1e-12
    assert r["endpoint"]["excludes_zero"] == "zero"
    a11p = shifted(0.4375)
    r = K.contrast({"a11": a11p, "a10": a10, "a01": a01, "a00": a00},
                   {"a11": 1, "a10": -1, "a01": -1, "a00": 1}, E4)
    assert r["endpoint"]["diff"] == 0.0625, r["endpoint"]["diff"]
    assert r["endpoint"]["excludes_zero"] == "pos"
    print("PASS additive effects -> 0; planted interaction recovered")


def test_refusals():
    rng = np.random.default_rng(4)
    A, B = arm(rng), arm(rng)
    Bs = {s: dict(r) for s, r in B.items()}
    Bs["fwe_0"]["input_sha256"] = "other"
    for bad in (Bs, {s: r for s, r in B.items() if s != "fwe_0"},
                {s: (dict(r, workload="niah") if s == "fwe_1" else r) for s, r in B.items()}):
        try:
            K.contrast({"A": A, "B": bad}, {"A": 1, "B": -1}, E4)
        except ValueError:
            continue
        raise AssertionError("mismatch not refused")
    print("PASS mismatched inputs refused")


if __name__ == "__main__":
    test_two_arm()
    test_interaction()
    test_additive_and_planted()
    test_refusals()
    print("ALL CONTRAST TESTS PASSED")
