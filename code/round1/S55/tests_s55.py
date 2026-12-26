#!/usr/bin/env python3
"""Tests for the S55 selection rule and analysis (synthetic unit JSONs; CPU, seconds).

    source code/env.sh; python3 code/round1/S55/tests_s55.py
"""
import json, os, sys, tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import select_units as SU   # noqa: E402
import s55_analyze as A     # noqa: E402

N_OK = 0


def ok(cond, msg):
    global N_OK
    if not cond:
        raise AssertionError(msg)
    N_OK += 1


def fake_unit(run, arm, sid, wl, correct, sha, relq=None, tf=None):
    return dict(seq_id=sid, workload=wl, arm=arm, correct=bool(correct), partial=float(correct),
                pred=str(int(correct)), gold="1", gen_text=str(int(correct)), gen_ids=[1],
                cost_frac=1.0 if arm == "exact" else 0.39, fallback_frac=0.0,
                rel_question_mean=relq, rel_question_max=relq, eps_del_mean=relq,
                validation=dict(passed=True), provenance=dict(input_sha256=sha, source_sha256={}),
                timing=dict(prefill_s=1.0, decode_s=0.1, total_s=1.1), gpu_memory=dict(peak_allocated_bytes=2 ** 30),
                teacher_force=tf, job="host/shard0of1", versions={}, N=100, block=32)


def build(tmp, run, acc, arm_flip, seed=0):
    """exact accuracies acc[task]; gated arms flip a fraction arm_flip of correct answers to wrong."""
    rng = np.random.default_rng(seed)
    rd = os.path.join(tmp, "root", run)
    os.makedirs(rd, exist_ok=True)
    shas = {}
    exact = []
    for t in ("niah", "fwe", "vt"):
        for i in range(40):
            sid = f"{t}_{i}"
            sha = f"{hash((run, sid)) & 0xffffffff:064x}"
            shas[f"data/wl/{run}/{sid}.npy"] = sha
            c = rng.random() < acc[t]
            tf = dict(defined=True, target_ids=[5, 6], sum_logprob=-1.0, mean_logprob=-0.5, argmax_match=1.0) if t != "fwe" else dict(defined=False)
            u = fake_unit(run, "exact", sid, t, c, sha, tf=tf)
            exact.append(u)
            json.dump(u, open(os.path.join(rd, f"{sid}.exact.json"), "w"))
    sel = SU.select(exact, run)
    os.makedirs(os.path.join(tmp, "sel"), exist_ok=True)
    json.dump({"runs": {run: sel}}, open(os.path.join(tmp, "sel", run + ".json"), "w"))
    for arm, tag in ((A.QUARTER, "fixed_mean_1-4_a4"), (A.ABS, "fixed_abs_4096_a4")):
        for u in exact:
            if u["seq_id"] not in sel["seq_ids"]:
                continue
            c = u["correct"] and not (rng.random() < arm_flip)
            tf = dict(u["teacher_force"])
            if tf.get("defined"):
                tf["sum_logprob"] = -1.5
                tf["mean_logprob"] = -0.75
            v = fake_unit(run, arm, u["seq_id"], u["workload"], c, u["provenance"]["input_sha256"],
                          relq=0.05 if arm == A.QUARTER else 0.1, tf=tf)
            json.dump(v, open(os.path.join(rd, f"{u['seq_id']}.{tag}.json"), "w"))
    return rd, shas, sel


def main():
    # ---- selection rule ----
    rows = [dict(arm="exact", seq_id=f"{t}_{i}", workload=t, correct=(i < k), validation=dict(passed=True))
            for t, k in (("niah", 38), ("fwe", 12), ("vt", 11)) for i in range(40)]
    s = SU.select(rows, "fd_llama3b_32k")
    ok(s["role"] == {"niah": "primary", "fwe": "primary", "vt": "structure"}, s["role"])     # 12/40 = .30 -> primary
    ok(len(s["seq_ids"]) == 90 and "vt_9" in s["seq_ids"] and "vt_10" not in s["seq_ids"], "32K sizes")
    s = SU.select(rows, "fd_llama3b_64k")
    ok(s["role"]["vt"] == "exact_only" and len(s["seq_ids"]) == 60 and "niah_29" in s["seq_ids"]
       and "niah_30" not in s["seq_ids"], "64K sizes")
    rows2 = [dict(r, correct=(r["workload"] == "niah")) for r in rows]
    s = SU.select(rows2, "fd_qwen8b_32k")
    ok(s["role"]["fwe"] == "structure" and len(s["seq_ids"]) == 60, "fwe gated out")
    # ---- decision categories ----
    ep = lambda x, lo, hi: dict(diff=x, ci95=[lo, hi], lb97_5=lo)
    ok(A.category(ep(-0.01, -0.04, 0.02)) == "a", "a")
    ok(A.category(ep(-0.02, -0.08, 0.03)) == "b", "b")
    ok(A.category(ep(-0.12, -0.2, -0.03)) == "c", "c")
    ok(A.category(ep(-0.03, -0.07, -0.005)) == "d", "d")
    ok(A.category(ep(-0.06, -0.09, 0.01)) == "b", "b with point below margin")
    ok("stays within the preregistered margin of $5$ points" in A.sentence("a", ep(-0.01, -0.04, 0.02), "32K"), "sentence a")
    ok("loses $12.0$ points" in A.sentence("c", ep(-0.12, -0.2, -0.03), "32K"), "sentence c")
    ok("scores fall by $8.0$ points at 64K" in A.fixed_m_sentence("c", ep(-0.08, -0.12, -0.04)), "fixed m sentence")
    # ---- full pipeline on synthetic runs ----
    with tempfile.TemporaryDirectory() as tmp:
        run = "fd_llama3b_32k"
        rd, shas, sel = build(tmp, run, dict(niah=0.95, fwe=0.5, vt=0.05), arm_flip=0.0)
        r = A.analyze_run(run, rd, os.path.join(tmp, "sel", run + ".json"), shas)
        ok(all(r["integrity"]["complete"].values()) and not r["integrity"]["input_sha_mismatch"]
           and r["integrity"]["selection_rederived_equal"], r["integrity"])
        ep_q = r["endpoints"][A.QUARTER]
        ok(ep_q["diff"] == 0.0 and ep_q["category"] == "a" and ep_q["tasks"] == ["fwe", "niah"], ep_q)
        ok(ep_q["same_gen_text_primary"] == 80, "gen_text identical")
        g = r["secondary"][f"goldll.{A.QUARTER}.niah"]["sum_logprob_diff"]
        ok(abs(g["mean"] + 0.5) < 1e-12, g)
        ok(abs(r["secondary"]["relq.abs_minus_quarter"]["mean"] - 0.05) < 1e-12, "relq diff")
        s08 = A.s08_outputs(rd, os.path.join(tmp, "s08", run))
        ok(os.path.exists(os.path.join(tmp, "s08", run, "pertask_stats.json")), "s08 written to dest")
        ok(all(c["fd_anchor_stats_bitwise"] for c in s08["checks"]), s08["checks"])
        # a lossy arm
        rd2, shas2, _ = build(tmp, "fd_llama3b_64k", dict(niah=0.95, fwe=0.6, vt=0.0), arm_flip=0.5, seed=1)
        r2 = A.analyze_run("fd_llama3b_64k", rd2, os.path.join(tmp, "sel", "fd_llama3b_64k.json"), shas2)
        e2 = r2["endpoints"][A.ABS]
        ok(e2["category"] == "c" and e2["diff"] < -0.2, e2["diff"])
        ok(r2["sentence_abs"].startswith("With the exact set held at $m = 4096$"), r2["sentence_abs"])
        # incomplete arm is reported, not analysed
        os.remove(os.path.join(rd2, "niah_0.fixed_abs_4096_a4.json"))
        r3 = A.analyze_run("fd_llama3b_64k", rd2, os.path.join(tmp, "sel", "fd_llama3b_64k.json"), shas2)
        ok(r3["endpoints"][A.ABS].get("incomplete") and not r3["integrity"]["complete"][A.ABS], "incomplete")
    print(f"tests_s55: {N_OK} checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
