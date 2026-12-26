#!/usr/bin/env python3
"""Plan step S32: closed-form cost_frac of the S32 drop arms (S09 key-pair ledger) and, when unit
JSONs are given, the per-unit check |cost_frac(unit) - closed form| <= 1e-4 (S32 acceptance) plus
bit-exact cost_pairs / exact_pairs.

  python3 code/round1/S32/cost_check.py precheck --out results/round1/S32/cost_precheck.json
  python3 code/round1/S32/cost_check.py units --units-dir results/e2e_r3 --out results/round1/S32/cost_check.json

Closed form: code/tools/cost_ledger.py keypair_prefill_pairs(N, frac, n_anchor_rows, remainder),
the account anchor_gate.py evaluates per block (anchor rows s_b pairs each; summary (d_v+1)/(2d) per
key, 0 for drop; exact set L*m_b; causal triangle; first and final partial block dense).  The mean
arms of e2e_r2 are listed too so the same-MAC / same-m relations can be read off one table.  The
tight MAC ledger (eq:app_cost_ours, gated block only) is reported for the equal-MAC design check.
"""
import argparse, glob, json, os, sys
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "code", "tools"))
import cost_ledger as C  # noqa: E402

RUNS = ("fd_llama3b_16k", "fd_qwen8b_16k")
# arm -> (frac as Fraction, n_anchor_rows, remainder)
ARMS = {
    "fixed_drop_1/4@a4": (Fraction(1, 4), 4, "drop"),
    "fixed_drop_71/256@a4": (Fraction(71, 256), 4, "drop"),
    "fixed_drop_17/64@a4": (Fraction(17, 64), 4, "drop"),
    "fixed_drop_1/4": (Fraction(1, 4), 1, "drop"),
    "fixed_drop_71/256": (Fraction(71, 256), 1, "drop"),
    "fixed_mean_1/4@a4": (Fraction(1, 4), 4, "mean"),
    "fixed_mean_1/4": (Fraction(1, 4), 1, "mean"),
}
TOL = 1e-4


def input_lengths(run):
    """seq_id -> N over the 200 inputs of the run (meta.json synthetic + meta_lb.json LongBench,
    as fulldepth.load_meta merges them)."""
    out = {}
    for fn in ("meta.json", "meta_lb.json"):
        p = os.path.join(REPO, "data", "wl", run, fn)
        if os.path.exists(p):
            for r in json.load(open(p)):
                out[r["seq_id"]] = int(r["N"])
    assert len(out) == 200, (run, len(out))
    return out


def model_dims(run):
    man = json.load(open(os.path.join(REPO, "data", "wl", run, "model_manifest.json")))
    cfg = man["config"]
    return int(cfg["num_attention_heads"]), int(cfg["num_hidden_layers"])


def closed(N, arm):
    frac, n_a, rem = ARMS[arm]
    pairs = C.keypair_prefill_pairs(N, float(frac), n_a, rem)
    return pairs, float(pairs / C.exact_pairs(N))


def precheck(out):
    res = {}
    for run in RUNS:
        Ns = input_lengths(run)
        row = {}
        for arm in ARMS:
            cf = [closed(N, arm)[1] for N in Ns.values()]
            row[arm] = dict(mean_cost_frac=sum(cf) / len(cf), min=min(cf), max=max(cf), n_inputs=len(cf))
        # tight MAC ledger per gated block at the mean history (design check of the equal-MAC arm)
        s = 8192
        mac = {arm: C.gate_block_macs(s, C.m_for_frac(s, float(f)), n_a, rem) / C.dense_block_macs(s)
               for arm, (f, n_a, rem) in ARMS.items()}
        res[run] = dict(keypair=row, tight_mac_ratio_gated_block_s8192=mac,
                        N_min=min(Ns.values()), N_max=max(Ns.values()))
    res["note"] = ("key-pair ledger (anchor_gate account) averaged over the 200 inputs of each run; "
                   "tight MAC ratio = gate_block_macs / dense_block_macs for one gated block with 8192 history keys")
    json.dump(res, open(out, "w"), indent=1, sort_keys=True)
    for run in RUNS:
        print(run, {a: round(v["mean_cost_frac"], 4) for a, v in res[run]["keypair"].items()})
    return res


def units(units_dir, out, arms=None):
    arms = arms or [a for a in ARMS if a.startswith("fixed_drop")]
    res, ok_all = {}, True
    for run in RUNS:
        Hq, nl = model_dims(run)
        per = {}
        for arm in arms:
            tag = arm.replace("/", "-").replace("@", "_")
            files = sorted(glob.glob(os.path.join(units_dir, run, f"*.{tag}.json")))
            if not files:
                continue
            n = n_ok = n_pairs = 0
            worst, sum_json, sum_cf = 0.0, 0.0, 0.0
            frac, n_a, rem = ARMS[arm]
            for f in files:
                u = json.load(open(f))
                if u.get("arm") != arm:
                    continue
                assert (u["selector"], u["remainder"], len(u["anchors"]), int(u["block"])) == ("fixed", rem, n_a, 32), f
                assert abs(float(u["level"]) - float(frac)) < 1e-12, f
                N = int(u["N"])
                pairs, cf = closed(N, arm)
                d = abs(cf - float(u["cost_frac"]))
                worst = max(worst, d)
                n += 1
                n_ok += int(d <= TOL)
                n_pairs += int(Fraction(u["cost_pairs"]) == pairs * nl * Hq
                               and Fraction(u["exact_pairs"]) == C.exact_pairs(N) * nl * Hq
                               and int(u["n_layers_logged"]) == nl)
                sum_json += float(u["cost_frac"])
                sum_cf += cf
            per[arm] = dict(n_units=n, n_within_tol=n_ok, n_cost_pairs_bit_exact=n_pairs, max_abs_diff=worst,
                            mean_cost_frac_unit=sum_json / n, mean_cost_frac_closed=sum_cf / n,
                            passed=bool(n_ok == n and n > 0))
            ok_all &= per[arm]["passed"]
        res[run] = per
    res["all_passed"] = bool(ok_all)
    res["tolerance"] = TOL
    json.dump(res, open(out, "w"), indent=1, sort_keys=True)
    print(json.dumps({r: {a: (v["n_units"], v["n_within_tol"], v["n_cost_pairs_bit_exact"], round(v["mean_cost_frac_unit"], 4))
                          for a, v in res[r].items()} for r in RUNS}, indent=1))
    print("all_passed", ok_all)
    return res


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("precheck"); p.add_argument("--out", required=True)
    p = sub.add_parser("units"); p.add_argument("--units-dir", required=True); p.add_argument("--out", required=True)
    p.add_argument("--arms")
    a = ap.parse_args()
    if a.cmd == "precheck":
        precheck(a.out)
    else:
        units(a.units_dir, a.out, a.arms.split(",") if a.arms else None)


if __name__ == "__main__":
    main()
