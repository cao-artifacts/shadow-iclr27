#!/usr/bin/env python3
"""Round-1 plan step S19, fallback branch ("two re-runs agree with each other but not with the
archive -> environment drift; investigate before new arms"). CPU analysis, reads only.

Part 1 (archive + smoke): every pair of runs of the same (run, seq_id, arm) that exists in this repo
    - round-1 exact (results/context/e2e_round1, H100 pods) vs round-2 exact (results/e2e_r2)
    - S19 smoke (H100 pod) vs e2e_r2, for exact / fixed_mean_1/4@a4 / fixed_mean_1/4
  classified by the GPU SKU of the two sides (hosts are fixed per pod), counting gen_ids differences.
Part 2 (H200 re-run): the three units whose gen_ids differ across SKUs (Llama exact fwe_3 and
  lb_2wikimqa_37 between round 1 and round 2; Qwen fixed_mean_1/4 vt_7 between e2e_r2 and the S19
  smoke) plus the Qwen exact vt_7 control, re-run on a 1xH200 pod (results/e2e_r3/repro_smoke/sku_h200/),
  compared with the H200 archive unit and the H100 unit.

    python3 code/round1/S19/sku_check.py [--out results/round1/S19/sku_check.json]
"""
import argparse, glob, json, os

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
H200_HOSTS = {"484b4c88e4b0"}          # e2e_r2 pod B (code/runpod/ledger_e2e_r2b.json: 4x H200)
H100_HOSTS = {"9aca1a931e41",          # e2e_r2 pod A (4x H100)
              "22ccd458ce67", "12633f5168ab",   # round-1 pods A/B (8x H100 each)
              "da0480211ba0"}          # S19 smoke pod y46h0y5dlsciei (1x H100)
ARMS = ("exact", "fixed_mean_1/4@a4", "fixed_mean_1/4")


def fn(arm):
    return arm.replace("/", "-").replace("@", "_")


def sku(u):
    h = u["job"].split("/")[0]
    if h in H200_HOSTS:
        return "H200"
    if h in H100_HOSTS:
        return "H100"
    return "H200" if h in SKU_EXTRA_H200 else "unknown:" + h


SKU_EXTRA_H200 = set()


def score(u):
    """fd_anchor_stats task metric: correct for niah/vt/fwe, partial (F1) for lb_*."""
    return float(u["partial"]) if u["workload"].startswith("lb_") else float(bool(u["correct"]))


def pair_key(a, b):
    return "-".join(sorted((sku(a), sku(b))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(REPO, "results/round1/S19/sku_check.json"))
    ap.add_argument("--h200-host", action="append", default=[], help="hostname of the S19 H200 pod")
    a = ap.parse_args()
    SKU_EXTRA_H200.update(a.h200_host)
    res = dict(step="S19", part1={}, part2={})
    tally = {}

    def add(label, x, y):
        k = pair_key(x, y)
        t = tally.setdefault(label, {}).setdefault(k, dict(n=0, n_gen_ids_diff=0, diffs=[]))
        t["n"] += 1
        if x["gen_ids"] != y["gen_ids"]:
            t["n_gen_ids_diff"] += 1
            t["diffs"].append(dict(run=x["run"], seq_id=x["seq_id"], arm=x["arm"], a_job=x["job"], b_job=y["job"],
                                   a_pred=x["pred"], b_pred=y["pred"], a_correct=x["correct"], b_correct=y["correct"],
                                   a_score=score(x), b_score=score(y)))

    for run in ("fd_llama3b_16k", "fd_qwen8b_16k"):
        for p in sorted(glob.glob(os.path.join(REPO, "results/context/e2e_round1", run, "*.exact.json"))):
            q = os.path.join(REPO, "results/e2e_r2", run, os.path.basename(p))
            if os.path.exists(q):
                add("round1_vs_round2_exact", json.load(open(p)), json.load(open(q)))
        for arm in ARMS:
            for p in sorted(glob.glob(os.path.join(REPO, "results/e2e_r3/repro_smoke/main", run, f"*.{fn(arm)}.json"))):
                q = os.path.join(REPO, "results/e2e_r2", run, os.path.basename(p))
                add(f"s19_smoke_vs_round2_{arm}", json.load(open(p)), json.load(open(q)))
    tot = {}
    for label, d in tally.items():
        for k, t in d.items():
            s = tot.setdefault(k, dict(n=0, n_gen_ids_diff=0))
            s["n"] += t["n"]
            s["n_gen_ids_diff"] += t["n_gen_ids_diff"]
    res["part1"] = dict(by_comparison=tally, total_by_sku_pair=tot)

    # part 2: H200 re-run
    sk = os.path.join(REPO, "results/e2e_r3/repro_smoke/sku_h200")
    rows = []
    for run, sid, arm in (("fd_llama3b_16k", "fwe_3", "exact"), ("fd_llama3b_16k", "lb_2wikimqa_37", "exact"),
                          ("fd_qwen8b_16k", "vt_7", "fixed_mean_1/4"), ("fd_qwen8b_16k", "vt_7", "exact")):
        p = os.path.join(sk, run, f"{sid}.{fn(arm)}.json")
        if not os.path.exists(p):
            continue
        h = json.load(open(p))
        r2 = json.load(open(os.path.join(REPO, "results/e2e_r2", run, f"{sid}.{fn(arm)}.json")))
        h100 = None
        for cand in (os.path.join(REPO, "results/e2e_r3/repro_smoke/main", run, f"{sid}.{fn(arm)}.json"),
                     os.path.join(REPO, "results/context/e2e_round1", run, f"{sid}.{fn(arm)}.json")):
            if os.path.exists(cand):
                h100 = json.load(open(cand))
                break
        rows.append(dict(run=run, seq_id=sid, arm=arm, h200_new_pred=h["pred"], h200_new_gen_ids=h["gen_ids"],
                         archive_r2_job=r2["job"], archive_r2_sku=sku(r2), archive_r2_pred=r2["pred"],
                         h100_job=h100["job"] if h100 else None, h100_pred=h100["pred"] if h100 else None,
                         same_gen_ids_as_archive_r2=h["gen_ids"] == r2["gen_ids"],
                         same_gen_ids_as_h100=(h100 is not None and h["gen_ids"] == h100["gen_ids"]),
                         input_sha_same=h["provenance"]["input_sha256"] == r2["provenance"]["input_sha256"],
                         source_sha_same=h["provenance"]["source_sha256"] == r2["provenance"]["source_sha256"],
                         cost_frac_same=h["cost_frac"] == r2["cost_frac"],
                         d_rel_question_mean=(None if h["rel_question_mean"] is None
                                              else h["rel_question_mean"] - r2["rel_question_mean"]),
                         versions=h["versions"]))
    # determinism on the H200 pod: two more fresh-process runs of the Qwen vt_7 fixed_mean_1/4 unit
    det = []
    for tag in ("sku_h200", "sku_h200_rerun1", "sku_h200_rerun2"):
        p = os.path.join(REPO, "results/e2e_r3/repro_smoke", tag, "fd_qwen8b_16k", "vt_7.fixed_mean_1-4.json")
        if os.path.exists(p):
            u = json.load(open(p))
            det.append(dict(tag=tag, job=u["job"], pred=u["pred"], gen_ids=u["gen_ids"],
                            rel_question_mean=u["rel_question_mean"], cost_frac=u["cost_frac"]))
    h100 = []
    for tag in ("main", "rerun1", "rerun2"):
        p = os.path.join(REPO, "results/e2e_r3/repro_smoke", tag, "fd_qwen8b_16k", "vt_7.fixed_mean_1-4.json")
        if os.path.exists(p):
            u = json.load(open(p))
            h100.append(dict(tag=tag, job=u["job"], pred=u["pred"], gen_ids=u["gen_ids"]))
    arch = json.load(open(os.path.join(REPO, "results/e2e_r2/fd_qwen8b_16k/vt_7.fixed_mean_1-4.json")))
    res["part2"] = dict(units=rows, vt7_fixed_mean_1_4=dict(
        archive_h200=dict(job=arch["job"], pred=arch["pred"], gen_ids=arch["gen_ids"]),
        h200_runs=det, h100_runs=h100,
        n_distinct_gen_ids_h200=len({tuple(x["gen_ids"]) for x in det}),
        n_distinct_gen_ids_h100=len({tuple(x["gen_ids"]) for x in h100})))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1, ensure_ascii=False)
    print(json.dumps(tot, indent=1))
    for label, d in tally.items():
        print(label, {k: (t["n"], t["n_gen_ids_diff"]) for k, t in d.items()})
    for r in rows:
        print({k: v for k, v in r.items() if k not in ("versions", "h200_new_gen_ids")})
    v = res["part2"]["vt7_fixed_mean_1_4"]
    print("vt_7 fixed_mean_1/4: archive(H200)", v["archive_h200"]["pred"], "| H200 runs",
          [x["pred"] for x in v["h200_runs"]], "| H100 runs", [x["pred"] for x in v["h100_runs"]])
    for label, d in tally.items():
        for k, t in d.items():
            for x in t["diffs"]:
                print("diff", label, k, x["run"], x["seq_id"], x["arm"], x["a_pred"], "|", x["b_pred"],
                      "score", x["a_score"], x["b_score"])


if __name__ == "__main__":
    main()
