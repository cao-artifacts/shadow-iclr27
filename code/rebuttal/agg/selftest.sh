#!/usr/bin/env bash
# Integration self-test of agg_fresh.py `run` / compare / heads / predict on real rows (CPU only, reads archived files).
#   bash code/rebuttal/agg/selftest.sh [OUT]        (default OUT = results/rebuttal/agg/selftest)
# 1. layout smoke: the pod_driver dry run (results/rebuttal/fresh_struct/dryrun/out, collection dry_niah4 = archived
#    niah_4, capsweep group dir gpu32/{h2lab,b4}, b6sub alias); one item per task, so levels are degenerate (no CI).
# 2. self-consistency: the archived test rows fed through `run` as collection setA (items 4-7) must reproduce the
#    acceptance aggregate exactly: compare columns paper == setA, head-level Spearman = Pearson = 1 and rule-transfer
#    agreement = AUROC = 1 on the setA sides, predictor transfer fresh == in-sample metrics; setB side skipped (absent).
# Needs results/rebuttal/agg/acceptance/aggregate.json (run `agg_fresh.py acceptance` first).
set -euo pipefail
S=<repo>
cd "$S"
OUT=${1:-results/rebuttal/agg/selftest}
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
PY="nice -n 10 python3 code/rebuttal/agg/agg_fresh.py"
mkdir -p "$OUT"

$PY run --root results/rebuttal/fresh_struct/dryrun/out --collections dry_niah4 --collection-spec dry_niah4:4:niah \
    --models llama,qwen --allow-absent --paper /nonexistent --workers 2 --out "$OUT/dryrun_layout" > "$OUT/dryrun_layout.log"

T5=niah,vt,fwe,lb_hotpotqa,lb_2wikimqa
$PY run --root /nonexistent --collections setA --collection-spec setA:4,5,6,7:$T5 --models llama,qwen --workers 2 \
    --src "setA.t6a=results/round2/T6/t6a/{model}/summary.jsonl" \
    --src "setA.t6b=results/round2/T6/t6b/{model}/summary.jsonl" \
    --src "setA.h2lab=results/round1/S20/b0_test/{model}/summary_shard*.jsonl" \
    --src "setA.b4=results/b4_test/{model}/summary.jsonl" \
    --src "setA.b6=results/round1/S22/b6_subspace/test/{model}/summary.jsonl" \
    --analyzers t6a,t6b,h2lab,b4,b6 --allow-absent --out "$OUT/archived_as_setA" > "$OUT/archived_as_setA.log"

python3 - "$OUT" <<'EOF'
import json, math, os, sys
out = sys.argv[1]
res = {}
d = json.load(open(f"{out}/dryrun_layout/aggregate.json"))
v = {m: {an: x["windows"] for an, x in r["validation"].items()} for m, r in d["collections"]["dry_niah4"].items()}
per = {"llama": 112, "qwen": 144}
exp = {m: {a: (n // 2 if a == "qrow" else n) for a in v[m]} for m, n in per.items()}   # qrow: late window only
res["dryrun_layout"] = dict(validation=v, ok=v == exp and all({"t6a", "t6b", "h2lab", "b4", "b6"} <= set(v[m]) for m in per))
c = json.load(open(f"{out}/archived_as_setA/compare.json"))
diff = []
for m, rec in c["models"].items():
    for k, q in rec["quantities"].items():
        a, b = q.get("paper"), q.get("setA")
        if (a is None) != (b is None) or (a and (a["value"] != b["value"] or a["ci95"] != b["ci95"])):
            diff.append((m, k))
    for col in ("paper_filler_indep",):
        for k, q in rec["quantities"].items():
            a, b = q.get(col), q.get("setA_filler_indep")
            if (a is None) != (b is None) or (a and (a["value"] != b["value"] or a["ci95"] != b["ci95"])):
                diff.append((m, k, "filler"))
    if rec["decisions"]["paper"] != rec["decisions"]["setA"]:
        diff.append((m, "decisions"))
res["compare_identity"] = dict(n_quantities=sum(len(r["quantities"]) for r in c["models"].values()), differences=diff, ok=not diff)
h = json.load(open(f"{out}/archived_as_setA/heads.json"))
bad, nq = [], 0
for side in ("setA_all", "setA_filler_indep"):
    for m, rec in h["sides"][side]["models"].items():
        for q, c in rec["correlations"].items():
            nq += 1
            if not math.isclose(c["spearman"], 1.0) or not math.isclose(c["pearson"], 1.0):
                bad.append((side, m, q, "corr"))
        for r, t in rec["rule_transfer"].items():
            e = t["transfer"]
            if e["agreement"] != 1.0 or (e["auroc"] is not None and e["auroc"] != 1.0):
                bad.append((side, m, r, "rule"))
res["heads_identity"] = dict(quantities=nq, bad=bad, ok=not bad and nq > 0,
                             setB_skipped=all("skipped" in v for v in h["sides"]["setB"]["models"].values()))
p = json.load(open(f"{out}/archived_as_setA/predict.json"))
badp, n = [], 0
for side in ("setA_all", "setA_filler_indep"):
    for m, rows in p["sides"][side].items():
        for x in rows:
            if "evaluated" not in x:
                continue
            n += 1
            a, b = x["fit_in_sample"], x["evaluated"]
            if any(a[k] != b[k] for k in ("tp", "fp", "fn", "tn", "auroc")):
                badp.append((side, m, x["predictor"], x["outcome"]))
res["predict_identity"] = dict(runs=n, bad=badp, ok=not badp and n > 0)
res["response_tables"] = dict(ok=os.path.exists(f"{out}/archived_as_setA/response_tables.md"))
res["passed"] = all(v["ok"] for v in res.values() if isinstance(v, dict))
json.dump(res, open(f"{out}/selftest.json", "w"), indent=1)
print(json.dumps(res, indent=1))
sys.exit(0 if res["passed"] else 1)
EOF
