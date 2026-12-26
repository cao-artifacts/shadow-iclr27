"""Aggregate W3 (fastcfg sweeps): operator error with 128-query blocks at fixed m, against 32-query blocks on the same rows.

    source code/env.sh
    python3 code/rebuttal/offline/agg_fastcfg.py --root results/rebuttal/offline/fastcfg [--validate]

Inputs: <root>/test/<model>/summary.jsonl (items 4-7, all tasks, quarter:128 and late:128) and
<root>/question_dev/<model>/summary.jsonl (items 0-3 of the synthetic tasks, late:128). Sets:
  test.<window>   test items, one window kind (quarter.L128: history N ~ n/4; late.L128: the last 128 rows), and both
  question        late.L128 of the 24 synthetic sequences (items 0-7 x fwe, niah, vt): the question rows of the final block
Per window and label (m = 256 ... 4096, N/4): the mean and the median over rows of l2v and rel, for the 128-row block
(blk) and for the same rows in 32-row blocks (t32); question rows (blk.q / t32.q). Cluster statistics as capagg (b4
scheme); paired L128 - t32 differences resample clusters jointly (multi_cluster_boot).
--validate: 32-row sub-block 0 of quarter.L128 and the last sub-block of late.L128 are the b4 quarter / late windows:
their first-anchor N/4 errors (zero-order and drop, L2/Vmax) are compared with results/b4_test (float32 on GPU); on the
synthetic question block they are compared with results/round1/S27/per_window.jsonl at m = 256 ... 4096 and N/4 = 4088.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C                                     # noqa: E402

SELECTORS = ("first", "max4")
REMAINDERS = ("zero", "drop")
METRICS = ("rel", "l2v")
STATS = ("mean", "median")


def g(key, i):
    return lambda r: r["scalars"][key][i]


def table_set(rows, labels, prefix_blk="blk", prefix_t32="t32"):
    out = {}
    for sel in SELECTORS:
        for rem in REMAINDERS:
            for met in METRICS:
                for st in STATS:
                    kb = f"{prefix_blk}.{sel}.{rem}.{met}.{st}"
                    kt = f"{prefix_t32}.{sel}.{rem}.{met}.{st}"
                    if kb not in rows[0]["scalars"]:
                        continue
                    res = {}
                    for i, lab in enumerate(labels):
                        res[lab] = dict(L128=C.level(rows, g(kb, i)), L32=C.level(rows, g(kt, i)) if kt in rows[0]["scalars"] else None,
                                        diff=C.paired(rows, g(kb, i), g(kt, i)) if kt in rows[0]["scalars"] else None)
                        if res[lab]["diff"]:
                            res[lab]["diff"].pop("per_item")
                    out[f"{sel}.{rem}.{met}.{st}"] = res
    return out


def exact_share(rows, labels):
    return {lab: dict(L128=float(np.mean([r["scalars"]["exact"][i] for r in rows])),
                      L32=float(np.mean([r["scalars"].get("t32.exact_share", [0] * len(labels))[i] for r in rows])))
            for i, lab in enumerate(labels)}


def validate(rows_test, rows_q, model):
    S = C.S
    b4 = {(r["unit"], r["window"]): r for r in C.load_rows(str(S / f"results/b4_test/{model}/summary.jsonl"))}
    lab = rows_test[0]["scalars"]["labels"].index("N/4")
    worst, n = 0.0, 0
    for r in rows_test:
        w = r["window"]
        if w == "quarter.L128":
            sb, bw = 0, "quarter"
        elif w == "late.L128":
            sb, bw = r["scalars"]["L"] // 32 - 1, "late"
        else:
            continue
        o = b4.get((r["unit"], bw))
        for rem, bk in (("zero", "anchor_only"), ("drop", "drop")):
            x = r["scalars"][f"t32.sb{sb}.first.{rem}.l2v.mean"][lab]
            y = o["err_mean"][f"gate.anchor_mass.f0.250000.{bk}"]
            worst = max(worst, abs(x - y))
            n += 1
    s27 = {}
    with open(S / "results/round1/S27/per_window.jsonl") as fh:
        for line in fh:
            r = json.loads(line)
            if r["kind"] == "question" and r["model"] == model:
                s27[r["unit"]] = r
    worst27, n27 = 0.0, 0
    for r in [x for x in rows_test + rows_q if x["window"] == "late.L128" and x["task"] in C.SYNTH]:
        o = s27[r["unit"]]
        sc = r["scalars"]
        sb = sc["L"] // 32 - 1
        for i, m in enumerate(sc[f"t32.sb{sb}.m_eff"]):
            j = o["m"].index(m)
            for sel in SELECTORS:
                for rem in REMAINDERS:
                    for met in METRICS:
                        a = sc[f"t32.sb{sb}.{sel}.{rem}.{met}.mean"][i]
                        b = o[f"err.{sel}.{rem}.{met}"][j]
                        worst27 = max(worst27, abs(a - b) / abs(b))
                        a = sc[f"t32.q.{sel}.{rem}.{met}.mean"][i]
                        b = o[f"err.{sel}.{rem}.{met}_q"][j]
                        worst27 = max(worst27, abs(a - b) / abs(b))
                        n27 += 2
    return dict(b4_N4_first_l2v=dict(compared=n, max_abs=worst, passed=worst <= 1e-5),
                s27_question_block=dict(compared=n27, max_rel=worst27, passed=worst27 <= 1e-6,
                                        note="S27 per_window rounded to 7 significant digits"))


ARCHIVED = dict(test=dict(items=(4, 5, 6, 7), tasks=("fwe", "lb_2wikimqa", "lb_hotpotqa", "niah", "vt"),
                          expected={"llama": 2240, "qwen": 2880}),
                question_dev=dict(items=(0, 1, 2, 3), tasks=("fwe", "niah", "vt"), expected={"llama": 672, "qwen": 864}),
                question_subsets={"question_test": (4, 5, 6, 7)})
FILLER_INDEPENDENT = ("fwe", "lb_hotpotqa", "lb_2wikimqa")       # Set A tasks with no development filler


def window_set(rows, labels):
    return dict(windows=len(rows), clusters=len({r["cluster"] for r in rows}), layers=len({r["layer"] for r in rows}),
                N_median=float(np.median([r["scalars"]["N"] for r in rows])),
                N_range=[int(min(r["scalars"]["N"] for r in rows)), int(max(r["scalars"]["N"] for r in rows))],
                exact_share=exact_share(rows, labels), table=table_set(rows, labels))


def question_set(q_rows, labels, allrows=True):
    out = dict(windows=len(q_rows), clusters=len({r["cluster"] for r in q_rows}),
               N=sorted({r["scalars"]["N"] for r in q_rows}),
               n_qrows={t: sorted({r["scalars"]["n_qrows"] for r in q_rows if r["task"] == t}) for t in C.SYNTH
                        if any(r["task"] == t for r in q_rows)},
               table_qrows=table_set(q_rows, labels, "blk.q", "t32.q"))
    if allrows:
        out["table_allrows"] = table_set(q_rows, labels)
    return out


def model_block(rt, rq_extra, question_subsets=None, filler_independent=False):
    """rt: the sweep with both window kinds; rq_extra: further late:128 rows of synthetic items (archived question_dev)."""
    labels = rt[0]["scalars"]["labels"]
    if any(r["scalars"]["labels"] != labels for r in rt + rq_extra):
        raise C.Incomplete("budget labels differ between rows")
    res = {}
    for wname in ("quarter.L128", "late.L128", "both"):
        rows = rt if wname == "both" else [r for r in rt if r["window"] == wname]
        res[f"test.{wname}"] = window_set(rows, labels)
        if filler_independent and wname == "late.L128":
            res["test.late.L128.filler_independent"] = window_set([r for r in rows if r["task"] in FILLER_INDEPENDENT], labels)
    q_rows = [r for r in rt + rq_extra if r["window"] == "late.L128" and r["task"] in C.SYNTH]
    if any(r["scalars"]["n_qrows"] <= 0 for r in q_rows):
        raise C.Incomplete("a synthetic late:128 window has no question rows (QROW_META missing on the sweep?)")
    if q_rows:
        res["question"] = question_set(q_rows, labels)
        for name, items in (question_subsets or {}).items():
            res[name] = question_set([r for r in q_rows if r["seq_index"] in items], labels, allrows=False)
        if filler_independent:
            res["question.filler_independent"] = question_set([r for r in q_rows if r["task"] in FILLER_INDEPENDENT], labels)
    res["labels"] = labels
    res["anchor_rows"] = {"128": rt[0]["scalars"]["anchor_rows"], "32": [0, 10, 21, 31]}
    res["note_N4"] = ("m = N/4 is round(N_block/4) for the 128-row block and round((N_block + 32 b)/4) for its 32-row "
                      "sub-block b, so the N/4 column compares slightly different m (up to +24 keys for the last sub-block); "
                      "the fixed-m columns compare the same m")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="archived preset: <root>/{test,question_dev}; prereg: the sweep dir")
    ap.add_argument("--out", default="")
    ap.add_argument("--models", default="llama,qwen")
    ap.add_argument("--preset", choices=("archived",))
    ap.add_argument("--prereg")
    ap.add_argument("--collection")
    ap.add_argument("--validate", action="store_true")
    args = ap.parse_args()
    out_dir = args.out or args.root
    C.assert_safe_out(out_dir)
    models = [m for m in args.models.split(",") if m]
    agg = dict(models={}, completeness={})
    for model in models:
        if args.preset == "archived":
            A = ARCHIVED
            rt = C.load_rows(os.path.join(args.root, "test", model, "summary.jsonl"))
            rq = C.load_rows(os.path.join(args.root, "question_dev", model, "summary.jsonl"))
            agg["completeness"][model] = dict(
                test=C.check_complete(rt, A["test"]["items"], A["test"]["tasks"], A["test"]["expected"][model],
                                      windows=("quarter.L128", "late.L128"), label=f"fastcfg test {model}"),
                question_dev=C.check_complete(rq, A["question_dev"]["items"], A["question_dev"]["tasks"],
                                              A["question_dev"]["expected"][model], windows=("late.L128",),
                                              label=f"fastcfg question_dev {model}"))
            res = model_block(rt, rq, A["question_subsets"])
            if args.validate:
                res["validation"] = validate(rt, rq, model)
            agg["source"] = dict(test=os.path.relpath(os.path.join(args.root, "test"), C.S),
                                 question_dev=os.path.relpath(os.path.join(args.root, "question_dev"), C.S))
        elif args.prereg and args.collection:
            sp = C.prereg_spec(args.prereg, "fastcfg", args.collection, [model])[model]
            rt = C.load_rows(os.path.join(args.root, model, "summary.jsonl"))
            agg["completeness"][model] = C.check_complete(rt, sp["items"], sp["tasks"], sp["expected"],
                                                          windows=("quarter.L128", "late.L128"), label=f"fastcfg {model}")
            if args.validate:
                raise SystemExit("--validate only with --preset archived")
            res = model_block(rt, [], filler_independent=True)
            agg["source"] = os.path.relpath(os.path.realpath(args.root), os.path.realpath(C.S))
        else:
            raise SystemExit("give --preset archived or --prereg/--collection: item sets are never implied")
        agg["models"][model] = res
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "aggregate.json"), "w") as fh:
        json.dump(agg, fh, indent=1)
    print(json.dumps({m: {k: v for k, v in d.items() if k in ("validation",)} for m, d in agg["models"].items()}, indent=1))


if __name__ == "__main__":
    main()
