#!/usr/bin/env python3
"""Completeness and integrity check of downloaded Experiment-1 pod outputs (run BEFORE aggregating).

Expected content is absolute (allhead_config.json), never inferred from what was found:
  sequences   items x tasks of the collection (setA: [1,2,4,5] x 5 tasks = 20; setA8: [6,8,9,11] x 5 = 20;
              archived_test: [4,5,6,7] x 5 = 20)
  pairs       layers x query heads (Llama 28 x 24 = 672, Qwen 36 x 32 = 1152, Mistral 32 x 32 = 1024)
  windows     quarter + late per pair and sequence -> 2 x sequences per pair
Per sequence: <seq>.jsonl with exactly layers x heads x 2 rows (no duplicates, every value the aggregation uses
finite), <seq>.done.json (rows count, layers, max_verify_rel_err < 5e-2), <seq>.fingerprint.jsonl (heads 0 and
Hq/2, every layer).  Per collection: plan_analyze.json (registered_run, items, tasks, collection; geometry sha =
geometry/geometry_allhead_meta.json; code sha256 = the shipped bundle manifest), status_analyze.json (done =
selected), geometry/check_geom.json pass_.  archived_test: the heads 0 / Hq/2 fingerprints must be bit-identical to
results/round1/S36/archive_fingerprints.jsonl (the archived captures).

    python3 code/rebuttal/allhead/check_outputs.py --pod results/rebuttal/allhead/pod_out --collections setA,archived_test
exit 0 = every requested (model, collection) is complete and consistent; 1 = something is missing or inconsistent
(the report lists exactly what).  --json OUT writes the full report.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import glob
import json
import math
from pathlib import Path

_HERE = Path(__file__).resolve().parent
REPO = _HERE.parents[2]
CONFIG = json.loads((_HERE / "allhead_config.json").read_text())
TASKS = tuple(CONFIG["tasks"])
WINDOWS = ("late", "quarter")
FAIL_TOL = 5e-2
# every value the aggregation reads (ahstats.KEYS / CAP / PRED)
ERR_KEYS = ("local.r8.exactexp", "local.r8.exactexp.restricted_f128", "global.r8.exactexp", "local.r8.p2",
            "anchor_only.r0", "gate.anchor_mass.f0.015625.anchor_only", "gate.anchor_mass.f0.015625.drop",
            "gate.query_own_topk.f0.015625.drop", "t6a.p2", "t6a.diag", "t6a.gate128_zero", "t6a.gate128_p2",
            "t6a.gate128_exactexp", "t6a.gate128_p2_projexact")
SC_KEYS = ("t6b.f0.007812.r8.cap", "t6b.f0.007812.m", "f0.007812.energy", "f0.007812.mass", "ess", "sink.wa")
PRED_KEYS = ("pred.ess", "pred.mass128", "pred.sink4")
CODE_FILES = {"allhead_pod_run.py": "code/rebuttal/allhead/allhead_pod_run.py",
              "allhead_ext.py": "code/rebuttal/allhead/allhead_ext.py",
              "allhead_config.json": "code/rebuttal/allhead/allhead_config.json",
              "allhead_analyzer.py": "code/round1/S36/allhead_analyzer.py",
              "capture_io.py": "code/round1/S28/capture_io.py",
              "runpod_capture_r3m.py": "code/rebuttal/fresh_struct/runpod_capture_r3m.py"}


def expected(model, collection):
    mc = CONFIG["models"][model]
    items = CONFIG["collections"][collection]["items"]
    seqs = [f"{t}_{i}" for i in items for t in TASKS]
    return dict(items=list(items), seqs=seqs, layers=mc["layers"], hq=mc["hq"], pairs=mc["layers"] * mc["hq"],
                rows_per_seq=mc["layers"] * mc["hq"] * len(WINDOWS), windows_per_pair=len(WINDOWS) * len(seqs))


def read_manifest(path):
    out = {}
    if path and Path(path).is_file():
        for line in Path(path).read_text().splitlines():
            sha, _, name = line.partition("  ")
            out[name.strip()] = sha.strip()
    return out


def finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def check(pod, model, collection, manifest=None, dry_heads=None, load_rows=True):
    """Report dict; with load_rows the parsed rows of the complete sequences are returned under 'rows'."""
    exp = expected(model, collection)
    heads = list(range(exp["hq"])) if dry_heads is None else list(dry_heads)
    want_rows = exp["layers"] * len(heads) * len(WINDOWS)
    d = Path(pod) / model / collection
    rep = dict(model=model, collection=collection, expected=dict(exp, heads=len(heads)), problems=[], missing_sequences=[],
               incomplete_sequences={}, nonfinite={}, complete_sequences=[], rows=[] if load_rows else None)
    if not (d / "rows").is_dir():
        rep["problems"].append(f"{d}/rows does not exist")
        rep["missing_sequences"] = list(exp["seqs"])
        rep["complete"] = False
        return rep
    found = {Path(p).name[:-6] for p in glob.glob(str(d / "rows" / "*.jsonl")) if not p.endswith(".fingerprint.jsonl")}
    extra = sorted(found - set(exp["seqs"]))
    if extra:
        rep["problems"].append(f"unexpected sequences (not in the registered items x tasks): {extra}")
    for sid in exp["seqs"]:
        rp, dp, fp = d / "rows" / f"{sid}.jsonl", d / "rows" / f"{sid}.done.json", d / "rows" / f"{sid}.fingerprint.jsonl"
        if not rp.exists():
            rep["missing_sequences"].append(sid)
            continue
        issues = []
        if dry_heads is None:
            if not dp.exists():
                issues.append("no done.json")
            else:
                dj = json.loads(dp.read_text())
                if dj.get("rows") != exp["rows_per_seq"] or dj.get("layers") != exp["layers"]:
                    issues.append(f"done.json rows/layers {dj.get('rows')}/{dj.get('layers')} != {exp['rows_per_seq']}/{exp['layers']}")
                if not (finite(dj.get("max_verify_rel_err")) and dj["max_verify_rel_err"] < FAIL_TOL):
                    issues.append(f"max_verify_rel_err {dj.get('max_verify_rel_err')}")
                if dj.get("collection") not in (None, collection):
                    issues.append(f"done.json collection {dj.get('collection')}")
            if not fp.exists():
                issues.append("no fingerprint.jsonl")
            else:
                fps = [json.loads(x) for x in fp.read_text().splitlines() if x.strip()]
                if len(fps) != 2 * exp["layers"] or {f["head"] for f in fps} != {0, exp["hq"] // 2}:
                    issues.append(f"fingerprints {len(fps)} rows, heads {sorted({f['head'] for f in fps})}")
        keys, nonfin, rows = Counter(), 0, []
        task, item = sid.rsplit("_", 1)
        for line in rp.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("task") != task or r.get("seq_index") != int(item) or r.get("cluster") != f"{task}:{item}":
                issues.append(f"row identity mismatch ({r.get('task')}, {r.get('seq_index')}, {r.get('cluster')})")
                break
            keys[(r["layer"], r["head"], r["window"])] += 1
            bad = [k for k in ERR_KEYS if not finite(r["err_mean"].get(k))] + \
                  [k for k in SC_KEYS if not finite(r["scalars"].get(k))] + \
                  [k for k in PRED_KEYS if not finite(r.get("pred", {}).get(k))]
            if bad:
                nonfin += 1
                rep["nonfinite"].setdefault(sid, Counter()).update(bad)
            if load_rows:
                rows.append(r)
        want = {(li, h, w) for li in range(exp["layers"]) for h in heads for w in WINDOWS}
        got = set(keys)
        dups = sum(1 for v in keys.values() if v > 1)
        miss = want - got
        if miss:
            issues.append(f"{len(miss)} of {len(want)} (layer, head, window) rows missing, e.g. {sorted(miss)[:3]}")
        if got - want:
            issues.append(f"{len(got - want)} rows outside the expected layers/heads/windows")
        if dups:
            issues.append(f"{dups} duplicated (layer, head, window) rows")
        if nonfin:
            issues.append(f"{nonfin} rows with non-finite values")
        if sum(keys.values()) != want_rows and not miss and not dups:
            issues.append(f"{sum(keys.values())} rows != {want_rows}")
        if issues:
            rep["incomplete_sequences"][sid] = issues
        else:
            rep["complete_sequences"].append(sid)
            if load_rows:
                rep["rows"].extend(rows)
    rep["nonfinite"] = {k: dict(v) for k, v in rep["nonfinite"].items()}
    if dry_heads is None:
        check_plan(d, Path(pod) / model / "geometry", exp, collection, manifest, rep)
        if collection == "archived_test":
            check_fingerprints(d, model, exp, rep)
    per_task = Counter(s.rsplit("_", 1)[0] for s in rep["complete_sequences"])
    rep["complete_sequences_per_task"] = {t: per_task.get(t, 0) for t in TASKS}
    rep["n_complete"] = len(rep["complete_sequences"])
    rep["complete"] = bool(rep["n_complete"] == len(exp["seqs"]) and not rep["problems"] and not rep["missing_sequences"]
                           and not rep["incomplete_sequences"])
    return rep


def check_plan(d, gdir, exp, collection, manifest, rep):
    pp = d / "plan_analyze.json"
    if not pp.exists():
        rep["problems"].append("plan_analyze.json missing")
        return
    plan = json.loads(pp.read_text())
    if not plan.get("registered_run"):
        rep["problems"].append("plan: registered_run is not true (smoke/test options were used)")
    if plan.get("items") != exp["items"] or list(plan.get("tasks") or []) != list(TASKS) or plan.get("collection") != collection:
        rep["problems"].append(f"plan: items/tasks/collection {plan.get('items')}/{plan.get('tasks')}/{plan.get('collection')}")
    if plan.get("parts") != ["s36", "t6b", "t6a"]:
        rep["problems"].append(f"plan: parts {plan.get('parts')}")
    meta = gdir / "geometry_allhead_meta.json"
    gsha = plan.get("geometry_sha256")
    if meta.exists():
        if json.loads(meta.read_text()).get("sha256") != gsha:
            rep["problems"].append("plan geometry sha256 != geometry/geometry_allhead_meta.json sha256")
    else:
        rep["problems"].append("geometry/geometry_allhead_meta.json missing (cannot tie the rows to the fitted geometry)")
    cg = gdir / "check_geom.json"
    if not cg.exists():
        rep["problems"].append("geometry/check_geom.json missing")
    elif not json.loads(cg.read_text()).get("pass_"):
        rep["problems"].append("geometry/check_geom.json pass_ is false")
    if manifest:
        for name, rel in CODE_FILES.items():
            got = (plan.get("code_sha256") or {}).get(name)
            if rel in manifest and got != manifest[rel]:
                rep["problems"].append(f"plan code sha256 of {name} != shipped bundle ({rel})")
    else:
        rep["warnings"] = rep.get("warnings", []) + ["no bundle manifest given: code sha256 not checked"]
    st = d / "status_analyze.json"
    if st.exists():
        s = json.loads(st.read_text())
        if not (s.get("done") == s.get("selected") == len(exp["seqs"])):
            rep["problems"].append(f"status_analyze.json done/selected {s.get('done')}/{s.get('selected')} != {len(exp['seqs'])}")
    else:
        rep["problems"].append("status_analyze.json missing (the driver did not finish this collection)")
    rep["plan"] = dict(geometry_sha256=gsha, code_sha256=plan.get("code_sha256"), gpu=(plan.get("capture_plan", {}).get("software") or {}).get("gpu_name"))


def check_fingerprints(d, model, exp, rep):
    arch = {}
    src = REPO / "results/round1/S36/archive_fingerprints.jsonl"
    if not src.is_file():
        rep.setdefault("warnings", []).append(f"{src} absent: archived_test fingerprints not compared (run locally)")
        return
    with open(src) as fh:
        for line in fh:
            x = json.loads(line)
            if x["model"] == model:
                arch[(x["seq"], x["layer"], x["head"])] = (x["Q"], x["K"], x["V"])
    n = eq = 0
    bad = []
    for sid in exp["seqs"]:
        fp = d / "rows" / f"{sid}.fingerprint.jsonl"
        if not fp.exists():
            continue
        for line in fp.read_text().splitlines():
            f = json.loads(line)
            ref = arch.get((f["seq"], f["layer"], f["head"]))
            n += 1
            if ref == (f["Q"], f["K"], f["V"]):
                eq += 1
            elif len(bad) < 10:
                bad.append((f["seq"], f["layer"], f["head"]))
    rep["fingerprints_vs_archive"] = dict(compared=n, bit_identical=eq, mismatches=bad)
    if n == 0 or eq != n:
        rep["problems"].append(f"archived_test fingerprints: {eq}/{n} bit-identical to the archived captures")


def summary_line(rep):
    e = rep["expected"]
    s = (f"{rep['model']}/{rep['collection']}: {rep['n_complete']}/{len(e['seqs'])} sequences complete "
         f"(per task {rep['complete_sequences_per_task']}); expected {e['pairs']} pairs x {e['windows_per_pair']} windows")
    if rep["missing_sequences"]:
        s += f"\n  MISSING sequences: {rep['missing_sequences']}"
    for sid, iss in rep["incomplete_sequences"].items():
        s += f"\n  INCOMPLETE {sid}: {'; '.join(iss)}"
    for p in rep["problems"]:
        s += f"\n  PROBLEM: {p}"
    if "fingerprints_vs_archive" in rep:
        s += f"\n  fingerprints vs archived captures: {rep['fingerprints_vs_archive']['bit_identical']}/{rep['fingerprints_vs_archive']['compared']}"
    s += "\n  -> " + ("COMPLETE" if rep["complete"] else "NOT COMPLETE")
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pod", required=True)
    ap.add_argument("--models", default="llama,qwen,mistral")
    ap.add_argument("--collections", default="setA")
    ap.add_argument("--bundle-manifest", default=str(REPO / "results/rebuttal/allhead/bundle/BUNDLE.sha256"))
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    manifest = read_manifest(a.bundle_manifest)
    reps, ok = [], True
    for m in a.models.split(","):
        for c in a.collections.split(","):
            if c == "archived_test" and m == "mistral":
                continue
            rep = check(a.pod, m, c, manifest, load_rows=False)
            rep.pop("rows", None)
            print(summary_line(rep))
            reps.append(rep)
            ok &= rep["complete"]
    if a.json:
        Path(a.json).write_text(json.dumps(reps, indent=1, default=str) + "\n")
    print("ALL COMPLETE" if ok else "NOT COMPLETE: do not aggregate without --allow-partial")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
