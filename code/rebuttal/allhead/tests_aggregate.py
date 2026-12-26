#!/usr/bin/env python3
"""Tests of the Experiment-1 completeness checks (check_outputs.py) and of aggregate_allhead.py's strict / partial modes.

A synthetic, complete Llama pod output is built from the CPU validation rows (archived two-head rows, items 4-7): every
head of a layer copies the row of head 0 or Hq/2 of that layer (values are not results, only the layout matters),
items 4,5,6,7 are relabelled 1,2,4,5 for setA; done / fingerprint / plan / status / geometry files are written as the
driver writes them, with the code sha256 of the shipped bundle manifest.  An archived_test collection uses the archived
fingerprints.  Cases: complete -> check exit 0 and strict aggregation COMPLETE; one sequence missing, one done.json
missing, one non-finite value, a code sha mismatch, a duplicated row, an extra sequence, a corrupted fingerprint ->
check exit 1 and strict aggregation exit 2; --allow-partial -> PARTIAL label, 19 sequences, the missing one named.

    TMPDIR=<scratch> python3 code/rebuttal/allhead/tests_aggregate.py --json results/rebuttal/allhead/dryrun/tests_aggregate.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

_HERE = Path(__file__).resolve().parent
REPO = _HERE.parents[2]
sys.path.insert(0, str(_HERE))
import check_outputs as CO  # noqa: E402

VAL = REPO / "results/rebuttal/allhead/dryrun/validation_rows.llama.jsonl"
RELABEL = {4: 1, 5: 2, 6: 4, 7: 5}
PY = sys.executable


def build(root, collection="setA"):
    exp = CO.expected("llama", collection)
    man = CO.read_manifest(REPO / "results/rebuttal/allhead/bundle/BUNDLE.sha256")
    src = [json.loads(x) for x in VAL.read_text().splitlines()]
    hq = exp["hq"]
    by_seq = {}
    for r in src:
        item = RELABEL[r["seq_index"]] if collection == "setA" else r["seq_index"]
        for h in range(hq):
            if (h < hq // 2) != (r["head"] == 0):
                continue
            x = dict(model="llama", collection=collection, task=r["task"], seq_index=item, cluster=f"{r['task']}:{item}",
                     layer=r["layer"], head=h, kv=h // 3, window=r["window"], q_start=r["q_start"],
                     err_mean=r["err_mean"], scalars=r["scalars"], pred=r["pred"])
            by_seq.setdefault(f"{r['task']}_{item}", []).append(x)
    d = root / "llama" / collection / "rows"
    d.mkdir(parents=True, exist_ok=True)
    arch_fp = {}
    for line in open(REPO / "results/round1/S36/archive_fingerprints.jsonl"):
        f = json.loads(line)
        if f["model"] == "llama":
            arch_fp[(f["seq"], f["layer"], f["head"])] = f
    for sid, rows in by_seq.items():
        with open(d / f"{sid}.jsonl", "w") as fh:
            for x in rows:
                fh.write(json.dumps(x, separators=(",", ":")) + "\n")
        (d / f"{sid}.done.json").write_text(json.dumps(dict(seq_id=sid, collection=collection, rows=len(rows),
                                                            layers=exp["layers"], max_verify_rel_err=0.002)))
        with open(d / f"{sid}.fingerprint.jsonl", "w") as fh:
            for li in range(exp["layers"]):
                for h in (0, hq // 2):
                    a = arch_fp.get((sid, li, h), dict(Q="q", K="k", V="v"))
                    fh.write(json.dumps(dict(model="llama", seq=sid, layer=li, head=h, Q=a["Q"], K=a["K"], V=a["V"])) + "\n")
    code = {n: man.get(rel) for n, rel in CO.CODE_FILES.items()}
    (root / "llama" / collection / "plan_analyze.json").write_text(json.dumps(dict(
        registered_run=True, items=exp["items"], tasks=list(CO.TASKS), collection=collection, parts=["s36", "t6b", "t6a"],
        geometry_sha256="g" * 64, code_sha256=code)))
    (root / "llama" / collection / "status_analyze.json").write_text(json.dumps(dict(done=20, selected=20)))
    g = root / "llama" / "geometry"
    g.mkdir(parents=True, exist_ok=True)
    (g / "geometry_allhead_meta.json").write_text(json.dumps(dict(sha256="g" * 64)))
    (g / "check_geom.json").write_text(json.dumps(dict(pass_=True)))


def run(args):
    p = subprocess.run([PY] + args, capture_output=True, text=True, cwd=REPO)
    return p.returncode, p.stdout + p.stderr


def check_rc(pod, colls="setA"):
    return run([str(_HERE / "check_outputs.py"), "--pod", str(pod), "--models", "llama", "--collections", colls])


def aggregate(pod, out, *extra):
    return run([str(_HERE / "aggregate_allhead.py"), "--pod", str(pod), "--models", "llama", "--reps", "30",
                "--out", str(out), *extra])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    res, ok = {}, True
    with tempfile.TemporaryDirectory(prefix="ah_aggtests_") as tmp:
        base = Path(tmp) / "base"
        build(base)
        build(base, "archived_test")

        def case(name, mutate, expect_check, expect_agg, colls="setA", extra=()):
            nonlocal ok
            pod = Path(tmp) / name
            shutil.copytree(base, pod)
            miss = mutate(pod) if mutate else None
            rc_c, out_c = check_rc(pod, colls)
            rc_a, out_a = aggregate(pod, Path(tmp) / f"agg_{name}", "--archived-collection",
                                    "archived_test" if "archived_test" in colls else "", *extra)
            good = rc_c == expect_check and rc_a == expect_agg
            if miss and expect_check == 1:
                good &= miss in out_c
            rec = dict(check_rc=rc_c, aggregate_rc=rc_a, ok=good, check_tail=out_c.strip().splitlines()[-3:])
            if rc_a == 0:
                agg = json.loads((Path(tmp) / f"agg_{name}" / "aggregate.json").read_text())
                rt = (Path(tmp) / f"agg_{name}" / "response_tables.md").read_text()
                rec.update(status=agg["status"], sequences=agg["models"]["llama"]["subsets"]["all5"]["sequences"],
                           partial_labels=rt.count("[PARTIAL]"))
                if "--allow-partial" in extra:
                    rec["ok"] = good and agg["partial"] and rt.count("[PARTIAL]") >= 7 and rec["sequences"] == 19
                else:
                    rec["ok"] = good and agg["status"] == "COMPLETE" and rec["sequences"] == 20
            res[name] = rec
            ok &= rec["ok"]
            print(name, rec)

        def drop_seq(pod):
            for p in (pod / "llama/setA/rows").glob("vt_2.*"):
                p.unlink()
            return "vt_2"

        def drop_done(pod):
            (pod / "llama/setA/rows/fwe_4.done.json").unlink()
            return "fwe_4"

        def nan_value(pod):
            p = pod / "llama/setA/rows/niah_1.jsonl"
            lines = p.read_text().splitlines()
            r = json.loads(lines[5])
            r["err_mean"]["t6a.p2"] = float("nan")
            lines[5] = json.dumps(r)
            p.write_text("\n".join(lines) + "\n")
            return "niah_1"

        def sha_mismatch(pod):
            p = pod / "llama/setA/plan_analyze.json"
            d = json.loads(p.read_text())
            d["code_sha256"]["allhead_ext.py"] = "0" * 64
            p.write_text(json.dumps(d))
            return "allhead_ext.py"

        def dup_row(pod):
            p = pod / "llama/setA/rows/lb_hotpotqa_5.jsonl"
            lines = p.read_text().splitlines()
            p.write_text("\n".join(lines + lines[:1]) + "\n")
            return "lb_hotpotqa_5"

        def extra_seq(pod):
            src = pod / "llama/setA/rows/fwe_1.jsonl"
            (pod / "llama/setA/rows/fwe_9.jsonl").write_text(src.read_text())
            return "fwe_9"

        def bad_fp(pod):
            p = pod / "llama/archived_test/rows/niah_4.fingerprint.jsonl"
            lines = p.read_text().splitlines()
            r = json.loads(lines[0])
            r["Q"] = "0" * 64
            lines[0] = json.dumps(r)
            p.write_text("\n".join(lines) + "\n")
            return "fingerprints"

        case("complete", None, 0, 0)
        case("complete_with_archived_test", None, 0, 0, colls="setA,archived_test")
        case("missing_sequence", drop_seq, 1, 2)
        case("missing_sequence_allow_partial", drop_seq, 1, 0, extra=("--allow-partial",))
        case("missing_done", drop_done, 1, 2)
        case("nonfinite", nan_value, 1, 2)
        case("code_sha_mismatch", sha_mismatch, 1, 2)
        case("duplicated_row", dup_row, 1, 2)
        case("extra_sequence", extra_seq, 1, 2)
        case("archived_fingerprint_mismatch", bad_fp, 1, 2, colls="setA,archived_test")
    out = dict(ok=ok, cases=res)
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1) + "\n")
    print("ALL OK" if ok else "FAILURES")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
