#!/usr/bin/env python3
"""Tests of the Experiment-2 completeness checks (check_outputs.py) and of aggregate_longctx.py's strict / partial modes.

A synthetic, complete pod output for llama_128k and llama_16k_ctrl is built in the driver's layout: every planned
(sequence, layer, head, block) row exists once; the scalars are copied from the CPU validation rows (16K; values are
not results, only the layout matters); done / plan / status / fingerprint files as the driver writes them, with the
analyser / driver sha256 of the shipped bundle manifest and, for the control, the archived S37 fingerprints.
Cases: complete -> check 0, strict aggregation 0 and the full response tables; time-budget stop (23 of 24 sequences,
status 23/24) -> check 1, aggregation 2; the same with --allow-partial -> PARTIAL labels and the task balance;
one layer missing; a non-finite value; an analyser sha mismatch; a smoke plan (max_seqs); a control fingerprint
mismatch; a requested run absent.

    TMPDIR=<scratch> python3 code/rebuttal/longctx/tests_aggregate.py --json results/rebuttal/longctx/dryrun/tests_aggregate.json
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
import longctx_analyzer as LA  # noqa: E402

VAL = REPO / "results/rebuttal/longctx/dryrun/validation_16k_rows.llama.jsonl"
PY = sys.executable


def build(root, run):
    exp = CO.expected(run)
    man = CO.read_manifest(REPO / "results/rebuttal/longctx/bundle/BUNDLE.sha256")
    tmpl = {}
    for line in open(VAL):
        r = json.loads(line)
        tmpl.setdefault(r["kind"], r["scalars"])
    meta = {r["seq_id"]: r for r in json.loads((REPO / LA.CONFIG["runs"][run]["wl"] / "meta.json").read_text())}
    d = root / run / "rows"
    d.mkdir(parents=True, exist_ok=True)
    arch = {}
    for line in open(REPO / "results/round1/S37/archive_fingerprints.jsonl"):
        x = json.loads(line)
        if x["model"] == exp["model"]:
            arch[(x["seq"], x["layer"], x["head"])] = x
    windows = {}
    for sid in exp["seqs"]:
        n, qs = int(meta[sid]["N"]), int(meta[sid]["question_start"])
        w = LA.windows_for(run, n, qs)
        windows[sid] = w
        task, item = sid.rsplit("_", 1)
        rows, fps = [], []
        for li in range(exp["layers"]):
            for ti, h in enumerate(exp["heads"]):
                for kind, start, s37 in w:
                    sc = dict(tmpl[kind], N=start)
                    rows.append(dict(run=run, model=exp["model"], task=task, seq=int(item), cluster=f"{task}:{item}", layer=li,
                                     head=h, head_index=ti, kind=kind, window=f"s{start}.L128", q_start=start, L=128,
                                     s37_starts=s37, n_seq=n, question_start=qs, verify_rel_err=0.002, scalars=sc))
                a = arch.get((sid, li, h), dict(Q="q", K="k", V="v"))
                fps.append(dict(seq=sid, layer=li, head=h, head_index=ti, Q=a["Q"], K=a["K"], V=a["V"]))
        with open(d / f"{sid}.jsonl", "w") as fh:
            for x in rows:
                fh.write(json.dumps(x, separators=(",", ":")) + "\n")
        if run.endswith("ctrl"):
            with open(d / f"{sid}.fingerprint.jsonl", "w") as fh:
                for x in fps:
                    fh.write(json.dumps(x) + "\n")
        (d / f"{sid}.done.json").write_text(json.dumps(dict(seq_id=sid, rows=len(rows), layers=exp["layers"],
                                                            windows=[[k, s] for k, s, _ in w], max_verify_rel_err=0.002)))
    shas = {n: man.get(rel) for n, rel in CO.CODE_FILES.items()}
    (root / run / "plan.json").write_text(json.dumps(dict(run=run, items=exp["items"], block_length=128, labels=list(LA.LABELS),
                                                          budgets=LA.CONFIG["budgets"], analyser_sha256=shas, max_seqs=None,
                                                          driver_sha256=man.get("code/rebuttal/longctx/longctx_pod_run.py"))))
    (root / run / "status.json").write_text(json.dumps(dict(done=len(exp["seqs"]), selected=len(exp["seqs"]))))


def run(args):
    p = subprocess.run([PY] + args, capture_output=True, text=True, cwd=REPO)
    return p.returncode, p.stdout + p.stderr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    res, ok = {}, True
    runs = "llama_128k,llama_16k_ctrl"
    with tempfile.TemporaryDirectory(prefix="lc_aggtests_") as tmp:
        base = Path(tmp) / "base"
        for r in runs.split(","):
            build(base, r)

        def case(name, mutate, exp_check, exp_agg, extra=(), runs_=runs, needle=None):
            nonlocal ok
            pod = Path(tmp) / name
            shutil.copytree(base, pod)
            if mutate:
                mutate(pod)
            rc_c, out_c = run([str(_HERE / "check_outputs.py"), "--pod", str(pod), "--runs", runs_])
            outd = Path(tmp) / f"agg_{name}"
            rc_a, out_a = run([str(_HERE / "aggregate_longctx.py"), "--pod", str(pod), "--runs", runs_, "--reps", "20",
                               "--out", str(outd), *extra])
            good = rc_c == exp_check and rc_a == exp_agg and (needle is None or needle in out_c + out_a)
            rec = dict(check_rc=rc_c, aggregate_rc=rc_a, check_tail=out_c.strip().splitlines()[-3:])
            if rc_a == 0:
                agg = json.loads((outd / "aggregate.json").read_text())
                rt = (outd / "response_tables.md").read_text()
                rec.update(status=agg["status"], tables=rt.count("## Table"), partial_labels=rt.count("PARTIAL"),
                           fast_note=rt.count("NOT the fast configuration") + rt.count("Contains the fast configuration"))
                if "--allow-partial" in extra:
                    good &= agg["partial"] and rec["partial_labels"] > 0 and "'niah': 7" in rt
                else:
                    good &= agg["status"] == "COMPLETE" and rec["tables"] > 10
            rec["ok"] = bool(good)
            res[name] = rec
            ok &= rec["ok"]
            print(name, rec)

        def budget_stop(pod):
            for p in (pod / "llama_128k/rows").glob("niah_7.*"):
                p.unlink()
            (pod / "llama_128k/status.json").write_text(json.dumps(dict(done=23, selected=24)))

        def drop_layer(pod):
            p = pod / "llama_128k/rows/vt_3.jsonl"
            p.write_text("".join(x for x in p.read_text().splitlines(True) if '"layer":5,' not in x))

        def nonfinite(pod):
            p = pod / "llama_128k/rows/fwe_0.jsonl"
            lines = p.read_text().splitlines()
            r = json.loads(lines[0])
            r["scalars"]["blk.first.zero.rel.mean"][2] = float("nan")
            lines[0] = json.dumps(r)
            p.write_text("\n".join(lines) + "\n")

        def sha_mismatch(pod):
            p = pod / "llama_128k/plan.json"
            d = json.loads(p.read_text())
            d["analyser_sha256"]["fastcfg.py"] = "0" * 64
            p.write_text(json.dumps(d))

        def smoke_plan(pod):
            p = pod / "llama_128k/plan.json"
            d = json.loads(p.read_text())
            d["max_seqs"] = 1
            p.write_text(json.dumps(d))

        def bad_fp(pod):
            p = pod / "llama_16k_ctrl/rows/niah_4.fingerprint.jsonl"
            lines = p.read_text().splitlines()
            r = json.loads(lines[3])
            r["V"] = "0" * 64
            lines[3] = json.dumps(r)
            p.write_text("\n".join(lines) + "\n")

        case("complete", None, 0, 0)
        case("budget_stop", budget_stop, 1, 2, needle="niah_7")
        case("budget_stop_allow_partial", budget_stop, 1, 0, extra=("--allow-partial",))
        case("missing_layer", drop_layer, 1, 2, needle="vt_3")
        case("nonfinite", nonfinite, 1, 2, needle="non-finite")
        case("analyser_sha_mismatch", sha_mismatch, 1, 2, needle="fastcfg.py")
        case("smoke_plan", smoke_plan, 1, 2, needle="max_seqs")
        case("ctrl_fingerprint_mismatch", bad_fp, 1, 2, needle="fingerprints")
        case("run_absent", None, 1, 2, runs_="llama_128k,qwen_32k", needle="ABSENT")
    out = dict(ok=ok, cases=res)
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1) + "\n")
    print("ALL OK" if ok else "FAILURES")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
