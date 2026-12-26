#!/usr/bin/env python3
"""Completeness and integrity check of downloaded Experiment-2 pod outputs (run BEFORE aggregating).

Expected content is absolute (longctx_config.json + the frozen inputs' meta.json), never inferred from what was found:
  sequences   items x tasks of the run (llama_128k, qwen_32k: 8 x {niah, vt, fwe} = 24; *_16k_ctrl: 4 x 3 = 12)
  rows        per sequence: layers x heads {0, Hq/2} x the blocks of longctx_analyzer.windows_for (Llama 28 layers,
              Qwen 36), each (layer, head, block start) exactly once, every reported list finite, the registered labels
Per sequence also <seq>.done.json (rows, layers, windows, max_verify_rel_err < 5e-2); per run plan.json (run, items,
block length, labels, budgets; analyser and driver sha256 = the shipped bundle manifest) and status.json (done =
selected).  Control runs (--fingerprint): the bf16 Q/K/V fingerprints of heads 0 / Hq/2 must be bit-identical to the
archived 16K captures (results/round1/S37/archive_fingerprints.jsonl).  The task balance is always printed.

    python3 code/rebuttal/longctx/check_outputs.py --pod results/rebuttal/longctx/pod_out
exit 0 = every requested run complete and consistent; 1 = otherwise (the report lists exactly what is missing).
"""
from __future__ import annotations

import argparse
from collections import Counter
import glob
import json
import math
from pathlib import Path
import sys

_HERE = Path(__file__).resolve().parent
REPO = _HERE.parents[2]
sys.path.insert(0, str(_HERE))
import longctx_analyzer as LA  # noqa: E402

LAYERS = {"llama": 28, "qwen": 36}
HEADS = {"llama": [0, 12], "qwen": [0, 16]}
FAIL_TOL = 5e-2
CTRL = ("llama_16k_ctrl", "qwen_16k_ctrl")
CODE_FILES = {"longctx_analyzer.py": "code/rebuttal/longctx/longctx_analyzer.py",
              "longctx_config.json": "code/rebuttal/longctx/longctx_config.json",
              "fastcfg.py": "code/rebuttal/offline/fastcfg.py", "gatecore.py": "code/rebuttal/offline/gatecore.py",
              "common.py": "code/rebuttal/offline/common.py"}


def read_manifest(path):
    out = {}
    if path and Path(path).is_file():
        for line in Path(path).read_text().splitlines():
            sha, _, name = line.partition("  ")
            out[name.strip()] = sha.strip()
    return out


def expected(run):
    cfg = LA.CONFIG["runs"][run]
    meta = {r["seq_id"]: r for r in json.loads((REPO / cfg["wl"] / "meta.json").read_text())}
    seqs = [f"{t}_{i}" for i in cfg["items"] for t in cfg["tasks"]]
    wins = {s: [(k, st) for k, st, _ in LA.windows_for(run, int(meta[s]["N"]), int(meta[s]["question_start"]))] for s in seqs}
    model = cfg["model"]
    return dict(run=run, model=model, seqs=seqs, tasks=list(cfg["tasks"]), items=list(cfg["items"]), layers=LAYERS[model],
                heads=HEADS[model], windows=wins, n_seq_tokens=sorted({int(meta[s]["N"]) for s in seqs}))


def allfinite(sc):
    for k, v in sc.items():
        if k.startswith(("blk.", "t32.")) and isinstance(v, list):
            if any(not (isinstance(x, (int, float)) and math.isfinite(x)) for x in v):
                return False
    return True


def check_rows_list(exp, rows_by_seq, rep):
    """Shared by the pod layout and by explicit --rows files (CPU validation rows)."""
    for sid in exp["seqs"]:
        rows = rows_by_seq.get(sid)
        if rows is None:
            rep["missing_sequences"].append(sid)
            continue
        want = {(li, h, st) for li in range(exp["layers"]) for h in exp["heads"] for _, st in exp["windows"][sid]}
        keys = Counter((r["layer"], r["head"], r["q_start"]) for r in rows)
        issues = []
        miss = want - set(keys)
        if miss:
            issues.append(f"{len(miss)} of {len(want)} (layer, head, block) rows missing, e.g. {sorted(miss)[:3]}")
        if set(keys) - want:
            issues.append(f"{len(set(keys) - want)} rows outside the planned layers/heads/blocks")
        dups = sum(1 for v in keys.values() if v > 1)
        if dups:
            issues.append(f"{dups} duplicated rows")
        bad = sum(1 for r in rows if not allfinite(r["scalars"]))
        if bad:
            issues.append(f"{bad} rows with non-finite values")
        lab = {tuple(r["scalars"].get("labels", ())) for r in rows}
        if lab != {tuple(LA.LABELS)}:
            issues.append(f"labels {lab} != registered {LA.LABELS}")
        if issues:
            rep["incomplete_sequences"][sid] = issues
        else:
            rep["complete_sequences"].append(sid)


def check(pod, run, manifest=None, rows_files=None):
    exp = expected(run)
    rep = dict(run=run, model=exp["model"], expected=dict(sequences=len(exp["seqs"]), layers=exp["layers"], heads=exp["heads"],
                                                          blocks_per_seq=len(next(iter(exp["windows"].values()))),
                                                          seq_tokens=exp["n_seq_tokens"]),
               problems=[], warnings=[], missing_sequences=[], incomplete_sequences={}, complete_sequences=[])
    rows_by_seq = {}
    if rows_files:
        for p in rows_files:
            for line in open(p):
                if line.strip():
                    r = json.loads(line)
                    rows_by_seq.setdefault(f"{r['task']}_{r['seq']}", []).append(r)
        rep["warnings"].append("explicit rows files: done.json / plan.json / status.json / fingerprints not checked")
    else:
        d = Path(pod) / run / "rows"
        if not d.is_dir():
            rep["problems"].append(f"{d} does not exist")
        found = {Path(p).name[:-6] for p in glob.glob(str(d / "*.jsonl")) if not p.endswith(".fingerprint.jsonl")}
        extra = sorted(found - set(exp["seqs"]))
        if extra:
            rep["problems"].append(f"unexpected sequences: {extra}")
        for sid in exp["seqs"]:
            rp, dp = d / f"{sid}.jsonl", d / f"{sid}.done.json"
            if rp.exists():
                rows_by_seq[sid] = [json.loads(x) for x in rp.read_text().splitlines() if x.strip()]
                want = exp["layers"] * len(exp["heads"]) * len(exp["windows"][sid])
                if not dp.exists():
                    rep["incomplete_sequences"].setdefault(sid, []).append("no done.json")
                else:
                    dj = json.loads(dp.read_text())
                    if dj.get("rows") != want or dj.get("layers") != exp["layers"]:
                        rep["incomplete_sequences"].setdefault(sid, []).append(f"done.json rows/layers {dj.get('rows')}/{dj.get('layers')}")
                    if [list(w) for w in exp["windows"][sid]] != dj.get("windows"):
                        rep["incomplete_sequences"].setdefault(sid, []).append("done.json windows != plan")
                    if not (isinstance(dj.get("max_verify_rel_err"), float) and dj["max_verify_rel_err"] < FAIL_TOL):
                        rep["incomplete_sequences"].setdefault(sid, []).append(f"max_verify_rel_err {dj.get('max_verify_rel_err')}")
        check_plan(Path(pod) / run, exp, manifest, rep)
        if run in CTRL:
            check_fingerprints(d, exp, rep)
    pre_incomplete = dict(rep["incomplete_sequences"])
    check_rows_list(exp, rows_by_seq, rep)
    for sid, iss in pre_incomplete.items():          # done.json problems make a sequence incomplete as well
        if sid in rep["complete_sequences"]:
            rep["complete_sequences"].remove(sid)
        rep["incomplete_sequences"][sid] = iss + [x for x in rep["incomplete_sequences"].get(sid, []) if x not in iss]
    per_task = Counter(s.rsplit("_", 1)[0] for s in rep["complete_sequences"])
    rep["complete_sequences_per_task"] = {t: per_task.get(t, 0) for t in exp["tasks"]}
    rep["n_complete"] = len(rep["complete_sequences"])
    rep["complete"] = bool(rep["n_complete"] == len(exp["seqs"]) and not rep["problems"] and not rep["missing_sequences"]
                           and not rep["incomplete_sequences"])
    rep["rows_by_seq"] = {s: rows_by_seq[s] for s in rep["complete_sequences"]}
    return rep


def check_plan(d, exp, manifest, rep):
    pp = d / "plan.json"
    if not pp.exists():
        rep["problems"].append("plan.json missing")
        return
    plan = json.loads(pp.read_text())
    if plan.get("run") != exp["run"] or plan.get("items") != exp["items"] or plan.get("block_length") != 128:
        rep["problems"].append(f"plan run/items/block_length {plan.get('run')}/{plan.get('items')}/{plan.get('block_length')}")
    if plan.get("labels") != list(LA.LABELS) or plan.get("budgets") != LA.CONFIG["budgets"]:
        rep["problems"].append("plan labels/budgets differ from the registered grid")
    if plan.get("max_seqs") is not None:
        rep["problems"].append(f"plan max_seqs = {plan.get('max_seqs')} (smoke run)")
    if manifest:
        for name, rel in CODE_FILES.items():
            if rel in manifest and (plan.get("analyser_sha256") or {}).get(name) != manifest[rel]:
                rep["problems"].append(f"plan analyser sha256 of {name} != shipped bundle ({rel})")
        rel = "code/rebuttal/longctx/longctx_pod_run.py"
        if rel in manifest and plan.get("driver_sha256") != manifest[rel]:
            rep["problems"].append("plan driver sha256 != shipped bundle")
    else:
        rep["warnings"].append("no bundle manifest: code sha256 not checked")
    st = d / "status.json"
    if st.exists():
        s = json.loads(st.read_text())
        if not (s.get("done") == s.get("selected") == len(exp["seqs"])):
            rep["problems"].append(f"status.json done/selected {s.get('done')}/{s.get('selected')} != {len(exp['seqs'])} "
                                   "(time budget or crash: the run is partial)")
    else:
        rep["problems"].append("status.json missing (the driver did not finish)")
    rep["plan"] = dict(gpu=(plan.get("capture_plan", {}).get("software") or {}).get("gpu_name"), device=plan.get("device"))


def check_fingerprints(d, exp, rep):
    arch = {}
    src = REPO / "results/round1/S37/archive_fingerprints.jsonl"
    if not src.is_file():
        rep["warnings"].append(f"{src} absent: control fingerprints not compared (run locally)")
        return
    for line in open(src):
        x = json.loads(line)
        if x["model"] == exp["model"]:
            arch[(x["seq"], x["layer"], x["head"])] = (x["Q"], x["K"], x["V"])
    n = eq = 0
    for sid in exp["seqs"]:
        fp = d / f"{sid}.fingerprint.jsonl"
        if not fp.exists():
            rep["problems"].append(f"{sid}: no fingerprint.jsonl (control runs are fingerprinted)")
            continue
        for line in fp.read_text().splitlines():
            f = json.loads(line)
            n += 1
            eq += arch.get((f["seq"], f["layer"], f["head"])) == (f["Q"], f["K"], f["V"])
    rep["fingerprints_vs_archive"] = dict(compared=n, bit_identical=eq)
    if n and eq != n:
        rep["problems"].append(f"control fingerprints: {eq}/{n} bit-identical to the archived 16K captures")


def summary_line(rep):
    e = rep["expected"]
    s = (f"{rep['run']}: {rep['n_complete']}/{e['sequences']} sequences complete; task balance {rep['complete_sequences_per_task']}; "
         f"expected {e['layers']} layers x heads {e['heads']} x {e['blocks_per_seq']} blocks per sequence ({e['seq_tokens']} tokens)")
    if rep["missing_sequences"]:
        s += f"\n  MISSING sequences: {rep['missing_sequences']}"
    for sid, iss in rep["incomplete_sequences"].items():
        s += f"\n  INCOMPLETE {sid}: {'; '.join(iss)}"
    for p in rep["problems"]:
        s += f"\n  PROBLEM: {p}"
    for w in rep["warnings"]:
        s += f"\n  warning: {w}"
    if "fingerprints_vs_archive" in rep:
        s += f"\n  fingerprints vs archived 16K captures: {rep['fingerprints_vs_archive']}"
    return s + "\n  -> " + ("COMPLETE" if rep["complete"] else "NOT COMPLETE")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pod", required=True)
    ap.add_argument("--runs", default="llama_128k,qwen_32k,llama_16k_ctrl,qwen_16k_ctrl")
    ap.add_argument("--bundle-manifest", default=str(REPO / "results/rebuttal/longctx/bundle/BUNDLE.sha256"))
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    man = read_manifest(a.bundle_manifest)
    ok, reps = True, []
    for run in a.runs.split(","):
        rep = check(a.pod, run, man)
        rep.pop("rows_by_seq")
        print(summary_line(rep))
        ok &= rep["complete"]
        reps.append(rep)
    if a.json:
        Path(a.json).write_text(json.dumps(reps, indent=1) + "\n")
    print("ALL COMPLETE" if ok else "NOT COMPLETE: do not aggregate without --allow-partial")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
