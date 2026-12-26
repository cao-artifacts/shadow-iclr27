#!/usr/bin/env python3
"""Registration, stamping and verification of the round-3 end-to-end preregistration (S18).

The repository is not a git repository, so file timestamps cannot prove that a note was written
before a run.  The proof is the sha256 of the note written into the frozen plan and the ledger of
every run before its first unit.  This tool keeps those records consistent.

  register        (S18, once) hash 17a/17b/17c + the registered analysis code, write
                  results/round1/S18/prereg_registration.json, code/runpod/prereg_r3.json and the
                  round-3 frozen plan results/e2e_r3/PLAN.json.  Refuses to re-register (the first
                  registration time is the one that counts) unless --force.
  verify          recompute every registered sha256 and compare (repro hook; exit 1 on mismatch).
  stamp           (GPU steps, before their first unit) merge the registered hashes into a plan /
                  binding JSON and a ledger JSON:  --step S32 --json <plan.json> [--json <ledger.json>]
                  [--extra key=value ...] (e.g. code sha256, reference-unit choice).
  check           (GPU steps / reviewers) check that a plan or ledger JSON carries the registered
                  hashes for the notes that govern --step, and list unit JSONs of --run-dir whose
                  provenance lacks them (only informative when the runner writes provenance.prereg).

Which notes govern which step: 17a -> S32 S33 S34 S56; 17b -> S35 S60 (and 17a); 17c -> S71 (and 17a).
"""
import argparse, datetime as dt, glob, hashlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
NOTES = {"17a": "docs/research_notes/17a_e2e_preregistration.md",
         "17b": "docs/research_notes/17b_baseline_addendum.md",
         "17c": "docs/research_notes/17c_drift_addendum.md"}
CODE = {"prereg_analysis.py": "code/round1/S18/prereg_analysis.py",
        "tests_prereg_analysis.py": "code/round1/S18/tests_prereg_analysis.py",
        "fd_anchor_pertask.py": "code/anchor/fd_anchor_pertask.py",
        "power_table.py": "code/round1/S18/power_table.py",
        "power_table.json": "results/round1/S18/power_table.json",
        "lb_fresh_counts.json": "results/round1/S18/lb_fresh_counts.json"}
GOVERNS = {"S32": ["17a"], "S33": ["17a"], "S34": ["17a"], "S56": ["17a"],
           "S35": ["17a", "17b"], "S60": ["17a", "17b"], "S71": ["17a", "17c"]}
REG = "results/round1/S18/prereg_registration.json"
LEDGER = "code/runpod/prereg_r3.json"
PLAN = "results/e2e_r3/PLAN.json"
AUTH = "confirmed by the author delegation of 2026-09-25"


def sha(rel):
    return hashlib.sha256(open(os.path.join(REPO, rel), "rb").read()).hexdigest()


def now():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load(rel):
    p = os.path.join(REPO, rel) if not os.path.isabs(rel) else rel
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)
    return None


def dump(obj, rel):
    p = os.path.join(REPO, rel) if not os.path.isabs(rel) else rel
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
        f.write("\n")
    os.replace(tmp, p)


REGISTERED_ARMS = {
    "S32": {"P0": ["fixed_drop_1/4@a4", "fixed_drop_71/256@a4"],
            "P1_conditional": ["fixed_drop_17/64@a4 (only if (1) and (2) judgments differ, or after submission)"],
            "P1": ["fixed_drop_1/4"], "P2_optional": ["fixed_drop_71/256"],
            "reference_units": ["e2e_r2 fixed_mean_1/4@a4", "e2e_r2 exact", "e2e_r2 fixed_mean_1/4"],
            "primary_contrast": "fixed_mean_1/4@a4 - fixed_drop_71/256@a4, E4, per model (17a 5.1)"},
    "S33": {"primary_arm": "fixed_mean_1/4@prog4",
            "secondary_arms": ["fixed_mean_11/32", "fixed_mean_1/4@prev4"],
            "conditional_arm": "fixed_mean_13/64@b8 (only if the primary fails on a model and budget allows)",
            "reference_units": ["e2e_r2 exact", "e2e_r2 fixed_mean_1/4@a4", "e2e_r2 fixed_mean_1/4"],
            "primary_comparison": "fixed_mean_1/4@prog4 vs exact, E4, delta=0.05, Holm across 2 models (17a 5.2)"},
    "S34": {"arm": "fixed_mean_1/4_ctr@a4", "gate": "S24 at m=1/4 (17a 5.3)"},
    "S56": {"models": {"Llama-3.2-3B": "unsloth/Llama-3.2-3B@d4446454d87d51aa42e1fb174f25acc5f8762331",
                       "Qwen3-8B-Base": "Qwen/Qwen3-8B-Base@49e3418fbbbca6ecbdf9608b4d22e5a407081db4",
                       "new": "mistralai/Mistral-7B-v0.3@caa1feb0e54d415e2df31207e5f4e273e33509b1",
                       "new_fallback": "unsloth/Meta-Llama-3.1-8B@e9a141a2091ea561b96483212645a2a05e6f99fc"},
            "arms": ["exact", "fixed_mean_1/4@a4", "best causal arm of S33",
                     "fixed_mean_1/4 (new model only)"],
            "n_per_model": {"Llama-3.2-3B": 1000, "Qwen3-8B-Base": 1000, "new": 480},
            "fresh_synthetic_seed": 20260925,
            "addendum": "docs/research_notes/17a_S56_addendum.md (after S33, before the first S56 unit)"},
    "S35": {"arms": ["exact (rerun)", "flexprefill_g0.9", "flexprefill_g0.95",
                     "flexprefill_g0.8 (conditional)", "MInference (optional)"]},
    "S60": {"arms": ["quoka_mean_1/4", "quoka_drop_1/4", "own_topk_drop_1/4 (conditional)",
                     "fixed_mean_1/4@a4 + best S47 remainder (conditional)"],
            "primary_comparison": "fixed_mean_1/4@a4 - quoka_mean_1/4, E4, TOST delta=0.05 (17b 1.3)"},
    "S71": {"variants": ["off0", "off9", "off25"],
            "arms": ["exact", "fixed_mean_1/4@a4", "fixed_mean_1/4@prog4", "fixed_mean_1/4 (off0 only)"],
            "units": 1600},
}


def block():
    reg = load(REG)
    if reg is None:
        sys.exit(f"no registration at {REG}")
    return reg


def cmd_register(a):
    if load(REG) is not None and not a.force:
        sys.exit(f"{REG} exists; the first registration time counts (use --force only to repair)")
    e2e = sorted(os.path.relpath(p, REPO) for p in glob.glob(os.path.join(REPO, "results", "e2e_r3", "**", "*"),
                                                              recursive=True) if os.path.isfile(p))
    units = [p for p in e2e if p.endswith(".json") and os.path.basename(p).count(".") >= 2]
    unit_arms = {}
    for p in units:
        key = os.path.dirname(p) + " :: " + os.path.basename(p).split(".", 1)[1][:-len(".json")]
        unit_arms[key] = unit_arms.get(key, 0) + 1
    t = now()
    reg = dict(step="S18", registered_utc=t, authority=AUTH,
               notes={k: dict(path=v, sha256=sha(v)) for k, v in NOTES.items()},
               code={k: dict(path=v, sha256=sha(v)) for k, v in CODE.items()},
               governs=GOVERNS,
               e2e_r3_files_at_registration=e2e,
               e2e_r3_unit_jsons_at_registration=len(units),
               e2e_r3_unit_arms_at_registration=unit_arms,
               note=("No unit of a registered round-3 arm existed when these notes were registered: results/e2e_r3 "
                     "held only the files listed (S15 causality tests and the S19 cross-pod smoke of archived arms "
                     "exact, fixed_mean_1/4@a4, fixed_mean_1/4, whose results the registrant did not read).  Every "
                     "round-3 run must copy notes.<k>.sha256 for the notes that govern it into its frozen plan and "
                     "its code/runpod ledger before its first unit (prereg_stamp.py stamp)."))
    dump(reg, REG)
    led = dict(kind="preregistration ledger (round-3 end-to-end)", registered_utc=t, authority=AUTH,
               notes=reg["notes"], analysis_code=reg["code"], governs=GOVERNS,
               instructions="copy the 'prereg' block written by prereg_stamp.py stamp into ledger_e2e_r3.json / "
                            "ledger_r3_<group>.json of each GPU step before its first unit")
    dump(led, LEDGER)
    plan = load(PLAN) or {}
    plan.setdefault("round", "e2e_r3")
    plan.setdefault("runs", {})
    plan["prereg"] = dict(registered_utc=t, notes=reg["notes"], analysis_code=reg["code"], governs=GOVERNS,
                          authority=AUTH, registered_arms=REGISTERED_ARMS,
                          rule="the notes above are frozen; GPU steps add their own entry under 'runs' "
                               "(prereg_stamp.py stamp --step <S> --json results/e2e_r3/PLAN.json) before their first unit")
    dump(plan, PLAN)
    print(json.dumps(dict(registered_utc=t, **{k: v["sha256"] for k, v in reg["notes"].items()}), indent=1))


def cmd_verify(a):
    reg = block()
    bad = []
    for grp in ("notes", "code"):
        for k, v in reg[grp].items():
            cur = sha(v["path"])
            ok = cur == v["sha256"]
            if grp == "notes":
                print(("PASS " if ok else "FAIL ") + f"{grp}/{k} {v['path']} {cur[:16]}")
                if not ok:
                    bad.append(k)
            else:
                # code may change later (bug fix, S32 contrast mode in fd_anchor_pertask); allowed only when the
                # new sha256 is recorded in the binding of the run that uses it (17a sec. 4.5): warn, do not fail
                print(("PASS " if ok else "WARN ") + f"{grp}/{k} {v['path']} {cur[:16]}"
                      + ("" if ok else f" (registered {v['sha256'][:16]}; new sha256 must be in the run bindings)"))
    for rel in (LEDGER, PLAN):
        x = load(rel)
        if x is None:
            print(f"FAIL {rel} missing"); bad.append(rel); continue
        notes = x.get("notes") or (x.get("prereg") or {}).get("notes")
        ok = notes == reg["notes"]
        print(("PASS " if ok else "FAIL ") + f"{rel} carries the registered note hashes")
        if not ok:
            bad.append(rel)
    sys.exit(1 if bad else 0)


def prereg_block(step):
    reg = block()
    if step not in GOVERNS:
        sys.exit(f"unknown step {step}; known: {sorted(GOVERNS)}")
    return dict(step=step, registered_utc=reg["registered_utc"],
                notes={k: reg["notes"][k] for k in GOVERNS[step]},
                analysis_code={k: reg["code"][k] for k in ("prereg_analysis.py", "fd_anchor_pertask.py")},
                authority=AUTH)


def cmd_stamp(a):
    blk = prereg_block(a.step)
    blk["stamped_utc"] = now()
    for kv in a.extra or []:
        k, v = kv.split("=", 1)
        blk.setdefault("extra", {})[k] = v
    for path in a.json:
        x = load(path) or {}
        if os.path.normpath(os.path.abspath(path)) == os.path.normpath(os.path.join(REPO, PLAN)):
            x.setdefault("runs", {})[a.step] = dict(x.get("runs", {}).get(a.step, {}), prereg=blk)
        else:
            x["prereg"] = blk
        dump(x, path)
        print(f"stamped {path} for {a.step}")


def cmd_check(a):
    reg = block()
    need = {k: reg["notes"][k]["sha256"] for k in GOVERNS[a.step]}
    bad = 0
    for path in a.json:
        x = load(path)
        if x is None:
            print(f"FAIL {path} missing"); bad += 1; continue
        blk = x.get("prereg")
        if blk is None and "runs" in x:
            blk = (x["runs"].get(a.step) or {}).get("prereg")
        got = {k: (blk or {}).get("notes", {}).get(k, {}).get("sha256") for k in need}
        ok = got == need
        print(("PASS " if ok else "FAIL ") + f"{path}: " + ", ".join(f"{k}={str(got[k])[:12]}" for k in need)
              + (f" (stamped {blk.get('stamped_utc')})" if blk else ""))
        bad += 0 if ok else 1
    if a.run_dir:
        units = [p for p in glob.glob(os.path.join(a.run_dir, "*.json")) if os.path.basename(p).count(".") >= 2]
        missing = []
        first = None
        for p in units:
            m = os.path.getmtime(p)
            first = m if first is None else min(first, m)
            u = json.load(open(p))
            pr = (u.get("provenance") or {}).get("prereg") or (u.get("provenance") or {}).get("prereg_sha256")
            if pr is None:
                missing.append(os.path.basename(p))
        print(f"INFO {len(units)} unit files; {len(missing)} without provenance.prereg (informative only)")
        if first is not None:
            print("INFO earliest unit mtime " + dt.datetime.fromtimestamp(first, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                  + f"; registration {reg['registered_utc']} (mtimes are not proof; the plan hash is)")
    sys.exit(1 if bad else 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("register"); p.add_argument("--force", action="store_true")
    sub.add_parser("verify")
    p = sub.add_parser("stamp"); p.add_argument("--step", required=True); p.add_argument("--json", action="append", required=True)
    p.add_argument("--extra", action="append")
    p = sub.add_parser("check"); p.add_argument("--step", required=True); p.add_argument("--json", action="append", default=[])
    p.add_argument("--run-dir")
    a = ap.parse_args()
    dict(register=cmd_register, verify=cmd_verify, stamp=cmd_stamp, check=cmd_check)[a.cmd](a)


if __name__ == "__main__":
    main()
