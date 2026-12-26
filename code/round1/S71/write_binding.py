#!/usr/bin/env python3
"""S71 binding record (17c sec. 5): written before the first GPU unit.

Writes a `binding` block (sha256 of the 17c scope addendum, the variant builder and manifests, the run
code and the analysis code; arms; target rows; UTC time) into
  results/e2e_r3_offset/PLAN.json   and   code/runpod/ledger_r3_S71.json,
then calls code/round1/S18/prereg_stamp.py stamp --step S71 on both files and on results/e2e_r3/PLAN.json
(runs.S71), passing the addendum and manifest hashes as --extra.  Refuses to overwrite an existing
binding unless --force (the first binding time is the one that counts).
"""
import argparse, datetime as dt, hashlib, json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
PLAN = "results/e2e_r3_offset/PLAN.json"
LEDGER = "code/runpod/ledger_r3_S71.json"
FILES = {
    "addendum_17c_S71": "docs/research_notes/17c_S71_addendum.md",
    "note_17c": "docs/research_notes/17c_drift_addendum.md",
    "note_17a": "docs/research_notes/17a_e2e_preregistration.md",
    "build_offset_variants.py": "code/tools/build_offset_variants.py",
    "off0/variant_manifest.json": "data/wl/fd_llama3b_16k_off0/variant_manifest.json",
    "off0/meta.json": "data/wl/fd_llama3b_16k_off0/meta.json",
    "off0/workload_manifest.json": "data/wl/fd_llama3b_16k_off0/workload_manifest.json",
    "off25/variant_manifest.json": "data/wl/fd_llama3b_16k_off25/variant_manifest.json",
    "off25/meta.json": "data/wl/fd_llama3b_16k_off25/meta.json",
    "off25/workload_manifest.json": "data/wl/fd_llama3b_16k_off25/workload_manifest.json",
    "anchor_gate_r3.py": "code/anchor/anchor_gate_r3.py",
    "fd_anchor_run_r3.py": "code/anchor/fd_anchor_run_r3.py",
    "fulldepth.py": "code/main_campaign/code/fulldepth.py",
    "fulldepth_models.py": "code/main_campaign/code/fulldepth_models.py",
    "prereg_analysis.py": "code/round1/S18/prereg_analysis.py",
    "fd_anchor_pertask.py": "code/anchor/fd_anchor_pertask.py",
    "s74_decision.json": "results/round1/S74/b7_offset/decision.json",
}
ARMS = {"fd_llama3b_16k_off0": ["exact", "fixed_mean_1/4@a4", "fixed_mean_1/4@prog4", "fixed_mean_1/4"],
        "fd_llama3b_16k_off25": ["exact", "fixed_mean_1/4@a4", "fixed_mean_1/4@prog4"]}


def sha(rel):
    return hashlib.sha256(open(os.path.join(REPO, rel), "rb").read()).hexdigest()


def load(rel):
    p = os.path.join(REPO, rel)
    return json.load(open(p)) if os.path.exists(p) else {}


def dump(obj, rel):
    p = os.path.join(REPO, rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p + ".tmp", "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
        f.write("\n")
    os.replace(p + ".tmp", p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    binding = dict(
        step="S71", written_utc=now,
        authority=("17c (S18) + docs/research_notes/17c_S71_addendum.md; scope per "
                   "docs/planning/decisions_round1.md sec. 6.2 (Llama only, rows 0 and 25, NIAH+FWE, <=4 GPU-h); "
                   "confirmed by the author delegation of 2026-09-25"),
        model="unsloth/Llama-3.2-3B@d4446454d87d51aa42e1fb174f25acc5f8762331",
        target_rows=[0, 25], row9_replacement="not applicable (row 9 not run; addendum sec. 1)",
        arms=ARMS, units_expected={k: 80 * len(v) for k, v in ARMS.items()},
        analysis=("prereg_analysis.endpoint(arm, exact, ['niah'|'fwe']) within each variant; "
                  "s71_judgment with the Llama model only (addendum sec. 3)"),
        sha256={k: dict(path=v, sha256=sha(v)) for k, v in FILES.items()})
    for rel in (PLAN, LEDGER):
        x = load(rel)
        if "binding" in x and not a.force:
            raise SystemExit(f"{rel} already has a binding (written {x['binding'].get('written_utc')}); --force to overwrite")
        x["binding"] = binding
        if rel == LEDGER:
            x.setdefault("note", "S71 ledger: binding record (17c sec. 5) and GPU pod use; pod-hours also appended to "
                                 "code/runpod/ledger_e2e_r3.json (pod entry steps) and results/round1/S71/gpu_ledger.json")
        dump(x, rel)
        print(f"binding written to {rel} at {now}")
    extra = [f"addendum_17c_S71_sha256={binding['sha256']['addendum_17c_S71']['sha256']}",
             f"variant_manifest_off0_sha256={binding['sha256']['off0/variant_manifest.json']['sha256']}",
             f"variant_manifest_off25_sha256={binding['sha256']['off25/variant_manifest.json']['sha256']}",
             f"build_offset_variants_sha256={binding['sha256']['build_offset_variants.py']['sha256']}",
             f"anchor_gate_r3_sha256={binding['sha256']['anchor_gate_r3.py']['sha256']}",
             f"fd_anchor_run_r3_sha256={binding['sha256']['fd_anchor_run_r3.py']['sha256']}",
             "scope=Llama-3.2-3B; rows 0,25; NIAH+FWE; 560 units (decisions_round1.md 6.2)"]
    cmd = [sys.executable, os.path.join(REPO, "code/round1/S18/prereg_stamp.py"), "stamp", "--step", "S71",
           "--json", os.path.join(REPO, "results/e2e_r3/PLAN.json"), "--json", os.path.join(REPO, PLAN),
           "--json", os.path.join(REPO, LEDGER)]
    for e in extra:
        cmd += ["--extra", e]
    subprocess.run(cmd, check=True)
    cmd = [sys.executable, os.path.join(REPO, "code/round1/S18/prereg_stamp.py"), "check", "--step", "S71",
           "--json", os.path.join(REPO, "results/e2e_r3/PLAN.json"), "--json", os.path.join(REPO, PLAN),
           "--json", os.path.join(REPO, LEDGER)]
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
