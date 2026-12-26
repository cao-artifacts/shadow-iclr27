#!/usr/bin/env python3
"""S02: freeze the S62 title-decision rules registered in docs/planning/decisions_round1.md.

register (default): extract the block between <!-- S62-RULES:BEGIN --> and
  <!-- S62-RULES:END -->, write a frozen copy and a JSON record with its sha256,
  the UTC time, the sha256 of the plan file the rules were copied from, and
  whether any result of the steps the rules are applied to (S11, S13, S22, S38,
  S39, S40, S53) already exists under results/round1/ at registration time.
  Refuses to overwrite an existing registration (the rules are frozen once registered).
--verify: recompute the block's sha256 and compare with the registration (exit 1 on mismatch).

Usage: python3 code/round1/S02/register_title_rules.py [--repo REPO] [--verify]
"""
import argparse
import datetime
import hashlib
import json
import os
import sys

BEGIN, END = "<!-- S62-RULES:BEGIN -->", "<!-- S62-RULES:END -->"
DATA_STEPS = ["S11", "S13", "S22", "S38", "S39", "S40", "S53"]


def block_of(path):
    s = open(path, encoding="utf-8").read()
    i, j = s.find(BEGIN), s.find(END)
    if i < 0 or j < 0 or j < i:
        raise SystemExit(f"markers not found in {path}")
    return s[i + len(BEGIN):j].strip("\n") + "\n"


def sha(b):
    return hashlib.sha256(b.encode("utf-8") if isinstance(b, str) else b).hexdigest()


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=os.path.abspath(os.path.join(here, "..", "..", "..")))
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    dec = os.path.join(a.repo, "docs", "planning", "decisions_round1.md")
    outdir = os.path.join(a.repo, "results", "round1", "S02")
    frozen = os.path.join(outdir, "title_rules_S62_frozen.md")
    reg = os.path.join(outdir, "title_rules_registration.json")
    blk = block_of(dec)
    if a.verify:
        r = json.load(open(reg, encoding="utf-8"))
        cur = sha(blk)
        fz = sha(open(frozen, encoding="utf-8").read())
        ok = cur == r["block_sha256"] == fz
        print(f"registered {r['block_sha256']}\ncurrent    {cur}\nfrozen     {fz}\n{'OK' if ok else 'MISMATCH'}")
        return 0 if ok else 1
    if os.path.exists(reg):
        raise SystemExit(f"{reg} exists: rules already registered (frozen); use --verify")
    os.makedirs(outdir, exist_ok=True)
    with open(frozen, "w", encoding="utf-8") as fh:
        fh.write(blk)
    plan = os.path.join(a.repo, "reviews", "round1_steps.md")
    existing = {s: os.path.isdir(os.path.join(a.repo, "results", "round1", s)) for s in DATA_STEPS}
    rec = {
        "step": "S02",
        "what": "S62 title rules (R0, T1-T4 thresholds, verb rule, ordered candidates, section-5 title) registered before S22/S38/S39/S40/S53 results",
        "registered_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "decisions_file": "docs/planning/decisions_round1.md",
        "block_markers": [BEGIN, END],
        "block_sha256": sha(blk),
        "frozen_copy": "results/round1/S02/title_rules_S62_frozen.md",
        "source_plan_file": "reviews/round1_steps.md",
        "source_plan_sha256": sha(open(plan, "rb").read()),
        "source_plan_mtime_utc": datetime.datetime.fromtimestamp(os.path.getmtime(plan), datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "results_round1_dirs_present_at_registration": existing,
        "read_by_registrant_before_registration": [],
        "note": ("Rules copied verbatim from reviews/round1_steps.md S62 (round 1 + review2 supplement). "
                 "results/round1/S11 existed (written by S11) but was not read by the registrant; "
                 "no S13/S22/S38/S39/S40/S53 round-1 results existed. "
                 "confirmed by the author delegation of 2026-09-25"),
    }
    with open(reg, "w", encoding="utf-8") as fh:
        json.dump(rec, fh, indent=1, ensure_ascii=False)
    print(json.dumps(rec, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
