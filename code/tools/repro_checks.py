#!/usr/bin/env python3
"""Comparison helpers used by code/tools/reproduce_cpu.sh.

Each subcommand prints one short verdict line ending in PASS or FAIL and exits 0/1.

  json NEW REF                      JSON-semantic equality (+ reports byte identity)
  e2e NEW_JSON REF_JSON NEW_MD REF_MD
                                    fd_anchor_stats run with --no-oracle vs the archived
                                    summary (which has 2 extra oracle_* rows): every
                                    non-oracle row must be equal, the three arms used in
                                    the paper (exact, fixed_mean_1/4, fixed_mean_1/4@a4)
                                    must be present, and the Markdown table rows of all
                                    non-oracle arms must be identical
  a2 NEW REF                        A2_decomposition.json equal except source.rows_file
                                    (a2_analyze.py records its --rows path verbatim)
  b0check LOG [TOL]                 parse b0_check_local.py stdout; PASS if the largest
                                    "max|... diff|" over all 96 comparisons is <= TOL
                                    (2 units x 2 windows x 3 bases x 4 ranks x {exact-exp, P2};
                                    default 1e-13; the archived run gave 1.94e-15)
  pdfdate NEW REF                   two matplotlib PDFs are byte-identical after removing
                                    the /CreationDate entry
  pdftext NEW_PDF REF_PDF           pdftotext output identical (page count also reported)
  npz NEW REF                       same keys in the same order, bitwise-equal arrays
"""
from __future__ import annotations

import json
import re
import subprocess
import sys

PAPER_ARMS = ("exact", "fixed_mean_1/4", "fixed_mean_1/4@a4")


def verdict(ok, msg):
    print(f"{msg} -> {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def load(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def cmd_json(new, ref):
    a, b = load(new), load(ref)
    same_bytes = open(new, "rb").read() == open(ref, "rb").read()
    return verdict(a == b, f"json-equal={a == b} byte-identical={same_bytes}")


def cmd_e2e(new_json, ref_json, new_md, ref_md):
    new, ref = load(new_json), load(ref_json)
    ref_non_oracle = [r for r in ref if not r["arm"].startswith("oracle")]
    rows_ok = new == ref_non_oracle
    arms = {r["arm"] for r in new}
    paper_ok = all(a in arms for a in PAPER_ARMS) and all(
        next(r for r in new if r["arm"] == a) == next(r for r in ref if r["arm"] == a)
        for a in PAPER_ARMS if a in arms)

    def table_rows(path):
        rows = {}
        for line in open(path, encoding="utf-8"):
            if line.startswith("| ") and not line.startswith("| arm "):
                arm = line.split("|")[1].strip()
                if not arm.startswith("oracle"):
                    rows[arm] = line.rstrip("\n")
        return rows

    md_ok = table_rows(new_md) == table_rows(ref_md)
    n_oracle = len(ref) - len(ref_non_oracle)
    return verdict(rows_ok and paper_ok and md_ok,
                   f"{len(new)} non-oracle rows equal={rows_ok} (archived has +{n_oracle} oracle rows, "
                   f"not recomputed); paper arms equal={paper_ok}; md table rows equal={md_ok}")


def cmd_a2(new, ref):
    a, b = load(new), load(ref)
    rows_new, rows_ref = a["source"].pop("rows_file"), b["source"].pop("rows_file")
    ok = a == b
    return verdict(ok, f"equal except source.rows_file={ok} (rows_file new={rows_new!r})")


def cmd_b0check(log, tol="1e-13"):
    text = open(log, encoding="utf-8").read()
    diffs = [float(x) for x in re.findall(r"diff\|=([0-9.eE+-]+)", text)]
    gaps = [float(x) for x in re.findall(r"identity_gap=([0-9.eE+-]+)", text)]
    ok = len(diffs) == 96 and max(diffs) <= float(tol)
    return verdict(ok, f"{len(diffs)} comparisons, max row diff={max(diffs) if diffs else float('nan'):.2e} "
                       f"(tol {float(tol):.0e}), max identity_gap={max(gaps) if gaps else float('nan'):.2e}")


def cmd_pdfdate(new, ref):
    strip = lambda b: re.sub(rb"/CreationDate \([^)]*\)", b"", b)  # noqa: E731
    a, b = open(new, "rb").read(), open(ref, "rb").read()
    ok = strip(a) == strip(b)
    return verdict(ok, f"identical except /CreationDate={ok} (raw bytes identical={a == b})")


def _pdf(path):
    text = subprocess.run(["pdftotext", path, "-"], check=True, capture_output=True).stdout
    info = subprocess.run(["pdfinfo", path], check=True, capture_output=True, text=True).stdout
    pages = int(re.search(r"^Pages:\s+(\d+)", info, re.M).group(1))
    return text, pages


def cmd_pdftext(new, ref):
    (ta, pa), (tb, pb) = _pdf(new), _pdf(ref)
    ok = ta == tb and pa == pb
    return verdict(ok, f"pdftotext identical={ta == tb}, pages {pa} vs {pb}")


def cmd_npz(new, ref):
    import numpy as np
    with np.load(new) as a, np.load(ref) as b:
        keys_ok = list(a.files) == list(b.files)
        bad = [k for k in b.files if k in a.files and (
            a[k].dtype != b[k].dtype or a[k].shape != b[k].shape or a[k].tobytes() != b[k].tobytes())]
        n = len(b.files)
    same_bytes = open(new, "rb").read() == open(ref, "rb").read()
    ok = keys_ok and not bad
    return verdict(ok, f"{n} arrays, keys/order equal={keys_ok}, differing arrays={bad[:5]}, "
                       f"file bytes identical={same_bytes}")


COMMANDS = {"json": cmd_json, "e2e": cmd_e2e, "a2": cmd_a2, "b0check": cmd_b0check,
            "pdfdate": cmd_pdfdate, "pdftext": cmd_pdftext, "npz": cmd_npz}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        sys.exit(__doc__)
    sys.exit(COMMANDS[sys.argv[1]](*sys.argv[2:]))
