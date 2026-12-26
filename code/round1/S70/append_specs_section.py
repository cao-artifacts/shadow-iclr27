#!/usr/bin/env python3
"""S70: insert (or replace) section 12 of docs/planning/baseline_specs.md from
code/round1/S70/specs_section.md, between the markers below.  Idempotent.  S06's assemble_specs.py
rewrites the whole file from its template; run S72's and then this script again afterwards.
--check: exit 1 if the file does not contain the current section verbatim (used by the repro hook)."""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
DOC = os.path.join(REPO, "docs", "planning", "baseline_specs.md")
SRC = os.path.join(HERE, "specs_section.md")
BEGIN, END = "<!-- S70:BEGIN -->", "<!-- S70:END -->"


def block():
    return f"{BEGIN}\n{open(SRC, encoding='utf-8').read().rstrip()}\n{END}\n"


def main(argv):
    doc = open(DOC, encoding="utf-8").read()
    new = block()
    if "--check" in argv:
        ok = new in doc
        print("S70 section present and current" if ok else "S70 section missing or stale")
        return 0 if ok else 1
    if BEGIN in doc and END in doc:
        head, rest = doc.split(BEGIN, 1)
        _, tail = rest.split(END, 1)
        doc = head + new + tail.lstrip("\n")
    else:
        doc = doc.rstrip() + "\n\n" + new
    with open(DOC, "w", encoding="utf-8") as f:
        f.write(doc)
    print("section 12 written to", DOC)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
