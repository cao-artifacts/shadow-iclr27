#!/usr/bin/env python3
"""Re-extract data/geometry_compact.npz from the main-campaign H2 geometry.json.

data/geometry_compact.npz is the --geometry input of the GPU sweeps
(code/anchor/b0_sweep.py, b2_mechanism.py, b4_confirm.py) and of
code/anchor/b0_check_local.py. No builder was archived. It is a lossless extract of
four fields of data/structure_campaign_20260910/h2/geometry.json (320 MB, produced by
the main campaign's structure_h2.py):

  geometry.json["geometries"][unit][field]   ->   npz key "<unit>.<field>"   (float64)

  unit  : 128 train-frozen head identities, e.g. "llama.L10.h1", "qwen.L35.h0"
          (json order, which is lexicographic)
  field : root (128x128), invroot (128x128), global_basis (128x128), global_spectrum (128,)
          (in exactly this order per unit)

-> 512 arrays, written with np.savez_compressed. code/anchor/b0_sweep.load_geometry()
splits the key at the last "." back into {unit: {field: array}}.

Usage:
  python3 code/tools/make_geometry_compact.py                  # build in scratch, --check
  python3 code/tools/make_geometry_compact.py --out PATH.npz    # write the npz to PATH
Default check = same key list in the same order + bitwise-equal float64 arrays
(np.array_equal on the raw bytes); it also reports whether the npz file bytes match.
Exit status 0 = PASS, 1 = FAIL. Runtime ~15 s (json parse dominates), ~2 GB RAM.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
FIELDS = ("root", "invroot", "global_basis", "global_spectrum")


def extract(geometry_json):
    """-> ordered dict {"<unit>.<field>": float64 array}."""
    with open(geometry_json, encoding="utf-8") as fh:
        geo = json.load(fh)["geometries"]
    arrays = {}
    for unit, g in geo.items():
        for field in FIELDS:
            arrays[f"{unit}.{field}"] = np.asarray(g[field], dtype=np.float64)
    return arrays


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--geometry-json",
                    default=os.path.join(REPO, "data/structure_campaign_20260910/h2/geometry.json"))
    ap.add_argument("--reference", default=os.path.join(REPO, "data/geometry_compact.npz"),
                    help="archived npz to compare with")
    ap.add_argument("--out", default=None,
                    help="where to write the rebuilt npz (default: a temp dir, deleted after the check)")
    ap.add_argument("--no-check", action="store_true")
    args = ap.parse_args(argv)

    if args.out and (os.path.abspath(args.out) == os.path.abspath(args.reference) or (
            os.path.exists(args.out) and os.path.samefile(args.out, args.reference))):
        sys.exit("refusing to overwrite the archived reference; pick another --out")

    arrays = extract(args.geometry_json)
    print(f"extracted {len(arrays)} arrays from {len(arrays) // len(FIELDS)} units")

    tmp = None
    out = args.out
    if out is None:
        tmp = tempfile.TemporaryDirectory(prefix="geometry_compact_")
        out = os.path.join(tmp.name, "geometry_compact.npz")
    np.savez_compressed(out, **arrays)
    if args.out:
        print(f"wrote {out}")
    if args.no_check:
        return 0

    ok = True
    with np.load(args.reference) as ref:
        ref_keys = list(ref.files)
        if ref_keys != list(arrays):
            ok = False
            print(f"key list differs: rebuilt {len(arrays)} vs archived {len(ref_keys)}; "
                  f"only rebuilt: {sorted(set(arrays) - set(ref_keys))[:5]}, "
                  f"only archived: {sorted(set(ref_keys) - set(arrays))[:5]}")
        bad = []
        for k in ref_keys:
            if k not in arrays:
                continue
            a, b = arrays[k], ref[k]
            if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
                bad.append(k)
        if bad:
            ok = False
            print(f"{len(bad)} arrays differ, e.g. {bad[:5]}")
    same_file = sha256(out) == sha256(args.reference)
    print(f"arrays bitwise-equal: {ok} ({len(arrays)} arrays)   npz file bytes identical: {same_file}")
    if tmp is not None:
        tmp.cleanup()
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
