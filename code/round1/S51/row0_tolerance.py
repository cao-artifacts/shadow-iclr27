#!/usr/bin/env python3
"""S51: relative size of the block-first-row change under the look-ahead selectors (App F, 'within rounding').

The S15 causality matrix (results/e2e_r3/causality_tests.json, single_layer.matrix, section E of
code/anchor/tests_anchor_gate_r3.py) records for every look-ahead case the absolute change of row 0
of the perturbed block, ||o'_0 - o_0|| (max over heads).  The S51 acceptance asks for the relative
tolerance max ||o'_0 - o_0|| / ||o_0|| <= 1e-5 (fp32, operator level).  This script re-runs exactly
the section-E look-ahead cases (same data, same perturbations, same gate module), recomputes the
absolute change (it must equal the archived value bit for bit) and divides by the per-head norm of
the unperturbed row-0 output.  Read-only on the repository; writes one JSON.

Run (repo root):  source code/env.sh; python3 code/round1/S51/row0_tolerance.py \
                     --out results/round1/S51/row0_tolerance.json
"""
import argparse
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "code", "anchor"))
sys.path.insert(0, os.path.join(REPO, "code", "main_campaign", "code"))

import torch  # noqa: E402

import tests_anchor_gate_r3 as T  # noqa: E402  (section-E data, perturbations and arm configs)

TOL_REL = 1e-5


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        h.update(fh.read())
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    arch = json.load(open(os.path.join(REPO, "results", "e2e_r3", "causality_tests.json")))
    matrix = arch["single_layer"]["matrix"]
    b0 = 160
    out = dict(step="S51", what=__doc__.strip().splitlines()[0], tol_rel=TOL_REL, block_start=b0,
               gate_module_sha256=sha(os.path.join(REPO, "code", "anchor", "anchor_gate_r3.py")),
               tests_module_sha256=sha(os.path.join(REPO, "code", "anchor", "tests_anchor_gate_r3.py")),
               torch=torch.__version__, configs={})
    all_ok = True
    for name, kw in T.LOOKAHEAD.items():
        drop = kw.get("remainder") == "drop"
        kinds = ("amp",) if name.startswith("pred") else ("needle", "random")
        ts = [15, 31] if name.startswith("pred") else [10, 21, 31]
        arch_cases = matrix[name]["per_case"]
        cases, ci = [], 0
        for seed in (0, 1, 2):
            q, k, v = T._data(seed)
            o1, _ = T.run_gate(T.g, q, k, v, 0.25, **kw)
            for t in ts:
                for kind in kinds:
                    q2, k2, v2 = T._needle(q, k, v, b0, t, kind, kw, 100 * seed + t)
                    o2, _ = T.run_gate(T.g, q2, k2, v2, 0.25, **kw)
                    dn = (o1[:, b0] - o2[:, b0]).norm(dim=-1)          # per head
                    on = o1[:, b0].norm(dim=-1)
                    rel = float((dn / on.clamp_min(1e-30)).max())
                    absd = float(dn.max())
                    ac = arch_cases[ci]
                    assert (ac["seed"], ac["t"], ac["kind"]) == (seed, t, kind), (name, ci, ac)
                    cases.append(dict(seed=seed, t=t, kind=kind, row0_abs=absd,
                                      row0_abs_archived=ac["row0"], row0_abs_equal_archived=absd == ac["row0"],
                                      row0_norm_min_over_heads=float(on.min()), row0_rel=rel))
                    ci += 1
        rel_max = max(c["row0_rel"] for c in cases)
        eq = all(c["row0_abs_equal_archived"] for c in cases)
        ok = (rel_max <= TOL_REL) if not drop else (rel_max > 1e-3)
        all_ok &= ok and eq
        out["configs"][name] = dict(remainder="drop" if drop else "zero-order", cases=len(cases),
                                    row0_rel_max=rel_max,
                                    row0_abs_max=max(c["row0_abs"] for c in cases),
                                    reproduces_archived_abs=eq,
                                    verdict=("changed (> 1e-3, drop control)" if drop else
                                             f"within rounding (<= {TOL_REL:g} relative)") if ok else "FAIL",
                                    per_case=cases)
        print(f"{name:22s} cases={len(cases):2d} row0 rel max={rel_max:.3e} abs==archived={eq} -> "
              f"{out['configs'][name]['verdict']}")
    out["all_zero_order_within_tol"] = all(
        c["row0_rel_max"] <= TOL_REL for c in out["configs"].values() if c["remainder"] == "zero-order")
    out["passed"] = bool(all_ok)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, sort_keys=True)
        fh.write("\n")
    print("passed" if all_ok else "FAILED")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
