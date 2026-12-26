"""S24 regression checks used by code/round1/repro_hooks/S24.sh.

  sample   compare a fresh capsweep sample (--new ROOT) with the archived test sweep
           results/round1/S24/b6_center/test: every err_mean key within --tol (default 1e-5)
  agg      recompute from the archived test summary rows the headline statistics of
           results/round1/S24/b6_center/aggregate.json (levels, paired k-bar_O - k-bar, (4)-(3), equal-cost pairs,
           the acceptance (ii) rules) and require exact equality
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "code" / "anchor"))

import capagg        # noqa: E402
import b6_aggregate as B  # noqa: E402

ARCH = REPO / "results" / "round1" / "S24" / "b6_center"


def sample(new_root, tol):
    new = capagg.load_rows(new_root)
    ref = {(r["unit"], r["window"]): r for r in capagg.load_rows(ARCH / "test")}
    worst, n = 0.0, 0
    for r in new:
        o = ref[(r["unit"], r["window"])]
        n += 1
        for k, v in r["err_mean"].items():
            worst = max(worst, abs(v - o["err_mean"][k]))
    ok = n > 0 and worst <= tol
    print(f"S24 sample sweep: {n} windows, {len(new[0]['err_mean']) if new else 0} keys each, max |d err_mean| "
          f"{worst:.1e} vs archived test sweep -> {'PASS' if ok else 'FAIL'}")
    return ok


def agg():
    arch = json.load(open(ARCH / "aggregate.json"))["splits"]["test"]
    rows = B.load_split(ARCH / "test")
    levels, pairs = B.levels_and_paired(rows)
    ec = B.equal_cost(rows)
    acc = B.acceptance_ii(pairs)
    keys = [k for k in pairs if k.endswith(("kbarO-kbar", "kbarO_m1-kbarO", "kbar-drop"))]
    same = all(pairs[k]["diff"] == arch["paired"][k]["diff"] and pairs[k]["ci"] == arch["paired"][k]["ci"] for k in keys)
    same &= all(levels[k]["mean"] == arch["levels"][k]["mean"] for k in levels)
    same &= all(ec["pairs"][k][c]["ci"] == arch["equal_cost"]["pairs"][k][c]["ci"] for k in ec["pairs"]
                for c in ("kbar-drop_kp", "kbar-drop_mac"))
    same &= acc["s43_add_row"] == arch["acceptance_ii"]["s43_add_row"] and acc["s34_triggered"] == arch["acceptance_ii"]["s34_triggered"]
    print(f"S24 aggregate recheck: {len(levels)} levels, {len(keys)} paired CIs, equal-cost CIs and acceptance (ii) "
          f"recomputed from the archived test rows -> {'PASS' if same else 'FAIL'}")
    return same


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("sample", "agg"))
    ap.add_argument("--new", default="")
    ap.add_argument("--tol", type=float, default=1e-5)
    a = ap.parse_args()
    ok = sample(a.new, a.tol) if a.mode == "sample" else agg()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
