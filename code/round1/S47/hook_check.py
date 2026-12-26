"""S47 regression checks used by code/round1/repro_hooks/S47.sh.

  sample   compare a fresh capsweep sample (--new ROOT) with the archived sweep results/round1/S47/b6_baselines: every
           err_mean key and every equal-storage / equal-cost scalar within --tol (default 1e-5; CPU fp32 moves values by
           ~1e-6 with the thread count)
  agg      re-run b6_baselines_aggregate.py on the archived rows into --new and require aggregate.json and aggregate.md
           to be byte-identical to results/round1/S47/aggregate.{json,md}
"""
from __future__ import annotations

import argparse
import filecmp
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "code" / "anchor"))

import capagg  # noqa: E402

ARCH = REPO / "results" / "round1" / "S47"


def sample(new_root, tol):
    new = capagg.load_rows(new_root)
    ref = {(r["unit"], r["window"]): r for r in capagg.load_rows(ARCH / "b6_baselines")}
    worst, n, nk = 0.0, 0, 0
    for r in new:
        o = ref[(r["unit"], r["window"])]
        n += 1
        for k, v in r["err_mean"].items():
            worst = max(worst, abs(v - o["err_mean"][k]))
        for k, v in r["scalars"].items():
            if k.startswith(("eqB.", "eqc.")) and isinstance(v, (int, float)):
                worst = max(worst, abs(v - o["scalars"][k]))
        nk = len(r["err_mean"]) + sum(k.startswith(("eqB.", "eqc.")) for k in r["scalars"])
    ok = n > 0 and worst <= tol
    print(f"S47 sample sweep: {n} windows, {nk} values each, max |diff| {worst:.1e} vs archived sweep -> "
          f"{'PASS' if ok else 'FAIL'}")
    return ok


def agg(new_dir):
    new_dir = Path(new_dir)
    new_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, str(HERE / "b6_baselines_aggregate.py"), "--root", str(ARCH / "b6_baselines"),
                    "--out", str(new_dir)], check=True, stdout=subprocess.DEVNULL)
    same = filecmp.cmp(new_dir / "aggregate.json", ARCH / "aggregate.json", shallow=False)
    same_md = filecmp.cmp(new_dir / "aggregate.md", ARCH / "aggregate.md", shallow=False)
    print(f"S47 aggregate recheck: aggregate.json {'identical' if same else 'DIFFERS'}, aggregate.md "
          f"{'identical' if same_md else 'DIFFERS'} -> {'PASS' if same and same_md else 'FAIL'}")
    return same and same_md


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("sample", "agg"))
    ap.add_argument("--new", required=True)
    ap.add_argument("--tol", type=float, default=1e-5)
    a = ap.parse_args()
    ok = sample(a.new, a.tol) if a.mode == "sample" else agg(a.new)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
