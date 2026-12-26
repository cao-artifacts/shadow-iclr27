"""Re-run the archived aggregate scripts with an average-rank Spearman and diff the outputs (plan step S07 (f)).

The archived scripts b0/b1/b2/b4_aggregate.py and diag/a2_analyze.py compute Spearman's rho from
``x.argsort().argsort()``, which gives tied values distinct, order-dependent ranks. This script runs
each of them twice in a subprocess, unchanged ("orig") and with its module-level ``spearman``
replaced by the average-rank version ("avg"), and compares both with the archived outputs:

  orig vs archived   must be identical (aggregate.md byte-identical, aggregate.json JSON-equal):
                     proves the harness itself changes nothing
  avg  vs archived   every table cell / JSON leaf that changes, with the largest change per column

Replacements:
  b0/b1/b2/b4_aggregate.spearman -> rankstats.spearman (average ranks; NaN if n < 3 or a side is constant)
  a2_analyze.spearman            -> same 400000-row subsample (seed 0) as the original, then average ranks
                                    (returns None when a side is constant, as the original's d == 0 branch)

Nothing in the repository is modified: the patch is an attribute assignment inside a child process,
every output goes to --out (and a2 runs through code/tools/compat_layout.sh in a scratch tree).

    source code/env.sh
    python3 code/round1/S07/spearman_ties_recheck.py --out results/round1/S07/spearman_ties [--skip-a2]

Writes OUT/ties_recheck.json, OUT/ties_recheck.md and OUT/{orig,avg}/<step>/aggregate.{json,md}.
Exit 0 iff every "orig" run reproduces the archive.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
A = REPO / "code" / "anchor"
RES = REPO / "results"

# name -> (module, argv builder(out_json), archived dir)
STEPS = {
    "b0": ("b0_aggregate", lambda o: ["--root", str(RES / "b0"), "--out", o, "--load-npz"], RES / "b0"),
    "b1": ("b1_aggregate", lambda o: ["--root", str(RES / "b1"), "--out", o], RES / "b1"),
    "b2": ("b2_aggregate", lambda o: ["--root", str(RES / "b2"), "--out", o], RES / "b2"),
    "b4_dev2": ("b4_aggregate", lambda o: ["--root", str(RES / "b4_dev2"), "--out", o, "--fit-seqs", "0,1",
                                           "--eval-seqs", "2,3"], RES / "b4_dev2"),
    "b4_test": ("b4_aggregate", lambda o: ["--root", str(RES / "b4_dev2"), "--test-root", str(RES / "b4_test"),
                                           "--out", o, "--fit-seqs", "0,1,2,3", "--eval-seqs", "4,5,6,7"],
                RES / "b4_test"),
}

# Child-process runner: import MODULE from DIR, optionally patch its spearman, run main() with ARGV.
RUNNER = r'''
import sys
mode, mod_dir, mod_name, anchor_dir = sys.argv[1:5]
argv = sys.argv[5:]
sys.path.insert(0, anchor_dir)
sys.path.insert(0, mod_dir)
import importlib
mod = importlib.import_module(mod_name)
if mode == "avg":
    if mod_name == "a2_analyze":
        import numpy as np
        from scipy.stats import rankdata
        def spearman(a, b, cap=400000, seed=0):
            rng = np.random.default_rng(seed)          # same subsample as the original
            if len(a) > cap:
                i = rng.choice(len(a), cap, replace=False)
                a, b = a[i], b[i]
            ra = rankdata(a, method="average").astype(np.float64)
            rb = rankdata(b, method="average").astype(np.float64)
            ra -= ra.mean(); rb -= rb.mean()
            d = float(np.sqrt((ra**2).sum() * (rb**2).sum()))
            return float((ra * rb).sum() / d) if d > 0 else None
        mod.spearman = spearman
    else:
        from rankstats import spearman
        mod.spearman = spearman
elif mode != "orig":
    raise SystemExit("mode must be orig or avg")
sys.argv = [mod_name + ".py"] + argv
mod.main()
'''

NUM_RE = re.compile(r"^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$|^[-+]?nan$|^[-+]?inf$", re.I)


def as_num(s):
    if isinstance(s, bool):
        return None
    if isinstance(s, (int, float)):
        return float(s)
    if isinstance(s, str) and NUM_RE.match(s.strip()):
        return float(s.strip())
    return None


def parse_md_tables(text):
    """[(title, header, rows)] for every markdown table in an aggregate.md."""
    lines = text.split("\n")
    tables, title, i = [], "", 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("### "):
            title = ln[4:].strip()
        if ln.startswith("|") and i + 1 < len(lines) and lines[i + 1].startswith("|---"):
            header = [c.strip() for c in ln.strip().strip("|").split("|")]
            rows, i = [], i + 2
            while i < len(lines) and lines[i].startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            tables.append((title, header, rows))
            continue
        i += 1
    return tables


def diff_md(new_text, ref_text):
    """Cell-level diff of two aggregate.md files with the same table layout."""
    tn, tr = parse_md_tables(new_text), parse_md_tables(ref_text)
    out = dict(identical=new_text == ref_text, layout_same=len(tn) == len(tr), changed_cells=[], columns={})
    for (title, hdr, rows), (title_r, hdr_r, rows_r) in zip(tn, tr):
        if title != title_r or hdr != hdr_r or len(rows) != len(rows_r):
            out["layout_same"] = False
            continue
        for ri, (row, row_r) in enumerate(zip(rows, rows_r)):
            for ci, (c, c_r) in enumerate(zip(row, row_r)):
                if c == c_r:
                    continue
                a, b = as_num(c), as_num(c_r)
                d = abs(a - b) if a is not None and b is not None and math.isfinite(a) and math.isfinite(b) else None
                label = " / ".join(row[:3])
                out["changed_cells"].append(dict(table=title, column=hdr[ci] if ci < len(hdr) else str(ci), row=label,
                                                 archived=c_r, avg_rank=c, abs_diff=d))
                col = out["columns"].setdefault(f"{title} :: {hdr[ci] if ci < len(hdr) else ci}",
                                                dict(n_changed=0, max_abs_diff=0.0, n_nonnumeric=0, signed_at_max=None))
                col["n_changed"] += 1
                if d is None:
                    col["n_nonnumeric"] += 1
                elif d > col["max_abs_diff"]:
                    col["max_abs_diff"] = d
                    col["signed_at_max"] = a - b
    return out


def json_leaves(obj, path=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from json_leaves(v, f"{path}/{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from json_leaves(v, f"{path}[{i}]")
    else:
        yield path, obj


def diff_json(new, ref):
    ln, lr = dict(json_leaves(new)), dict(json_leaves(ref))
    changed = []
    for p in sorted(set(ln) | set(lr)):
        a, b = ln.get(p, "<missing>"), lr.get(p, "<missing>")
        if a == b or (isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b)):
            continue
        x, y = as_num(a), as_num(b)
        d = abs(x - y) if x is not None and y is not None and math.isfinite(x) and math.isfinite(y) else None
        changed.append(dict(path=p, archived=b, avg_rank=a, abs_diff=d))
    return dict(equal=not changed, n_changed=len(changed), changed=changed,
                max_abs_diff=max((c["abs_diff"] for c in changed if c["abs_diff"] is not None), default=0.0))


def run_child(mode, mod_dir, mod_name, argv, stdout_path, cwd=None, prefix=()):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    env.setdefault("OMP_NUM_THREADS", "8")
    cmd = list(prefix) + [sys.executable, "-c", RUNNER, mode, str(mod_dir), mod_name, str(A)] + list(argv)
    with open(stdout_path, "w") as fh:
        subprocess.run(cmd, stdout=fh, stderr=subprocess.PIPE, cwd=cwd, env=env, check=True, text=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-a2", action="store_true")
    ap.add_argument("--steps", default=",".join(STEPS))
    args = ap.parse_args()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    report = dict(description="archived aggregate scripts re-run with an average-rank Spearman (avg) and unchanged "
                              "(orig); both compared with the archived outputs", steps={})
    ok = True
    for name in [s for s in args.steps.split(",") if s]:
        mod, argv_fn, ref_dir = STEPS[name]
        rec = {}
        for mode in ("orig", "avg"):
            d = out / mode / name
            d.mkdir(parents=True, exist_ok=True)
            run_child(mode, A, mod, argv_fn(str(d / "aggregate.json")), d / "aggregate.md")
            new_md = (d / "aggregate.md").read_text()
            ref_md = (ref_dir / "aggregate.md").read_text()
            new_js = json.loads((d / "aggregate.json").read_text())
            ref_js = json.loads((ref_dir / "aggregate.json").read_text())
            md = diff_md(new_md, ref_md)
            js = diff_json(new_js, ref_js)
            rec[mode] = dict(md_identical=md["identical"], md_layout_same=md["layout_same"], json_equal=js["equal"],
                             json_n_changed=js["n_changed"], json_max_abs_diff=js["max_abs_diff"])
            if mode == "avg":
                rec["avg"]["md_columns_changed"] = md["columns"]
                rec["avg"]["md_changed_cells"] = md["changed_cells"]
        if not (rec["orig"]["md_identical"] and rec["orig"]["json_equal"]):
            ok = False
        report["steps"][name] = rec
        print(f"{name}: orig md_identical={rec['orig']['md_identical']} json_equal={rec['orig']['json_equal']}; "
              f"avg md_identical={rec['avg']['md_identical']} changed_cells={len(rec['avg']['md_changed_cells'])} "
              f"json_max_abs_diff={rec['avg']['json_max_abs_diff']:.4g}", flush=True)
    if not args.skip_a2:
        rec = {}
        with tempfile.TemporaryDirectory(prefix="s07_compat_") as tree:
            for mode in ("orig", "avg"):
                d = out / mode / "a2"
                d.mkdir(parents=True, exist_ok=True)
                run_child(mode, "claude.private/code/diag", "a2_analyze",
                          ["--rows", "claude.private/results/diag/A2_rows.npz", "--out", str(d / "A2_decomposition.json")],
                          d / "stdout.txt", prefix=[str(REPO / "code" / "tools" / "compat_layout.sh"), tree, "--"])
                new_js = json.loads((d / "A2_decomposition.json").read_text())
                ref_js = json.loads((RES / "diag" / "A2_decomposition.json").read_text())
                # a2_analyze.py records its --rows path verbatim (repro_checks.py a2 ignores it too)
                new_js["source"].pop("rows_file", None)
                ref_js["source"].pop("rows_file", None)
                js = diff_json(new_js, ref_js)
                rec[mode] = dict(json_equal=js["equal"], json_n_changed=js["n_changed"], json_max_abs_diff=js["max_abs_diff"])
                if mode == "avg":
                    rec["avg"]["changed"] = js["changed"]
        # orig must equal the archived A2 JSON except source.rows_file (the rule of repro_checks.py a2)
        if not rec["orig"]["json_equal"]:
            ok = False
        report["steps"]["a2"] = rec
        print(f"a2: orig json_equal={rec['orig']['json_equal']}; avg changed={rec['avg']['json_n_changed']} "
              f"max={rec['avg']['json_max_abs_diff']:.4g}", flush=True)
    # headline: the largest change per step (numeric md cells; a2 JSON leaves)
    head = {}
    for name, rec in report["steps"].items():
        if name == "a2":
            ch = [c for c in rec["avg"]["changed"] if c["abs_diff"] is not None]
            best = max(ch, key=lambda c: c["abs_diff"], default=None)
            head[name] = dict(max_abs_diff=best["abs_diff"] if best else 0.0, where=best["path"] if best else None,
                              n_changed=rec["avg"]["json_n_changed"])
        else:
            cols = rec["avg"]["md_columns_changed"]
            best = max(cols.items(), key=lambda kv: kv[1]["max_abs_diff"], default=None)
            head[name] = dict(md_identical=rec["avg"]["md_identical"], n_cells_changed=len(rec["avg"]["md_changed_cells"]),
                              max_abs_diff=best[1]["max_abs_diff"] if best else 0.0,
                              signed_at_max=best[1]["signed_at_max"] if best else None,
                              where=best[0] if best else None)
    report["headline"] = head
    report["orig_reproduces_archive"] = ok
    (out / "ties_recheck.json").write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    md = ["# Spearman with average ranks: effect on the archived aggregates", "",
          "orig = archived script unchanged; avg = its `spearman` replaced by average ranks. Differences are avg - archived.", "",
          f"orig reproduces every archived output: {ok}", "",
          "| step | avg output identical | cells / leaves changed | max |change| | where |", "|---|---|---|---|---|"]
    for name, h in head.items():
        ident = h.get("md_identical", report["steps"][name]["avg"]["json_equal"])
        n = h.get("n_cells_changed", h.get("n_changed"))
        md.append(f"| {name} | {ident} | {n} | {h['max_abs_diff']:.3f} | {h['where']} |")
    md += ["", "## Changed columns (md tables)", "", "| step | table :: column | cells changed | max |change| | signed at max |",
           "|---|---|---|---|---|"]
    for name, rec in report["steps"].items():
        if name == "a2":
            continue
        for col, c in sorted(rec["avg"]["md_columns_changed"].items(), key=lambda kv: -kv[1]["max_abs_diff"]):
            sm = f"{c['signed_at_max']:+.3f}" if c["signed_at_max"] is not None else "-"
            md.append(f"| {name} | {col} | {c['n_changed']} | {c['max_abs_diff']:.3f} | {sm} |")
    if "a2" in report["steps"]:
        md += ["", "## a2_analyze (JSON leaves)", ""]
        for c in report["steps"]["a2"]["avg"]["changed"]:
            md.append(f"- `{c['path']}`: {c['archived']} -> {c['avg_rank']}")
    (out / "ties_recheck.md").write_text("\n".join(md) + "\n")
    print(json.dumps(head, indent=1, ensure_ascii=False))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
