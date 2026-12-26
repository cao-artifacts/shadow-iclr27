#!/usr/bin/env python3
"""Round-1 step S39: regression checks for Section 5.3/5.5, App D and the new figure fig_app_shared_capture.

  1. rerun   code/round1/S39/s39_rowseg.py into DIR/rerun (with --check-tex <repo>/tex): the four outputs are
             byte-identical to results/round1/S39, every claim the text makes holds on the data (asserted by the
             script), the generated tab:app_decay block is in tex/appendix.tex and every paper string is in the tex;
  2. figure  figures/make_appendix_figures.py:fig_app_shared_capture built in memory (save intercepted): every
             plotted line and bar equals results/round1/S39/figure_data.json;
  3. wording in the paragraphs S39 owns (tex/mechanism.tex Section 5.3 and 5.5, tex/appendix.tex App D, the
             shared-set sentence of tex/e2e.tex): no 'stabl', 'stabil', 'invariant' or 'does not grow' once
             \\label/\\cref/\\ref keys, figure file names and 'prefix-invariant' are removed, and no unscoped
             'shared set' / 'shared keys' (the only 'block-shared' allowed is the negated criterion of App D).

Usage: python3 code/round1/S39/check_s39.py --repo REPO --out DIR [--workers 4] [--skip-rerun]
Exit status 0 iff every check passes.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import filecmp
import importlib.util
import json
import os
import re
import subprocess

OUTPUTS = ("rowseg.json", "rowseg.md", "figure_data.json", "tab_app_decay.tex")
BANNED = re.compile(r"stabl|stabil|invariant|does not grow", re.I)
SHARED = re.compile(r"shared (set|keys|exact)|block-shared", re.I)


def owned_text(repo):
    mech = open(os.path.join(repo, "tex", "mechanism.tex")).read()
    app = open(os.path.join(repo, "tex", "appendix.tex")).read()
    e2e = open(os.path.join(repo, "tex", "e2e.tex")).read()
    i = mech.index("\\subsection{How far one anchor's set carries across the block}")
    j = mech.index("\\subsection{Analytical decomposition of remainder error}")
    k = mech.index("\\subsection{The mechanism and architectural implications}")
    a = app.index("\\label{app:block_stability}")
    a0 = app.rindex("\\section{", 0, a)
    b = app.index("% APPENDIX E")
    e = e2e.index("four-anchor selector belongs to that family;")
    e1 = e2e.index("\n\n", e)
    return {"mechanism 5.3": mech[i:j], "mechanism 5.5": mech[k:], "appendix D": app[a0:b], "e2e sentence": e2e[e:e1]}


def clean(t):
    t = re.sub(r"\\(label|cref|Cref|ref)\{[^}]*\}", "", t)
    t = t.replace("fig_app_block_stability", "").replace("prefix-invariant", "")
    return t


def check_wording(repo):
    hits = []
    for name, t in owned_text(repo).items():
        c = clean(t)
        for mt in BANNED.finditer(c):
            hits.append((name, c[max(0, mt.start() - 40):mt.end() + 40].replace("\n", " ")))
        for mt in SHARED.finditer(c):
            ctx = c[max(0, mt.start() - 60):mt.end() + 20].replace("\n", " ")
            if "calling the set block-shared" in ctx:
                continue
            hits.append((name, ctx))
    return hits


def check_figure(repo):
    spec = importlib.util.spec_from_file_location("s39_maf", os.path.join(repo, "figures", "make_appendix_figures.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    figs = {}
    mod.save = lambda fig, stem: figs.__setitem__(stem, fig)
    mod.fig_app_shared_capture()
    fig = figs["fig_app_shared_capture"]
    d = json.load(open(os.path.join(repo, "results", "round1", "S39", "figure_data.json")))
    axes = sorted(fig.axes, key=lambda a: (-round(a.get_position().y0, 3), a.get_position().x0))
    bad = []
    for i, m in enumerate(mod.MODELS):
        ax = axes[i]
        got = [list(map(float, l.get_ydata())) for l in ax.lines if len(l.get_ydata()) == 32]
        exp = [d[m]["capture_L32_quarter_late"][k]["mean"] for k, *_ in mod.CAPTURE_SERIES]
        if got != exp:
            bad.append(f"panel {'ab'[i]} lines differ from figure_data")
    ax = axes[2]
    heights = [float(p.get_height()) for p in ax.patches]
    exp = [x for m in mod.MODELS for x in d[m]["persistence_classes"]["sink_removed"]]
    if heights != exp:
        bad.append("panel c bars differ from figure_data")
    ax = axes[3]
    got = [list(map(float, l.get_ydata())) for l in ax.lines if len(l.get_ydata()) == 4]
    exp = [d[m]["drift_L32_N64_zo"][pos][an]["mean"] for pos, _ in mod.DRIFT_POS for m in mod.MODELS for an in ("first", "max4")]
    if got != exp:
        bad.append("panel d lines differ from figure_data")
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--skip-rerun", action="store_true")
    args = ap.parse_args()
    ok = True
    res = os.path.join(args.repo, "results", "round1", "S39")
    if not args.skip_rerun:
        rr = os.path.join(args.out, "rerun")
        os.makedirs(rr, exist_ok=True)
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        p = subprocess.run([sys.executable, os.path.join(args.repo, "code", "round1", "S39", "s39_rowseg.py"), "--repo", args.repo,
                            "--out", rr, "--workers", str(args.workers), "--check-tex", os.path.join(args.repo, "tex")],
                           capture_output=True, text=True, env=env)
        print(p.stdout.strip())
        if p.returncode != 0:
            print(p.stderr[-2000:])
            ok = False
        same = {f: filecmp.cmp(os.path.join(rr, f), os.path.join(res, f), shallow=False) for f in OUTPUTS}
        print("rerun byte-identical:", same)
        ok &= all(same.values())
    else:
        p = subprocess.run([sys.executable, os.path.join(args.repo, "code", "round1", "S39", "s39_rowseg.py"), "--repo", args.repo,
                            "--out", res, "--tex-only", "--check-tex", os.path.join(args.repo, "tex")],
                           capture_output=True, text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        print(p.stdout.strip())
        ok &= p.returncode == 0
    claims = json.load(open(os.path.join(res, "rowseg.json")))["claims"]
    print(f"claims: {sum(claims.values())}/{len(claims)} hold")
    ok &= all(claims.values())
    fb = check_figure(args.repo)
    print("figure data:", "equal to figure_data.json" if not fb else fb)
    ok &= not fb
    wh = check_wording(args.repo)
    print("wording hits in S39 paragraphs:", wh if wh else "none")
    ok &= not wh
    print("S39:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
