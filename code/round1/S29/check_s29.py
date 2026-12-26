#!/usr/bin/env python3
"""Round-1 step S29: checks for the four figures whose in-figure titles and panels S29 changed.

  fig_layers (make_figures.py)               (b) title, (c) title + S11 anchor-mass marks
  fig_gating (make_figures.py)               (a)/(b) titles, (b) extra 'global r=8 P2 summary' bar
  fig_app_r_sweep (make_appendix_figures.py) (a)/(b) titles
  fig_app_block_stability (same)             both panels redrawn by row offset from the anchor (S13 data)

The script imports the two figure scripts, intercepts their save() so that nothing is written,
builds the four figures in memory and checks:

  titles      every set_title string of the four figures equals the S29 specification
  forbidden   no visible figure text (titles, labels, ticks, legends, notes) and no caption body of
              the four figures contains a phrase retired by the review (case-insensitive)
  overlap     no two visible text boxes of a figure overlap after drawing (titles do not run into
              panel letters, neighbouring titles, axis labels or tick labels)
  data        every plotted value equals its source: b2 aggregate (energy bars), S11 median_M
              (mass marks), b0 direction/gate tables (fig_gating), paper_numbers (r sweep),
              S13 segment_table (block panels; exact float equality); the block panels and the
              App D caption numbers are also recomputed independently from the per-row b1 npz files
  claims      the data statements the new titles make hold on the plotted data
  baseline    (only with --baseline DIR) relative to the figure files present when S29 started,
              exactly these four figures changed: the other PNGs are byte-identical and the other
              PDFs identical except /CreationDate

Usage:  python3 code/round1/S29/check_s29.py --out DIR [--repo REPO] [--figdir DIR] [--baseline DIR]
Writes DIR/checks.json and DIR/checks.md; exit status 0 iff every check passes.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import glob
import hashlib
import importlib.util
import itertools
import json
import os
import re
import subprocess

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_DEFAULT = os.path.normpath(os.path.join(HERE, "..", "..", ".."))

CHANGED = ("fig_layers", "fig_gating", "fig_app_r_sweep", "fig_app_block_stability")
UNCHANGED = ("fig_e2e", "fig_app_layer_depth", "fig_app_remainder_decomposition", "fig_app_e2e_tasks")

TITLES = {  # figure stem -> set_title strings in panel order (S29 spec, review2 revision)
    "fig_layers": ["Few-direction and few-key\nerrors rise with ESS",
                   "Top-1/128 basis: diagnostic error\nclose to the full-history basis",
                   "Direction energy carried\nby the top keys"],
    "fig_gating": ["Keeping one mean state for the rest beats\ndropping it at every exact-set size",
                   "Better directions pay off mainly when\nthe exponential is taken exactly"],
    "fig_app_r_sweep": ["Directions improve with $r$,\n$P_2$ improves little",
                        "Rows with error $\\leq$.03 grow for the\ndiagnostic, slowly under $P_2$"],
    "fig_app_block_stability": ["Within-block error by distance\nfrom the anchor",
                                "Overlap of anchor and per-query\ntop-$m$ sets falls with distance"],
}
FORBIDDEN = ["matches the full", "nearly matches", "shared keys", "does not grow", "stability",
             "isolate shared background", "pay off only", "stays flat", "stagnat", "every budget"]
CAPTION_FILES = {"fig_layers": "tex/mechanism.tex", "fig_gating": "tex/paradox.tex",
                 "fig_app_r_sweep": "tex/appendix.tex", "fig_app_block_stability": "tex/appendix.tex"}
SEGMENTS = ((0, 1), (1, 8), (8, 16), (16, 24), (24, 32), (32, 64), (64, 96), (96, 128), (128, 192), (192, 256))
MODELS = ("llama", "qwen")


def seglabel(s, e):
    return "%d" % s if e - s == 1 else "%d-%d" % (s, e - 1)


# ----------------------------------------------------------------------------------------------- figures
def import_script(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_figures(figdir):
    """Run the four figure functions with save() intercepted; return {stem: Figure}, modules."""
    main = import_script(os.path.join(figdir, "make_figures.py"), "s29_make_figures")
    app = import_script(os.path.join(figdir, "make_appendix_figures.py"), "s29_make_appendix_figures")
    figs = {}
    for mod in (main, app):
        mod.save = lambda fig, stem: figs.__setitem__(stem, fig)
    main.fig_layers()
    main.fig_gating()
    app.fig_app_r_sweep()
    app.fig_app_block_stability()
    for f in figs.values():
        f.canvas.draw()
    return figs, main, app


def visible_texts(fig):
    import matplotlib.text as mtext
    out = []
    for t in fig.findobj(mtext.Text):
        if not t.get_visible() or not t.get_text().strip():
            continue
        # tick labels outside the view limits are not drawn
        ax = t.axes
        out.append(t)
    return out


def title_strings(fig):
    axes = [a for a in fig.axes if a.get_title(loc="left")]
    axes.sort(key=lambda a: a.get_position().x0)
    return [a.get_title(loc="left") for a in axes]


def text_overlaps(fig):
    r = fig.canvas.get_renderer()
    texts = []
    for t in visible_texts(fig):
        bb = t.get_window_extent(r)
        if bb.width <= 0 or bb.height <= 0:
            continue
        texts.append((t.get_text(), bb))
    bad = []
    for (s1, b1), (s2, b2) in itertools.combinations(texts, 2):
        if b1.overlaps(b2):
            ix = min(b1.x1, b2.x1) - max(b1.x0, b2.x0)
            iy = min(b1.y1, b2.y1) - max(b1.y0, b2.y0)
            if ix > 0.5 and iy > 0.5:  # ignore touching boxes (sub-pixel)
                bad.append(dict(a=s1, b=s2, overlap_px=[round(ix, 1), round(iy, 1)]))
    return bad


# ----------------------------------------------------------------------------------------------- captions
def caption_of(tex, stem):
    i = tex.index("figures/%s.pdf" % stem)
    j = tex.index("\\caption{", i) + len("\\caption{")
    depth, k = 1, j
    while depth:
        c = tex[k]
        if c == "{" and tex[k - 1] != "\\":
            depth += 1
        elif c == "}" and tex[k - 1] != "\\":
            depth -= 1
        k += 1
    body = tex[j:k - 1]
    return re.sub(r"\\label\{[^}]*\}", "", body)


def find_forbidden(text):
    low = text.lower()
    return [w for w in FORBIDDEN if w in low]


# ----------------------------------------------------------------------------------------------- data
def load(repo, rel):
    with open(os.path.join(repo, "results", rel)) as fh:
        return json.load(fh)


def bar_heights(ax):
    import matplotlib.patches as mp
    return [p.get_height() for p in ax.patches if isinstance(p, mp.Rectangle) and p.get_width() > 0
            and p.get_height() > 0]


def check_layers(repo, fig):
    b2 = load(repo, "b2/aggregate.json")
    s11 = load(repo, "round1/S11/null_energy_mass.json")
    ax = sorted(fig.axes, key=lambda a: a.get_position().x0)[2]
    cols = {"1/128": 7, "1/64": 8, "1/16": 9}
    fr = ["1/128", "1/64", "1/16"]
    energy = {m: [float([r for r in b2["restricted_basis"] if r[0] == m][0][cols[f]]) for f in fr] for m in MODELS}
    mass = {m: [float(s11["models"][m]["summary"][f]["median_M"]) for f in fr] for m in MODELS}
    s11E = {m: [float(s11["models"][m]["summary"][f]["median_E"]) for f in fr] for m in MODELS}
    bars = bar_heights(ax)
    marks = []
    for coll in ax.collections:  # hlines -> LineCollection
        for seg in coll.get_segments():
            marks.append(float(seg[0][1]))
    ok_bars = bars == energy["llama"] + energy["qwen"]
    ok_marks = marks == mass["llama"] + mass["qwen"]
    e_below_m = all(e < mm for m in MODELS for e, mm in zip(energy[m], mass[m]))
    e_matches_s11 = all(abs(e - s) < 5e-4 for m in MODELS for e, s in zip(energy[m], s11E[m]))
    return dict(energy_bars=energy, mass_marks=mass, bars_equal_b2=ok_bars, marks_equal_s11_median_M=ok_marks,
                b2_bars_equal_s11_median_E_to_3dp=e_matches_s11, median_energy_below_median_mass_all_budgets=e_below_m,
                ok=bool(ok_bars and ok_marks and e_matches_s11 and e_below_m))


def check_gating(repo, fig):
    b0 = load(repo, "b0/aggregate.json")
    axa, axb = sorted(fig.axes, key=lambda a: a.get_position().x0)
    want = [("anchor_only", 0, "-"), ("global", 8, "exactexp"), ("local", 8, "exactexp"),
            ("global", 8, "p2"), ("local", 8, "p2")]
    ref = {m: [float([r for r in b0["direction_table"] if r[0] == m and r[1] == b and r[2] == rr and r[3] == im][0][4])
               for b, rr, im in want] for m in MODELS}
    bars = bar_heights(axb)
    ok_b = bars == ref["llama"] + ref["qwen"]
    gain = {m: dict(exact=ref[m][1] - ref[m][2], p2=ref[m][3] - ref[m][4]) for m in MODELS}
    mainly_exact = all(gain[m]["exact"] > gain[m]["p2"] >= 0 for m in MODELS)
    gate = {}
    for m in MODELS:
        g = {}
        for approx in ("anchor_only", "drop"):
            rec = [r for r in b0["gate_table"] if r[0] == m and r[1] == "anchor_mass" and r[2] == approx][0]
            g[approx] = [float(c.split("/")[0]) for c in rec[3:9]]
        gate[m] = g
    mean_beats_drop = all(a < d for m in MODELS for a, d in zip(gate[m]["anchor_only"], gate[m]["drop"]))
    # the plotted lines of panel (a) are the gate_table values
    ys = sorted(tuple(np.round(l.get_ydata(), 10)) for l in axa.lines if len(l.get_ydata()) == 6)
    exp_lines = []
    for m in MODELS:
        for approx in ("drop", "anchor_only", "local8_exactexp"):
            rec = [r for r in b0["gate_table"] if r[0] == m and r[1] == "anchor_mass" and r[2] == approx][0]
            exp_lines.append(tuple(np.round([float(c.split("/")[0]) for c in rec[3:9]], 10)))
    ok_a = ys == sorted(exp_lines)
    return dict(panel_b_bars=ref, panel_b_bars_equal_b0=ok_b, global_to_local_gain=gain,
                gain_larger_under_exact_exponential=mainly_exact, panel_a_lines_equal_b0=ok_a,
                zero_order_beats_drop_at_all_6_sizes=mean_beats_drop,
                ok=bool(ok_b and mainly_exact and ok_a and mean_beats_drop))


def check_r_sweep(repo, fig):
    rows = load(repo, "paper_numbers.json")["b0_direction"]
    dims = [1, 2, 4, 8, 16]
    g = lambda m, b, im, col: [float([r for r in rows if r[0] == m and r[1] == b and r[2] == d and r[3] == im][0][col])
                               for d in dims]
    out = {}
    ok = True
    for m in MODELS:
        ex_err, p2_err = g(m, "local", "exactexp", 4), g(m, "local", "p2", 4)
        ex_le, p2_le = g(m, "local", "exactexp", 6), g(m, "local", "p2", 6)
        d = dict(diag_err_r1_r16=[ex_err[0], ex_err[-1]], p2_err_r1_r16=[p2_err[0], p2_err[-1]],
                 diag_rows_le03_r1_r16=[ex_le[0], ex_le[-1]], p2_rows_le03_r1_r16=[p2_le[0], p2_le[-1]],
                 diag_err_decreasing=all(a > b for a, b in zip(ex_err, ex_err[1:])),
                 p2_err_gain_below_quarter_of_diag_gain=(p2_err[0] - p2_err[-1]) < 0.25 * (ex_err[0] - ex_err[-1]),
                 diag_rows_increasing=all(a < b for a, b in zip(ex_le, ex_le[1:])),
                 p2_rows_nondecreasing=all(a <= b for a, b in zip(p2_le, p2_le[1:])),
                 p2_rows_gain_below_quarter_of_diag_gain=(p2_le[-1] - p2_le[0]) < 0.25 * (ex_le[-1] - ex_le[0]))
        d["ok"] = all(v for k, v in d.items() if isinstance(v, bool))
        ok &= d["ok"]
        out[m] = d
    out["ok"] = bool(ok)
    return out


def recompute_b1(repo):
    """Independent task-equal segment means straight from results/pod_results/b1/<model>/*.L256.npz."""
    keys = ("err.first.f0.015625.anchor_only", "err.first.f0.015625.drop", "err.own.f0.015625.drop",
            "vec.first.f0.007812.overlap_with_own")
    res = {}
    for m in MODELS:
        paths = sorted(glob.glob(os.path.join(repo, "results", "pod_results", "b1", m, "*.L256.npz")))
        per_task = {}
        for p in paths:
            task = os.path.basename(p).split(".")[1].rsplit("_", 1)[0]
            with np.load(p) as z:
                row = {k: np.asarray(z[k], dtype=np.float64) for k in keys}
            per_task.setdefault(task, []).append(row)
        seg = {}
        for k in keys:
            tmeans = []
            for task, rows in sorted(per_task.items()):
                arr = np.stack([r[k] for r in rows])  # (units, 256)
                tmeans.append([arr[:, s:e].mean() for s, e in SEGMENTS])
            seg[k] = np.mean(np.array(tmeans), axis=0)
        res[m] = dict(n_blocks=len(paths), tasks=sorted(per_task), seg=seg)
    return res


def check_block(repo, fig, app):
    s13 = load(repo, "round1/S13/stage1_rows.json")
    # panels: 4 axes; sort by x: [a0, a, b0, b]
    axes = sorted(fig.axes, key=lambda a: a.get_position().x0)
    panels = {"a": axes[0:2], "b": axes[2:4]}
    series = app.BLOCK_OFFSET_SERIES
    ok_plot = True
    detail = {}
    for pn, (ax0, ax) in panels.items():
        lines = [l for l in ax.lines if len(l.get_ydata()) == len(SEGMENTS) - 1]
        row0 = [c.lines[0] for c in ax0.containers]  # errorbar containers: data line first
        exp_lines, exp_row0 = [], []
        for m in MODELS:
            for key, *_ in series[pn]:
                tab = s13["models"][m]["segment_table"][key]
                assert [t["rows"] for t in tab] == [seglabel(s, e) for s, e in SEGMENTS]
                exp_row0.append(tab[0]["mean"])
                exp_lines.append([t["mean"] for t in tab[1:]])
        got_lines = [list(map(float, l.get_ydata())) for l in lines]
        got_row0 = [float(l.get_ydata()[0]) for l in row0]
        ok = got_lines == exp_lines and got_row0 == exp_row0
        # row 0 is not on the row axis: the row axis starts at 1
        ok &= min(min(l.get_xdata()) for l in lines) >= 1.0
        detail[pn] = dict(lines_equal_S13_segment_means=got_lines == exp_lines,
                          row0_points_equal_S13=got_row0 == exp_row0, n_lines=len(lines), n_row0=len(row0))
        ok_plot &= ok
    # independent recomputation from npz
    ind = recompute_b1(repo)
    maxdiff = 0.0
    for m in MODELS:
        for k, v in ind[m]["seg"].items():
            ref = np.array([t["mean"] for t in s13["models"][m]["segment_table"][k]])
            maxdiff = max(maxdiff, float(np.abs(v - ref).max()))
    # App D caption numbers
    cap = {}
    for m in MODELS:
        seg = ind[m]["seg"]
        fd, od = seg["err.first.f0.015625.drop"], seg["err.own.f0.015625.drop"]
        ov = seg["vec.first.f0.007812.overlap_with_own"]
        cap[m] = dict(ratio_1_7="%.2f" % (fd[1] / od[1]), ratio_8_15="%.2f" % (fd[2] / od[2]),
                      ratio_192_255="%.2f" % (fd[9] / od[9]),
                      own_drop_change_1_7_to_192_255="%.0f%%" % (100 * (od[9] / od[1] - 1)),
                      first_drop_change_1_7_to_192_255="%.0f%%" % (100 * (fd[9] / fd[1] - 1)),
                      overlap_1_7="%.2f" % ov[1], overlap_192_255="%.2f" % ov[9], overlap_row0="%.3f" % ov[0],
                      anchor_only_row0="%.1e" % seg["err.first.f0.015625.anchor_only"][0],
                      drop_row0_first_minus_own="%.1e" % (fd[0] - od[0]), n_blocks=ind[m]["n_blocks"])
    expect = dict(llama=dict(ratio_1_7="1.44", ratio_8_15="1.57", ratio_192_255="1.57",
                             own_drop_change_1_7_to_192_255="-31%", overlap_1_7="0.51", overlap_192_255="0.17"),
                  qwen=dict(ratio_1_7="1.62", ratio_8_15="1.69", ratio_192_255="1.71",
                            own_drop_change_1_7_to_192_255="-40%", overlap_1_7="0.52", overlap_192_255="0.23"))
    ok_cap = all(cap[m][k] == v for m in MODELS for k, v in expect[m].items())
    ok_cap &= cap["llama"]["n_blocks"] + cap["qwen"]["n_blocks"] == 2560
    ok_cap &= all(cap[m]["first_drop_change_1_7_to_192_255"].startswith("-") for m in MODELS)
    return dict(plot=detail, plot_equals_S13=bool(ok_plot), independent_npz_vs_S13_maxabs=maxdiff,
                caption_numbers=cap, caption_numbers_expected=expect, caption_numbers_ok=bool(ok_cap),
                ok=bool(ok_plot and maxdiff < 1e-12 and ok_cap))


# ----------------------------------------------------------------------------------------------- baseline
def sha(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def check_baseline(repo, figdir, base):
    tool = os.path.join(repo, "code", "tools", "repro_checks.py")
    out, ok = {}, True
    for stem in CHANGED + UNCHANGED:
        d = {}
        for ext in ("png", "pdf"):
            new, old = os.path.join(figdir, "%s.%s" % (stem, ext)), os.path.join(base, "%s.%s" % (stem, ext))
            d[ext + "_bytes_identical"] = sha(new) == sha(old)
            if ext == "pdf":
                r = subprocess.run([sys.executable, tool, "pdfdate", new, old], capture_output=True, text=True)
                d["pdf_identical_except_creationdate"] = r.returncode == 0
        d["changed"] = not d["png_bytes_identical"] or not d["pdf_identical_except_creationdate"]
        want_changed = stem in CHANGED
        d["as_expected"] = d["changed"] == want_changed and (want_changed or d["png_bytes_identical"])
        ok &= d["as_expected"]
        out[stem] = d
    others = sorted(os.path.basename(p) for p in glob.glob(os.path.join(figdir, "fig_*.*"))
                    if os.path.splitext(os.path.basename(p))[0] not in CHANGED + UNCHANGED)
    out["unexpected_files"] = others
    out["ok"] = bool(ok and not others)
    return out


# ----------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=REPO_DEFAULT)
    ap.add_argument("--figdir", default=None, help="directory holding the scripts and fig_* files (default REPO/figures)")
    ap.add_argument("--baseline", default=None, help="directory with the fig_* files as they were when S29 started")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    repo = os.path.abspath(a.repo)
    figdir = os.path.abspath(a.figdir or os.path.join(repo, "figures"))
    os.makedirs(a.out, exist_ok=True)
    os.environ.setdefault("OMP_NUM_THREADS", "4")

    figs, main_mod, app_mod = build_figures(figdir)
    res = {"step": "S29", "repo": repo, "figdir": figdir}

    # titles
    tcheck = {}
    for stem in CHANGED:
        got = title_strings(figs[stem])
        tcheck[stem] = dict(got=got, expected=TITLES[stem], ok=got == TITLES[stem])
    res["titles"] = tcheck

    # forbidden phrases in visible figure text and captions
    fcheck = {}
    for stem in CHANGED:
        txt = [t.get_text() for t in visible_texts(figs[stem])]
        with open(os.path.join(repo, CAPTION_FILES[stem])) as fh:
            cap = caption_of(fh.read(), stem)
        hits_fig = sorted({w for t in txt for w in find_forbidden(t)})
        hits_cap = find_forbidden(cap)
        fcheck[stem] = dict(figure_text_hits=hits_fig, caption_hits=hits_cap, n_figure_texts=len(txt),
                            caption_chars=len(cap), ok=not hits_fig and not hits_cap)
    res["forbidden"] = dict(phrases=FORBIDDEN, per_figure=fcheck)

    # overlaps
    res["overlap"] = {stem: dict(overlaps=text_overlaps(figs[stem])) for stem in CHANGED}
    for stem in CHANGED:
        res["overlap"][stem]["ok"] = not res["overlap"][stem]["overlaps"]

    # data
    res["data"] = dict(fig_layers=check_layers(repo, figs["fig_layers"]),
                       fig_gating=check_gating(repo, figs["fig_gating"]),
                       fig_app_r_sweep=check_r_sweep(repo, figs["fig_app_r_sweep"]),
                       fig_app_block_stability=check_block(repo, figs["fig_app_block_stability"], app_mod))

    if a.baseline:
        res["baseline"] = check_baseline(repo, figdir, os.path.abspath(a.baseline))

    verdicts = dict(titles=all(v["ok"] for v in tcheck.values()),
                    forbidden=all(v["ok"] for v in fcheck.values()),
                    overlap=all(v["ok"] for v in res["overlap"].values()),
                    data=all(v["ok"] for v in res["data"].values()))
    if a.baseline:
        verdicts["baseline"] = res["baseline"]["ok"]
    res["verdicts"] = verdicts
    res["pass"] = all(verdicts.values())

    def _conv(o):
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))

    with open(os.path.join(a.out, "checks.json"), "w") as fh:
        json.dump(res, fh, indent=1, sort_keys=True, default=_conv)
        fh.write("\n")
    L = ["# S29 figure checks", "", "| check | result |", "|---|---|"]
    L += ["| %s | %s |" % (k, "PASS" if v else "FAIL") for k, v in verdicts.items()]
    L += ["", "Titles:", ""]
    L += ["- %s: %s" % (s, " / ".join(t.replace("\n", " ") for t in tcheck[s]["got"])) for s in CHANGED]
    L += ["", "Forbidden phrases (%s): figure-text hits %s; caption hits %s" % (
        ", ".join(FORBIDDEN), {s: fcheck[s]["figure_text_hits"] for s in CHANGED},
        {s: fcheck[s]["caption_hits"] for s in CHANGED}), ""]
    L += ["Text overlaps: %s" % {s: len(res["overlap"][s]["overlaps"]) for s in CHANGED}, ""]
    d = res["data"]
    L += ["fig_layers (c): energy bars %s; mass marks %s; median energy below median mass at all three budgets: %s" % (
        d["fig_layers"]["energy_bars"], d["fig_layers"]["mass_marks"],
        d["fig_layers"]["median_energy_below_median_mass_all_budgets"]), ""]
    L += ["fig_gating (b): bars %s; global->local gain %s" % (d["fig_gating"]["panel_b_bars"],
                                                               d["fig_gating"]["global_to_local_gain"]), ""]
    b = d["fig_app_block_stability"]
    L += ["fig_app_block_stability: plotted = S13 segment means: %s; independent npz vs S13 max|diff| %.2e; caption numbers %s" % (
        b["plot_equals_S13"], b["independent_npz_vs_S13_maxabs"], b["caption_numbers"]), ""]
    if a.baseline:
        L += ["Baseline comparison:", ""]
        L += ["- %s: png identical %s, pdf identical except /CreationDate %s, changed %s, as expected %s" % (
            s, v["png_bytes_identical"], v["pdf_identical_except_creationdate"], v["changed"], v["as_expected"])
            for s, v in res["baseline"].items() if isinstance(v, dict)]
    L += ["", "Overall: %s" % ("PASS" if res["pass"] else "FAIL")]
    with open(os.path.join(a.out, "checks.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("S29 checks: %s -> %s" % (verdicts, "PASS" if res["pass"] else "FAIL"))
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
