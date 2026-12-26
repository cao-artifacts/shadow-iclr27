"""Render fig_app_kernels (plan step S21) without touching figures/.

    python3 code/round1/S21/make_fig_app_kernels.py [--out-dir results/round1/S21] [--results-root results]
    python3 code/round1/S21/make_fig_app_kernels.py --check-existing   # acceptance (4)

The figure function lives in fig_app_kernels_func.py and is written to be appended verbatim to
figures/make_appendix_figures.py. Default mode imports that script (read-only), injects the function into its
namespace, redirects its output directory and draws fig_app_kernels.{pdf,png}.

--check-existing builds a scratch copy of figures/ (script + style/) with the function appended and
fig_app_kernels() added to __main__, runs it, and compares the five existing appendix figures it writes with the
committed ones (PNG pixel arrays must be identical; PDFs are compared after removing /CreationDate). Prints JSON and
exits 0 iff all five are unchanged. The three main-text figures come from figures/make_figures.py, which this step
does not change.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
FIG_DIR = os.path.join(REPO, "figures")
FUNC = os.path.join(HERE, "fig_app_kernels_func.py")
EXISTING = ["fig_app_r_sweep", "fig_app_layer_depth", "fig_app_block_stability", "fig_app_remainder_decomposition", "fig_app_e2e_tasks"]


def render(out_dir, results_root):
    spec = importlib.util.spec_from_file_location("make_appendix_figures", os.path.join(FIG_DIR, "make_appendix_figures.py"))
    maf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(maf)
    exec(compile(open(FUNC).read(), FUNC, "exec"), maf.__dict__)
    maf.HERE = out_dir
    maf.RESULTS = results_root
    os.makedirs(out_dir, exist_ok=True)
    maf.fig_app_kernels()


def strip_pdf(b):
    return re.sub(rb"/CreationDate \([^)]*\)", b"", b)


def check_existing():
    import numpy as np
    from matplotlib.image import imread
    tmp = tempfile.mkdtemp(prefix="s21_figcheck_", dir=os.environ.get("S21_SCRATCH", None))
    fig_copy = os.path.join(tmp, "figures")
    os.makedirs(fig_copy)
    shutil.copytree(os.path.join(FIG_DIR, "style"), os.path.join(fig_copy, "style"),
                    ignore=shutil.ignore_patterns("__pycache__"))
    os.symlink(os.path.join(REPO, "results"), os.path.join(tmp, "results"))
    src = open(os.path.join(FIG_DIR, "make_appendix_figures.py")).read()
    head, sep, main = src.rpartition('if __name__ == "__main__":')
    assert sep, "no __main__ block"
    new = head + open(FUNC).read() + "\n\n" + sep + main.rstrip("\n") + "\n    fig_app_kernels()\n"
    with open(os.path.join(fig_copy, "make_appendix_figures.py"), "w") as fh:
        fh.write(new)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([sys.executable, os.path.join(fig_copy, "make_appendix_figures.py")], capture_output=True, text=True, env=env)
    res = dict(scratch=tmp, returncode=r.returncode, stdout=r.stdout[-2000:], stderr=r.stderr[-2000:], figures={})
    ok = r.returncode == 0
    for stem in EXISTING:
        a = imread(os.path.join(FIG_DIR, stem + ".png"))
        b = imread(os.path.join(fig_copy, stem + ".png"))
        png_same = a.shape == b.shape and bool(np.array_equal(a, b))
        pdf_same = strip_pdf(open(os.path.join(FIG_DIR, stem + ".pdf"), "rb").read()) == strip_pdf(open(os.path.join(fig_copy, stem + ".pdf"), "rb").read())
        res["figures"][stem] = dict(png_pixels_identical=png_same, pdf_identical_without_creationdate=pdf_same)
        ok &= png_same
    res["new_figure_written"] = os.path.exists(os.path.join(fig_copy, "fig_app_kernels.pdf"))
    ok &= res["new_figure_written"]
    res["all_existing_unchanged"] = bool(ok)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=os.path.join(REPO, "results", "round1", "S21"))
    ap.add_argument("--results-root", default=os.path.join(REPO, "results"))
    ap.add_argument("--check-existing", action="store_true")
    args = ap.parse_args()
    if args.check_existing:
        res = check_existing()
        print(json.dumps(res, indent=1))
        sys.exit(0 if res["all_existing_unchanged"] else 1)
    render(args.out_dir, args.results_root)
