"""S01 acceptance (b), (e), (f), (j), (k), (l): wording greps with the review2 whitelist, style checks on
the text the revisions added, the three DIRECT sentences, bib keys, and the LaTeX build log.

  (e)/(j) banned patterns in tex/: every hit must be on the whitelist (App A 'floor' of the eigenvalue
          floor, 3 hits; 'upper bound only' after prop:weighted; e2e 'prefix-invariant').
  (f)     text added since docs/archive/pre_review1_tex (whitespace-insensitive token diff) contains no
          '---', an em dash, 'delve' or 'leverag'.
  (l)     the beta-scale sentence, the App H block-length sentence and the e2e input-length disclosure
          are in tex/; 'Total MACs' no longer occurs.
  (b)/(k) every \\cite key exists in bib/references.bib; build/main.log (from `make`) has no undefined
          or multiply defined reference/citation and no LaTeX error; page count from pdfinfo; the page
          on which the References heading starts (the body ends before it) from pdftotext.
Writes results/round1/S01/lint.json; exit 1 if any check fails. Run `make` in the repo root first.
"""
import json, os, re, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from s01lib import REPO, OUT, FILES, token_changes

BANNED = [r"refut", r"inescapable", r"invariant", r"lockstep", r"near-exact", r"upper bound", r"floor",
          r"what they allow", r"isolates their respective", r"Total MACs", r"require full QK",
          r"individual contributions"]
WHITELIST = [  # (file, regex that the hit's surrounding text must match, expected count)
    ("appendix", r"floor", 3, "App A eigenvalue floor of R (lambda_0)"),
    ("appendix", r"upper bound only", 1, "after prop:weighted"),
    ("e2e", r"prefix-invariant", 1, "e2e look-ahead paragraph"),
]
STYLE = [r"---", "\u2014", r"(?i)delve", r"(?i)leverag"]
SENTENCES = {
    "beta_scale": ("appendix", "Our code diagonalizes $\\beta J = \\beta^2 R C R$; the eigenvectors and energy "
                               "shares are unchanged, while the stored eigenvalues and traces are $\\beta$ times "
                               "those of $J$."),
    "appH_block_length": ("appendix", "every window is a complete block of $L$ queries ($L = 32$ except in the "
                                      "block-length sweep of \\cref{app:block_stability})"),
    "appH_input_lengths": ("appendix", "The 120 synthetic end-to-end inputs (NIAH, FWE, VT) have exactly "
                                       "$16{,}384$ tokens"),
    "appG_label": ("appendix", "MACs of the listed products for the block:"),
}


def norm(s):
    return " ".join(s.split())


def main():
    tex = {f: open(os.path.join(REPO, "tex", f + ".tex")).read() for f in FILES}
    res = {"banned": [], "style": [], "sentences": {}, "bib": {}, "build": {}}
    ok = True
    # (e)/(j)
    counts = {}
    for f, t in tex.items():
        for pat in BANNED:
            for m in re.finditer(pat, t, re.I):
                line = t.count("\n", 0, m.start()) + 1
                ctx = t[max(0, m.start() - 40):m.end() + 40].replace("\n", " ")
                wl = None
                for wf, wre, _, why in WHITELIST:
                    if wf == f and re.search(wre, t[max(0, m.start() - 10):m.end() + 20], re.I):
                        wl = why
                        counts[(wf, wre)] = counts.get((wf, wre), 0) + 1
                res["banned"].append(dict(file=f, line=line, pattern=pat, ctx=ctx, whitelisted=wl))
                ok &= wl is not None
    res["whitelist_counts"] = {"%s:%s" % k: v for k, v in counts.items()}
    for wf, wre, n, _ in WHITELIST:
        ok &= counts.get((wf, wre), 0) == n
    # (f)
    for f in FILES:
        old = open(os.path.join(REPO, "docs/archive/pre_review1_tex", f + ".tex")).read()
        for c in token_changes(old, tex[f]):
            for pat in STYLE:
                if c["new"] and re.search(pat, c["new"]):
                    res["style"].append(dict(file=f, line=c["line_new"], pattern=pat, new=c["new"][:200]))
                    ok = False
    # (l)
    for k, (f, s) in SENTENCES.items():
        res["sentences"][k] = norm(s) in norm(tex[f])
        ok &= res["sentences"][k]
    res["sentences"]["no_Total_MACs"] = all("Total MACs" not in t for t in tex.values())
    ok &= res["sentences"]["no_Total_MACs"]
    # (b) bib keys
    bib = open(os.path.join(REPO, "bib/references.bib")).read()
    keys = set(re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", bib))
    cited = set()
    for t in list(tex.values()) + [open(os.path.join(REPO, "main.tex")).read()]:
        for m in re.finditer(r"\\cite[pt]?\*?(?:\[[^\]]*\])*\{([^}]*)\}", t):
            cited |= {k.strip() for k in m.group(1).split(",") if k.strip()}
    missing = sorted(cited - keys)
    res["bib"] = dict(n_cited=len(cited), missing=missing)
    ok &= not missing
    # (b)/(k) build
    log_p = os.path.join(REPO, "build/main.log")
    pdf_p = os.path.join(REPO, "build/main.pdf")
    log = open(log_p, errors="replace").read()
    und = re.findall(r"(?:Reference|Citation) `[^']*' on page \d+ undefined", log)
    mult = re.findall(r"multiply[- ]defined", log, re.I)
    errs = re.findall(r"^! .*", log, re.M)
    info = subprocess.run(["pdfinfo", pdf_p], capture_output=True, text=True).stdout
    pages = int(re.search(r"Pages:\s+(\d+)", info).group(1))
    ref_page = concl_page = ref_frac = None
    for p in range(1, pages + 1):
        txt = subprocess.run(["pdftotext", "-f", str(p), "-l", str(p), pdf_p, "-"],
                             capture_output=True, text=True).stdout
        lines = [l for l in txt.splitlines() if l.strip() and not re.fullmatch(r"\s*\d+\s*", l)]
        if concl_page is None and any(re.fullmatch(r"\s*(\d+\s+)?C\s?ONCLUSION\s*", l) for l in lines):
            concl_page = p
        hit = [i for i, l in enumerate(lines) if re.fullmatch(r"\s*R\s?EFERENCES\s*", l)]
        if ref_page is None and hit:
            ref_page, ref_frac = p, round(hit[0] / max(1, len(lines)), 2)
    alltxt = subprocess.run(["pdftotext", pdf_p, "-"], capture_output=True, text=True).stdout
    res["build"] = dict(pages=pages, conclusion_page=concl_page, references_page=ref_page,
                        body_pages_approx=(ref_page - 1 + ref_frac) if ref_page else None,
                        undefined=len(und), multiply_defined=len(mult), latex_errors=errs[:5],
                        qq_in_pdf=alltxt.count("??"), log_mtime=os.path.getmtime(log_p),
                        tex_mtime=max(os.path.getmtime(os.path.join(REPO, "tex", f + ".tex")) for f in FILES))
    ok &= not und and not mult and not errs and res["build"]["log_mtime"] >= res["build"]["tex_mtime"]
    res["ok"] = bool(ok)
    json.dump(res, open(os.path.join(OUT, "lint.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in res.items() if k != "banned"}, ensure_ascii=False)[:1500])
    print("banned hits", len(res["banned"]), "all whitelisted", all(b["whitelisted"] for b in res["banned"]))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
