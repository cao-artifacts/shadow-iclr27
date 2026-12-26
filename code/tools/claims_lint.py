#!/usr/bin/env python3
"""claims_lint: wording lint for the manuscript (plan steps S67 and S65 share this tool).

Scans, after removing LaTeX comments and the arguments of \\label, \\ref, \\cref, \\Cref, \\eqref,
\\autoref, \\pageref, \\cite*, \\includegraphics, \\input, \\include and \\url:
  * tex/*.tex and main.tex (including \\title),
  * the string arguments of set_title, set_xlabel, set_ylabel, suptitle, text, title, xlabel and
    ylabel calls in figures/*.py (these are the in-figure titles and axis labels),
and applies four rules:
  1. words   every hit of a pattern in code/tools/claims_lint_words.txt must be exempted by the
             pattern's allow-regex or whitelisted in code/tools/claims_lint_whitelist.tsv
             (file, line, pattern, anchor, reason, ledger row; matched by file + pattern + anchor,
             the line is reported when it has drifted);
  2. dashes  no em dash (U+2014) and no '---' in scanned text; '--' and U+2013 only between the two
             ends of a range (digits, math, labels such as C1--C4), except whitelisted name pairs;
             TikZ path lines are skipped for this rule;
  3. budget  every comparative use of 'budget' ((same|equal|common|matched|fixed|given|lower|higher|
             larger|smaller) [word] budget, at (a|the|this|every) budget, state budget) names its
             unit (exact-set size m or m/N, stored numbers or states, key pairs, MACs) in the same
             or the previous sentence; every other use counts as defined when setup.tex defines the
             budget as the exact-set size m (reported as m/N);
  4. selftest regression cases (label, file name, prose) behave as specified.
Exit status 0 iff all four rules pass.  Outputs (optional): --json, --md, --budget-json.

Usage: python3 code/tools/claims_lint.py [--repo DIR] [--json F] [--md F] [--budget-json F]
                                          [--strict-lines] [--quiet]
"""
import argparse, ast, glob, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEF_REPO = os.path.abspath(os.path.join(HERE, "..", ".."))

STRIP_CMDS = ("label", "ref", "cref", "Cref", "eqref", "autoref", "pageref", "includegraphics",
              "input", "include", "url", "bibliography", "bibliographystyle")
RE_STRIP = re.compile(r"\\(?:(?:%s)|cite[a-zA-Z]*)\*?(?:\[[^\]\n]*\])*\{[^{}\n]*\}" % "|".join(STRIP_CMDS))
FIG_CALLS = {"set_title", "set_xlabel", "set_ylabel", "suptitle", "text", "title", "xlabel", "ylabel"}


def strip_comment(line):
    out, i = [], 0
    while i < len(line):
        c = line[i]
        if c == "\\" and i + 1 < len(line):
            out.append(line[i:i + 2]); i += 2; continue
        if c == "%":
            break
        out.append(c); i += 1
    return "".join(out)


def strip_args(text):
    return RE_STRIP.sub(lambda m: "\\" + re.match(r"\\([a-zA-Z]+)", m.group(0)).group(1) + "{}", text)


def load_tex_units(repo):
    """Return list of (relpath, stripped_text, line_starts, raw_lines, tikz_lines)."""
    files = sorted(glob.glob(os.path.join(repo, "tex", "*.tex"))) + [os.path.join(repo, "main.tex")]
    units = []
    for p in files:
        raw = open(p, encoding="utf-8").read().split("\n")
        stripped, tikz, in_tikz = [], set(), False
        for k, ln in enumerate(raw):
            s = strip_comment(ln)
            if "\\begin{tikzpicture}" in s:
                in_tikz = True
            if in_tikz:
                tikz.add(k + 1)
            if "\\end{tikzpicture}" in s:
                in_tikz = False
            stripped.append(strip_args(s))
        units.append((os.path.relpath(p, repo), "\n".join(stripped), raw, tikz))
    return units


def fig_strings(repo):
    """Visible strings in the figure scripts: (relpath, line, text)."""
    out = []
    for p in sorted(glob.glob(os.path.join(repo, "figures", "*.py"))):
        src = open(p, encoding="utf-8").read()
        try:
            tree = ast.parse(src)
        except SyntaxError as e:  # pragma: no cover
            out.append((os.path.relpath(p, repo), e.lineno or 0, "<<syntax error>>"))
            continue

        def strs(node):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                return [node.value]
            if isinstance(node, ast.JoinedStr):
                return ["".join(v.value if isinstance(v, ast.Constant) else " " for v in node.values)]
            if isinstance(node, ast.BinOp):
                return strs(node.left) + strs(node.right)
            if isinstance(node, ast.IfExp):
                return strs(node.body) + strs(node.orelse)
            if isinstance(node, (ast.Tuple, ast.List)):
                return [s for e in node.elts for s in strs(e)]
            return []

        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                f = node.func
                name = f.attr if isinstance(f, ast.Attribute) else (f.id if isinstance(f, ast.Name) else None)
                if name in FIG_CALLS:
                    args = node.args[2:3] if name == "text" else node.args[:1]
                    args = list(args) + [k.value for k in node.keywords if k.arg in ("s", "label", "t")]
                    for a in args:
                        for s in strs(a):
                            out.append((os.path.relpath(p, repo), a.lineno, s))
    return out


def load_words(path):
    rules, group = [], ""
    for ln in open(path, encoding="utf-8"):
        ln = ln.rstrip("\n")
        if not ln.strip() or ln.lstrip().startswith("#"):
            continue
        if ln.startswith("["):
            group = ln.strip("[] ")
            continue
        parts = [x.strip() for x in ln.split(":::")]
        pat = parts[0]
        allow = parts[1] if len(parts) > 1 and parts[1] else None
        reason = parts[2] if len(parts) > 2 else ""
        if pat.startswith("re:"):
            rx = re.compile(pat[3:], re.I)
        else:
            words = [re.escape(w) for w in pat.split()]
            lead = r"(?<![A-Za-z0-9])" if re.match(r"[A-Za-z0-9]", pat) else ""
            rx = re.compile(lead + r"\s+".join(words), re.I)
        if allow:
            allow = allow.replace(" ", r"\s+")
        rules.append(dict(pattern=pat, rx=rx, allow=re.compile(allow, re.I) if allow else None,
                          allow_src=allow, reason=reason, group=group))
    return rules


def load_whitelist(path):
    rows = []
    if not os.path.exists(path):
        return rows
    for k, ln in enumerate(open(path, encoding="utf-8")):
        if k == 0 or not ln.strip() or ln.startswith("#"):
            continue
        c = ln.rstrip("\n").split("\t")
        c += [""] * (6 - len(c))
        rows.append(dict(file=c[0], line=int(c[1]) if c[1].isdigit() else 0, pattern=c[2],
                         anchor=c[3], reason=c[4], ledger=c[5], used=0, row=k + 1))
    return rows


def lineno(text, pos):
    return text.count("\n", 0, pos) + 1


def context(text, a, b, w=60):
    s = text[max(0, a - w):min(len(text), b + w)]
    return re.sub(r"\s+", " ", s).strip()


def norm(s):
    return re.sub(r"\s+", " ", s).strip().lower()


def scan_words(sources, rules, wl, strict_lines):
    hits = []
    for rel, text, is_fig in sources:
        for r in rules:
            for m in r["rx"].finditer(text):
                a, b = m.span()
                ln = lineno(text, a) if not is_fig else is_fig
                ctx = context(text, a, b)
                h = dict(file=rel, line=ln, pattern=r["pattern"], group=r["group"], match=m.group(0),
                         context=ctx, status="violation", rule="")
                if r["allow"] is not None:
                    for am in r["allow"].finditer(text, max(0, a - 120), min(len(text), b + 120)):
                        if am.start() <= a and am.end() >= b:
                            h.update(status="exempt", rule="allow-regex: " + r["reason"])
                            break
                if h["status"] == "violation":
                    left = norm(text[max(0, a - 200):a])
                    wide = left + " " + norm(text[a:min(len(text), b + 200)])
                    center = len(left)
                    best = None
                    for w in wl:
                        if w["file"] == rel and w["pattern"] == r["pattern"] and w["anchor"]:
                            if strict_lines and w["line"] != ln:
                                continue
                            an = norm(w["anchor"])
                            for mm in re.finditer(re.escape(an), wide):
                                if mm.start() <= center + len(m.group(0)) and mm.end() >= center:
                                    dist = 0
                                else:
                                    dist = min(abs(mm.start() - center), abs(mm.end() - center))
                                if best is None or dist < best[0]:
                                    best = (dist, w)
                    if best is not None:
                        w = best[1]
                        w["used"] += 1
                        h.update(status="whitelisted", rule="whitelist row %d: %s [ledger %s]%s" % (
                            w["row"], w["reason"], w["ledger"], "" if w["line"] == ln else " (line drift %d->%d)" % (w["line"], ln)))
                hits.append(h)
    return hits


RANGE_L = re.compile(r"(\d|\$|\}|\)|[A-Z]\d*|[a-z]\d)\s*$")
RANGE_R = re.compile(r"^\s*(\d|\$|\\?\{|[A-Z]\d*|[a-z]\d|\+|-|\\|\()")
CELL = re.compile(r"(?:^|&|\{)\s*$")
CELL_R = re.compile(r"^\s*(?:&|\\\\|\}|$)")
NAME_PAIRS = re.compile(r"(Cauchy|Davis|Wang)--(Schwarz|Kahan|Samworth)")


def scan_dashes(units, figs, wl):
    out = []
    for rel, text, raw, tikz in units:
        for m in re.finditer(r"\u2014|---|--|\u2013", text):
            ln = lineno(text, m.start())
            if ln in tikz:
                continue
            tok = m.group(0)
            ok, why = False, ""
            if tok in ("--", "\u2013"):
                left = text[max(0, m.start() - 12):m.start()]
                right = text[m.end():m.end() + 12]
                ok = bool(RANGE_L.search(left)) and bool(RANGE_R.search(right))
                if not ok and CELL.search(left) and CELL_R.search(right):
                    ok, why = True, "empty table cell"
                elif not ok and NAME_PAIRS.search(text[max(0, m.start() - 8):m.end() + 9]):
                    ok, why = True, "two-person name pair (Cauchy--Schwarz, Davis--Kahan)"
                elif ok:
                    why = "range"
            h = dict(file=rel, line=ln, pattern="dash " + repr(tok), match=tok,
                     context=context(text, m.start(), m.end(), 40), status="ok" if ok else "violation", rule=why if ok else "")
            if not ok:
                wide = norm(text[max(0, m.start() - 80):m.end() + 80])
                for w in wl:
                    if w["file"] == rel and w["pattern"] == "dash" and norm(w["anchor"]) in wide:
                        w["used"] += 1
                        h.update(status="whitelisted", rule="whitelist row %d: %s" % (w["row"], w["reason"]))
                        break
            out.append(h)
    for rel, ln, s in figs:
        for m in re.finditer(r"\u2014|---", s):
            out.append(dict(file=rel, line=ln, pattern="dash", match=m.group(0), context=s, status="violation", rule=""))
    return out


BUDGET_CMP = re.compile(
    r"\b(?:(?:same|equal|common|matched|fixed|given|lower|higher|larger|smaller)\s+(?:[A-Za-z-]+\s+)?budgets?"
    r"|at\s+(?:a|the|this|every)\s+budget|state\s+budgets?)\b", re.I)
BUDGET_ANY = re.compile(r"\bbudgets?\b", re.I)
UNIT = re.compile(
    r"exact-set size|\$m\s*/\s*N\$|m/N|\$m\s*=|\bm\s*=\s*N|\$m\$|\$m'|key[- ]pairs?|key-pair|\bMACs?\b|multiply-accumulates|"
    r"stored numbers|numbers per block|\bnumbers\b|block states|\bstates\b|state count|\$N/\d+\$|N/\d+|quarter of the history|"
    r"exact keys|exact set|\\frac\{1\}\{\d+\}", re.I)


def sentences(text):
    """Split stripped text into sentences with (start, end) spans; paragraph breaks also split."""
    spans, start = [], 0
    for m in re.finditer(r"(?<=[.!?])\s+(?=[A-Z\\(])|\n\s*\n", text):
        spans.append((start, m.start()))
        start = m.end()
    spans.append((start, len(text)))
    return spans


def scan_budget(units, figs):
    report = dict(comparative=[], other=[], definition=None)
    setup = [u for u in units if u[0] == "tex/setup.tex"]
    if setup:
        txt = setup[0][1]
        for a, b in sentences(txt):
            s = txt[a:b]
            if re.search(r"\bbudget\b", s, re.I) and re.search(r"exact-set size", s, re.I) and re.search(r"m\s*/\s*N", s):
                report["definition"] = dict(file="tex/setup.tex", line=lineno(txt, a), sentence=re.sub(r"\s+", " ", s))
                break
    for rel, text, raw, tikz in units:
        sp = sentences(text)
        for m in BUDGET_ANY.finditer(text):
            k = next(i for i, (a, b) in enumerate(sp) if a <= m.start() <= b)
            cur = text[sp[k][0]:sp[k][1]]
            prev = text[sp[k - 1][0]:sp[k - 1][1]] if k > 0 else ""
            cmpm = None
            for c in BUDGET_CMP.finditer(text, max(0, m.start() - 40), min(len(text), m.end() + 5)):
                if c.start() <= m.start() < c.end():
                    cmpm = c
            row = dict(file=rel, line=lineno(text, m.start()), context=context(text, m.start(), m.end(), 70))
            if cmpm is not None:
                u = UNIT.search(cur) or UNIT.search(prev)
                row.update(use=cmpm.group(0), unit=u.group(0) if u else None,
                           unit_where=("same sentence" if UNIT.search(cur) else "previous sentence") if u else None,
                           status="ok" if u else "violation")
                report["comparative"].append(row)
            else:
                row.update(status="ok" if report["definition"] else "violation",
                           defined_at=("%s:%d" % (report["definition"]["file"], report["definition"]["line"])) if report["definition"] else None)
                report["other"].append(row)
    for rel, ln, s in figs:
        for m in BUDGET_ANY.finditer(s):
            c = BUDGET_CMP.search(s)
            u = UNIT.search(s)
            row = dict(file=rel, line=ln, context=s)
            if c:
                row.update(use=c.group(0), unit=u.group(0) if u else None, status="ok" if u else "violation")
                report["comparative"].append(row)
            else:
                row.update(status="ok" if report["definition"] else "violation")
                report["other"].append(row)
    return report


def selftest(rules):
    cases = [("\\includegraphics[width=\\linewidth]{figures/fig_app_block_stability.pdf}", False),
             ("see \\cref{app:block_stability} for details", False),
             ("\\label{app:block_stability}", False),
             ("\\caption{Block Length Stability of the set}", True),
             ("% Block Length Stability (comment)", False)]
    stab = [r for r in rules if r["pattern"] == "stability"]
    res = []
    for src, want in cases:
        t = strip_args(strip_comment(src))
        got = any(r["rx"].search(t) for r in stab)
        res.append(dict(case=src, expect_hit=want, hit=got, ok=(got == want)))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=DEF_REPO)
    ap.add_argument("--words", default=None)
    ap.add_argument("--whitelist", default=None)
    ap.add_argument("--json", default=None)
    ap.add_argument("--md", default=None)
    ap.add_argument("--budget-json", default=None)
    ap.add_argument("--strict-lines", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    words = a.words or os.path.join(a.repo, "code", "tools", "claims_lint_words.txt")
    wlp = a.whitelist or os.path.join(a.repo, "code", "tools", "claims_lint_whitelist.tsv")
    rules = load_words(words)
    wl = load_whitelist(wlp)
    units = load_tex_units(a.repo)
    figs = fig_strings(a.repo)
    sources = [(u[0], u[1], False) for u in units] + [(r, s, ln) for r, ln, s in figs]
    hits = scan_words(sources, rules, wl, a.strict_lines)
    dashes = scan_dashes(units, figs, wl)
    budget = scan_budget(units, figs)
    st = selftest(rules)
    viol = [h for h in hits if h["status"] == "violation"]
    dviol = [h for h in dashes if h["status"] == "violation"]
    bviol = [r for r in budget["comparative"] + budget["other"] if r["status"] == "violation"]
    stfail = [c for c in st if not c["ok"]]
    unused = [w for w in wl if w["used"] == 0]
    summary = dict(words_hits=len(hits), words_exempt=sum(h["status"] == "exempt" for h in hits),
                   words_whitelisted=sum(h["status"] == "whitelisted" for h in hits), words_violations=len(viol),
                   dash_violations=len(dviol), dash_whitelisted=sum(h["status"] == "whitelisted" for h in dashes),
                   budget_comparative=len(budget["comparative"]), budget_other=len(budget["other"]),
                   budget_violations=len(bviol), budget_definition=budget["definition"],
                   selftest_fail=len(stfail), whitelist_rows=len(wl), whitelist_unused=len(unused),
                   fig_strings=len(figs), files=[u[0] for u in units])
    ok = not viol and not dviol and not bviol and not stfail
    summary["pass"] = ok
    out = dict(summary=summary, hits=hits, dashes=[d for d in dashes if d["status"] != "ok"], budget=budget,
               selftest=st, whitelist_unused=[{k: w[k] for k in ("row", "file", "line", "pattern", "anchor")} for w in unused])
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1, ensure_ascii=False)
    if a.budget_json:
        json.dump(budget, open(a.budget_json, "w"), indent=1, ensure_ascii=False)
    if a.md:
        with open(a.md, "w") as f:
            f.write("# claims_lint report\n\n")
            f.write("| item | value |\n|---|---|\n")
            for k, v in summary.items():
                if k != "files":
                    f.write("| %s | %s |\n" % (k, json.dumps(v, ensure_ascii=False) if isinstance(v, dict) else v))
            f.write("\n## Word hits\n\n| file:line | pattern | status | rule | context |\n|---|---|---|---|---|\n")
            for h in hits:
                f.write("| %s:%s | %s | %s | %s | %s |\n" % (h["file"], h["line"], h["pattern"].replace("|", "\\|"), h["status"],
                                                        h["rule"].replace("|", "\\|"), h["context"].replace("|", "\\|")))
            f.write("\n## Dashes needing attention\n\n")
            for d in out["dashes"]:
                f.write("- %s:%s %s %s: %s\n" % (d["file"], d["line"], d["pattern"], d["status"], d["context"]))
            f.write("\n## Budget report\n\nDefinition: %s\n\n| file:line | use | unit | where | status |\n|---|---|---|---|---|\n" % (
                json.dumps(budget["definition"], ensure_ascii=False)))
            for r in budget["comparative"]:
                f.write("| %s:%s | %s | %s | %s | %s |\n" % (r["file"], r["line"], r.get("use"), r.get("unit"), r.get("unit_where"), r["status"]))
            f.write("\nOther uses (defined at the setup definition): %d, violations %d\n" % (
                len(budget["other"]), sum(r["status"] != "ok" for r in budget["other"])))
    if not a.quiet:
        for h in viol:
            print("VIOLATION %s:%s [%s] %s" % (h["file"], h["line"], h["pattern"], h["context"]))
        for d in dviol:
            print("DASH %s:%s %s %s" % (d["file"], d["line"], d["pattern"], d["context"]))
        for r in bviol:
            print("BUDGET %s:%s %s" % (r["file"], r["line"], r["context"]))
        for c in stfail:
            print("SELFTEST FAIL", c)
        for w in unused:
            print("WARN unused whitelist row %d %s:%s %s" % (w["row"], w["file"], w["line"], w["pattern"]))
        print(json.dumps({k: v for k, v in summary.items() if k not in ("files", "budget_definition")}))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
