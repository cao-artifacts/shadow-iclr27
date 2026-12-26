#!/usr/bin/env python3
"""S67: extract the sentences the claims ledger must cover from the manuscript.

Classes (S65 method 1, applied to the submission version by S67):
  abstract     every sentence of tex/abstract.tex
  title        \\title of main.tex and the \\section titles of the main text
  contribution every \\item of the contribution list in tex/intro.tex
  caption      every \\caption (figures and tables, main text and appendix)
  sec-first / sec-last   first and last sentence of the body of every \\section (main text and appendix)
  conclusion   every sentence of tex/conclusion.tex
  p2-direction every sentence that compares P2 across directions (S65 3''', R2-M2/D.8.4)
  direct-s75   the two DIRECT sentences of the S47 review note (low-rank term on the tail / on every key)
Each item: id, cls, file, line, text (LaTeX, whitespace-normalized, comments removed).
"""
import json, os, re, sys

MAIN_ORDER = ["abstract", "intro", "related", "setup", "paradox", "mechanism", "gated", "e2e", "conclusion", "appendix"]


def strip_comments(t):
    out = []
    for ln in t.split("\n"):
        out.append(re.sub(r"(?<!\\)%.*$", "", ln))
    return "\n".join(out)


def balanced(t, i):
    """t[i] == '{'; return index after the matching '}'"""
    d = 0
    for k in range(i, len(t)):
        if t[k] == "{" and (k == 0 or t[k - 1] != "\\"):
            d += 1
        elif t[k] == "}" and t[k - 1] != "\\":
            d -= 1
            if d == 0:
                return k + 1
    return len(t)


def norm(s):
    return re.sub(r"\s+", " ", s).strip()


ABBR = re.compile(r"(?:e\.g|i\.e|vs|cf|al|Fig|Eq|resp|approx|et al)\.$")


def sentences(text):
    """split running LaTeX text into sentences (keeps LaTeX)"""
    text = norm(text)
    out, start = [], 0
    for m in re.finditer(r"(?<=[.!?])(\)|\})?\s+(?=[A-Z\\$(])", text):
        cand = text[start:m.start() + (len(m.group(1)) if m.group(1) else 0)]
        if ABBR.search(cand) or re.search(r"\$[^$]*$", cand.count("$") % 2 and cand or ""):
            continue
        out.append(cand.strip())
        start = m.end()
    if text[start:].strip():
        out.append(text[start:].strip())
    return [s for s in out if s]


ENV_DROP = re.compile(r"\\begin\{(figure\*?|table\*?|tikzpicture|align\*?|equation\*?|itemize|enumerate|proof|proposition|remark|definition|tabular)\}.*?\\end\{\1\}", re.S)


def body_text(t):
    t = ENV_DROP.sub(" ", t)
    t = re.sub(r"\\\[.*?\\\]", " ", t, flags=re.S)
    t = re.sub(r"\\(label|input)\{[^}]*\}", " ", t)
    t = re.sub(r"\\(sub)*section\*?\{[^}]*\}", " ", t)
    t = re.sub(r"\\paragraph\{[^}]*\}", " ", t)
    t = re.sub(r"\\(begin|end)\{abstract\}", " ", t)
    t = re.sub(r"\\textbf\{[^{}]*\.\}", " ", t)          # bold run-in headings such as \textbf{Sparse selection.}
    t = re.sub(r"\\textbf\{([^{}]*)\}", r"\1", t)
    t = re.sub(r"\\definecolor\{[^}]*\}\{[^}]*\}\{[^}]*\}", " ", t)
    t = re.sub(r"\\setlength\{[^}]*\}\{[^}]*\}", " ", t)
    return t


def extract(root):
    items = []

    def add(cls, f, line, text):
        items.append(dict(id="%s:%s:%d" % (cls, f.split("/")[-1].replace(".tex", ""), line), cls=cls, file=f,
                          line=line, text=norm(text)))

    raw = {n: open(os.path.join(root, "tex", n + ".tex"), encoding="utf-8").read() for n in MAIN_ORDER}
    main = open(os.path.join(root, "main.tex"), encoding="utf-8").read()
    m = re.search(r"\\title\{([^}]*)\}", main)
    add("title", "main.tex", main[:m.start()].count("\n") + 1, m.group(1))
    for n in MAIN_ORDER:
        t = strip_comments(raw[n])
        f = "tex/%s.tex" % n
        lineof = lambda pos, t=t: t[:pos].count("\n") + 1
        # section titles (main text)
        if n != "appendix":
            for s in re.finditer(r"\\section\{([^}]*)\}", t):
                add("title", f, lineof(s.start()), s.group(1))
        # captions
        for c in re.finditer(r"\\caption(?:\[[^\]]*\])?\{", t):
            e = balanced(t, c.end() - 1)
            add("caption", f, lineof(c.start()), t[c.end():e - 1])
        # sections: first / last sentence
        secs = list(re.finditer(r"\\section\{([^}]*)\}", t))
        bounds = [(s.start(), secs[k + 1].start() if k + 1 < len(secs) else len(t)) for k, s in enumerate(secs)]
        if n == "abstract":
            bounds = []
            for k, s in enumerate(sentences(body_text(t))):
                pos = t.find(s[:25].replace("\\\\", "\\")) if False else 0
                items.append(dict(id="abstract:%d" % (k + 1), cls="abstract", file=f, line=0, text=s))
        for a, b in bounds:
            sents = sentences(body_text(t[a:b]))
            if not sents:
                continue
            add("sec-first", f, lineof(a), sents[0])
            add("sec-last", f, lineof(a), sents[-1])
        if n == "conclusion":
            for k, s in enumerate(sentences(body_text(t))):
                items.append(dict(id="conclusion:%d" % (k + 1), cls="conclusion", file=f, line=0, text=s))
        if n == "intro":
            it = re.search(r"\\begin\{itemize\}(.*?)\\end\{itemize\}", t, re.S)
            for k, x in enumerate(re.split(r"\\item\b", it.group(1))[1:]):
                items.append(dict(id="contribution:%d" % (k + 1), cls="contribution", file=f,
                                  line=lineof(it.start()), text=norm(x)))
        # P2 across directions and the two DIRECT sentences (S47 review note)
        pc = re.search(r"\\paragraph\{Paired changes on the same rows\.\}(.*?)(?=\\paragraph|\\section|\\subsection|\Z)", t, re.S)
        if pc:
            for s in sentences(body_text(pc.group(1))):
                items.append(dict(id="p2dir:%s:%d" % (n, len(items)), cls="p2-direction", file=f, line=0, text=s))
        for s in sentences(body_text(t)):
            low = s.lower()
            if n in ("abstract", "intro", "paradox", "appendix", "conclusion") and (
                    ("better" in low and "direction" in low) or "the better the directions" in low
                    or ("global $r=1$" in s and "local $r=8$" in s and "p_2" in low)) and not (pc and s in pc.group(1)):
                items.append(dict(id="p2dir:%s:%d" % (n, len(items)), cls="p2-direction", file=f, line=0, text=s))
            if ("lowers the error further" in low or "also helps once the exact columns" in low
                    or "argue against is spending the low-rank term" in low or "argue against is asking the low-rank term" in low):
                items.append(dict(id="direct:%s:%d" % (n, len(items)), cls="direct-s75", file=f, line=0, text=s))
    # line numbers for sentence items: locate the first 40 characters in the raw file
    for it in items:
        if it["line"]:
            continue
        r = raw[it["file"].split("/")[-1][:-4]]
        key = re.escape(it["text"][:40]).replace("\\ ", r"\s+")
        mm = re.search(key, r)
        it["line"] = r[:mm.start()].count("\n") + 1 if mm else -1
    return items


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    its = extract(root)
    for it in its:
        print("%-14s %-22s %5d  %s" % (it["cls"], it["file"], it["line"], it["text"][:150]))
    print(len(its), "items", file=sys.stderr)
