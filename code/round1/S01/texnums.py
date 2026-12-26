"""S01 helper: find the numbers that the review revisions introduced into tex/.

A number occurrence is "new" if it sits in a replaced or inserted run of a token-level diff between
an older snapshot and the current file (whitespace is normalized first, so re-wrapped lines do not
count).  Citation keys, labels, references, model names (Llama-3.2-3B, Qwen3-8B-Base), number
formats (float32, bf16), dataset names (2WikiMQA), the metric name L2/Vmax and quartile names Q1-Q4
are masked before tokenizing.

An occurrence is "sourced" (needs a ledger entry) if it is a decimal, a percentage, has three or
more digits, or stands in running text outside math mode; the remaining ones (small integers in
math mode: indices, exponents, formula constants) are "structural" and are reported but need no
data source.
"""
import difflib, os, re

FILES = ["abstract", "intro", "related", "setup", "paradox", "mechanism", "gated", "e2e",
         "conclusion", "appendix"]

MASK_PATTERNS = [
    r"\\(?:citep|citet|cite|label|cref|Cref|ref|eqref|autoref|input|include|begin|end|url|texttt)\*?\{[^{}]*\}",
    r"Llama-3\.2-3B", r"Qwen3-8B-Base", r"Qwen3", r"Llama-3\.2", r"float(?:32|64)", r"bf16", r"fp32", r"fp16",
    r"2WikiMQA", r"L2/Vmax", r"\bQ[1-4]\b", r"\bH100\b", r"\bH200\b", r"torch\.\w+(?:\.\w+)*",
    r"\\\\\[[0-9.]+(?:mm|pt|em|ex)\]", r"\\(?:vspace|hspace)\*?\{[^{}]*\}", r"\\resizebox\{[^{}]*\}\{[^{}]*\}",
    r"\\linewidth", r"\\textwidth", r"\bT[46]\b", r"\bT8\b",
]
MASK = re.compile("|".join(MASK_PATTERNS))
TOK = re.compile(r"\\[A-Za-z]+|\d+(?:\{,\}\d{3})+|\d{1,3}(?:,\d{3})+(?![\d])|\d*\.\d+|\d+|[A-Za-z]+|\S")
NUMRE = re.compile(r"\d+(?:\{,\}\d{3})+|\d{1,3}(?:,\d{3})+|\d*\.\d+|\d+")


def normalize(raw):
    """Collapse whitespace runs to one space; return (text, map normalized index -> raw index)."""
    out, idx = [], []
    i, n = 0, len(raw)
    while i < n:
        c = raw[i]
        if c.isspace():
            j = i
            while j < n and raw[j].isspace():
                j += 1
            out.append(" "); idx.append(i); i = j
        else:
            out.append(c); idx.append(i); i += 1
    return "".join(out), idx


def strip_comments(raw):
    # drop LaTeX comments (unescaped %) up to end of line, keep length
    return re.sub(r"(?<!\\)%[^\n]*", lambda m: " " * len(m.group(0)), raw)


def math_mask(s):
    """Boolean list: True where s is inside math ($..$, \\(..\\), \\[..\\], equation/align)."""
    m = [False] * len(s)
    for mm in re.finditer(r"\\begin\{(equation|align|gather|multline)\*?\}.*?\\end\{\1\*?\}", s, re.S):
        for k in range(mm.start(), mm.end()):
            m[k] = True
    for mm in re.finditer(r"\\\[.*?\\\]|\\\(.*?\\\)", s, re.S):
        for k in range(mm.start(), mm.end()):
            m[k] = True
    inm, i = False, 0
    while i < len(s):
        if s[i] == "\\":
            if inm:
                m[i] = True
                if i + 1 < len(s):
                    m[i + 1] = True
            i += 2
            continue
        if s[i] == "$":
            m[i] = True
            inm = not inm
            i += 1
            continue
        if inm:
            m[i] = True
        i += 1
    return m


def masked(s):
    return MASK.sub(lambda mm: "#" * len(mm.group(0)), s)


def tokens(s):
    return [(mm.group(0), mm.start()) for mm in TOK.finditer(masked(s))]


def new_occurrences(old_raw, new_raw):
    """Number tokens of new_raw that lie in replaced/inserted runs of the token diff.
    Returns list of dicts with token, normalized position, raw line, math flag, pct flag."""
    old, _ = normalize(strip_comments(old_raw))
    new, idx = normalize(strip_comments(new_raw))
    a, b = tokens(old), tokens(new)
    sm = difflib.SequenceMatcher(None, [t for t, _ in a], [t for t, _ in b], autojunk=False)
    mm = math_mask(new)
    res = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag not in ("replace", "insert"):
            continue
        for t, p in b[j1:j2]:
            if not NUMRE.fullmatch(t):
                continue
            pct = new[p + len(t):p + len(t) + 2] == "\\%"
            digits = re.sub(r"\D", "", t)
            sourced = ("." in t) or pct or len(digits) >= 3 or ("," in t) or not mm[p]
            res.append({"tok": t, "pos": p, "line": new_raw.count("\n", 0, idx[p]) + 1,
                        "math": mm[p], "pct": pct, "sourced": sourced,
                        "ctx": new[max(0, p - 60):p + 45]})
    return res, new


def read(d, f):
    return open(os.path.join(d, f + ".tex")).read()
