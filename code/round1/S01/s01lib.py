"""Shared helpers of the S01 registration scripts (edit labels, tex snapshots, token diff)."""
import difflib, json, os, re

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
INP = os.path.join(REPO, "results/round1/S01/inputs")
OUT = os.path.join(REPO, "results/round1/S01")
FILES = ["abstract", "intro", "related", "setup", "paradox", "mechanism", "gated", "e2e",
         "conclusion", "appendix"]


def read_tree(d):
    return {f"tex/{f}.tex": open(os.path.join(d, f + ".tex")).read() for f in FILES}


def load_edits(rnd):
    """Edits of one round in their canonical list order, each with a label 'r1:intro[3]' that
    matches the per-file numbering of reviews/round1_dispositions.md (sec. 3.2 for review1,
    sec. 4.2 for review2)."""
    E = json.load(open(os.path.join(INP, f"{rnd}_edits.json")))
    tag = {"review1": "r1", "review2": "r2"}[rnd]
    cnt = {}
    for k, e in enumerate(E):
        f = e["file"].split("/")[1][:-4]
        cnt[f] = cnt.get(f, 0) + 1
        e["k"] = k
        e["label"] = f"{tag}:{f}[{cnt[f]}]"
    return E


def line_of(text, idx):
    return text.count("\n", 0, idx) + 1


def locate(text, s):
    """1-based [first, last] line of s in text if it occurs exactly once, else None."""
    if not s.strip() or text.count(s) != 1:
        return None
    i = text.index(s)
    return [line_of(text, i), line_of(text, i + max(len(s) - 1, 0))]


TOK = re.compile(r"\S+")


def token_changes(a, b, ctx=6):
    """Whitespace-insensitive diff: list of changed token runs between a and b (re-wrapped lines
    produce no change). Each item: old, new (joined tokens), context before/after, and the
    1-based line in b where the change starts."""
    ta = [(m.group(0), m.start()) for m in TOK.finditer(a)]
    tb = [(m.group(0), m.start()) for m in TOK.finditer(b)]
    sm = difflib.SequenceMatcher(None, [t for t, _ in ta], [t for t, _ in tb], autojunk=False)
    out = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        pos_b = tb[j1][1] if j1 < len(tb) else len(b)
        pos_a = ta[i1][1] if i1 < len(ta) else len(a)
        out.append({
            "tag": tag,
            "old": " ".join(t for t, _ in ta[i1:i2]),
            "new": " ".join(t for t, _ in tb[j1:j2]),
            "before": " ".join(t for t, _ in tb[max(0, j1 - ctx):j1]),
            "after": " ".join(t for t, _ in tb[j2:j2 + ctx]),
            "line_old": line_of(a, pos_a),
            "line_new": line_of(b, pos_b),
        })
    return out


def group_changes(changes, max_line_gap=2):
    """Group change runs whose start lines (in the new text) are at most max_line_gap apart;
    a rewritten sentence often shows up as several runs separated by a few equal tokens."""
    groups = []
    for c in changes:
        if groups and c["line_new"] - groups[-1][-1]["line_new"] <= max_line_gap:
            groups[-1].append(c)
        else:
            groups.append([c])
    out = []
    for g in groups:
        out.append({"line_new": g[0]["line_new"], "line_old": g[0]["line_old"],
                    "old": " … ".join(c["old"] for c in g if c["old"]),
                    "new": " … ".join(c["new"] for c in g if c["new"]),
                    "context": g[0]["before"] + " <<>> " + g[-1]["after"], "runs": len(g)})
    return out


def short(s, n=110):
    s = " ".join(s.split())
    return s if len(s) <= n else s[:n - 1] + "…"
