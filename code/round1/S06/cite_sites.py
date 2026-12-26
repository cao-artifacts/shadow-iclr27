"""S06: list every sentence in tex/*.tex that cites one of the audited bib keys.
Output: TSV (file, first_line, last_line, keys, sentence) on stdout. Read-only on tex/."""
import glob, os, re, sys

KEYS = ["quoka2026", "li2024snapkv", "reskv2026", "momentkv2026", "cobs2026", "muse2025",
        "clusterattention2026", "approxrank2026", "topk2025theory", "sata2026",
        "lai2025flexprefill", "jiang2024minference", "chen2021scatterbrain"]
repo = sys.argv[1]
rows = []
for path in sorted(glob.glob(os.path.join(repo, "tex", "*.tex"))) + [os.path.join(repo, "main.tex")]:
    lines = open(path, encoding="utf-8").read().split("\n")
    # character offset -> line number
    text, starts = "", []
    for ln in lines:
        starts.append(len(text))
        text += (ln if not ln.lstrip().startswith("%") else "") + "\n"
    def line_of(pos):
        lo = 0
        for i, s in enumerate(starts):
            if s <= pos:
                lo = i
            else:
                break
        return lo + 1
    # sentence boundaries: '.' followed by whitespace and an uppercase letter / backslash-cref, or blank line
    bounds = [0] + [m.end() for m in re.finditer(r"(?<!e\.g)(?<!i\.e)(?<!\bvs)(?<!et al)\.\s+(?=[A-Z\\])|\n\s*\n", text)] + [len(text)]
    for a, b in zip(bounds, bounds[1:]):
        s = text[a:b]
        hit = [k for k in KEYS if re.search(r"\\cite[pt]?\{[^}]*\b" + k + r"\b", s)]
        if hit:
            rows.append((os.path.relpath(path, repo), line_of(a + len(s) - len(s.lstrip())), line_of(b - 1),
                         ",".join(hit), re.sub(r"\s+", " ", s).strip()))
print("file\tfirst_line\tlast_line\tkeys\tsentence")
for r in rows:
    print("\t".join(map(str, r)))
