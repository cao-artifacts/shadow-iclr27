"""S06: compute the printed section numbers (1, 2.3, A.1, ...) of a flattened arXiv LaTeX source,
so that every cell of the comparison table can cite a section number.
Usage: python3 section_map.py <flat.tex> [...]  -> JSON {file: [[number, level, title, line], ...]}"""
import json, re, sys


def smap(path):
    lines = open(path, encoding="utf-8", errors="replace").read().split("\n")
    sec = sub = subsub = 0
    appendix = False
    out = []
    pat = re.compile(r"^\s*\\(section|subsection|subsubsection)(\*?)\s*(?:\[[^\]]*\])?\{(.*)")
    for i, ln in enumerate(lines, 1):
        if re.match(r"^\s*\\appendix\b", ln) or re.match(r"^\s*\\begin\{appendices\}", ln):
            appendix, sec, sub, subsub = True, 0, 0, 0
            continue
        m = pat.match(ln)
        if not m:
            continue
        kind, star, rest = m.groups()
        # title: balanced-brace prefix of rest
        depth, title = 1, ""
        for ch in rest:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    break
            title += ch
        if star:
            out.append(["*", kind, title.strip(), i])
            continue
        if kind == "section":
            sec, sub, subsub = sec + 1, 0, 0
        elif kind == "subsection":
            sub, subsub = sub + 1, 0
        else:
            subsub += 1
        head = chr(ord("A") + sec - 1) if appendix else str(sec)
        num = head + ("" if kind == "section" else f".{sub}") + (f".{subsub}" if kind == "subsubsection" else "")
        out.append([num, kind, title.strip(), i])
    return out


if __name__ == "__main__":
    res = {p.split("/")[-1]: smap(p) for p in sys.argv[1:]}
    json.dump(res, sys.stdout, indent=0, ensure_ascii=False)
