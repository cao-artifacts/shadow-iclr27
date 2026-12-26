#!/usr/bin/env python3
"""S70: build the component-by-component comparison (appendix section app:related_table, table
tab:app_related) from code/round1/S70/table_rows.py and S06's comparison table.

Checks (all must pass; exit 1 otherwise):
  * every external cell carries the version S06 read and a source tag whose every piece occurs in S06's
    source string for the same cell (results/round1/S06/comparison_table.json);
  * every code line range cited in our rows lists expected substrings that occur in that range of
    code/anchor/anchor_gate.py (or fd_anchor_run.py);
  * the cost column equals the cost_frac of the two end-to-end arms in results/e2e_r2/*/summary.json,
    rounded to three decimals, identical for the two models;
  * the four-anchor causal cell says look-ahead; no 'novel' / novelty 'first' wording; no em dash;
  * every sentence in tex/ that states precedent or non-novelty is mapped to a verdict in
    table_rows.NOVELTY_SENTENCES (unmapped sentences fail);
  * the related.tex Positioning pointer sentence is present (after --write-tex, in --check mode).

Usage:
  build_related_table.py [--out DIR]            write related_table.json + app_related_table.tex to DIR
                                                (default results/round1/S70)
  build_related_table.py --write-tex            also replace the S70 block in tex/appendix.tex
  build_related_table.py --check [--out DIR]    rebuild into DIR and require tex/appendix.tex to hold the
                                                current block and related.tex the pointer sentence
  --with-supplementary                          add the Clustered attention / Multipole attention rows
                                                (needs bib keys vyas2020clustered, hooper2025multipole)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE)
import table_rows as T  # noqa: E402

S06_JSON = os.path.join(REPO, "results", "round1", "S06", "comparison_table.json")
APPENDIX = os.path.join(REPO, "tex", "appendix.tex")
RELATED = os.path.join(REPO, "tex", "related.tex")
BIB = os.path.join(REPO, "bib", "references.bib")
SUMMARIES = {
    "llama3b": os.path.join(REPO, "results", "e2e_r2", "fd_llama3b_16k", "summary.json"),
    "qwen8b": os.path.join(REPO, "results", "e2e_r2", "fd_qwen8b_16k", "summary.json"),
}
BEGIN = "% S70:BEGIN app:related_table"
END = "% S70:END app:related_table"
POINTER = (r"\Cref{tab:app_related} compares the two selectors of this paper with the closest methods column "
           r"by column; each column of the anchor-gated representation has a precedent there.")
NOVELTY_RE = re.compile(r"precedent|claim neither|each component|every component|do not claim|"
                        r"not claim|not about a new", re.I)

FAILS: list[str] = []
WARNS: list[str] = []
SOFT_TEX = False          # --soft-tex: checks that depend on tex/ edited after S70 only warn


def fail(msg):
    FAILS.append(msg)
    print("FAIL", msg)


def tex_fail(msg):
    """A check on tex/ as it stands now (later steps may legitimately rewrite it)."""
    if SOFT_TEX:
        WARNS.append(msg)
        print("WARN", msg)
    else:
        fail(msg)


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def norm_src(s):
    s = s.replace("\\S", "§").replace("~", " ").replace("--", "-").replace("\\", "")
    return re.sub(r"\s+", " ", s).strip()


# ----------------------------------------------------------------------------- external rows
def check_external(rows, s06):
    by_key = {r["bib_key"]: r for r in s06["rows"] + s06["supplementary_rows"]}
    out = []
    for row in rows:
        s = by_key.get(row["bib_key"])
        rec = {"method": row["method"], "bib_key": row["bib_key"], "arxiv": row["arxiv"],
               "version": row["version"], "group": row["group"], "cells": {}}
        if row.get("note_tex"):
            rec["note_tex"] = row["note_tex"]
        if s is None:
            fail(f"{row['method']}: no S06 row for {row['bib_key']}")
            out.append(rec)
            continue
        if s["arxiv_version"] != f"{row['arxiv']}{row['version']}":
            fail(f"{row['method']}: S06 read {s['arxiv_version']}, table says {row['arxiv']}{row['version']}")
        for cid, _ in T.COLUMNS:
            text, tag = row["cells"][cid]
            s06c = s["cells"][cid]
            src = norm_src(s06c["source"])
            pieces = [norm_src(p) for p in tag.split(",")]
            missing = [p for p in pieces if p not in src]
            ver_in_s06 = src.startswith(row["version"] + " ") or f" {row['version']} " in f" {src} "
            ok = not missing and (ver_in_s06 or "not stated" in text)
            if not ok:
                fail(f"{row['method']} {cid}: tag pieces {missing} not in S06 source '{s06c['source']}'"
                     + ("" if ver_in_s06 else f" (version {row['version']} absent)"))
            rec["cells"][cid] = {"tex": text, "tag": f"{row['version']} {tag}", "s06_text": s06c["text"],
                                 "s06_source": s06c["source"], "tag_in_s06_source": ok}
        out.append(rec)
    return out


# ----------------------------------------------------------------------------- our rows
def check_code_refs():
    res = {}
    cache = {}
    for (path, a, b), needles in T.CODE_REFS.items():
        if path not in cache:
            with open(os.path.join(REPO, path), encoding="utf-8") as f:
                cache[path] = f.read().splitlines()
        seg = "\n".join(cache[path][a - 1:b])
        miss = [n for n in needles if n not in seg]
        if miss:
            fail(f"{path}:{a}-{b} lacks {miss}")
        res[f"{path}:{a}-{b}"] = {"expected": needles, "ok": not miss}
    return res


def our_tag(refs, paper):
    ag = [(a, b) for (p, a, b) in refs if p == T.AG]
    other = [(p, a, b) for (p, a, b) in refs if p != T.AG]
    parts = []
    if ag:
        parts.append("l.~" + ", ".join(f"{a}--{b}" if a != b else f"{a}" for a, b in ag))
    for p, a, b in other:
        name = os.path.basename(p).replace("_", r"\_")
        parts.append(rf"\texttt{{{name}}} l.~{a}" + (f"--{b}" if b != a else ""))
    tag = ", ".join(parts)
    if paper:
        tag += "; " + ", ".join(paper)
    return tag


def build_ours():
    out = []
    for row in T.OURS:
        rec = {"id": row["id"], "arm": row["arm"], "method_tex": row["method_tex"], "cells": {}}
        for cid, _ in T.COLUMNS:
            text, refs, paper = row["cells"][cid]
            for r in refs:
                if r not in T.CODE_REFS:
                    fail(f"{row['id']} {cid}: code range {r} not in CODE_REFS")
            rec["cells"][cid] = {"tex": text, "tag": our_tag(refs, paper),
                                 "code_refs": [f"{p}:{a}-{b}" for p, a, b in refs], "paper_refs": paper}
        out.append(rec)
    if "look-ahead" not in T.OURS[1]["cells"]["C7"][0]:
        fail("four-anchor C7 does not say look-ahead")
    return out


def costs():
    res = {}
    for arm in ("fixed_mean_1/4", "fixed_mean_1/4@a4"):
        vals = {}
        for m, path in SUMMARIES.items():
            rows = json.load(open(path))
            hit = [r for r in rows if r.get("arm") == arm]
            if len(hit) != 1:
                fail(f"{arm} not unique in {path}")
                continue
            vals[m] = hit[0]["cost_frac"]
        r3 = {m: f"{v:.3f}".lstrip("0") for m, v in vals.items()}
        if len(set(r3.values())) != 1:
            fail(f"{arm}: models differ at 3 decimals {r3}")
        res[arm] = {"cost_frac": vals, "tex": sorted(set(r3.values()))[0] if r3 else "?",
                    "source": {m: os.path.relpath(p, REPO) + f" [arm={arm}].cost_frac" for m, p in SUMMARIES.items()}}
    return res


# ----------------------------------------------------------------------------- audits
def novelty_audit():
    hits = []
    keys = {re.sub(r"\s+", " ", k): v for k, v in T.NOVELTY_SENTENCES.items()}
    for fn in sorted(os.listdir(os.path.join(REPO, "tex"))):
        if not fn.endswith(".tex"):
            continue
        txt = open(os.path.join(REPO, "tex", fn), encoding="utf-8").read()
        if fn == "appendix.tex" and BEGIN in txt:          # our own generated block is checked separately
            head, rest = txt.split(BEGIN, 1)
            txt = head + rest.split(END, 1)[-1]
        flat = re.sub(r"(?<!\\)%.*", "", txt)
        flat = re.sub(r"\s+", " ", flat)
        for sent in re.split(r"(?<=[.;])\s+(?=[A-Z\\])", flat):
            if not NOVELTY_RE.search(sent):
                continue
            if "we do not claim that it is tight" in sent:          # appendix bound; not about components
                continue
            match = [k for k in keys if k in sent]
            if not match:
                tex_fail(f"unmapped novelty/precedent sentence in {fn}: {sent[:160]}")
                hits.append({"file": fn, "sentence": sent, "verdict": "UNMAPPED"})
                continue
            v = keys[match[0]]
            hits.append({"file": fn, "sentence": sent, "key": match[0], "verdict": v[0], "columns": v[1],
                         "note": v[2]})
    return hits


def description_conflicts():
    rel = re.sub(r"\s+", " ", open(RELATED, encoding="utf-8").read())
    out = []
    for needle, col, src in T.DESCRIPTION_CONFLICTS:
        n = re.sub(r"\s+", " ", needle)
        out.append({"sentence_fragment": needle, "table_cells": col, "replacement": src,
                    "still_in_related_tex": n in rel})
    return out


def forbidden_words(block):
    bad = []
    txt = re.sub(r"(?<!\\)%.*", "", block)
    if re.search(r"\bnovel", txt, re.I):
        bad.append("novel")
    for m in re.finditer(r"\bfirst\b", txt, re.I):
        ctx = txt[max(0, m.start() - 12): m.end() + 12]
        if not re.search(r"block-first|first and final|first-order|first order|first block|row 0|"
                         r"first (?:key|and last)", ctx, re.I):
            bad.append("first: " + ctx.replace("\n", " "))
    if "---" in txt:
        bad.append("em dash")
    return bad


# ----------------------------------------------------------------------------- tex
def cell(text, tag):
    return rf"\raggedright {text} [{tag}]"


def method_cell(row):
    note = rf"\newline ({row['note_tex']})" if row.get("note_tex") else ""
    return (rf"\raggedright {row['method']}\newline \citep{{{row['bib_key']}}}\newline "
            rf"arXiv {row['arxiv']}{note}")


def tabular(ours, ext, part):
    if part == "A":
        cols, head = ["C1", "C2", "C3", "C4"], T.HEAD_A
        spec = r"@{}p{1.8cm}p{2.75cm}p{2.75cm}p{2.75cm}p{2.75cm}@{}"
    else:
        cols, head = ["C5", "C6", "C7", "C8"], T.HEAD_B
        spec = r"@{}p{1.8cm}p{2.75cm}p{2.5cm}p{2.5cm}p{2.3cm}p{0.6cm}@{}"
    ncol = len(head)
    L = [rf"\begin{{tabular}}{{{spec}}}", r"\toprule"]
    L.append(" & ".join(rf"\raggedright\textbf{{{h}}}" for h in head) + r" \tabularnewline")
    L.append(r"\midrule")
    L.append(rf"\multicolumn{{{ncol}}}{{@{{}}l}}{{\textit{{This paper (zero-order remainder, $m=N/4$)}}}}"
             r" \tabularnewline")
    for r in ours:
        cells = [rf"\raggedright {r['method_tex']}"]
        cells += [cell(r["cells"][c]["tex"], r["cells"][c]["tag"]) for c in cols]
        if part == "B":
            cells.append(rf"\raggedright {r['cost_tex']}")
        L.append(" & ".join(cells) + r" \tabularnewline")
    for g in ("prefill", "decode", "fullseq"):
        rows = [r for r in ext if r["group"] == g]
        if not rows:
            continue
        L.append(r"\midrule")
        L.append(rf"\multicolumn{{{ncol}}}{{@{{}}l}}{{\textit{{{T.GROUP_TITLES[g]}}}}} \tabularnewline")
        for r in rows:
            cells = [method_cell(r)]
            cells += [cell(r["cells"][c]["tex"], r["cells"][c]["tag"]) for c in cols]
            if part == "B":
                cells.append("")
            L.append(" & ".join(cells) + r" \tabularnewline")
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    return "\n".join(L)


SECTION_INTRO = r"""\section{Component-by-component comparison}\label{app:related_table}

\Cref{tab:app_related} compares the two selectors of this paper, the block-first row alone (1 anchor) and four rows per block (4 anchors, \cref{sec:e2e}), both with the zero-order remainder, with the closest published methods along eight components: which queries choose the keys (C1); how their scores are combined over the query axis (C2); whether the keys that are not selected still contribute to the numerator, and through which statistic (C3); whether they keep a share of the normalizer in the same softmax (C4); around which point and to which order their contribution is approximated (C5); the stage at which the method acts and whether its selection is rebuilt or evicted (C6); whether it is strictly causal (C7); and the state it keeps besides the KV cache (C8). Every cell of another method is taken from the full text of the arXiv version named in the table, and its bracket gives the version and section; `not stated' marks what the paper leaves open. Every cell of our rows gives the lines of \texttt{code/anchor/anchor\_gate.py} in the supplementary code that implement it and, where one exists, the equation or section of this paper. The table compares designs, not accuracy, and gives a cost only for our rows.

Every column of our two rows has a precedent in the table. QuoKA chooses the keys of each prefill chunk from a few of its queries, takes the maximum of their scores and rebuilds the set for every chunk, so that, like our four-anchor selector, its selection looks ahead within the chunk (C1, C2, C6, C7). MomentKV, ResKV, MuSe and ClusterAttention keep the keys they do not compute exactly through summary statistics in the same normalization (C3, C4), and ResKV and MuSe keep, for each group they summarize, the same three parts as our block state: a mean key, a value summary and a mass (C8). MuSe also tilts its summaries toward a reference query, the centroid of a query cluster, and keeps the value at zero order (C5); it corrects the log-mass around each summary's own tilted key mean, where our rows use the full-history tilted mean $\bar{k}$ (\cref{app:bounds} discusses that choice of center).

No method in the table contains either of our rows as a special case in C1 to C4. The methods that choose keys from representative queries (QuoKA, SnapKV, FlexPrefill, MInference) drop the keys they do not choose. The methods that keep those keys choose by an eviction score, by clusters or per query, and all but MuSe summarize without a tilt: MomentKV and ResKV keep unweighted statistics of the evicted keys and ClusterAttention unweighted cluster centroids. A MuSe summary of one key cluster has the form of our remainder, with the query-cluster centroid in place of the anchor and a different center for the log-mass term, but MuSe chooses its exact keys for each query from key clusters rather than once per block from the block's own rows.

COBS~\citep{cobs2026} reports that expanding its block scores around a calibrated reference query instead of the origin lowers its long-context retrieval score, and attributes this to tilted moments that all query heads of a KV group must share and to queries far from the reference point (\S7.7 of v1). Our state is kept for each query head (C8), so sharing across the heads of a group does not apply to the runs we report; it would apply to a variant that shares one state across the heads of a group, which we have not tested. Distance from the reference point does apply to us: a single block-first anchor misses keys that question rows later in the block need (\cref{sec:e2e})."""

CAPTION_A = (r"\textbf{Component-by-component comparison, part 1 (C1--C4).} Our two selectors (zero-order "
             r"remainder, $m=N/4$, as in \cref{tab:e2e}) against the closest published methods. Brackets give "
             r"the arXiv version and section each cell is taken from; for our rows, `l.' gives lines of "
             r"\texttt{code/anchor/anchor\_gate.py} in the supplementary code. \Cref{app:related_table} "
             r"defines the columns.")
CAPTION_B = (r"\textbf{Component-by-component comparison, part 2 (C5--C8 and cost).} Cost is the key-pair "
             r"account of \cref{sec:setup} at $m=N/4$, with dense attention $=1$, averaged over the 200 "
             r"end-to-end inputs of each model; the two models agree to three decimals (\cref{tab:e2e}). "
             r"The other methods count cost in other units, which we do not convert here.")


def section_tex(ours, ext):
    blk = [BEGIN + " (generated by code/round1/S70/build_related_table.py from table_rows.py; "
           "edit those, not this block)",
           "% " + "=" * 78, "% APPENDIX: component-by-component comparison (S70)", "% " + "=" * 78,
           SECTION_INTRO, "",
           r"\begin{table}[p]", r"\centering", rf"\caption{{{CAPTION_A}}}", r"\label{tab:app_related}", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}", r"\renewcommand{\arraystretch}{1.0}",
           tabular(ours, ext, "A"), r"\end{table}", "",
           r"\begin{table}[p]", r"\ContinuedFloat", r"\centering", rf"\caption[]{{{CAPTION_B}}}",
           r"\vspace{1mm}", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}", r"\renewcommand{\arraystretch}{1.0}",
           tabular(ours, ext, "B"), r"\end{table}", END]
    return "\n".join(blk) + "\n"


def write_appendix(block):
    txt = open(APPENDIX, encoding="utf-8").read()
    if BEGIN in txt:
        head, rest = txt.split(BEGIN, 1)
        _, tail = rest.split(END + "\n", 1) if END + "\n" in rest else rest.split(END, 1)
        txt = head + block + tail
    else:
        txt = txt.rstrip("\n") + "\n\n" + block
    with open(APPENDIX, "w", encoding="utf-8") as f:
        f.write(txt)


# ----------------------------------------------------------------------------- main
def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(REPO, "results", "round1", "S70"))
    ap.add_argument("--write-tex", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--with-supplementary", action="store_true")
    ap.add_argument("--soft-tex", action="store_true",
                    help="checks of the current tex/ (appendix block, pointer, novelty mapping) only warn")
    a = ap.parse_args(argv)
    global SOFT_TEX
    SOFT_TEX = a.soft_tex

    s06 = json.load(open(S06_JSON))
    ext_rows = list(T.EXTERNAL)
    if a.with_supplementary:
        bib = open(BIB, encoding="utf-8").read()
        for r in T.SUPPLEMENTARY:
            if "{" + r["bib_key"] + "," not in bib:
                fail(f"--with-supplementary: bib key {r['bib_key']} missing")
        ext_rows += T.SUPPLEMENTARY
    ext = check_external(ext_rows, s06)
    supp = check_external(T.SUPPLEMENTARY, s06) if not a.with_supplementary else []
    code = check_code_refs()
    ours = build_ours()
    cost = costs()
    for r in ours:
        r["cost_tex"] = cost[r["arm"]]["tex"]
    for m in [r["method"] for r in ext_rows]:
        if m not in T.SPECIAL_CASE:
            fail(f"special-case verdict missing for {m}")
    triggered = [m for m, (v, _) in T.SPECIAL_CASE.items() if v != "no"]
    block = section_tex(ours, ext)
    bad = forbidden_words(block + POINTER)
    for b in bad:
        fail(f"forbidden wording in S70 text: {b}")
    for c, (methods, _) in T.PRECEDENTS.items():
        names = {r["method"] for r in ext}
        if not set(methods) <= names:
            fail(f"precedent map {c} names methods not in the table: {set(methods) - names}")
    audit = novelty_audit()
    conflicts = description_conflicts()

    os.makedirs(a.out, exist_ok=True)
    tex_path = os.path.join(a.out, "app_related_table.tex")
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write(block)
    if a.write_tex:
        write_appendix(block)
        print("appendix block written to", APPENDIX)
    appendix_txt = open(APPENDIX, encoding="utf-8").read()
    related_txt = re.sub(r"\s+", " ", open(RELATED, encoding="utf-8").read())
    in_appendix = block in appendix_txt
    pointer_present = re.sub(r"\s+", " ", POINTER) in related_txt
    if a.check or a.write_tex:
        if not in_appendix:
            tex_fail("tex/appendix.tex does not hold the current S70 block")
        if not pointer_present:
            tex_fail("related.tex Positioning lacks the S70 pointer sentence")

    rec = {
        "step": "S70",
        "table": "tab:app_related (appendix section app:related_table, tex/appendix.tex between S70 markers)",
        "inputs": {os.path.relpath(p, REPO): sha(p) for p in
                   [S06_JSON, os.path.join(REPO, T.AG), os.path.join(REPO, T.RUN)] + list(SUMMARIES.values())},
        "note_on_code_version": ("code/anchor/anchor_gate.py is the file that produced results/e2e_r2 "
                                 "(sha256 80b25fcc...); the anonymized supplement ships a copy that differs "
                                 "only on lines 33 and 41 (results/round1/S17/SCRUB_NOTES.json), so the line "
                                 "numbers in the table hold for both."),
        "columns": [{"id": c, "name": n} for c, n in T.COLUMNS],
        "our_rows": ours,
        "external_rows": ext,
        "supplementary_rows_not_in_tex": {
            "reason": "bib keys vyas2020clustered / hooper2025multipole do not exist yet (reference stage, S05 "
                      "X04/R12); rerun with --with-supplementary once they do (S64).",
            "rows": supp},
        "code_ref_checks": code,
        "cost": cost,
        "special_case_rule": {"triggered": triggered,
                              "verdicts": {m: {"special_case": v, "reason": why}
                                           for m, (v, why) in T.SPECIAL_CASE.items()},
                              "consequence": ("no special-case sentence appended to Positioning"
                                              if not triggered else "append the special-case sentence")},
        "precedents_by_column": {c: {"methods": m, "what": w} for c, (m, w) in T.PRECEDENTS.items()},
        "positioning_pointer": {"sentence": POINTER, "present_in_related_tex": pointer_present},
        "novelty_sentence_audit": audit,
        "description_conflicts_pending_S67_S64": conflicts,
        "checks": {"fails": FAILS, "n_external_cells": sum(len(r["cells"]) for r in ext),
                   "n_our_cells": sum(len(r["cells"]) for r in ours),
                   "external_cells_with_version_and_section": sum(
                       1 for r in ext for c in r["cells"].values() if c["tag_in_s06_source"]),
                   "appendix_block_current": in_appendix, "forbidden_wording": bad},
    }
    with open(os.path.join(a.out, "related_table.json"), "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=1, ensure_ascii=False)
        f.write("\n")
    # tex-independent core (inputs, rows, code checks, cost, rules): byte-compared by the repro hook
    core = {k: rec[k] for k in ("step", "inputs", "columns", "our_rows", "external_rows",
                                "supplementary_rows_not_in_tex", "code_ref_checks", "cost",
                                "special_case_rule", "precedents_by_column")}
    core["positioning_pointer"] = POINTER
    with open(os.path.join(a.out, "table_core.json"), "w", encoding="utf-8") as f:
        json.dump(core, f, indent=1, ensure_ascii=False)
        f.write("\n")
    n_ext = rec["checks"]["n_external_cells"]
    print(f"external cells {rec['checks']['external_cells_with_version_and_section']}/{n_ext} traced to S06; "
          f"our cells {rec['checks']['n_our_cells']}; code ranges {sum(v['ok'] for v in code.values())}/{len(code)}; "
          f"cost {cost['fixed_mean_1/4']['tex']}/{cost['fixed_mean_1/4@a4']['tex']}; special case triggered: "
          f"{triggered or 'none'}; novelty sentences {len(audit)}; appendix current {in_appendix}; "
          f"pointer {pointer_present}")
    if WARNS:
        print(f"S70 build: {len(WARNS)} WARN (tex/ changed after S70; re-audit with the builder)")
    if FAILS:
        print(f"S70 build: {len(FAILS)} FAIL")
        return 1
    print("S70 build: ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
