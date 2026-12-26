"""Markdown writers of the Experiment-2 aggregate (aggregate.md = working summary; response_tables.md = English tables,
each naming model, input length, sequences, rows and metric; Llama 128K and Qwen 32K strictly separate)."""
from __future__ import annotations

MAIN_RUNS = ("llama_128k", "qwen_32k")
CTRL_RUNS = ("llama_16k_ctrl", "qwen_16k_ctrl")
LAYERS = {"llama": 28, "qwen": 36}
SEL_NAME = {"first": "one anchor row", "max4": "four anchor rows"}
MET_NAME = {"rel": "output-relative error ||o_hat - o|| / ||o||", "l2v": "L2/Vmax ||o_hat - o|| / Vmax"}


def f(x, k=3):
    return "-" if x is None else f"{x:.{k}f}"


def fci(c, k=3):
    if c is None or c.get("mean") is None:
        return "-"
    return f"{c['mean']:.{k}f}" + (f" [{c['ci95'][0]:.{k}f}, {c['ci95'][1]:.{k}f}]" if c.get("ci95") else "")


def table(header, rows):
    s = "| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n"
    for r in rows:
        s += "| " + " | ".join("-" if v is None else str(v) for v in r) + " |\n"
    return s + "\n"


def tag(agg, run):
    lab = ""
    if agg["dryrun"]:
        lab = " **[DRY RUN]**"
    if agg["partial"]:
        lab += " **[PARTIAL]**"
    if not agg["runs"][run]["complete"]:
        lab += " **[PARTIAL RUN]**"
    return lab


def block_name(b):
    return "question rows" if b["kind"] == "question" else f"filler, history {b['history']:,}"


def run_header(agg, run):
    v = agg["runs"][run]
    layers = LAYERS[v["model"]]
    return (f"Model and inputs: {v['label']}. {v['note']} Sequences: {v['sequences']} (per task {v['sequences_per_task']}); "
            f"heads 0 and Hq/2 of all {layers} layers, so every block value averages {layers} x 2 = {2 * layers} head-layer "
            f"pairs per sequence. Remainder: zero-order unless stated.\n\n")


def write_response_tables(agg, path):
    s = "# Experiment 2: operator error with 128-query blocks vs 32-query blocks on the same rows - response tables\n\n"
    s += f"Status: **{agg['status']}**.\n\n"
    s += ("Blocks of L = 128 queries are compared with the same 128 rows gated as four consecutive 32-query blocks (each with "
          "its own anchor rows, history and exact set). Value of a block: mean (or median) over its rows; then mean over "
          "layers and heads within a sequence, sequences equal within task, tasks equal; 95% intervals from the task-stratified "
          "cluster bootstrap (2000 resamples). A budget m >= N makes the 128-query block exact (shown as 'exact'). Fixed-m "
          "columns use the same m for both block lengths; for N/128 ... N/4 each 32-query block uses round(f x its own history), "
          "so m differs slightly between the two columns. Question rows: the final block of each input, statistics over its "
          "question rows only. Anchor rows: one = block-first row; four = rows (0, 42, 85, 127) for L = 128 and (0, 10, 21, 31) "
          "for L = 32.\n\n")
    s += ("Only the Llama-3.2-3B 128K run contains the configuration that ran faster than dense attention in app:timing "
          "(128K tokens, L = 128, one anchor row, m = 1024). Qwen3-8B-Base is measured at 32K, its maximum without YaRN; "
          "those numbers are not measurements of the timed 128K configuration.\n\n")
    n = 0
    for run in MAIN_RUNS + CTRL_RUNS:
        if run not in agg["runs"]:
            continue
        v = agg["runs"][run]
        blocks = list(v["blocks"].values())
        labels = blocks[0]["labels"]
        li = labels.index("1024")
        T = tag(agg, run)
        if run in CTRL_RUNS:
            s += f"## Control: {v['label']}{T}\n\n" + run_header(agg, run)
        for sel in ("first", "max4"):
            n += 1
            rows = []
            for b in blocks:
                q = ".q" if b["kind"] == "question" else ""
                if b["exact"][li]:
                    rows.append([block_name(b), "exact"] + ["-"] * 7)
                    continue
                c = b["cells"]
                p = b["paired"].get(f"L128_vs_t32{q}.{sel}.zero.rel", [None] * len(labels))[li] or {}
                rows.append([block_name(b), b["rows"], fci(c[f"blk{q}.{sel}.zero.rel.mean"][li]), fci(c[f"t32{q}.{sel}.zero.rel.mean"][li]),
                             f"{f(p.get('diff'), 4)} [{f((p.get('diff_ci95') or [None, None])[0], 4)}, {f((p.get('diff_ci95') or [None, None])[1], 4)}]",
                             f(p.get("ratio")), f(c[f"blk{q}.{sel}.zero.rel.median"][li]["mean"]), f(c[f"t32{q}.{sel}.zero.rel.median"][li]["mean"]),
                             f"{f(c[f'blk{q}.{sel}.zero.l2v.mean'][li]['mean'], 4)} / {f(c[f't32{q}.{sel}.zero.l2v.mean'][li]['mean'], 4)}"])
            s += f"## Table {n}. m = 1024, {SEL_NAME[sel]}: {v['label']}{T}\n\n" + run_header(agg, run)
            s += "Metric: output-relative error (mean over rows, with CI; median over rows) and L2/Vmax (mean over rows); L128 = one 128-query block, 32 = the same rows as four 32-query blocks.\n\n"
            s += table(["Block", "Block rows (layers x heads x sequences)", "rel, L128 (mean)", "rel, 32 (mean)", "L128 - 32",
                        "L128 / 32", "rel, L128 (median)", "rel, 32 (median)", "L2/Vmax, L128 / 32 (mean)"], rows)
        if run in CTRL_RUNS:
            continue
        for met in ("rel", "l2v"):
            for stat in ("mean", "median"):
                for sel in ("first", "max4"):
                    n += 1
                    rows = []
                    for b in blocks:
                        q = ".q" if b["kind"] == "question" else ""
                        r = [block_name(b)]
                        for j, lab in enumerate(labels):
                            if b["exact"][j]:
                                r.append("exact")
                                continue
                            x = b["cells"][f"blk{q}.{sel}.zero.{met}.{stat}"][j]["mean"]
                            y = b["cells"][f"t32{q}.{sel}.zero.{met}.{stat}"][j]["mean"]
                            r.append(f"{f(x)} / {f(y)}")
                        rows.append(r)
                    s += f"## Table {n}. {MET_NAME[met]}, {stat} over rows, {SEL_NAME[sel]}, every budget: {v['label']}{T}\n\n" + run_header(agg, run)
                    s += f"Cells: L = 128 block / same rows as four 32-query blocks ({stat} over rows, then averaged as above). Columns: exact budget m.\n\n"
                    s += table(["Block"] + [f"m = {lab}" for lab in labels], rows)
        n += 1
        rows = []
        for b in blocks:
            q = ".q" if b["kind"] == "question" else ""
            if b["exact"][li]:
                rows.append([block_name(b), "exact", "exact"])
                continue
            rows.append([block_name(b)] + [f"{f(b['cells'][f'blk{q}.{sel}.drop.rel.mean'][li]['mean'])} / "
                                           f"{f(b['cells'][f't32{q}.{sel}.drop.rel.mean'][li]['mean'])}" for sel in ("first", "max4")])
        s += f"## Table {n}. Keys outside the exact set dropped (no remainder), m = 1024: {v['label']}{T}\n\n" + run_header(agg, run)
        s += "Metric: output-relative error, mean over rows; cells L128 / 32.\n\n"
        s += table(["Block", "one anchor row", "four anchor rows"], rows)
    path.write_text(s)


def write_md(agg, path):
    s = f"# Experiment 2 aggregate ({agg['status']})\n\ncode `{agg['code']}`\n\n## Integrity\n\n"
    for run, r in agg["integrity"].items():
        if r.get("absent"):
            s += f"- {run}: ABSENT\n"
            continue
        s += (f"- {run}: {r['n_complete']}/{r['expected']['sequences']} sequences complete, task balance "
              f"{r['complete_sequences_per_task']}; missing {r['missing_sequences']}; incomplete {list(r['incomplete_sequences'])}; "
              f"problems {r['problems']}; complete={r['complete']}\n")
        if "fingerprints_vs_archive" in r:
            s += f"  - fingerprints vs archived 16K captures: {r['fingerprints_vs_archive']}\n"
    for run, v in agg["runs"].items():
        s += f"\n## {v['label']}{tag(agg, run)}\n\n{v['note']}\n\nm = 1024, one anchor row, zero-order, relative L2 (mean; question block: question rows):\n\n"
        rows = []
        for h in v["headline_m1024"]:
            p = h["paired"] or {}
            rows.append([h["block"], h["history"], "exact" if h["exact"] else fci(h["L128"], 4), "exact" if h["exact"] else fci(h["t32"], 4),
                         f(p.get("diff"), 4), f(p.get("ratio"), 4), h["L128_meets_005"]])
        s += table(["block", "history", "L=128", "32-query blocks", "L128 - t32", "ratio", "L128 <= .05"], rows)
        s += f"S37 reproduction (32-query sub-blocks at S37 windows): {v['reproduction_vs_s37']}\n"
    path.write_text(s)
