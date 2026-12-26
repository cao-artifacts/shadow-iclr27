"""Shared helpers for the offline rebuttal analyzers (code/rebuttal/offline).

* Paths: S (the submission workspace) and R (the archived predecessor, read-only).
* load_archived(name, path): import an archived module from its file under a unique module name, without
  touching the file (PYTHONDONTWRITEBYTECODE=1 keeps __pycache__ out of archived folders).
* Question-row metadata: question_start per (model, seq_id) comes ONLY from meta files passed explicitly, by
  the environment variable QROW_META ("model=path[,model=path...]", each path a frozen-input meta.json list
  of records with seq_id, question_start, N and input_sha256). There is no default path and no model
  constant, so the analyzers run unchanged on new captures of new items and of new models (Mistral, 128K).
* Statistics: capagg (b4 scheme: clusters = task:seq, clusters equal within task, tasks equal; cluster
  bootstrap within task, 2000 resamples, seed 202609102) and multi_cluster_boot of
  code/round2/T6/aggregate.py (joint resampling of several per-cluster quantities; ratios, closures).
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
S = HERE.parents[2]                                   # code/rebuttal/offline -> S
R = Path("<archive>")                 # archived workspace (read only)
ANCHOR = S / "code" / "anchor"
for _p in (str(ANCHOR), str(S / "code" / "main_campaign" / "code")):
    if _p not in sys.path:
        sys.path.append(_p)
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

SYNTH = ("fwe", "niah", "vt")
TASKS = ("fwe", "lb_2wikimqa", "lb_hotpotqa", "niah", "vt")


def load_archived(name, path):
    """Import an archived module from its file under the unique name `name` (the file is only read)."""
    if name in sys.modules:
        return sys.modules[name]
    path = Path(path)
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ question-row metadata
def parse_meta_spec(text):
    """'llama=/p/meta.json,qwen=/q/meta.json' -> {model: [paths]} (a model may be given several files)."""
    out = defaultdict(list)
    for item in [s.strip() for s in (text or "").split(",") if s.strip()]:
        model, eq, path = item.partition("=")
        if not eq or not model or not path:
            raise ValueError(f"QROW_META item {item!r}: expected model=path")
        out[model].append(path)
    return dict(out)


@lru_cache(maxsize=None)
def _meta_records(path):
    with open(path) as fh:
        recs = json.load(fh)
    if isinstance(recs, dict):                         # tolerate {seq_id: record}
        recs = [dict(r, seq_id=k) for k, r in recs.items()]
    return {r["seq_id"]: r for r in recs}


def question_record(model, seq_id, spec=None):
    """The meta record (with question_start) for model / seq_id, or None if no meta file is given for the
    model or the record has no question_start (LongBench). Raises if QROW_META names the model twice for
    the same seq_id with different question starts."""
    spec = parse_meta_spec(os.environ.get("QROW_META", "") if spec is None else spec)
    found = None
    for path in spec.get(model, ()):
        rec = _meta_records(path).get(seq_id)
        if rec is None or rec.get("question_start") is None:
            continue
        if found is not None and int(found["question_start"]) != int(rec["question_start"]):
            raise AssertionError(f"conflicting question_start for {model} {seq_id} in QROW_META")
        found = rec
    return found


def meta_models():
    return sorted(parse_meta_spec(os.environ.get("QROW_META", "")))


def question_rows(model, task, seq_index, n_seq, start, length):
    """(question_start, row indices inside the window) for a window that contains question rows, else
    (None, None). Checks that the meta record belongs to a sequence of n_seq tokens."""
    rec = question_record(model, f"{task}_{seq_index}")
    if rec is None:
        return None, None
    qs = int(rec["question_start"])
    n_meta = int(rec.get("seq_len", rec.get("N", n_seq)))
    if n_meta != n_seq:
        raise AssertionError(f"meta for {model} {task}_{seq_index} has length {n_meta}, capture has {n_seq}: "
                             "wrong QROW_META file for these captures")
    stop = start + length
    if not (qs < stop and stop > start):
        return qs, None
    lo = max(qs - start, 0)
    return qs, np.arange(lo, length)


def anchor_rows(length, n=4):
    """The four-anchor rule scaled to a block of `length` rows: round(k (L-1) / 3), k = 0..3.
    L = 32 gives (0, 10, 21, 31), the rows of sec:e2e; L = 128 gives (0, 42, 85, 127)."""
    rows = tuple(int(round(k * (length - 1) / (n - 1))) for k in range(n))
    if len(set(rows)) != len(rows):
        raise ValueError(f"block of {length} rows is too short for {n} distinct anchor rows")
    return rows


# ------------------------------------------------------------------ statistics
def capagg():
    import capagg as _c                                  # code/anchor/capagg.py (archived, imported)
    return _c


def t6agg():
    return load_archived("t6_aggregate_archived", S / "code" / "round2" / "T6" / "aggregate.py")


def multi_cluster_boot(per_cluster, fn):
    return t6agg().multi_cluster_boot(per_cluster, fn)


def cluster_task(c):
    return c.split(":")[0]


def ckey(c):
    t, s = c.split(":")
    return (t, int(s))


def per_cluster_values(rows, getters):
    """{cluster: np.array(K)}: window values of K getters averaged within each cluster."""
    per = defaultdict(list)
    for r in rows:
        per[r["cluster"]].append([g(r) for g in getters])
    return {c: np.mean(v, axis=0) for c, v in sorted(per.items(), key=lambda kv: ckey(kv[0]))}


def level(rows, getter):
    st = multi_cluster_boot(per_cluster_values(rows, [getter]), lambda a: a[..., 0])
    return dict(mean=st["estimate"], ci95=st["ci95"], clusters=st["clusters"])


def paired(rows, ga, gb):
    """a - b: estimate, CI (joint cluster resampling; equals capagg.paired_cluster_stat), the number of
    clusters on the side of the estimate, per-task estimates with their own within-task bootstrap."""
    pc = per_cluster_values(rows, [ga, gb])
    st = multi_cluster_boot(pc, lambda a: a[..., 0] - a[..., 1])
    d = {c: float(v[0] - v[1]) for c, v in pc.items()}
    est = st["estimate"]
    side = sum((x < 0) if est < 0 else (x > 0) for x in d.values())
    by_task = defaultdict(dict)
    for c, x in d.items():
        by_task[cluster_task(c)][c] = x
    per_task = {}
    for t, vals in sorted(by_task.items()):
        cb = capagg().cluster_bootstrap(vals)
        # side = items on the side of the ALL-TASK estimate; n_neg = items with a - b < 0 (unambiguous)
        per_task[t] = dict(diff=cb["estimate"], ci95=cb["ci95"], clusters=len(vals),
                           side=sum((x < 0) if est < 0 else (x > 0) for x in vals.values()),
                           n_neg=sum(x < 0 for x in vals.values()))
    return dict(diff=est, ci95=st["ci95"], clusters=st["clusters"], side=side, n_neg=sum(x < 0 for x in d.values()),
                per_task=per_task, per_item={c: d[c] for c in sorted(d, key=ckey)})


def ratio_of_means(rows, g_num, g_den):
    """mean(num) / mean(den) over task-equal cluster means, with joint cluster resampling."""
    st = multi_cluster_boot(per_cluster_values(rows, [g_num, g_den]), lambda a: a[..., 0] / a[..., 1])
    return dict(value=st["estimate"], ci95=st["ci95"], clusters=st["clusters"])


def fmt(x, k=4):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "-"
    return f"{x:.{k}f}"


def fmt_ci(ci, k=4):
    return "-" if not ci else f"[{ci[0]:.{k}f}, {ci[1]:.{k}f}]"


def fmt_s(x, k=4):
    return "-" if x is None else f"{x:+.{k}f}"


class Incomplete(SystemExit):
    pass


def check_complete(rows, items, tasks, expected=None, windows=None, label=""):
    """Fail loudly unless the rows are exactly items x tasks clusters, every cluster has the same set of
    (layer, head, window) units with exactly one row each, the window names are `windows` (if given) and the
    row count is `expected` (if given). Returns a summary dict."""
    want = {f"{t}:{i}" for t in tasks for i in items}
    have = {r["cluster"] for r in rows}
    if have != want:
        raise Incomplete(f"{label}: clusters differ from items x tasks: missing {sorted(want - have, key=ckey)[:10]}"
                         f" ({len(want - have)}), unexpected {sorted(have - want, key=ckey)[:10]} ({len(have - want)})")
    per = defaultdict(list)
    for r in rows:
        per[r["cluster"]].append((r["layer"], r.get("head_index", r["head"]), r["window"]))
    ref = None
    for c, units in per.items():
        if len(units) != len(set(units)):
            raise Incomplete(f"{label}: duplicate (layer, head, window) rows in cluster {c}")
        if ref is None:
            ref = set(units)
        elif set(units) != ref:
            raise Incomplete(f"{label}: cluster {c} has {len(units)} units, others {len(ref)} (different unit sets)")
    wins = sorted({u[2] for u in ref})
    if windows is not None and set(wins) != set(windows):
        raise Incomplete(f"{label}: window names {wins} != expected {sorted(windows)}")
    if expected is not None and len(rows) != int(expected):
        raise Incomplete(f"{label}: {len(rows)} rows, expected {expected}")
    return dict(rows=len(rows), clusters=len(have), items=sorted(items), tasks=sorted(tasks),
                units_per_cluster=len(ref), layers=len({u[0] for u in ref}), heads=len({u[1] for u in ref}), windows=wins)


def prereg_spec(prereg, analyzer, collection, models):
    """items, tasks and expected window counts of one analyzer x collection from code/rebuttal/fresh_struct/prereg.json."""
    with open(prereg) as fh:
        P = json.load(fh)
    out = {}
    for m in models:
        key = f"{analyzer}.{collection}.{m}"
        if key not in P["expected"]["windows"]:
            raise Incomplete(f"prereg has no expected entry {key}")
        e = P["expected"]["windows"][key]
        out[m] = dict(items=list(e["items"]), tasks=list(e["tasks"]), expected=int(e["windows"]), clusters=int(e["clusters"]))
        if len(out[m]["items"]) * len(out[m]["tasks"]) != out[m]["clusters"]:
            raise Incomplete(f"prereg {key}: items x tasks != clusters")
    return out


def assert_safe_out(path):
    """Refuse an output directory inside the archived workspace (resolved: iclr.rank is a symlink into S) or inside
    archived folders of S other than results/rebuttal/offline."""
    out = Path(os.path.realpath(path))
    rr, ss = Path(os.path.realpath(R)), Path(os.path.realpath(S))
    inside = lambda a, b: a == b or b in a.parents          # noqa: E731
    if inside(out, rr) or inside(out, ss / "iclr.rank"):
        raise SystemExit(f"refusing output {out}: inside the archived workspace")
    if inside(out, ss / "results" / "rebuttal" / "offline"):
        return
    for sub in ("results", "code", "data", "tex", "archive"):
        if inside(out, ss / sub):
            raise SystemExit(f"refusing output {out}: inside archived folder {ss / sub}")


def load_rows(path):
    rows = {}
    with open(path) as fh:
        for line in fh:
            r = json.loads(line)
            rows[(r["unit"], r["window"])] = r
    return [rows[k] for k in sorted(rows)]


def md_table(header, lines):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in line) + " |" for line in lines]
    return "\n".join(out)
