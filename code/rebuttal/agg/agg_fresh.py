#!/usr/bin/env python3
"""agg_fresh: aggregation layer for the operator-level replication on fresh inputs (ICLR 2027 author response).

Turns the per-window capsweep summary rows of the analyzers h2lab, t6a, t6b, b4 (optional b6/b6sub, norms128, qrow)
into the numbers of the paper's analyses (a)-(d), at three reporting levels (all tasks, the filler-independent subset
fwe + lb_hotpotqa + lb_2wikimqa, every task), with per-item (cluster-level) values, a paper-vs-fresh comparison with
the frozen decision rules, and a head-level stability / prediction block.

Statistics are the paper's and come from the archived functions, imported unchanged:
  * levels and paired differences: capagg.level_cluster_stat / paired_cluster_stat (= b4_aggregate: cluster task:item,
    clusters equal within task, tasks equal, cluster bootstrap within task, 2000 resamples, seed 202609102) and the T6
    helpers cmean / paired, which are the same statistic through multi_cluster_boot;
  * ratios (closures, shares) and joint differences: code/round2/T6/aggregate.py multi_cluster_boot (clusters
    resampled jointly for numerator and denominator);
  * (c)(d) blocks: T6 levels_block / gap_block / t6a_block / t6b1_block / t6b2_block / t6c_block / kernel_block /
    decisions, called with T6.MODELS set to one model (each call is per model in the archive as well);
  * basis-layer controls (optional b6 rows): code/round1/S22/aggregate.py block_controls / block_angles.
The archived modules are imported from their files (never run as scripts, never written to); their path constants are
not used: rows are read and validated here, then handed to the block functions as window lists.

Subcommands (see README.md next to this file for the exact command lines):
  acceptance   archived rows of the paper's test split (items 4-7) -> results/rebuttal/agg/acceptance
  run          fresh sweeps (<root>/<collection>/<analyzer>/<model>/summary*.jsonl, capsweep group dirs found too)
  compare      paper-vs-fresh tables from two aggregate.json files
  predict      threshold rule fitted on archived rows, evaluated on fresh rows (any predictor x any outcome)
  fields       per-window fields available in each analyzer's rows (predictor candidates)

Hard assertions (AggError, exit code 2): per (analyzer, collection, model) the window count equals
items x tasks x layers x 2 heads x 2 windows (Llama 112, Qwen 144, Mistral 128 windows per item), the cluster set is
exactly task:item over the collection, every cluster has the full layer x head x window grid, no (seq, layer, head,
window) key is duplicated, no row comes from another model, item, task, layer, head or window, the cluster field (when
present) equals task:seq_index, npz files are either complete or absent, and the analyzers of one collection cover the
same windows.
"""
from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse                      # noqa: E402
import glob                          # noqa: E402
import hashlib                       # noqa: E402
import importlib.util                # noqa: E402
import json                          # noqa: E402
import math                          # noqa: E402
import re                            # noqa: E402
import time                          # noqa: E402
from collections import Counter, defaultdict   # noqa: E402
from concurrent.futures import ProcessPoolExecutor   # noqa: E402
from pathlib import Path             # noqa: E402

import numpy as np                   # noqa: E402

HERE = Path(__file__).resolve().parent
S = HERE.parents[2]                                     # <repo>
sys.path[:0] = [str(S / "code" / "anchor"), str(S / "code" / "main_campaign" / "code")]

import capagg                        # noqa: E402  (code/anchor/capagg.py, unchanged)


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


T6_PATH = S / "code" / "round2" / "T6" / "aggregate.py"
S22_PATH = S / "code" / "round1" / "S22" / "aggregate.py"
T = _load_module("t6_aggregate_archived", T6_PATH)     # importing defines functions only (main() is not run)
_S22 = None


def s22():
    global _S22
    if _S22 is None:
        _S22 = _load_module("s22_aggregate_archived", S22_PATH)
    return _S22


# ------------------------------------------------------------------ fixed design
LAYERS = {"llama": 28, "qwen": 36, "mistral": 32}
HEAD_IDS = {"llama": (0, 12), "qwen": (0, 16), "mistral": (0, 16)}   # original q-head ids [0, Hq//2]
WINDOWS = ("quarter", "late")
TASKS5 = ("niah", "vt", "fwe", "lb_hotpotqa", "lb_2wikimqa")
FILLER_INDEP = ("fwe", "lb_hotpotqa", "lb_2wikimqa")
PAPER_ITEMS = (4, 5, 6, 7)
DEFAULT_SETA = (1, 2, 4, 5, 6, 8, 9, 11, 12, 13, 14, 16, 21, 22, 23, 27)
DEFAULT_SETB = tuple(range(16))
SETB_TASKS = ("niah", "vt", "fwe")
DEFAULT_B6SUB = (1, 2, 4, 5, 6, 8, 9, 11)
PREREG = S / "code" / "rebuttal" / "fresh_struct" / "prereg.json"
MAX_WORKERS = 6
TAG = "f0.007812"                                        # m = N/128
THR_RF, THR_CLOSE, CAP_HI = 0.003, 0.75, 0.95
CTRL_BASE = ("unif", "next", "pas", "mm", "oracle")

CORE = ("t6a", "t6b", "h2lab", "b4")
OPTIONAL = ("b6", "norms128", "qrow")
ALIASES = {"b6": ("b6", "b6sub"), "qrow": ("qrow", "qrow_budget")}
PREREG_NAME = {"b6": "b6sub", "qrow": "qrow_budget"}
KEEP = {"t6a": ("scalars", "err_mean", "err_le03"), "t6b": ("scalars", "err_mean"), "h2lab": ("scalars", "err_mean", "err_le03"),
        "b4": ("scalars", "err_mean", "err_le03", "vec_mean", "vec_max"), "b6": ("scalars", "err_mean"),
        "norms128": ("scalars", "err_mean"), "qrow": ("scalars",)}
ID_FIELDS = ("unit", "model", "task", "seq_index", "cluster", "layer", "head", "head_index", "window", "q_start", "wall")

PAPER_SRC = {"t6a": "results/round2/T6/t6a/{model}/summary.jsonl",
             "t6b": "results/round2/T6/t6b/{model}/summary.jsonl",
             "h2lab": "results/round1/S20/b0_test/{model}/summary_shard*.jsonl",
             "b4": "results/b4_test/{model}/summary.jsonl",
             "b6": "results/round1/S22/b6_subspace/test/{model}/summary.jsonl"}

# (a): fixed-rank pairs, before -> after (dE = after - before; negative = lower error)
PAIRS_A = {"g8_l8": ("global.r8", "local.r8"), "g1_l8": ("global.r1", "local.r8"),
           "l1_l8": ("local.r1", "local.r8"), "l4_l8": ("local.r4", "local.r8")}
S69_KEYS = {"g8_l8": "global.r8->local_tilted.r8", "g1_l8": "global.r1->local_tilted.r8",
            "l1_l8": "local_tilted.r1->local_tilted.r8", "l4_l8": "local_tilted.r4->local_tilted.r8"}
B4_LEVEL_KEYS = ("anchor_only.r0", "local.r8.exactexp", "local.r8.p2", "global.r8.exactexp", "random.r8.exactexp",
                 "local.r8.exactexp.restricted_f128", "gate.anchor_mass.f0.007812.drop", "gate.anchor_mass.f0.007812.anchor_only",
                 "gate.anchor_mass.f0.007812.local8_p2", "gate.anchor_mass.f0.007812.local8_exactexp",
                 "gate.query_own_topk.f0.007812.drop")


class AggError(RuntimeError):
    """A hard assertion on the rows failed."""


# ------------------------------------------------------------------ small helpers
def V(value, ci=None, **extra):
    v = None if value is None or (isinstance(value, float) and not math.isfinite(value)) else float(value)
    out = dict(value=v, ci95=[float(x) for x in ci] if ci else None)
    out.update(extra)
    return out


def from_capagg(st):
    return V(st["estimate"], st["ci95"], clusters=st["clusters"])


def from_cmean(st):
    return V(st["mean"], st["ci95"], clusters=st.get("clusters"))


def from_paired(st):
    return V(st["diff"], st["ci95"])


def from_ratio(st):
    return V(st["value"], st["ci95"])


def _jload(path):
    with open(path) as fh:
        return json.load(fh)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def jdump(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1, default=_json_default)
        fh.write("\n")
    os.replace(tmp, path)


def _json_default(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def fmt(x, k=4):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "-"
    return f"{x:.{k}f}"


def fmtv(v, k=4):
    if not v or v.get("value") is None:
        return "-"
    s = fmt(v["value"], k)
    if v.get("ci95"):
        s += f" [{fmt(v['ci95'][0], k)}, {fmt(v['ci95'][1], k)}]"
    return s


def printed(x, digits):
    """Number in the paper's printed style: leading zero dropped (".0225", "-.0225", "1.08")."""
    s = f"{x:.{digits}f}"
    if s.startswith("0."):
        s = s[1:]
    elif s.startswith("-0."):
        s = "-" + s[2:]
    return s


# ------------------------------------------------------------------ configuration
def load_config(prereg_path=PREREG):
    cfg = dict(source="defaults", prereg=None,
               setA=dict(items=list(DEFAULT_SETA), tasks=list(TASKS5)),
               setB=dict(items=list(DEFAULT_SETB), tasks=list(SETB_TASKS)),
               paper=dict(items=list(PAPER_ITEMS), tasks=list(TASKS5)),
               b6sub_items=list(DEFAULT_B6SUB), models=["llama", "qwen", "mistral"], expected=None)
    p = Path(prereg_path)
    if p.exists():
        pr = _jload((p))
        ir = pr["item_rules"]
        cfg.update(source=str(p), prereg=dict(path=str(p), sha256=sha256(p)),
                   setA=dict(items=list(ir["setA"]["items"]), tasks=list(TASKS5)),
                   setB=dict(items=list(ir["setB"]["items"]), tasks=list(ir["setB"]["tasks"])),
                   b6sub_items=list(ir.get("b6sub_subset", {}).get("items", DEFAULT_B6SUB)),
                   models=list(pr.get("models", {}).keys()) or cfg["models"],
                   expected=pr.get("expected", {}).get("windows"))
        for m in cfg["models"]:
            if m not in LAYERS:
                raise AggError(f"prereg model {m!r} has no layer count in agg_fresh.LAYERS")
            ml = pr["models"][m]
            if int(ml.get("layers", LAYERS[m])) != LAYERS[m]:
                raise AggError(f"prereg layers for {m} = {ml.get('layers')} != {LAYERS[m]}")
            if tuple(ml.get("captured_query_heads", HEAD_IDS[m])) != HEAD_IDS[m]:
                raise AggError(f"prereg captured heads for {m} = {ml.get('captured_query_heads')} != {HEAD_IDS[m]}")
    return cfg


def analyzer_plan(cfg, collection, analyzer):
    """(items, tasks, windows, exact) expected for one analyzer of one collection."""
    custom = collection in cfg.get("custom", {})
    if custom:                                  # --collection-spec overrides the built-in definition
        coll = cfg["custom"][collection]
    elif collection in ("paper", "setA", "setB"):
        coll = cfg[collection]
    else:
        raise AggError(f"unknown collection {collection!r} (use --collection-spec NAME:items:tasks)")
    items, tasks, windows, exact = list(coll["items"]), list(coll["tasks"]), WINDOWS, True
    if analyzer == "b6" and collection == "setA" and not custom:
        items = list(cfg["b6sub_items"])
    if analyzer == "qrow":                      # question block = the late window of the synthetic tasks (prereg: exact)
        tasks = [t for t in tasks if t in SETB_TASKS]
        windows = ("late",)
    return items, tasks, windows, exact


def expected_windows(model, items, tasks, windows=WINDOWS):
    return len(items) * len(tasks) * LAYERS[model] * len(HEAD_IDS[model]) * len(windows)


# ------------------------------------------------------------------ source discovery
def find_files(root, collection, analyzer, model, layout, overrides):
    """Summary files and npz directory of one (collection, analyzer, model), or (None, None) if absent."""
    key = f"{collection}.{analyzer}"
    if key in overrides:
        pat = overrides[key].format(model=model, collection=collection, analyzer=analyzer, root=root)
        files = sorted(glob.glob(pat))
        return (files, str(Path(files[0]).parent)) if files else (None, None)
    if collection == "paper":
        if analyzer not in PAPER_SRC:
            return None, None
        files = sorted(glob.glob(str(S / PAPER_SRC[analyzer].format(model=model))))
        return (files, str(Path(files[0]).parent)) if files else (None, None)
    cands = []
    for nm in ALIASES.get(analyzer, (analyzer,)):
        d = Path(layout.format(root=root, collection=collection, analyzer=nm, model=model))
        if d.is_dir():
            cands.append(d)
        else:   # capsweep layout with several analyzers in one pass: <...>/<group>/<analyzer>/<model>
            cands += [Path(p) for p in sorted(glob.glob(layout.replace("{analyzer}", "*/{analyzer}").format(
                root=root, collection=collection, analyzer=nm, model=model))) if Path(p).is_dir()]
    cands = sorted(set(cands))
    if len(cands) > 1:
        raise AggError(f"{key}.{model}: several candidate directories {[str(c) for c in cands]}; pass --src {key}=<glob>")
    if not cands:
        return None, None
    files = sorted(str(p) for p in cands[0].glob("summary*.jsonl"))
    return (files, str(cands[0])) if files else (None, None)


def parse_overrides(pairs):
    out = {}
    for p in pairs or []:
        k, _, v = p.partition("=")
        if not v or "." not in k:
            raise SystemExit(f"--src expects COLLECTION.ANALYZER=GLOB with {{model}}, got {p!r}")
        out[k] = v
    return out


# ------------------------------------------------------------------ loading and validation
def read_rows(files, keep):
    rows, lines = [], 0
    for f in files:
        with open(f) as fh:
            for line in fh:
                if not line.strip():
                    continue
                lines += 1
                r = json.loads(line)
                rows.append({k: r[k] for k in (*ID_FIELDS, *keep) if k in r})
    return rows, lines


def validate_rows(rows, *, analyzer, collection, model, items, tasks, windows=WINDOWS, exact=True):
    """Hard assertions on one (analyzer, collection, model). Adds `cluster` where missing (b0 rows have none).
    Returns a summary dict; raises AggError listing every problem."""
    tag = f"{analyzer}.{collection}.{model}"
    L, heads = LAYERS[model], set(HEAD_IDS[model])
    items_s, tasks_s, win_s = set(items), set(tasks), set(windows)
    problems = []
    seen = Counter()
    per_cluster = defaultdict(set)
    bad = defaultdict(list)
    for r in rows:
        task, seq, layer, head, win = r.get("task"), r.get("seq_index"), r.get("layer"), r.get("head"), r.get("window")
        cl = f"{task}:{seq}"
        if r.get("model") != model:
            bad["foreign model"].append(r.get("unit"))
        if "cluster" in r and r["cluster"] != cl:
            bad["cluster field != task:seq_index"].append(r.get("unit"))
        r["cluster"] = cl
        if r.get("unit") != f"{model}.{task}_{seq}.L{layer}.h{head}":
            bad["unit name does not match model/task/seq/layer/head"].append(r.get("unit"))
        if seq not in items_s:
            bad["item outside the collection"].append(r.get("unit"))
        if task not in tasks_s:
            bad["task outside the collection"].append(r.get("unit"))
        if not (isinstance(layer, int) and 0 <= layer < L):
            bad["layer outside 0..L-1"].append(r.get("unit"))
        if head not in heads:
            bad[f"head not in {sorted(heads)}"].append(r.get("unit"))
        if win not in win_s:
            bad[f"window not in {sorted(win_s)}"].append(f"{r.get('unit')}.{win}")
        key = (f"{task}_{seq}", layer, head, win)
        seen[key] += 1
        per_cluster[cl].add((layer, head, win))
    for what, units in bad.items():
        problems.append(f"{len(units)} rows: {what} (e.g. {units[:3]})")
    dups = [k for k, n in seen.items() if n > 1]
    if dups:
        problems.append(f"{len(dups)} duplicated (seq, layer, head, window) keys, {sum(seen[k] - 1 for k in dups)} extra rows "
                        f"(e.g. {dups[:3]})")
    exp_clusters = {f"{t}:{i}" for t in tasks for i in items}
    grid = {(li, h, w) for li in range(L) for h in heads for w in windows}
    if exact:
        exp = expected_windows(model, items, tasks, windows)
        if len(rows) != exp:
            problems.append(f"{len(rows)} rows != expected {exp} ({len(items)} items x {len(tasks)} tasks x {L} layers x "
                            f"{len(heads)} heads x {len(windows)} windows)")
        missing_c = sorted(exp_clusters - set(per_cluster))
        if missing_c:
            problems.append(f"{len(missing_c)} expected clusters absent (e.g. {missing_c[:5]})")
        short = {c: len(grid - g) for c, g in per_cluster.items() if g != grid}
        if short:
            problems.append(f"{len(short)} clusters without the full {len(grid)}-window grid (missing per cluster, e.g. "
                            f"{dict(list(sorted(short.items()))[:5])})")
    else:
        if not rows:
            problems.append("no rows")
    if problems:
        raise AggError(f"{tag}: " + "; ".join(problems))
    per_task = Counter(c.split(":")[0] for c in per_cluster)
    return dict(windows=len(rows), clusters=len(per_cluster), clusters_per_task=dict(sorted(per_task.items())),
                windows_per_cluster=sorted({len(g) for g in per_cluster.values()}),
                expected=expected_windows(model, items, tasks, windows) if exact else None, exact=exact)


def windows_A(rows, npz_dir, npz):
    """The window dicts of T6 aggregate.load_A (same code path), built from validated rows; without npz the
    rows-1..31 and kernel-error fields are NaN (flagged npz=False)."""
    wins = []
    nan32 = np.full(32, np.nan)
    for r in sorted(rows, key=lambda r: (r["unit"], r["window"])):
        err = dict(r["err_mean"])
        noanc, le3 = {}, dict(r["err_le03"])
        if npz:
            z = np.load(os.path.join(npz_dir, f"{r['unit']}.{r['window']}.npz"))
            for k in z.files:
                if k.startswith("err."):
                    noanc[k[4:]] = float(np.mean(z[k][1:]))
        else:
            noanc = {k: float("nan") for k in err}
        for c, n in T.SEEDED.items():
            for v in ("", "_projexact"):
                err[f"ctrl.{c}_p2{v}"] = float(np.mean([r["err_mean"][f"ctrl.{c}{s}_p2{v}"] for s in range(n)]))
                noanc[f"ctrl.{c}_p2{v}"] = float(np.mean([noanc[f"ctrl.{c}{s}_p2{v}"] for s in range(n)]))
                le3[f"ctrl.{c}_p2{v}"] = float(np.mean([r["err_le03"][f"ctrl.{c}{s}_p2{v}"] for s in range(n)]))
        wk = {}
        for X in T.A.MAIN_ARMS:
            for p in T.A.WK_PARTS:
                wk[f"{X}.{p}"] = float(np.mean(z[f"vec.wk.{X}.{p}"][1:])) if npz else float("nan")
        sc = dict(r["scalars"])
        for c, n in T.SEEDED.items():
            for q in ("M", "size", "overlap"):
                sc[f"ctrl.{c}.{q}"] = float(np.mean([r["scalars"][f"ctrl.{c}{s}.{q}"] for s in range(n)]))
        rows_vec = {k: (z[f"vec.{k}"] if npz else nan32) for k in ("pi_S", "pi_H", "pi_Hp", "wk.p2.d", "wk.p2.p")}
        wins.append(dict(cluster=r["cluster"], unit=r["unit"], window=r["window"], layer=r["layer"], err=err, noanc=noanc,
                         le3=le3, wk=wk, sc=sc, rowvec=rows_vec, wall=r["wall"]))
    return wins


def windows_B(rows):
    """The window dicts of T6 aggregate.load_B (same mapping)."""
    wins = []
    for r in sorted(rows, key=lambda r: (r["unit"], r["window"])):
        e = r["err_mean"]
        err = {"local": e["local.r8.exactexp"], "global": e["global.r8.exactexp"], "anchor_only": e["anchor_only.r0"],
               "notS": e["notS.r8"], "notS_rc": e["notS_rc.r8"]}
        for tag in T.TAGS:
            err[f"{tag}.restricted"] = e[f"{tag}.restricted.r8"]
            err[f"{tag}.hprime"] = e[f"{tag}.hprime.r8"]
            err[f"{tag}.hprime_rc"] = e[f"{tag}.hprime_rc.r8"]
        wins.append(dict(cluster=r["cluster"], unit=r["unit"], window=r["window"], err=err, sc=r["scalars"], wall=r["wall"]))
    return wins


def npz_state(rows, npz_dir):
    have = sum(os.path.exists(os.path.join(npz_dir, f"{r['unit']}.{r['window']}.npz")) for r in rows)
    if have == 0:
        return False
    if have != len(rows):
        raise AggError(f"{npz_dir}: npz present for {have} of {len(rows)} windows (partial npz)")
    return True


def load_collection_model(cfg, collection, model, root, layout, overrides, analyzers, allow_absent):
    """Read and validate every analyzer of one (collection, model)."""
    D = dict(collection=collection, model=model, rows={}, validation={}, sources={}, absent=[], npz={})
    for an in analyzers:
        files, d = find_files(root, collection, an, model, layout, overrides)
        if not files:
            D["absent"].append(an)
            continue
        items, tasks, wins, exact = analyzer_plan(cfg, collection, an)
        rows, lines = read_rows(files, KEEP.get(an, ("scalars", "err_mean")))
        v = validate_rows(rows, analyzer=an, collection=collection, model=model, items=items, tasks=tasks, windows=wins, exact=exact)
        if lines != len(rows):
            raise AggError(f"{an}.{collection}.{model}: {lines} lines != {len(rows)} rows")
        exp_pr = None if collection in cfg.get("custom", {}) else \
            (cfg.get("expected") or {}).get(f"{PREREG_NAME.get(an, an)}.{collection}.{model}")
        if exact and exp_pr and int(exp_pr["windows"]) != v["windows"]:
            raise AggError(f"{an}.{collection}.{model}: {v['windows']} windows != prereg expected {exp_pr['windows']}")
        D["rows"][an] = rows
        D["validation"][an] = v
        D["sources"][an] = dict(files=files, dir=d, sha256={f: sha256(f) for f in files})
        if an in ("t6a", "t6b", "h2lab", "b4", "b6"):
            D["npz"][an] = npz_state(rows, d)
    missing_core = [a for a in D["absent"] if a in CORE]
    if missing_core and not allow_absent:
        raise AggError(f"{collection}.{model}: analyzers {missing_core} absent (pass --allow-absent to skip them)")
    # every full-grid analyzer of the collection must cover the same windows (b6 on setA covers a subset of items)
    ref = None
    for an in ("t6a", "t6b", "h2lab", "b4", "norms128", "b6"):
        if an not in D["rows"]:
            continue
        keys = {(r["unit"], r["window"]) for r in D["rows"][an]}
        if an == "b6" and collection == "setA" and collection not in cfg.get("custom", {}):
            if ref is not None and not keys <= ref:
                raise AggError(f"b6.{collection}.{model}: windows not contained in the other analyzers' windows")
            continue
        if ref is None:
            ref, ref_an = keys, an
        elif keys != ref:
            raise AggError(f"{collection}.{model}: {an} covers {len(keys)} windows, {ref_an} {len(ref)}; "
                           f"{len(keys ^ ref)} differ")
    if "t6a" in D["rows"]:
        D["WA"] = windows_A(D["rows"]["t6a"], D["sources"]["t6a"]["dir"], D["npz"]["t6a"])
    if "t6b" in D["rows"]:
        D["WB"] = windows_B(D["rows"]["t6b"])
    return D


# ------------------------------------------------------------------ statistics on one level
def task_of(c):
    return c.split(":")[0]


def subset(D, tasks):
    tasks = set(tasks)
    out = dict(rows={an: [r for r in rs if r["task"] in tasks] for an, rs in D["rows"].items()})
    for k in ("WA", "WB"):
        if k in D:
            out[k] = [w for w in D[k] if task_of(w["cluster"]) in tasks]
    return out


def degenerate(sub):
    """True if some task of the level has fewer than two clusters in some analyzer (bootstrap CI undefined)."""
    for rs in sub["rows"].values():
        per = defaultdict(set)
        for r in rs:
            per[r["task"]].add(r["cluster"])
        if any(len(v) < 2 for v in per.values()):
            return True
    return False


def S69_branch(st):
    """S69 rule on one model: A if mean dE_P2 < 0 and CI upper < 0; B if > 0 and CI lower > 0; C otherwise."""
    v, ci = st["value"], st["ci95"]
    if v is None or ci is None:
        return "undetermined"
    if v < 0 and ci[1] < 0:
        return "A"
    if v > 0 and ci[0] > 0:
        return "B"
    return "C"


def twohead_share_class(a, b):
    """Neutral class of the two shares over the 2 x L captured (layer, head) pairs. It uses the S36 rule-(3) cut
    points (.80, .50), but the S36 categories ('all_heads', ...) are defined on all 1,824 pairs and are NOT applied
    here (code review 1, F3)."""
    lo = min(a, b)
    return "min(A,B) >= .80" if lo >= 0.80 else "min(A,B) in [.50,.80)" if lo >= 0.50 else "min(A,B) < .50"


def pair_values(rows, fn):
    """S12 pair weighting (code/round1/S36/s36_aggregate.py Grid.pair_value): per (layer, head) pair, the window
    mean within each cluster, clusters equal within task, tasks equal. Returns {(layer, head): value}."""
    acc = defaultdict(lambda: defaultdict(list))
    for r in rows:
        v = fn(r)
        if v is None or not math.isfinite(v):
            continue
        acc[(r["layer"], r["head"])][r["cluster"]].append(v)
    out = {}
    for p, cl in acc.items():
        per_task = defaultdict(list)
        for c, vals in cl.items():
            per_task[task_of(c)].append(float(np.mean(vals)))
        out[p] = float(np.mean([np.mean(v) for v in per_task.values()]))
    return out


def pair_shares(rows, restricted, local, glob_):
    E = lambda k: (lambda r: r["err_mean"][k])   # noqa: E731
    pr, pf, pg = pair_values(rows, E(restricted)), pair_values(rows, E(local)), pair_values(rows, E(glob_))
    pairs = sorted(pr)
    d_rf = np.array([pr[p] - pf[p] for p in pairs])
    d_rg = np.array([pr[p] - pg[p] for p in pairs])
    okA, okB = d_rf <= THR_RF, d_rg < 0
    A, B, X = float(okA.mean()), float(okB.mean()), float((okA & okB).mean())
    return dict(pairs=len(pairs), A=A, B=B, X=X, twohead_share_class=twohead_share_class(A, B),
                d_rf_median=float(np.median(d_rf)), d_rg_median=float(np.median(d_rg)),
                failing=[f"L{p[0]}.h{p[1]}" for p, a, b in zip(pairs, okA, okB) if not (a and b)],
                definition="per (layer, head) pair over the TWO captured heads of every layer (2 x L pairs; not the "
                           "paper's 1,824 all-head pairs): S12 weighting of window err_mean; A = share d_rf <= +.003, "
                           "B = share d_rg < 0, X = both")


def item_summary(values, estimate, kind):
    """Distribution of per-item values: min / quartiles / max, number of items with the sign of the level estimate,
    and the threshold counts relevant to `kind`."""
    vals = np.array([v for v in values.values() if v is not None and math.isfinite(v)], float)
    if not vals.size:
        return None
    q = np.quantile(vals, [0.25, 0.5, 0.75])
    out = dict(n=int(vals.size), min=float(vals.min()), q25=float(q[0]), median=float(q[1]), q75=float(q[2]),
               max=float(vals.max()), unweighted_mean=float(vals.mean()), level_estimate=estimate)
    if estimate is not None and math.isfinite(estimate) and estimate != 0:
        out["n_same_sign_as_estimate"] = int(np.sum(np.sign(vals) == np.sign(estimate)))
    if kind == "closure":
        out["n_ge_0.75"] = int(np.sum(vals >= THR_CLOSE))
    elif kind == "d_rf":
        out["n_le_0.003"] = int(np.sum(vals <= THR_RF))
    elif kind == "d_rg":
        out["n_lt_0"] = int(np.sum(vals < 0))
    elif kind == "capture":
        out["n_ge_0.95"] = int(np.sum(vals >= CAP_HI))
    return out


def per_cluster_mean(wins, fn):
    acc = defaultdict(list)
    for w in wins:
        acc[w["cluster"]].append(fn(w))
    return {c: float(np.mean(v)) for c, v in sorted(acc.items())}


def per_cluster_ratio(wins, fnum, fden):
    num, den = per_cluster_mean(wins, fnum), per_cluster_mean(wins, fden)
    return {c: (num[c] / den[c] if den[c] != 0 else float("nan")) for c in num}


def compute_level(model, sub, with_blocks=True):
    """All statistics of one (collection, model, level)."""
    T.MODELS = (model,)
    m = model
    E = T.E
    H, out = {}, dict(windows={an: len(rs) for an, rs in sub["rows"].items()},
                      clusters={an: len({r["cluster"] for r in rs}) for an, rs in sub["rows"].items()})
    deg = degenerate(sub)
    out["degenerate"] = deg
    per_item = {}

    # ---- (a) fixed-rank pairs from the h2lab rows
    h2 = sub["rows"].get("h2lab")
    if h2:
        fr = {}
        for name, (before, after) in PAIRS_A.items():
            rec = {}
            for kind, sfx in (("diag", "exactexp"), ("P2", "p2")):
                st = capagg.paired_cluster_stat(h2, f"{after}.{sfx}", f"{before}.{sfx}")
                rec[f"dE_{kind}"] = from_capagg(st)
                rec[f"before_{kind}"] = from_capagg(capagg.level_cluster_stat(h2, f"{before}.{sfx}"))
                rec[f"after_{kind}"] = from_capagg(capagg.level_cluster_stat(h2, f"{after}.{sfx}"))
            pc = defaultdict(list)
            for r in h2:
                e = r["err_mean"]
                pc[r["cluster"]].append([e[f"{after}.p2"] - e[f"{before}.p2"], e[f"{after}.exactexp"] - e[f"{before}.exactexp"]])
            pc = {c: np.mean(v, axis=0) for c, v in pc.items()}
            rec["share_P2_of_diag"] = from_capagg(T.multi_cluster_boot(pc, lambda a: a[..., 0] / a[..., 1]))
            rec["S69_branch"] = S69_branch(rec["dE_P2"])
            fr[name] = rec
            for q in ("dE_diag", "dE_P2", "share_P2_of_diag"):
                H[f"a.{name}.{q}"] = rec[q]
        fr["definition"] = ("dE = error(after) - error(before), window err_mean (32 rows incl. the anchor row, the S69 "
                            "with-anchor convention), capagg.paired_cluster_stat; share = dE_P2 / dE_diag, ratio of "
                            "task-equal cluster means, clusters resampled jointly (multi_cluster_boot)")
        out["fixed_rank"] = fr
        H["a.level.local.r8.exactexp"] = fr["g8_l8"]["after_diag"]
        H["a.level.local.r8.p2"] = fr["g8_l8"]["after_P2"]
        H["a.level.global.r8.exactexp"] = fr["g8_l8"]["before_diag"]
        H["a.level.global.r8.p2"] = fr["g8_l8"]["before_P2"]
        H["a.level.global.r1.exactexp"] = fr["g1_l8"]["before_diag"]
        H["a.level.global.r1.p2"] = fr["g1_l8"]["before_P2"]
        for name in ("g8_l8", "g1_l8"):
            before, after = PAIRS_A[name]
            for kind, sfx in (("diag", "exactexp"), ("P2", "p2")):
                vals = per_cluster_mean(h2, lambda r, a=after, b=before, s=sfx: r["err_mean"][f"{a}.{s}"] - r["err_mean"][f"{b}.{s}"])
                est = H[f"a.{name}.dE_{kind}"]["value"]
                per_item[f"{name}.dE_{kind}"] = dict(items=vals, summary=item_summary(vals, est, "diff"))

    # ---- (b) restricted basis, full-history local, frozen global, capture (t6b rows; T6 helpers)
    WB = sub.get("WB")
    if WB:
        b = {}
        for nm, key in (("restricted", f"{TAG}.restricted"), ("local", "local"), ("global", "global"),
                        ("anchor_only", "anchor_only"), ("hprime", f"{TAG}.hprime"), ("hprime_rc", f"{TAG}.hprime_rc"),
                        ("notS", "notS")):
            b[f"err.{nm}"] = from_cmean(T.cmean(WB, E(key)))
        for a_, b_ in (("restricted", "local"), ("restricted", "global"), ("local", "global"), ("hprime", "local"),
                       ("hprime", "global"), ("hprime", "restricted")):
            ka = f"{TAG}.{a_}" if a_ in ("restricted", "hprime") else a_
            kb = f"{TAG}.{b_}" if b_ in ("restricted", "hprime") else b_
            b[f"{a_}_minus_{b_}"] = from_paired(T.paired(WB, E(ka), E(kb)))
        for nm, key in (("capture", f"{TAG}.r8.cap"), ("hprime.capture", f"{TAG}.hprime.cap"), ("notS.capture", "notS.cap")):
            vals = [w["sc"][key] for w in WB]
            q = T.qs(vals, (0.10, 0.25, 0.50, 0.75, 0.90))
            for k, v in q.items():
                b[f"{nm}.{k}"] = V(v)
            b[f"{nm}.frac_ge_95"] = V(float(np.mean(np.asarray(vals) >= CAP_HI)))
            b[f"{nm}.frac_ge_95_cluster"] = from_cmean(T.cmean(WB, lambda w, k=key: float(w["sc"][k] >= CAP_HI)))
            b[f"{nm}.cluster_mean"] = from_cmean(T.cmean(WB, lambda w, k=key: w["sc"][k]))
        b["mass_H.q50"] = V(T.qs([w["sc"][f"{TAG}.M"] for w in WB], (0.5,))["q50"])
        out["basis"] = b
        for k, v in b.items():
            if k.startswith(("hprime", "notS")) or k.startswith("err.hprime") or k.startswith("err.notS"):
                H[f"d.{k}"] = v
            else:
                H[f"b.{k}"] = v
        out["pairs_t6b"] = pair_shares(sub["rows"]["t6b"], f"{TAG}.restricted.r8", "local.r8.exactexp", "global.r8.exactexp")
        for k in ("A", "B", "X"):
            H[f"b.pairs.{k}"] = V(out["pairs_t6b"][k])
        for nm, fa, fb, kind in (("restricted_minus_local", f"{TAG}.restricted", "local", "d_rf"),
                                 ("restricted_minus_global", f"{TAG}.restricted", "global", "d_rg"),
                                 ("hprime_minus_local", f"{TAG}.hprime", "local", "d_rf")):
            vals = per_cluster_mean(WB, lambda w, a=fa, c=fb: w["err"][a] - w["err"][c])
            est = b[nm]["value"]
            per_item[nm] = dict(items=vals, summary=item_summary(vals, est, kind))
        acc = defaultdict(list)
        for w in WB:
            acc[w["cluster"]].append(w["sc"][f"{TAG}.r8.cap"])
        cm = {c: float(np.median(v)) for c, v in sorted(acc.items())}
        per_item["capture_median"] = dict(items=cm, summary=item_summary(cm, b["capture.q50"]["value"], "capture"))
        cf = {c: float(np.mean(np.asarray(v) >= CAP_HI)) for c, v in sorted(acc.items())}
        per_item["capture_frac_ge_95"] = dict(items=cf, summary=item_summary(cf, b["capture.frac_ge_95"]["value"], "fraction"))

    # ---- b4 route: tab:operator candidates, the drop arm, restricted_f128
    b4 = sub["rows"].get("b4")
    if b4:
        lv = {k: from_capagg(capagg.level_cluster_stat(b4, k)) for k in B4_LEVEL_KEYS}
        rec = dict(levels=lv,
                   restricted_minus_local=from_capagg(capagg.paired_cluster_stat(b4, "local.r8.exactexp.restricted_f128", "local.r8.exactexp")),
                   restricted_minus_global=from_capagg(capagg.paired_cluster_stat(b4, "local.r8.exactexp.restricted_f128", "global.r8.exactexp")),
                   gate_zero_minus_drop=from_capagg(capagg.paired_cluster_stat(b4, "gate.anchor_mass.f0.007812.anchor_only", "gate.anchor_mass.f0.007812.drop")))
        rec["pairs"] = pair_shares(b4, "local.r8.exactexp.restricted_f128", "local.r8.exactexp", "global.r8.exactexp")
        out["b4"] = rec
        H["c.err.drop"] = lv["gate.anchor_mass.f0.007812.drop"]
        H["b4.err.restricted_f128"] = lv["local.r8.exactexp.restricted_f128"]
        H["b4.restricted_minus_local"] = rec["restricted_minus_local"]
        H["b4.restricted_minus_global"] = rec["restricted_minus_global"]
        for k in ("A", "B", "X"):
            H[f"b4.pairs.{k}"] = V(rec["pairs"][k])

    # ---- (c)(d) T6 blocks on the t6a windows (+ t6b windows for T6b-2)
    WA = sub.get("WA")
    if WA:
        if deg or not with_blocks:
            out["t6"] = dict(skipped="a task of this level has fewer than two clusters (bootstrap CI undefined)" if deg else "disabled")
            levels = None
            for arm in ("p2", "diag", "gate128_zero", "gate128_p2", "gate128_exactexp", "gate128_p2_projexact"):
                H[f"c.err.{arm}" if arm != "gate128_p2_projexact" else "d.err.projexact"] = from_cmean(T.cmean(WA, E(arm)))
        else:
            WAm, WBm = {m: WA}, ({m: WB} if WB else None)
            levels = T.levels_block(WAm)
            gap = T.gap_block(WAm, levels)
            t6a = T.t6a_block(WAm, levels, gap)
            t6b1 = T.t6b1_block(WAm, levels, gap)
            t6c = T.t6c_block(WAm, levels, gap)
            t6b2 = T.t6b2_block(WAm, WBm, gap) if WBm else None
            blocks = dict(levels=levels, gap=gap, t6a=t6a, t6b1=t6b1, t6c=t6c, t6b2=t6b2)
            blocks["kernel_error"] = T.kernel_block(WAm) if all(not math.isnan(w["wk"]["p2.d"]) for w in WA[:1]) else None
            if t6b2 is not None:
                dec = T.decisions(gap, t6a, t6b1, t6b2, t6c)
                blocks["decisions"] = {k: {kk: vv for kk, vv in v.items() if kk != "both_models"} for k, v in dec.items()}
            out["t6"] = blocks
            for arm in ("p2", "diag", "gate128_zero", "gate128_p2", "gate128_exactexp"):
                st = levels[arm][m]
                H[f"c.err.{arm}"] = V(st["mean"], st["ci95"], mean_noanchor=st["mean_noanchor"], le3=st["le3"])
            st = levels["gate128_p2_projexact"][m]
            H["d.err.projexact"] = V(st["mean"], st["ci95"], mean_noanchor=st["mean_noanchor"])
            for arm in ("gate128_p2", "gate128_zero", "gate128_exactexp"):
                H[f"c.g.{arm}"] = V(gap[arm][m]["g"], gap[arm][m]["g_ci95"])
            for c in CTRL_BASE:
                H[f"c.g.ctrl.{c}"] = V(gap[f"ctrl.{c}_p2"][m]["g"], gap[f"ctrl.{c}_p2"][m]["g_ci95"])
                H[f"c.err.ctrl.{c}"] = V(levels[f"ctrl.{c}_p2"][m]["mean"], levels[f"ctrl.{c}_p2"][m]["ci95"])
                H[f"c.top_minus_ctrl.{c}"] = from_paired(t6c[m]["full"][c]["top_minus_control"])
            H["d.g.projexact"] = from_ratio(t6a[m]["closure_B"])
            H["d.share_B_of_C"] = from_ratio(t6a[m]["share_B_of_C"])
            H["d.delta_BC"] = from_paired(t6a[m]["delta_BC"])
            f = t6b1[m]["full"]
            H["d.g.sink_only"] = from_ratio(f["closure"]["S"])
            H["d.g.gate_or_sink"] = from_ratio(f["closure"]["HS"])
            H["d.g.gate_minus_sink"] = from_ratio(f["closure"]["HmS"])
            H["d.delta_ns"] = from_paired(f["delta_ns"])
            H["d.inc_closure_ns"] = from_ratio(f["inc_closure_ns"])
            H["d.survival"] = from_ratio(f["survival"])
            H["d.sink_share"] = from_ratio(f["sink_share"])
            H["d.pi_S_row_median"] = V(t6b1[m]["sets"]["pi_S_row_median"]["rows_all"])
            H["d.mass_S.q50"] = V(t6b1[m]["sets"]["mass_S"]["window_quantiles"]["q50"])
            H["d.g.hprime128_p2"] = V(gap["hprime128_p2"][m]["g"], gap["hprime128_p2"][m]["g_ci95"])
            for nm, arm in (("gate128_p2", "gate128_p2"), ("projexact", "gate128_p2_projexact"), ("sink_only", "sink_only_p2"),
                            ("hprime128_p2", "hprime128_p2")):
                vals = per_cluster_ratio(WA, lambda w, a=arm: w["err"]["p2"] - w["err"][a], lambda w: w["err"]["p2"] - w["err"]["diag"])
                key = {"gate128_p2": "c.g.gate128_p2", "projexact": "d.g.projexact", "sink_only": "d.g.sink_only",
                       "hprime128_p2": "d.g.hprime128_p2"}[nm]
                per_item[f"closure.{nm}"] = dict(items=vals, summary=item_summary(vals, H[key]["value"], "closure"))

    # ---- optional: S22 basis-layer controls (b6 / b6sub rows)
    b6 = sub["rows"].get("b6")
    if b6:
        M = s22()
        M.MODELS = (m,)
        rows = {"dev": {m: []}, "test": {m: b6}}
        ctrl = M.block_controls(rows)[f"test.{m}.1/128"]
        ang = M.block_angles(rows)[f"test.{m}.1/128"]
        out["b6"] = dict(controls_1_128=ctrl, angles_1_128=ang, windows=len(b6))
        for k, st in ctrl["levels"].items():
            if st:
                H[f"b6.err.{k}"] = V(st["est"], st["ci"])
        H["b6.capture.q50"] = V(ang["capture"]["q50"])

    # ---- generic extra analyzers
    if sub["rows"].get("norms128"):
        rs = sub["rows"]["norms128"]
        keys = sorted(rs[0]["err_mean"])
        out["norms128"] = {k: from_capagg(capagg.level_cluster_stat(rs, k)) for k in keys}
    if sub["rows"].get("qrow"):
        out["qrow"] = dict(windows=len(sub["rows"]["qrow"]), note="validated only; aggregated by code/rebuttal/offline")

    # ---- decision rules at this level
    rules = {}
    if "a.g1_l8.dE_P2" in H:
        rules["S69_branch"] = dict(pair="global.r1->local.r8", dE_P2=H["a.g1_l8.dE_P2"], branch=S69_branch(H["a.g1_l8.dE_P2"]))
        rules["S69_branch_fixed_rank_descriptive"] = dict(pair="global.r8->local.r8", dE_P2=H["a.g8_l8.dE_P2"],
                                                          branch=S69_branch(H["a.g8_l8.dE_P2"]))
    if "c.g.gate128_p2" in H:
        g = H["c.g.gate128_p2"]
        rules["S21_rule3_gate128_p2"] = dict(g=g, closes=bool(g["value"] >= THR_CLOSE))
        closing = sorted(a for a, rec in out["t6"]["gap"].items() if rec[m]["closes_gap"])
        rules["S21_rule3_arms_closing"] = [a for a in closing if "oracle" not in a]
        rules["S21_rule3_oracle_labeled_reaching_threshold"] = [a for a in closing if "oracle" in a]   # cannot establish outcome B
    if "decisions" in out.get("t6", {}):
        rules["T6"] = {k: v[m] for k, v in out["t6"]["decisions"].items()}
    if "b.restricted_minus_local" in H:
        d_rf, d_rg = H["b.restricted_minus_local"], H["b.restricted_minus_global"]
        rules["restricted_basis"] = dict(
            d_rf=d_rf, d_rg=d_rg, d_rf_le_003=bool(d_rf["value"] <= THR_RF), d_rg_lt_0=bool(d_rg["value"] < 0),
            d_rg_ci_upper_lt_0=None if d_rg["ci95"] is None else bool(d_rg["ci95"][1] < 0),
            holds=bool(d_rf["value"] <= THR_RF and d_rg["value"] < 0),
            pairs=dict((k, out["pairs_t6b"][k]) for k in ("pairs", "A", "B", "X", "twohead_share_class")),
            definition="restricted - local <= +.003 (paired point estimate) and restricted - global < 0 (point estimate; "
                       "CI upper < 0 reported too); per-pair shares A/B/X over the two captured heads per layer")
    if "b4.restricted_minus_local" in H:
        rules["restricted_basis_b4_route"] = dict(
            d_rf=H["b4.restricted_minus_local"], d_rg=H["b4.restricted_minus_global"],
            holds=bool(H["b4.restricted_minus_local"]["value"] <= THR_RF and H["b4.restricted_minus_global"]["value"] < 0),
            pairs=dict((k, out["b4"]["pairs"][k]) for k in ("pairs", "A", "B", "X", "twohead_share_class")))
    out["rules"] = rules
    out["headline"] = H
    out["per_item"] = per_item
    return out


# ------------------------------------------------------------------ one (collection, model) job
def levels_of(collection, tasks):
    lv = {"all": list(tasks)}
    fi = [t for t in tasks if t in FILLER_INDEP]
    if fi and len(fi) < len(tasks) and any(t in ("niah", "vt") for t in tasks) and any(t.startswith("lb_") for t in tasks):
        lv["filler_independent"] = fi
    for t in tasks:
        lv[f"task:{t}"] = [t]
    return lv


def run_job(job):
    t0 = time.time()
    cfg = job["cfg"]
    D = load_collection_model(cfg, job["collection"], job["model"], job["root"], job["layout"], job["overrides"],
                              job["analyzers"], job["allow_absent"])
    if not D["rows"]:
        return dict(collection=job["collection"], model=job["model"], absent=D["absent"], levels={}, validation={})
    tasks = analyzer_plan(cfg, job["collection"], "t6a")[1]
    res = dict(collection=job["collection"], model=job["model"], validation=D["validation"], absent=D["absent"],
               npz=D["npz"], sources={an: dict(files=[os.path.relpath(f, S) if str(f).startswith(str(S)) else f
                                                      for f in v["files"]], sha256=v["sha256"]) for an, v in D["sources"].items()},
               levels={})
    for name, tl in levels_of(job["collection"], tasks).items():
        res["levels"][name] = compute_level(job["model"], subset(D, tl), with_blocks=job.get("blocks", True))
        res["levels"][name]["tasks"] = tl
    if job.get("loader_check"):
        res["loader_check"] = loader_check(D, job["model"])
    res["elapsed_s"] = round(time.time() - t0, 1)
    return res


def loader_check(D, model):
    """Acceptance only: our window dicts equal those of the archived T6 load_A / load_B (default paths, TEST_SEQS)."""
    out = {}
    if "WA" in D:
        ref = T.load_A(model)
        out["load_A"] = _same_windows(D["WA"], ref)
    if "WB" in D:
        ref = T.load_B(model)
        out["load_B"] = _same_windows(D["WB"], ref)
    return out


def _same_windows(a, b):
    if len(a) != len(b):
        return dict(equal=False, reason=f"{len(a)} vs {len(b)} windows")
    for x, y in zip(a, b):
        if set(x) != set(y):
            return dict(equal=False, reason=f"fields differ at {x.get('unit')}")
        for k in x:
            if not _eq(x[k], y[k]):
                return dict(equal=False, reason=f"{x['unit']}.{x['window']} field {k}")
    return dict(equal=True, windows=len(a))


def _eq(a, b):
    if isinstance(a, dict):
        return isinstance(b, dict) and set(a) == set(b) and all(_eq(a[k], b[k]) for k in a)
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True)
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b


def run_jobs(jobs, workers):
    workers = max(1, min(int(workers), MAX_WORKERS, len(jobs)))
    if workers == 1:
        return [run_job(j) for j in jobs]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(run_job, jobs))


def assemble(results, cfg, meta):
    agg = dict(meta=meta, config={k: v for k, v in cfg.items() if k != "expected"}, collections={})
    for r in results:
        agg["collections"].setdefault(r["collection"], {})[r["model"]] = r
    return agg


# ------------------------------------------------------------------ markdown of an aggregate
B6_NOTE = " [Set A: 8 items/task (1,2,4,5,6,8,9,11) = 40 clusters, 24 on the filler-independent tasks; not run on Set B]"
HEADLINE_ROWS = [
    ("(a) fixed rank r=8, global->local: dE diag", "a.g8_l8.dE_diag", 4),
    ("(a) fixed rank r=8, global->local: dE P2", "a.g8_l8.dE_P2", 4),
    ("(a) r=8: share dE_P2 / dE_diag", "a.g8_l8.share_P2_of_diag", 3),
    ("(a) global r=1 -> local r=8: dE diag", "a.g1_l8.dE_diag", 4),
    ("(a) global r=1 -> local r=8: dE P2", "a.g1_l8.dE_P2", 4),
    ("(a) r=1->8: share dE_P2 / dE_diag", "a.g1_l8.share_P2_of_diag", 3),
    ("(b) restricted basis (top N/128) error", "b.err.restricted", 4),
    ("(b) full-history local error", "b.err.local", 4),
    ("(b) frozen global error", "b.err.global", 4),
    ("(b) restricted - local", "b.restricted_minus_local", 4),
    ("(b) restricted - global", "b.restricted_minus_global", 4),
    ("(b) capture q25", "b.capture.q25", 3),
    ("(b) capture median", "b.capture.q50", 3),
    ("(b) capture q75", "b.capture.q75", 3),
    ("(b) windows with capture >= .95", "b.capture.frac_ge_95", 3),
    ("(b) share of the 2xL two-captured-head pairs with d_rf <= .003 (A)", "b.pairs.A", 3),
    ("(b) share of the 2xL two-captured-head pairs with d_rg < 0 (B)", "b.pairs.B", 3),
    ("(c) P2 error", "c.err.p2", 4),
    ("(c) diagnostic error", "c.err.diag", 4),
    ("(c) gate128 zero-order", "c.err.gate128_zero", 4),
    ("(c) gate128 + P2", "c.err.gate128_p2", 4),
    ("(c) gate128 + e^t rest", "c.err.gate128_exactexp", 4),
    ("(c) gate128 drop (b4)", "c.err.drop", 4),
    ("(c) closure g gate128_p2", "c.g.gate128_p2", 3),
    ("(c) closure g uniform set", "c.g.ctrl.unif", 3),
    ("(c) closure g next-ranked", "c.g.ctrl.next", 3),
    ("(c) closure g mass-sampled (pas)", "c.g.ctrl.pas", 3),
    ("(c) closure g mass-matched (mm)", "c.g.ctrl.mm", 3),
    ("(c) closure g per-row oracle", "c.g.ctrl.oracle", 3),
    ("(d) projected-only closure", "d.g.projexact", 3),
    ("(d) projected-only error", "d.err.projexact", 4),
    ("(d) share of full-logit reduction", "d.share_B_of_C", 3),
    ("(d) omitted directions E[B]-E[C]", "d.delta_BC", 4),
    ("(d) sink-only closure", "d.g.sink_only", 3),
    ("(d) sink-in-every-arm increment E[S]-E[HuS]", "d.delta_ns", 4),
    ("(d) increment as share of gap", "d.inc_closure_ns", 3),
    ("(d) non-sink part alone closure", "d.g.gate_minus_sink", 3),
    ("(d) restricted basis without sinks: error", "d.err.hprime", 4),
    ("(d) without sinks - global", "d.hprime_minus_global", 4),
    ("(d) without sinks - restricted", "d.hprime_minus_restricted", 4),
    ("(d) without sinks: capture median", "d.hprime.capture.q50", 3),
    ("(d) without sinks exact + P2: closure", "d.g.hprime128_p2", 3),
    ("(d) sink mass median (rows)", "d.pi_S_row_median", 3),
    ("(b6) low-mass tail basis error" + B6_NOTE, "b6.err.tail", 4),
    ("(b6) uniform-set basis error" + B6_NOTE, "b6.err.unif", 4),
    ("(b6) next-ranked basis error" + B6_NOTE, "b6.err.next", 4),
    ("(b6) mass-sampled basis error" + B6_NOTE, "b6.err.pas", 4),
    ("(b6) mass-matched basis error" + B6_NOTE, "b6.err.mm", 4),
]
ITEM_ROWS = ["restricted_minus_local", "restricted_minus_global", "hprime_minus_local", "capture_median",
             "capture_frac_ge_95", "closure.gate128_p2", "closure.projexact", "closure.sink_only", "closure.hprime128_p2",
             "g8_l8.dE_diag", "g8_l8.dE_P2", "g1_l8.dE_diag", "g1_l8.dE_P2"]


def write_aggregate_md(agg, path):
    L = [f"# agg_fresh aggregate ({agg['meta']['mode']})", "",
         f"Generated {agg['meta']['utc']} by `code/rebuttal/agg/agg_fresh.py`. Cluster means (b4 convention: cluster "
         "task:item, clusters equal within task, tasks equal) with 95% cluster bootstrap (2000 resamples, seed 202609102); "
         "ratios and paired differences resample clusters jointly (T6 multi_cluster_boot). Quantiles are over windows.", ""]
    for coll, models in agg["collections"].items():
        for m, res in models.items():
            if not res.get("levels"):
                L += [f"## {coll} / {m}: not run ({res.get('absent')})", ""]
                continue
            lvn = list(res["levels"])
            L += [f"## {coll} / {m}", "", "Windows: " + ", ".join(f"{an} {v['windows']} ({v['clusters']} clusters)"
                                                                    for an, v in res["validation"].items()), ""]
            L += ["| quantity | " + " | ".join(lvn) + " |", "|---|" + "---|" * len(lvn)]
            for lab, key, k in HEADLINE_ROWS:
                cells = [fmtv(res["levels"][n]["headline"].get(key), k) for n in lvn]
                if all(c == "-" for c in cells):
                    continue
                L.append(f"| {lab} | " + " | ".join(cells) + " |")
            L += ["", f"Per-item values (level `all`): min / q25 / median / q75 / max; items with the sign of the level "
                      "estimate; threshold counts", "",
                  "| quantity | n | min | q25 | median | q75 | max | estimate | same sign | threshold count |", "|---|---|---|---|---|---|---|---|---|---|"]
            for q in ITEM_ROWS:
                rec = res["levels"]["all"]["per_item"].get(q)
                if not rec or not rec["summary"]:
                    continue
                s = rec["summary"]
                thr = next((f"{k}: {v}" for k, v in s.items() if k.startswith("n_") and k not in ("n", "n_same_sign_as_estimate")), "-")
                L.append(f"| {q} | {s['n']} | {fmt(s['min'])} | {fmt(s['q25'])} | {fmt(s['median'])} | {fmt(s['q75'])} | "
                         f"{fmt(s['max'])} | {fmt(s['level_estimate'])} | {s.get('n_same_sign_as_estimate', '-')} | {thr} |")
            rl = res["levels"]["all"]["rules"]
            L += ["", "Decision rules (level `all`): " + "; ".join(_rule_line(rl)), ""]
    Path(path).write_text("\n".join(L) + "\n")


def _rule_line(rl):
    out = []
    if "S69_branch" in rl:
        out.append(f"S69 branch {rl['S69_branch']['branch']}")
    if "S21_rule3_gate128_p2" in rl:
        out.append(f"S21 rule (3) gate128_p2 g={fmt(rl['S21_rule3_gate128_p2']['g']['value'], 3)} "
                   f"{'closes' if rl['S21_rule3_gate128_p2']['closes'] else 'does not close'}")
    if "restricted_basis" in rl:
        r = rl["restricted_basis"]
        out.append(f"restricted basis d_rf={fmt(r['d_rf']['value'])} d_rg={fmt(r['d_rg']['value'])} holds={r['holds']} "
                   f"(two captured heads per layer, {r['pairs']['pairs']} pairs: A={fmt(r['pairs']['A'], 3)} "
                   f"B={fmt(r['pairs']['B'], 3)}, {r['pairs']['twohead_share_class']})")
    for k, v in rule_verdicts(rl).items():
        if k.startswith("T6"):
            out.append(f"{k} = {v['verdict']}" + (f" ({fmt(v['value'], 3)})" if v.get("value") is not None else ""))
    return out


# ------------------------------------------------------------------ acceptance
ACCEPT = [
    # label, headline key, digits, {model: printed}, source in the paper
    ("(a) r=8 global->local, dE diag", "a.g8_l8.dE_diag", 4, {"llama": "-.0225", "qwen": "-.0219"}, "intro.tex:15"),
    ("(a) r=8 global->local, dE P2", "a.g8_l8.dE_P2", 4, {"llama": "-.0025", "qwen": "-.0055"}, "intro.tex:15"),
    ("(a) global r=1 -> local r=8, dE diag", "a.g1_l8.dE_diag", 4, {"llama": "-.0496", "qwen": "-.0481"}, "paradox.tex:24"),
    ("(a) global r=1 -> local r=8, dE P2", "a.g1_l8.dE_P2", 4, {"llama": "-.0111", "qwen": "-.0158"}, "paradox.tex:25"),
    ("(b) restricted basis error", "b.err.restricted", 4, {"llama": ".0223", "qwen": ".0289"}, "mechanism.tex:21"),
    ("(b) full-history local error", "b.err.local", 4, {"llama": ".0205", "qwen": ".0268"}, "mechanism.tex:21"),
    ("(b) frozen global error", "b.err.global", 4, {"llama": ".0430", "qwen": ".0487"}, "mechanism.tex:21"),
    ("(b) capture median", "b.capture.q50", 3, {"llama": ".978", "qwen": ".985"}, "mechanism.tex:27"),
    ("(c) closure g gate128_p2", "c.g.gate128_p2", 3, {"llama": ".954", "qwen": ".944"}, "mechanism.tex:37"),
    ("(c) gate128_p2 error", "c.err.gate128_p2", 4, {"llama": ".0228", "qwen": ".0290"}, "mechanism.tex:37"),
    ("(c) gate128 zero-order error", "c.err.gate128_zero", 4, {"llama": ".0272", "qwen": ".0338"}, "mechanism.tex:37"),
    ("(c) gate128 + e^t rest error", "c.err.gate128_exactexp", 4, {"llama": ".0172", "qwen": ".0216"}, "mechanism.tex:37"),
    ("(c) gate128 drop error (b4)", "c.err.drop", 4, {"llama": ".0377", "qwen": ".0450"}, "mechanism.tex:37"),
    ("(d) projected-only closure", "d.g.projexact", 3, {"llama": ".890", "qwen": ".815"}, "mechanism.tex:37"),
    ("(d) sink-only closure", "d.g.sink_only", 3, {"llama": ".316", "qwen": ".418"}, "mechanism.tex:40"),
    # further printed numbers of the same paragraphs
    ("(c) P2 error", "c.err.p2", 4, {"llama": ".0695", "qwen": ".0653"}, "mechanism.tex:37"),
    ("(c) diagnostic error", "c.err.diag", 4, {"llama": ".0205", "qwen": ".0268"}, "mechanism.tex:37"),
    ("(d) projected-only error", "d.err.projexact", 4, {"llama": ".0259", "qwen": ".0339"}, "mechanism.tex:37"),
    ("(d) share of full-logit reduction", "d.share_B_of_C", 2, {"llama": ".93", "qwen": ".86"}, "mechanism.tex:37"),
    ("(d) omitted directions", "d.delta_BC", 4, {"llama": ".0031", "qwen": ".0050"}, "mechanism.tex:37"),
    ("(c) closure mass-sampled set (pas)", "c.g.ctrl.pas", 3, {"llama": ".900", "qwen": ".869"}, "mechanism.tex:37"),
    ("(c) closure per-row oracle", "c.g.ctrl.oracle", 2, {"llama": "1.08", "qwen": "1.20"}, "mechanism.tex:37"),
    ("(d) sink mass median", "d.pi_S_row_median", 2, {"llama": ".83", "qwen": ".36"}, "mechanism.tex:40"),
    ("(d) sink-in-every-arm increment", "d.delta_ns", 4, {"llama": ".0314", "qwen": ".0205"}, "mechanism.tex:40"),
    ("(d) increment as share of gap", "d.inc_closure_ns", 3, {"llama": ".641", "qwen": ".533"}, "mechanism.tex:40"),
    ("(d) restricted without sinks: capture median", "d.hprime.capture.q50", 3, {"llama": ".969", "qwen": ".980"}, "mechanism.tex:40"),
    ("(d) restricted without sinks - global", "d.hprime_minus_global", 4, {"llama": "-.0158", "qwen": "-.0166"}, "mechanism.tex:40"),
    ("(d) restricted without sinks: error", "d.err.hprime", 4, {"llama": ".0273", "qwen": ".0321"}, "mechanism.tex:40"),
    ("(d) restricted without sinks - restricted", "d.hprime_minus_restricted", 4, {"llama": ".0050", "qwen": ".0032"}, "mechanism.tex:40"),
    ("(d) restricted without sinks exact: closure", "d.g.hprime128_p2", 3, {"llama": ".662", "qwen": ".654"}, "mechanism.tex:40"),
    ("(b6) low-mass tail basis error", "b6.err.tail", 4, {"llama": ".0416", "qwen": ".0465"}, "mechanism.tex:31"),
    ("(b) fixed heads: share d_rf <= .003 (b4 route)", "b4.pairs.A", 3, {"llama": ".750", "qwen": ".694"}, "S36 prereg fixed_heads_reference"),
    ("(b) fixed heads: share d_rg < 0 (b4 route)", "b4.pairs.B", 3, {"llama": ".964", "qwen": ".986"}, "S36 prereg fixed_heads_reference"),
    ("(b) fixed heads: share of both (b4 route)", "b4.pairs.X", 3, {"llama": ".732", "qwen": ".681"}, "S36 prereg fixed_heads_reference"),
]


def acceptance_checks(agg):
    out = []
    have_b6 = all("b6" in agg["collections"]["paper"][m]["levels"]["all"] for m in ("llama", "qwen"))
    for lab, key, digits, want, src in ACCEPT:
        if key.startswith("b6.") and not have_b6:
            continue
        for m, w in want.items():
            res = agg["collections"]["paper"].get(m)
            v = res["levels"]["all"]["headline"].get(key) if res and res.get("levels") else None
            got = printed(v["value"], digits) if v and v["value"] is not None else None
            out.append(dict(label=lab, key=key, model=m, paper=w, computed=got, value=v["value"] if v else None,
                            ci95=v["ci95"] if v else None, match=got == w, source=src))
    # "Equal-sized uniform and next-ranked exact sets close at most .12"
    for m in ("llama", "qwen"):
        H = agg["collections"]["paper"][m]["levels"]["all"]["headline"]
        mx = max(H["c.g.ctrl.unif"]["value"], H["c.g.ctrl.next"]["value"])
        out.append(dict(label="(c) uniform/next-ranked closures at most .12", key="max(c.g.ctrl.unif, c.g.ctrl.next)", model=m,
                        paper="<= .12", computed=printed(mx, 2), value=mx, ci95=None, match=round(mx, 2) <= 0.12, source="mechanism.tex:37"))
    return out


def _leaves(a, prefix=""):
    if isinstance(a, dict):
        for k, v in a.items():
            yield from _leaves(v, f"{prefix}.{k}" if prefix else str(k))
    elif isinstance(a, (list, tuple)):
        for i, v in enumerate(a):
            yield from _leaves(v, f"{prefix}[{i}]")
    else:
        yield prefix, a


def _get(d, path):
    cur = d
    for part in re.findall(r"[^.\[\]]+|\[\d+\]", path):
        if part.startswith("["):
            idx = int(part[1:-1])
            if not isinstance(cur, list) or idx >= len(cur):
                return KeyError
            cur = cur[idx]
        else:
            if not isinstance(cur, dict) or part not in cur:
                return KeyError
            cur = cur[part]
    return cur


def cross_check_archived(agg):
    """Full-precision comparison with the archived aggregates computed by the archived scripts."""
    out = {}
    # T6 aggregate.json: every numeric leaf of levels/gap/t6a/t6b1/t6b2/t6c/kernel_error/decisions, per model
    t6 = _jload((S / "results" / "round2" / "T6" / "aggregate.json"))
    n = 0
    worst, bad, missing = 0.0, [], []
    for m in ("llama", "qwen"):
        mine = agg["collections"]["paper"][m]["levels"]["all"]["t6"]
        for blk in ("levels", "gap"):
            for arm, rec in t6[blk].items():
                for path, ref in _leaves(rec.get(m, {})):
                    n, worst = _cmp_leaf(mine[blk].get(arm, {}).get(m, {}), path, ref, f"{blk}.{arm}.{m}.{path}", n, worst, bad, missing)
        for blk in ("t6a", "t6b1", "t6b2", "t6c"):
            for path, ref in _leaves(t6[blk][m]):
                n, worst = _cmp_leaf(mine[blk][m], path, ref, f"{blk}.{m}.{path}", n, worst, bad, missing)
        if t6.get("kernel_error") and mine.get("kernel_error"):
            for X, rec in t6["kernel_error"]["arms"].items():
                for path, ref in _leaves(rec.get(m, {})):
                    n, worst = _cmp_leaf(mine["kernel_error"]["arms"][X][m], path, ref, f"kernel.{X}.{m}.{path}", n, worst, bad, missing)
        if t6.get("kernel_error") and mine.get("kernel_error"):
            for sub_ in ("bound_violations", "pooled_rows"):
                for path, ref in _leaves(t6["kernel_error"][sub_].get(m, {})):
                    n, worst = _cmp_leaf(mine["kernel_error"][sub_][m], path, ref, f"kernel.{sub_}.{m}.{path}", n, worst, bad, missing)
        for k, rec in t6["decisions"].items():
            if m in rec:
                for path, ref in _leaves(rec[m]):
                    n, worst = _cmp_leaf(mine["decisions"].get(k, {}).get(m, {}), path, ref, f"decisions.{k}.{m}.{path}", n, worst, bad, missing)
    out["T6_aggregate_json"] = dict(path="results/round2/T6/aggregate.json", leaves_compared=n, max_abs_diff=worst,
                                    mismatches=bad[:20], n_mismatch=len(bad), missing=missing[:20], n_missing=len(missing),
                                    passed=not bad and not missing)
    # S69 A2_paired.json: with-anchor paired means and CIs (H2 route) vs the h2lab route
    a2 = _jload((S / "results" / "round1" / "S69" / "A2_paired.json"))
    items = {}
    for m in ("llama", "qwen"):
        fr = agg["collections"]["paper"][m]["levels"]["all"]["fixed_rank"]
        for name, key in S69_KEYS.items():
            wa = a2["test"]["pairs"][key][m]["with_anchor"]
            for kind in ("diag", "P2"):
                ref = wa[f"mean_dE_{kind}"]
                mine = fr[name][f"dE_{kind}"]
                a_ = [mine["value"], *mine["ci95"]]
                b_ = [ref["estimate"], *ref["ci95"]]
                d = max(abs(x - y) for x, y in zip(a_, b_))
                items[f"{m}.{name}.dE_{kind}"] = dict(mine=a_, s69=b_, max_abs_diff=d, bitwise=d == 0.0,
                                                      ok=[f"{x:.4f}" for x in a_] == [f"{y:.4f}" for y in b_])
    out["S69_A2_paired_json"] = dict(path="results/round1/S69/A2_paired.json", items=items, passed=all(v["ok"] for v in items.values()),
                                     max_abs_diff=max(v["max_abs_diff"] for v in items.values()),
                                     criterion="estimate and both CI ends equal at 4 decimals (the printed precision)",
                                     note="S69 used the main-campaign H2 arrays (float64 numpy); here the S20 h2lab rows (CPU float32)")
    # S22 aggregate.json: basis-layer control levels (rounded to 6 digits there) and capture median
    if all("b6" in agg["collections"]["paper"][m]["levels"]["all"] for m in ("llama", "qwen")):
        s = _jload((S / "results" / "round1" / "S22" / "aggregate.json"))
        items = {}
        for m in ("llama", "qwen"):
            mine = agg["collections"]["paper"][m]["levels"]["all"]["b6"]
            ref = s["controls"][f"test.{m}.1/128"]["levels"]
            for k, st in ref.items():
                if st:
                    d = abs(mine["controls_1_128"]["levels"][k]["est"] - st["est"])
                    items[f"{m}.{k}"] = dict(mine=mine["controls_1_128"]["levels"][k]["est"], s22=st["est"], abs_diff=d, ok=d <= 1e-12)
            q, qm = s["angles"][f"test.{m}.1/128"]["capture"]["q50"], mine["angles_1_128"]["capture"]["q50"]
            items[f"{m}.capture_q50"] = dict(mine=qm, s22=q, abs_diff=abs(qm - q), ok=abs(qm - q) <= 1e-12)
        out["S22_aggregate_json"] = dict(path="results/round1/S22/aggregate.json", items=items, passed=all(v["ok"] for v in items.values()))
    # b4_test aggregate.json (4-decimal strings)
    b4 = _jload((S / "results" / "b4_test" / "aggregate.json"))
    items = {}
    for m_, key, mean, ci, _ in b4["levels"]:
        if m_ not in ("llama", "qwen") or key not in B4_LEVEL_KEYS:
            continue
        v = agg["collections"]["paper"][m_]["levels"]["all"]["b4"]["levels"][key]
        got = f"{v['value']:.4f}"
        gci = f"[{v['ci95'][0]:.4f},{v['ci95'][1]:.4f}]"
        items[f"{m_}.{key}"] = dict(mine=[got, gci], b4=[mean, ci], ok=(got == mean and gci == ci))
    out["b4_test_aggregate_json"] = dict(path="results/b4_test/aggregate.json", items=items, passed=all(v["ok"] for v in items.values()))
    return out


def _cmp_leaf(mine_root, path, ref, label, n, worst, bad, missing):
    if isinstance(ref, bool) or ref is None or isinstance(ref, str):
        got = _get(mine_root, path) if path else mine_root
        if got is KeyError:
            missing.append(label)
        elif got != ref:
            bad.append(dict(path=label, mine=got, archived=ref))
        return n + 1, worst
    if isinstance(ref, (int, float)):
        got = _get(mine_root, path) if path else mine_root
        if got is KeyError:
            missing.append(label)
            return n, worst
        if isinstance(ref, float) and math.isnan(ref):
            ok = isinstance(got, float) and math.isnan(got)
            d = 0.0
        else:
            d = abs(float(got) - float(ref))
            ok = d <= 1e-12 * max(1.0, abs(float(ref)))
        if not ok:
            bad.append(dict(path=label, mine=got, archived=ref))
        return n + 1, max(worst, d)
    return n, worst


def write_acceptance_md(acc, path):
    L = ["# Acceptance: agg_fresh on the archived test rows (items 4-7)", "",
         f"Generated {acc['utc']}. Sources: " + ", ".join(f"`{v}`" for v in PAPER_SRC.values()) + ".", "",
         f"**Printed-precision checks: {acc['n_match']}/{acc['n_checks']} match.**", "",
         "| quantity | model | paper | computed | value [95% CI] | match | paper source |", "|---|---|---|---|---|---|---|"]
    for c in acc["checks"]:
        ci = f"[{c['ci95'][0]:.5f}, {c['ci95'][1]:.5f}]" if c.get("ci95") else ""
        L.append(f"| {c['label']} | {c['model']} | {c['paper']} | {c['computed']} | {fmt(c['value'], 5)} {ci} | "
                 f"{'yes' if c['match'] else '**NO**'} | {c['source']} |")
    L += ["", "## Full-precision cross-checks against the archived aggregates", ""]
    for k, v in acc["cross_checks"].items():
        extra = (f"{v['leaves_compared']} leaves, max |diff| {v['max_abs_diff']:.3g}, {v['n_mismatch']} mismatches, "
                 f"{v['n_missing']} missing") if "leaves_compared" in v else f"{len(v['items'])} items"
        L.append(f"- `{v['path']}`: passed={v['passed']} ({extra})")
    L += ["", "## Loader equivalence (our window dicts vs archived T6 load_A / load_B)", ""]
    for m, v in acc["loader_check"].items():
        L.append(f"- {m}: " + ", ".join(f"{k} equal={x['equal']} ({x.get('windows', x.get('reason'))})" for k, x in v.items()))
    L += ["", "## Row validation", ""]
    for m, v in acc["validation"].items():
        L.append(f"- {m}: " + ", ".join(f"{an} {x['windows']}/{x['expected']} windows, {x['clusters']} clusters" for an, x in v.items()))
    Path(path).write_text("\n".join(L) + "\n")


# ------------------------------------------------------------------ compare (paper vs fresh)
COMPARE_COLUMNS = (("paper", "paper", "all"), ("paper_filler_indep", "paper", "filler_independent"),
                   ("setA", "setA", "all"), ("setA_filler_indep", "setA", "filler_independent"), ("setB", "setB", "all"))
COLUMN_DOC = {
    "paper": "the paper's analyses recomputed from the archived test rows (20 inputs, 4 per task); equal to the printed "
             "numbers EXCEPT the pair-share rows, which are the two captured heads per layer of the archived rows (the paper "
             "prints 74%/72% and 97%/96% over all 1,824 head-layer pairs)",
    "paper_filler_indep": "the same archived rows on fwe + lb_hotpotqa + lb_2wikimqa (12 inputs)",
    "setA": "Set A, frozen fresh inputs, all five tasks (80 inputs; NIAH/VT share filler text with the archived inputs)",
    "setA_filler_indep": "Set A on fwe + lb_hotpotqa + lb_2wikimqa (48 inputs)",
    "setB": "Set B, new-book synthetic inputs, niah + vt + fwe (48 inputs)",
}
T6_PRIMARY = ("T6a_1_polynomial_localization", "T6a_2_omitted_directions", "T6a_3_reading", "T6b1_1_sink_only",
              "T6b1_2_nonsink_increment", "T6b1_3_reading", "T6b1_4_nonsink_alone", "T6b1_5_sink_controlled",
              "T6b2_1_match_full", "T6b2_2_beats_global", "T6b2_3_gate_closure")
# every frozen rule / reading: (key, label, thresholds used to flag a CI that spans a cut point)
VERDICT_RULES = [
    ("S69_branch", "S69 branch (global r=1 -> local r=8, dE_P2; A: CI < 0)", (0.0,)),
    ("S21_rule3", "S21 rule (3): exact-set closure g(gate128_p2) >= .75", (0.75,)),
    ("T6a_1_polynomial_localization", "T6a-1: projected-only closure >= .75", (0.75,)),
    ("T6a_2_omitted_directions", "T6a-2 (reading): E[proj-only] - E[full-logit], CI vs 0", (0.0,)),
    ("T6a_3_reading", "T6a-3 (reading): share of the full-logit reduction (.75 / .50)", (0.75, 0.50)),
    ("T6b1_1_sink_only", "T6b1-1: sink-only closure >= .75", (0.75,)),
    ("T6b1_2_nonsink_increment", "T6b1-2: sink-in-every-arm increment, CI lower > 0", (0.0,)),
    ("T6b1_3_reading", "T6b1-3 (reading): sink share of the gate's reduction (.90 / .50)", (0.90, 0.50)),
    ("T6b1_4_nonsink_alone", "T6b1-4: non-sink part alone closure >= .75", (0.75,)),
    ("T6b1_5_sink_controlled", "T6b1-5: sink-controlled closure >= .75", (0.75,)),
    ("T6b1_1_sink_only.proj", "T6b1-1 (projected): sink-only closure >= .75", (0.75,)),
    ("T6b1_2_nonsink_increment.proj", "T6b1-2 (projected): increment, CI lower > 0", (0.0,)),
    ("T6b1_3_reading.proj", "T6b1-3 (projected, reading): sink share (.90 / .50)", (0.90, 0.50)),
    ("T6b1_4_nonsink_alone.proj", "T6b1-4 (projected): non-sink alone closure >= .75", (0.75,)),
    ("T6b1_5_sink_controlled.proj", "T6b1-5 (projected): sink-controlled closure >= .75", (0.75,)),
    ("T6b2_1_match_full", "T6b2-1: sink-excluded basis - full-history <= .003", (0.003,)),
    ("T6b2_2_beats_global", "T6b2-2: sink-excluded basis - global, CI upper < 0", (0.0,)),
    ("T6b2_3_gate_closure", "T6b2-3: sink-excluded exact set closure >= .75", (0.75,)),
    ("T6c_top_outperforms", "T6c (descriptive): top-m beats control (unif/next/pas/mm/oracle), full logits", ()),
    ("restricted_d_rf", "restricted - full-history <= +.003 (point estimate)", (0.003,)),
    ("restricted_d_rg", "restricted - global < 0 (point estimate; CI upper reported)", (0.0,)),
]
SHORT_READING = (("lowers the error further", "lowers further"), ("raises the error", "raises"),   # order matters: the
                 ("no detectable difference", "no detectable difference"),                      # 'more than half but not
                 ("captures most of the full-logit", "proj-only captures most"),                # nearly all' text also
                 ("much better than the projected", "full-logit much better"),                  # contains 'nearly all'
                 ("both parts contribute", "both parts contribute"),
                 ("more than half but not nearly all", "more than half, not nearly all"),
                 ("captures nearly all of the gate", "nearly all"), ("at most half", "at most half"))


def _short(reading):
    for k, v in SHORT_READING:
        if k in reading:
            return v
    return reading


def _level(aggs, coll, level, m):
    a = aggs.get(coll)
    if not a:
        return None
    res = a["collections"].get(coll, {}).get(m)
    if not res or not res.get("levels"):
        return None
    return res["levels"].get(level)


def rule_verdicts(rl):
    """Every frozen rule and reading of one level: {key: dict(verdict, value, ci95, kind, ci_spans_cut)}."""
    out = {}
    for key, label, cuts in VERDICT_RULES:
        rec = None
        if key == "S69_branch" and "S69_branch" in rl:
            v = rl["S69_branch"]["dE_P2"]
            rec = dict(verdict=rl["S69_branch"]["branch"], value=v["value"], ci95=v["ci95"], kind="branch")
        elif key == "S21_rule3" and "S21_rule3_gate128_p2" in rl:
            g = rl["S21_rule3_gate128_p2"]["g"]
            rec = dict(verdict=rl["S21_rule3_gate128_p2"]["closes"], value=g["value"], ci95=g["ci95"], kind="bool")
        elif key == "T6c_top_outperforms" and "T6" in rl and key in rl["T6"]:
            full = rl["T6"][key]["full"]
            rec = dict(verdict=f"{sum(full.values())}/{len(full)}", value=None, ci95=None, kind="count",
                       detail={c: bool(b) for c, b in full.items()})
        elif key.startswith("T6") and "T6" in rl and key in rl["T6"]:
            d = rl["T6"][key]
            num = next((k for k in ("closure", "delta_BC", "share_B_of_C", "delta_ns", "sink_share", "diff") if k in d), None)
            if "reading" in d:
                rec = dict(verdict=_short(d["reading"]), reading=d["reading"], kind="reading")
            elif d.get("defined") is False:
                rec = dict(verdict="undefined", kind="bool")
            else:
                rec = dict(verdict=d.get("holds"), kind="bool")
            rec.update(value=d.get(num) if num else None, ci95=d.get("ci95"))
        elif key == "restricted_d_rf" and "restricted_basis" in rl:
            r = rl["restricted_basis"]
            rec = dict(verdict=r["d_rf_le_003"], value=r["d_rf"]["value"], ci95=r["d_rf"]["ci95"], kind="bool")
        elif key == "restricted_d_rg" and "restricted_basis" in rl:
            r = rl["restricted_basis"]
            rec = dict(verdict=r["d_rg_lt_0"], value=r["d_rg"]["value"], ci95=r["d_rg"]["ci95"], kind="bool",
                       ci_upper_lt_0=r["d_rg_ci_upper_lt_0"])
        if rec is None:
            continue
        ci = rec.get("ci95")
        rec["ci_spans_cut"] = None if not ci or not cuts else bool(any(ci[0] <= c <= ci[1] for c in cuts))
        rec["label"] = label
        out[key] = rec
    return out


def verdict_table(aggs, models):
    """Frozen rules: verdict per model x collection, with the paper's verdict for comparison (Mistral: the common
    Llama/Qwen paper verdict when they agree)."""
    cols = [c for c in COMPARE_COLUMNS if c[0] != "paper_filler_indep"]
    V_ = {m: {col: (rule_verdicts(lv["rules"]) if (lv := _level(aggs, coll, level, m)) else None) for col, coll, level in cols}
          for m in models}
    rows = []
    for key, label, _ in VERDICT_RULES:
        row = dict(key=key, label=label, cells={})
        for m in models:
            ref = (V_[m]["paper"] or {}).get(key)
            if ref is None and m not in ("llama", "qwen"):
                rl, rq = (V_.get("llama", {}).get("paper") or {}).get(key), (V_.get("qwen", {}).get("paper") or {}).get(key)
                ref = rl if rl and rq and rl["verdict"] == rq["verdict"] else None
                ref_note = "common Llama/Qwen paper verdict" if ref else "no common paper verdict"
            else:
                ref_note = "paper verdict of this model"
            for col, _, _ in cols:
                v = (V_[m][col] or {}).get(key)
                if v is None:
                    continue
                cell = dict(v)
                cell["paper_verdict"] = ref["verdict"] if ref else None
                cell["paper_reference"] = ref_note
                cell["differs_from_paper"] = None if ref is None else bool(v["verdict"] != ref["verdict"])
                row["cells"][f"{m}.{col}"] = cell
        if row["cells"]:
            rows.append(row)
    diffs = [dict(rule=r["key"], column=c, verdict=x["verdict"], paper=x["paper_verdict"], value=x.get("value"), ci95=x.get("ci95"),
                  ci_spans_cut=x.get("ci_spans_cut"))
             for r in rows for c, x in r["cells"].items() if x["differs_from_paper"]]
    return dict(columns=[f"{m}.{c[0]}" for m in models for c in cols], rows=rows, differences_from_paper=diffs,
                note="verdict = the frozen rule applied unchanged; value [95% CI] = the number it rests on; ci_spans_cut = the "
                     "CI contains a cut point of the rule (the verdict is not resolved by the data at 95%)")


def compare(paper_agg, fresh_agg, models):
    aggs = {"paper": paper_agg, "setA": fresh_agg, "setB": fresh_agg}
    out = dict(columns=[c[0] for c in COMPARE_COLUMNS], column_doc=COLUMN_DOC, models={}, joint={})
    for m in models:
        rec = dict(quantities={}, decisions={})
        for lab, key, k in HEADLINE_ROWS:
            row = {}
            for col, coll, level in COMPARE_COLUMNS:
                lv = _level(aggs, coll, level, m)
                row[col] = lv["headline"].get(key) if lv else None
            if any(v for v in row.values()):
                rec["quantities"][key] = dict(label=lab, digits=k, **row)
        for col, coll, level in COMPARE_COLUMNS:
            lv = _level(aggs, coll, level, m)
            if not lv:
                continue
            d = {k: v["verdict"] for k, v in rule_verdicts(lv["rules"]).items()}
            rl = lv["rules"]
            if "restricted_basis" in rl:
                r = rl["restricted_basis"]
                d["restricted_d_rg_ci_upper_lt_0"] = r["d_rg_ci_upper_lt_0"]
                d["twohead_pairs_A"], d["twohead_pairs_B"] = r["pairs"]["A"], r["pairs"]["B"]
                d["twohead_pairs_share_class"] = r["pairs"]["twohead_share_class"]
            rec["decisions"][col] = d
        out["models"][m] = rec
    for col, _, _ in COMPARE_COLUMNS:          # joint over models, booleans AND readings (code review 1, F2)
        present = [m for m in models if col in out["models"][m]["decisions"]]
        if not present:
            continue
        j = {"models": present, "rules": {}}
        keys = [k for k, _, _ in VERDICT_RULES] + ["restricted_d_rg_ci_upper_lt_0", "twohead_pairs_share_class"]
        for k in keys:
            vals = {m: out["models"][m]["decisions"][col].get(k) for m in present}
            if all(v is None for v in vals.values()):
                continue
            rec = dict(values=vals, same_across_models=len({json.dumps(v) for v in vals.values()}) == 1)
            if all(isinstance(v, bool) for v in vals.values()):
                rec["all_models"] = all(vals.values())
            if k == "S69_branch":
                rec["joint_branch"] = ("A" if all(v == "A" for v in vals.values()) else
                                       "B" if all(v == "B" for v in vals.values()) else "C")
            j["rules"][k] = rec
        j["rules_not_same_across_models"] = [k for k, r in j["rules"].items() if not r["same_across_models"]]
        out["joint"][col] = j
    out["verdicts"] = verdict_table(aggs, models)
    return out


def _vcell(x, bold):
    v = x["verdict"]
    s = v if isinstance(v, str) else str(v)
    if x.get("value") is not None:              # errors / error differences (|v| < .1): 4 decimals; closures, shares: 3
        k = 4 if abs(x["value"]) < 0.1 else 3
        s += f" ({fmt(x['value'], k)}"
        s += f" [{fmt(x['ci95'][0], k)}, {fmt(x['ci95'][1], k)}])" if x.get("ci95") else ")"
    if x.get("ci_spans_cut"):
        s += " CI spans cut"
    return f"**{s} (paper: {x['paper_verdict']})**" if bold else s


def write_verdicts_md(vt, models, L):
    cols = [c for c, _, _ in COMPARE_COLUMNS if c != "paper_filler_indep"]
    L += ["## Frozen rules: verdict per model x collection", "",
          vt["note"] + ". Bold = differs from the paper's verdict (for Mistral: from the common Llama/Qwen paper verdict).", ""]
    for m in models:
        present = [c for c in cols if any(f"{m}.{c}" in r["cells"] for r in vt["rows"])]
        L += [f"### {m}", "", "| rule | " + " | ".join(present) + " |", "|---|" + "---|" * len(present)]
        for r in vt["rows"]:
            cells = []
            for c in present:
                x = r["cells"].get(f"{m}.{c}")
                cells.append("-" if x is None else _vcell(x, bool(x["differs_from_paper"])))
            L.append(f"| {r['label']} | " + " | ".join(cells) + " |")
        L.append("")
    if vt["differences_from_paper"]:
        L += ["Differences from the paper's verdict:", ""]
        for d in vt["differences_from_paper"]:
            ci = f" [{fmt(d['ci95'][0], 3)}, {fmt(d['ci95'][1], 3)}]" if d.get("ci95") else ""
            L.append(f"- {d['rule']} on {d['column']}: {d['verdict']} (paper: {d['paper']}); value {fmt(d['value'], 3)}{ci}"
                     f"{'; the CI spans the cut point' if d.get('ci_spans_cut') else ''}")
    else:
        L.append("No verdict differs from the paper's.")
    L.append("")
    return L


def write_compare_md(cmp_, path):
    cols = cmp_["columns"]
    L = ["# Paper vs fresh inputs", ""] + [f"- **{c}**: {cmp_['column_doc'][c]}" for c in cols] + [
        "", "Mistral has no paper value. Cluster means [95% cluster bootstrap]. Pair-share rows (A, B) are over the two "
        "captured heads of every layer (2 x L pairs: Llama 56, Qwen 72, Mistral 64), never all heads. (b6) rows: Set A uses "
        "8 items per task (40 clusters; 24 on the filler-independent tasks).", ""]
    for m, rec in cmp_["models"].items():
        L += [f"## {m}", "", "| quantity | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
        for key, q in rec["quantities"].items():
            L.append(f"| {q['label']} | " + " | ".join(fmtv(q.get(c), q["digits"]) for c in cols) + " |")
        keys = sorted({k for d in rec["decisions"].values() for k in d})
        L += ["", "| decision rule | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
        for k in keys:
            cells = []
            for c in cols:
                v = rec["decisions"].get(c, {}).get(k, "-")
                cells.append(fmt(v, 3) if isinstance(v, float) else str(v))
            L.append(f"| {k} | " + " | ".join(cells) + " |")
        L.append("")
    L += ["## Joint over models (per column; booleans and readings)", ""]
    for col, j in cmp_["joint"].items():
        nd = j["rules_not_same_across_models"]
        L.append(f"- {col} ({', '.join(j['models'])}): " + ("every rule and reading gives the same verdict on every model" if not nd else
                 "NOT the same across models: " + "; ".join(f"{k} = {j['rules'][k]['values']}" for k in nd)))
    L.append("")
    L = write_verdicts_md(cmp_["verdicts"], list(cmp_["models"]), L)
    Path(path).write_text("\n".join(L) + "\n")


# ------------------------------------------------------------------ head-level stability (see stability.py)
def _op(op, x, t):
    return {"<=": x <= t, "<": x < t, ">=": x >= t, ">": x > t}[op]


def confusion(pred, act):
    pred, act = np.asarray(pred, bool), np.asarray(act, bool)
    tp, fp = int((pred & act).sum()), int((pred & ~act).sum())
    fn, tn = int((~pred & act).sum()), int((~pred & ~act).sum())
    n = tp + fp + fn + tn
    rec = dict(n=n, tp=tp, fp=fp, fn=fn, tn=tn,
               precision=tp / (tp + fp) if tp + fp else None, recall=tp / (tp + fn) if tp + fn else None,
               specificity=tn / (tn + fp) if tn + fp else None, agreement=(tp + tn) / n if n else None,
               predicted_positive_rate=(tp + fp) / n if n else None, actual_positive_rate=(tp + fn) / n if n else None)
    rec["balanced_accuracy"] = (None if rec["recall"] is None or rec["specificity"] is None
                                else (rec["recall"] + rec["specificity"]) / 2)
    return rec


def pearson(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.std(x[ok]) == 0 or np.std(y[ok]) == 0:
        return float("nan")
    return float(np.corrcoef(x[ok], y[ok])[0, 1])


# ------------------------------------------------------------------ predictor -> outcome threshold rules
NAMED = {  # outcome / predictor shortcuts: (analyzer, field, key, minus_key)
    "d_rf": ("t6b", "err_mean", f"{TAG}.restricted.r8", "local.r8.exactexp"),
    "d_rg": ("t6b", "err_mean", f"{TAG}.restricted.r8", "global.r8.exactexp"),
    "d_hl": ("t6b", "err_mean", f"{TAG}.hprime.r8", "local.r8.exactexp"),
    "capture": ("t6b", "scalars", f"{TAG}.r8.cap", None),
    "mass_H": ("t6a", "scalars", "mass_H", None),
    "mass_S": ("t6a", "scalars", "mass_S", None),
    "tail_mass_128": ("b4", "scalars", f"{TAG}.tail_mass", None),
    "ess": ("b4", "scalars", "ess", None),
    "anchor_entropy": ("b4", "scalars", "anchor_entropy", None),
    "gap_p2_minus_gate": ("t6a", "err_mean", "p2", "gate128_p2"),
    "dE_diag_g8l8": ("h2lab", "err_mean", "local.r8.exactexp", "global.r8.exactexp"),
    "dE_P2_g8l8": ("h2lab", "err_mean", "local.r8.p2", "global.r8.p2"),
}
def parse_spec(spec):
    """'name' (NAMED) or 'analyzer:field:key' or 'analyzer:field:keyA - keyB'."""
    if spec in NAMED:
        return NAMED[spec]
    parts = spec.split(":", 2)
    if len(parts) != 3:
        raise SystemExit(f"bad spec {spec!r}: use a name from {sorted(NAMED)} or analyzer:field:key[ - key2]")
    an, field, key = parts
    a, _, b = key.partition(" - ")
    return (an, field, a.strip(), b.strip() or None)


def fit_threshold(x, y):
    """Threshold t and direction maximising balanced accuracy of 'x >= t' (ge) or 'x <= t' (le) for the binary y."""
    x, y = np.asarray(x, float), np.asarray(y, bool)
    ok = np.isfinite(x)
    x, y = x[ok], y[ok]
    P, N = int(y.sum()), int((~y).sum())
    if P == 0 or N == 0:
        return None
    xs = np.unique(x)
    cands = np.concatenate([[xs[0] - 1.0], (xs[:-1] + xs[1:]) / 2, [xs[-1] + 1.0]])
    order = np.argsort(x)
    xsort, ysort = x[order], y[order]
    best = None
    for direction in ("ge", "le"):
        idx = np.searchsorted(xsort, cands, side="left")        # count of x < t
        pos_below = np.concatenate([[0], np.cumsum(ysort)])[idx]
        neg_below = idx - pos_below
        if direction == "ge":                                   # predict positive if x >= t
            tp, fp = P - pos_below, N - neg_below
        else:                                                   # predict positive if x <= t: x < t  or x == t (no ties at midpoints)
            idx2 = np.searchsorted(xsort, cands, side="right")
            pb2 = np.concatenate([[0], np.cumsum(ysort)])[idx2]
            tp, fp = pb2, idx2 - pb2
        bal = (tp / P + (N - fp) / N) / 2
        i = int(np.argmax(bal))
        cand = (float(bal[i]), direction, float(cands[i]))
        if best is None or cand[0] > best[0] + 1e-15:
            best = cand
    return dict(threshold=best[2], direction=best[1], balanced_accuracy_fit=best[0])


def apply_threshold(rule, x):
    x = np.asarray(x, float)
    return x >= rule["threshold"] if rule["direction"] == "ge" else x <= rule["threshold"]


def load_rows_for(cfg, collection, model, root, layout, overrides, analyzers, keep=None):
    """Validated rows of several analyzers of one (collection, model); absent analyzers are left out."""
    out = {}
    for an in analyzers:
        files, _ = find_files(root, collection, an, model, layout, overrides)
        if not files:
            continue
        items, tasks, wins, exact = analyzer_plan(cfg, collection, an)
        rows, _ = read_rows(files, keep or ("scalars", "err_mean", "err_le03", "vec_mean", "vec_max"))
        validate_rows(rows, analyzer=an, collection=collection, model=model, items=items, tasks=tasks, windows=wins, exact=exact)
        out[an] = rows
    return out


# ------------------------------------------------------------------ fields
def list_fields(rows_by_an):
    out = {}
    for an, rs in rows_by_an.items():
        r = rs[0]
        rec = {}
        for field in ("scalars", "vec_mean", "vec_max"):
            if field in r:
                rec[field] = sorted(k for k, v in r[field].items() if isinstance(v, (int, float)))
                lists = sorted(k for k, v in r[field].items() if isinstance(v, list))
                if lists:
                    rec[f"{field}_lists"] = lists
        rec["err_mean_keys"] = len(r.get("err_mean", {}))
        out[an] = rec
    return out


def read_first_rows(files):
    with open(files[0]) as fh:
        return [json.loads(fh.readline())]


# ------------------------------------------------------------------ CLI
def meta_block(mode, args):
    return dict(mode=mode, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), argv=sys.argv,
                code_sha256={str(p.relative_to(S)): sha256(p) for p in (HERE / "agg_fresh.py", T6_PATH, S22_PATH, S / "code/anchor/capagg.py",
                                                                         S / "code/anchor/b4_aggregate.py", S / "code/anchor/rankstats.py")},
                bootstrap=dict(reps=capagg.BOOTSTRAP_REPS, seed=capagg.BOOTSTRAP_SEED), numpy=np.__version__)


def cmd_acceptance(args):
    cfg = load_config(args.prereg)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    analyzers = list(CORE) + (["b6"] if not args.no_b6 else [])
    jobs = [dict(cfg=cfg, collection="paper", model=m, root=None, layout=None, overrides={}, analyzers=analyzers,
                 allow_absent=False, loader_check=True) for m in ("llama", "qwen")]
    t0 = time.time()
    results = run_jobs(jobs, args.workers)
    agg = assemble(results, cfg, meta_block("acceptance", args))
    agg["meta"]["elapsed_s"] = round(time.time() - t0, 1)
    jdump(agg, out / "aggregate.json")
    write_aggregate_md(agg, out / "aggregate.md")
    checks = acceptance_checks(agg)
    acc = dict(utc=agg["meta"]["utc"], checks=checks, n_checks=len(checks), n_match=sum(c["match"] for c in checks),
               mismatches=[c for c in checks if not c["match"]], cross_checks=cross_check_archived(agg),
               loader_check={r["model"]: r.get("loader_check") for r in results},
               validation={r["model"]: r["validation"] for r in results})
    acc["passed"] = (acc["n_match"] == acc["n_checks"] and all(v["passed"] for v in acc["cross_checks"].values())
                     and all(x["equal"] for v in acc["loader_check"].values() for x in v.values()))
    jdump(acc, out / "acceptance.json")
    write_acceptance_md(acc, out / "acceptance.md")
    rows_by_an = {an: read_first_rows(find_files(None, "paper", an, "llama", None, {})[0]) for an in analyzers}
    jdump(list_fields(rows_by_an), out / "fields.json")
    print(json.dumps(dict(passed=acc["passed"], printed=f"{acc['n_match']}/{acc['n_checks']}",
                          mismatches=[(c["label"], c["model"], c["paper"], c["computed"]) for c in acc["mismatches"]],
                          cross_checks={k: v["passed"] for k, v in acc["cross_checks"].items()},
                          loader_check=acc["loader_check"], elapsed_s=agg["meta"]["elapsed_s"]), indent=1))
    return 0 if acc["passed"] else 1


def add_custom(cfg, specs):
    for spec in specs or []:
        name, items, tasks = spec.split(":")
        cfg.setdefault("custom", {})[name] = dict(items=[int(i) for i in items.split(",")], tasks=tasks.split(","))
    return cfg


def cmd_run(args):
    cfg = add_custom(load_config(args.prereg), args.collection_spec)
    models = args.models.split(",") if args.models else cfg["models"]
    colls = args.collections.split(",")
    analyzers = args.analyzers.split(",") if args.analyzers else list(CORE) + list(OPTIONAL)
    overrides = parse_overrides(args.src)
    out = Path(args.out)
    if str(out.resolve()).startswith(str((S / "iclr.rank").resolve())) or "/iclr.rank/" in str(out.resolve()):
        raise SystemExit("refusing to write under iclr.rank")
    out.mkdir(parents=True, exist_ok=True)
    jobs = [dict(cfg=cfg, collection=c, model=m, root=args.root, layout=args.layout, overrides=overrides,
                 analyzers=analyzers, allow_absent=args.allow_absent) for c in colls for m in models]
    t0 = time.time()
    results = run_jobs(jobs, args.workers)
    agg = assemble(results, cfg, meta_block("run", args))
    agg["meta"]["elapsed_s"] = round(time.time() - t0, 1)
    jdump(agg, out / "aggregate.json")
    write_aggregate_md(agg, out / "aggregate.md")
    summary = dict(aggregate=str(out / "aggregate.json"),
                   validation={f"{r['collection']}.{r['model']}": {an: f"{v['windows']}/{v['expected']}" for an, v in r["validation"].items()}
                               for r in results}, absent={f"{r['collection']}.{r['model']}": r["absent"] for r in results if r["absent"]})
    paper = Path(args.paper)
    if paper.exists():
        pagg = _jload(paper)
        cmp_ = compare(pagg, agg, models)
        jdump(cmp_, out / "compare.json")
        write_compare_md(cmp_, out / "compare.md")
        summary.update(compare=str(out / "compare.json"),
                       verdicts_differing_from_paper=[(d["rule"], d["column"], d["verdict"], d["paper"])
                                                      for d in cmp_["verdicts"]["differences_from_paper"]])
        if not args.no_heads:
            import stability as ST
            heads, pred = ST.run(cfg, args.root, args.layout, overrides, models, args.workers)
            jdump(heads, out / "heads.json")
            jdump(pred, out / "predict.json")
            ST.write_md(heads, pred, out / "heads.md")
            summary.update(heads=str(out / "heads.json"), predict=str(out / "predict.json"))
        if not args.no_tables:
            import response_tables as RT
            RT.build(pagg, agg, out)
            summary["response_tables"] = str(out / "response_tables.md")
    else:
        summary["compare"] = f"skipped: {paper} not found (run the acceptance subcommand first)"
    print(json.dumps(summary, indent=1))
    return 0


def cmd_compare(args):
    pagg, fagg = _jload(args.paper), _jload(args.fresh)
    cmp_ = compare(pagg, fagg, args.models.split(","))
    out = Path(args.out)
    jdump(cmp_, out / "compare.json")
    write_compare_md(cmp_, out / "compare.md")
    print(out / "compare.md")
    return 0


def cmd_predict(args):
    """Any predictor (name or analyzer:field:key[ - key2]) -> a frozen pair rule, pair level, fitted on archived pairs."""
    import stability as ST
    cfg = add_custom(load_config(args.prereg), args.collection_spec)
    if args.outcome not in ST.RULES:
        raise SystemExit(f"--outcome must be one of {list(ST.RULES)}")
    an, field, key, minus = parse_spec(args.predictor)
    extra = {"__predictor__": (an, field, key, minus)}
    analyzers = sorted(set(ST.NEEDED) | {an})
    sd = ST.SIDES[args.side]
    res = []
    for m in args.models.split(","):
        arch = load_rows_for(cfg, "paper", m, None, None, {}, analyzers)
        fresh = load_rows_for(cfg, sd["fresh"], m, args.root, args.layout, parse_overrides(args.src), analyzers)
        ga, gf = ST.PairGrid(arch, sd["tasks"], extra), ST.PairGrid(fresh, sd["tasks"], extra)
        la, lf = ST.rule_labels(ga, args.outcome)[0], ST.rule_labels(gf, args.outcome)[0]
        res.append(dict(model=m, side=args.side, side_label=sd["label"], **ST.predictor_transfer(
            ga.quant("__predictor__"), la, gf.quant("__predictor__"), lf, args.predictor, args.outcome, f"{m} archived pairs")))
    if args.out:
        jdump(res, args.out)
    print(json.dumps(res, indent=1, default=_json_default))
    return 0


def cmd_fields(args):
    cfg = load_config(args.prereg)
    rows_by_an = {}
    for an in list(CORE) + list(OPTIONAL):
        files, _ = find_files(args.root, args.collection, an, args.model, args.layout, parse_overrides(args.src))
        if files:
            rows_by_an[an] = read_first_rows(files)
    print(json.dumps(list_fields(rows_by_an), indent=1))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--prereg", default=str(PREREG), help="prereg.json (items/models); defaults are used if absent")
    common.add_argument("--workers", type=int, default=4, help=f"worker processes (capped at {MAX_WORKERS})")
    a = sub.add_parser("acceptance", parents=[common])
    a.add_argument("--out", default=str(S / "results" / "rebuttal" / "agg" / "acceptance"))
    a.add_argument("--no-b6", action="store_true", help="skip the archived S22 b6_subspace rows")
    r = sub.add_parser("run", parents=[common])
    r.add_argument("--root", required=True, help="sweep output root (pod_driver: <pod_run>/out)")
    r.add_argument("--collections", default="setA,setB")
    r.add_argument("--collection-spec", action="append", help="custom collection NAME:items:tasks, e.g. dry:4:niah")
    r.add_argument("--models", default=None, help="default: prereg models (llama,qwen,mistral)")
    r.add_argument("--analyzers", default=None, help=f"default: {','.join(CORE + OPTIONAL)} (absent optional ones are skipped)")
    r.add_argument("--layout", default="{root}/{collection}/{analyzer}/{model}",
                   help="directory template; a capsweep group level (<...>/<group>/<analyzer>/<model>) is found automatically")
    r.add_argument("--src", action="append", help="override: COLLECTION.ANALYZER=GLOB (with {model}) for the summary files")
    r.add_argument("--allow-absent", action="store_true", help="skip (collection, model, analyzer) combinations with no rows")
    r.add_argument("--out", default=str(S / "results" / "rebuttal" / "agg" / "fresh"))
    r.add_argument("--paper", default=str(S / "results" / "rebuttal" / "agg" / "acceptance" / "aggregate.json"))
    r.add_argument("--no-heads", action="store_true", help="skip the head-level stability / threshold-transfer block")
    r.add_argument("--no-tables", action="store_true", help="skip response_tables.{md,json}")
    c = sub.add_parser("compare", parents=[common])
    c.add_argument("--paper", required=True)
    c.add_argument("--fresh", required=True)
    c.add_argument("--models", default="llama,qwen,mistral")
    c.add_argument("--out", required=True)
    p = sub.add_parser("predict", parents=[common])
    p.add_argument("--root", required=True)
    p.add_argument("--collection", default="setA")
    p.add_argument("--collection-spec", action="append", help="custom collection NAME:items:tasks")
    p.add_argument("--models", default="llama,qwen")
    p.add_argument("--layout", default="{root}/{collection}/{analyzer}/{model}")
    p.add_argument("--src", action="append")
    p.add_argument("--predictor", required=True, help=f"name ({', '.join(sorted(NAMED))}) or analyzer:field:key[ - key2]")
    p.add_argument("--outcome", required=True, help="a pair rule of stability.RULES, e.g. 'd_rf <= .003', 'closure_gate128_p2 >= .75'")
    p.add_argument("--side", default="setB", choices=("setB", "setA_filler_indep", "setA_all"))
    p.add_argument("--out", default=None)
    f = sub.add_parser("fields", parents=[common])
    f.add_argument("--root", default=None)
    f.add_argument("--collection", default="paper")
    f.add_argument("--model", default="llama")
    f.add_argument("--layout", default="{root}/{collection}/{analyzer}/{model}")
    f.add_argument("--src", action="append")
    args = ap.parse_args(argv)
    try:
        return {"acceptance": cmd_acceptance, "run": cmd_run, "compare": cmd_compare, "predict": cmd_predict,
                "fields": cmd_fields}[args.cmd](args)
    except AggError as exc:
        print(f"AGGREGATION ASSERTION FAILED: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
