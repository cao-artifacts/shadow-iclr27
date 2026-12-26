"""capagg: the cluster aggregation used by every capsweep analysis (plan step S07).

A thin wrapper so that new capture analyses aggregate exactly like the preregistered b4 tables:
windows are averaged within a cluster (task:seq), clusters weigh equally within a task and tasks
equally, and the 95% interval is a cluster bootstrap within task, 2000 resamples, seed 202609102.
The three functions below are re-exported unchanged from code/anchor/b4_aggregate.py (the archived
original, not modified), so a capsweep result aggregated here matches results/b4_test/aggregate.*
digit for digit.

    cluster_bootstrap(values_by_cluster, reps=2000, seed=202609102)
    level_cluster_stat(rows, key, field="err_mean")
    paired_cluster_stat(rows, key_a, key_b, field="err_mean")
    spearman(x, y)                 average ranks for ties (from rankstats; NOT b4_aggregate.spearman)
    load_rows(root)                every <root>/*/summary.jsonl row (a capsweep --out or results/b4_*)
    fmt_level(stat)                ('0.0272', '[0.0261,0.0282]') in the b4 table format

Per-cluster differences and the small-sample sensitivity functions (sign counts, stratified t
intervals, sign-flip tests, leave-one-task-out) belong to plan step S14
(code/anchor/b4_cluster_sensitivity.py); when that module exists it is exposed here as
``capagg.sensitivity`` so analyses can reach both through one import.
"""
from __future__ import annotations

import glob
import importlib
import json
import os

from b4_aggregate import cluster_bootstrap, cluster_task_mean, level_cluster_stat, paired_cluster_stat
from rankstats import spearman

__all__ = ["cluster_bootstrap", "cluster_task_mean", "level_cluster_stat", "paired_cluster_stat", "spearman",
           "load_rows", "fmt_level", "sensitivity", "BOOTSTRAP_REPS", "BOOTSTRAP_SEED"]

BOOTSTRAP_REPS = 2000
BOOTSTRAP_SEED = 202609102


def load_rows(root):
    rows = []
    for path in sorted(glob.glob(os.path.join(str(root), "*", "summary.jsonl"))):
        with open(path) as fh:
            rows.extend(json.loads(line) for line in fh)
    return rows


def fmt_level(stat, digits=4):
    mean = f"{stat['estimate']:.{digits}f}"
    ci = f"[{stat['ci95'][0]:.{digits}f},{stat['ci95'][1]:.{digits}f}]" if stat.get("ci95") else "-"
    return mean, ci


def __getattr__(name):
    if name == "sensitivity":      # plan step S14's module, imported lazily if present
        try:
            return importlib.import_module("b4_cluster_sensitivity")
        except ImportError as exc:
            raise AttributeError("capagg.sensitivity: code/anchor/b4_cluster_sensitivity.py (S14) not available") from exc
    raise AttributeError(name)
