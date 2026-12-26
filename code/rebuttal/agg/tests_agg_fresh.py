#!/usr/bin/env python3
"""Unit tests for agg_fresh: the hard assertions on synthetic rows, source discovery, and small statistics helpers.

    PYTHONDONTWRITEBYTECODE=1 TMPDIR=<scratch> python3 code/rebuttal/agg/tests_agg_fresh.py -v

Temporary files go to tempfile's directory (set TMPDIR to a scratch directory). Nothing under the repository is
written. The end-to-end checks on real rows are the `acceptance` subcommand and integration_selftest.sh.
"""
from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import json        # noqa: E402
import tempfile    # noqa: E402
import unittest    # noqa: E402
from pathlib import Path   # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import agg_fresh as A   # noqa: E402


def make_rows(model, items, tasks, windows=A.WINDOWS, layers=None):
    """One synthetic capsweep row per (item, task, layer, head, window), with the identity fields of the real rows."""
    rows = []
    L = A.LAYERS[model] if layers is None else layers
    for t in tasks:
        for i in items:
            for li in range(L):
                for hi, h in enumerate(A.HEAD_IDS[model]):
                    for w in windows:
                        rows.append(dict(unit=f"{model}.{t}_{i}.L{li}.h{h}", model=model, task=t, seq_index=i, cluster=f"{t}:{i}",
                                         layer=li, head=h, head_index=hi, window=w, q_start=4096, wall=0.1,
                                         scalars={"ess": 1.0 + li}, err_mean={"x": 0.01 * (li + 1)}, err_le03={"x": 1.0}))
    return rows


def validate(rows, model, items, tasks, **kw):
    return A.validate_rows(rows, analyzer="t6b", collection="setA", model=model, items=items, tasks=tasks, **kw)


class ExpectedCounts(unittest.TestCase):
    def test_windows_per_item(self):
        self.assertEqual(A.expected_windows("llama", [1], ["niah"]), 112)
        self.assertEqual(A.expected_windows("qwen", [1], ["niah"]), 144)
        self.assertEqual(A.expected_windows("mistral", [1], ["niah"]), 128)

    def test_collections(self):
        cfg = A.load_config(prereg_path="/nonexistent/prereg.json")       # defaults
        self.assertEqual(cfg["setA"]["items"], [1, 2, 4, 5, 6, 8, 9, 11, 12, 13, 14, 16, 21, 22, 23, 27])
        self.assertEqual(A.expected_windows("llama", cfg["setA"]["items"], cfg["setA"]["tasks"]), 8960)
        self.assertEqual(A.expected_windows("qwen", cfg["setA"]["items"], cfg["setA"]["tasks"]), 11520)
        self.assertEqual(A.expected_windows("mistral", cfg["setA"]["items"], cfg["setA"]["tasks"]), 10240)
        self.assertEqual(A.expected_windows("llama", cfg["setB"]["items"], cfg["setB"]["tasks"]), 5376)
        self.assertEqual(len({f"{t}:{i}" for t in cfg["setA"]["tasks"] for i in cfg["setA"]["items"]}), 80)
        self.assertEqual(len({f"{t}:{i}" for t in cfg["setB"]["tasks"] for i in cfg["setB"]["items"]}), 48)
        items, tasks, _, _ = A.analyzer_plan(cfg, "setA", "b6")
        self.assertEqual(items, [1, 2, 4, 5, 6, 8, 9, 11])

    def test_prereg_agrees_with_formula(self):
        if not A.PREREG.exists():
            self.skipTest("no prereg.json")
        cfg = A.load_config()
        for key, rec in cfg["expected"].items():
            an, coll, model = key.split(".")
            if not rec.get("exact"):
                continue
            wins = ("late",) if an == "qrow_budget" else A.WINDOWS
            self.assertEqual(A.expected_windows(model, rec["items"], rec["tasks"], wins), rec["windows"], key)


class Validation(unittest.TestCase):
    items, tasks = [1, 2], ["niah", "lb_hotpotqa"]

    def test_complete_passes(self):
        for m in ("llama", "qwen", "mistral"):
            rows = make_rows(m, self.items, self.tasks)
            v = validate(rows, m, self.items, self.tasks)
            self.assertEqual(v["windows"], 4 * A.LAYERS[m] * 4)
            self.assertEqual(v["clusters"], 4)
            self.assertEqual(v["clusters_per_task"], {"lb_hotpotqa": 2, "niah": 2})
            self.assertEqual(v["windows_per_cluster"], [A.LAYERS[m] * 4])

    def assertFails(self, rows, needle, model="llama", **kw):
        with self.assertRaises(A.AggError) as cm:
            validate(rows, model, kw.pop("items", self.items), kw.pop("tasks", self.tasks), **kw)
        self.assertIn(needle, str(cm.exception))

    def test_missing_window(self):
        rows = make_rows("llama", self.items, self.tasks)
        del rows[5]
        self.assertFails(rows, "rows != expected")

    def test_missing_cluster(self):
        rows = [r for r in make_rows("llama", self.items, self.tasks) if r["cluster"] != "niah:2"]
        self.assertFails(rows, "expected clusters absent")

    def test_duplicate_identical_row(self):
        rows = make_rows("llama", self.items, self.tasks)
        rows.append(dict(rows[0]))
        self.assertFails(rows, "duplicated (seq, layer, head, window)")

    def test_duplicate_compensated_count(self):
        """A duplicate that replaces a missing window keeps the count right but must still fail."""
        rows = make_rows("llama", self.items, self.tasks)
        rows[1] = dict(rows[0])
        self.assertFails(rows, "duplicated")

    def test_unexpected_item(self):
        rows = make_rows("llama", self.items, self.tasks) + make_rows("llama", [3], ["niah"])[:1]
        self.assertFails(rows, "item outside the collection")

    def test_unexpected_item_swapped(self):
        """Rows of an archived/dev item in place of a fresh one (same count) fail."""
        rows = make_rows("llama", [1, 7], self.tasks)
        self.assertFails(rows, "item outside the collection")

    def test_unexpected_task(self):
        rows = make_rows("llama", self.items, self.tasks) + make_rows("llama", [1], ["vt"])[:1]
        self.assertFails(rows, "task outside the collection")

    def test_foreign_model(self):
        rows = make_rows("llama", self.items, self.tasks)
        rows[0]["model"] = "qwen"
        self.assertFails(rows, "foreign model")

    def test_wrong_cluster_field(self):
        rows = make_rows("llama", self.items, self.tasks)
        rows[0]["cluster"] = "niah:9"
        self.assertFails(rows, "cluster field != task:seq_index")

    def test_missing_cluster_field_is_derived(self):
        rows = make_rows("llama", self.items, self.tasks)
        for r in rows:
            del r["cluster"]
        validate(rows, "llama", self.items, self.tasks)
        self.assertTrue(all(r["cluster"] == f"{r['task']}:{r['seq_index']}" for r in rows))

    def test_wrong_head(self):
        rows = make_rows("qwen", self.items, self.tasks)
        for r in rows:
            if r["head"] == 16:
                r["head"] = 12
                r["unit"] = r["unit"].replace(".h16", ".h12")
        self.assertFails(rows, "head not in", model="qwen")

    def test_layer_out_of_range(self):
        rows = make_rows("llama", self.items, self.tasks)
        rows[0]["layer"] = 28
        rows[0]["unit"] = rows[0]["unit"].replace(".L0.", ".L28.")
        self.assertFails(rows, "layer outside")

    def test_wrong_layer_count_model(self):
        """Mistral rows (32 layers) checked as Llama (28) fail."""
        rows = make_rows("llama", self.items, self.tasks, layers=32)
        self.assertFails(rows, "layer outside")

    def test_unit_name_mismatch(self):
        rows = make_rows("llama", self.items, self.tasks)
        rows[0]["unit"] = "llama.niah_2.L0.h0"
        self.assertFails(rows, "unit name")

    def test_unexpected_window(self):
        rows = make_rows("llama", self.items, self.tasks)
        rows[0]["window"] = "start"
        self.assertFails(rows, "window not in")

    def test_qrow_plan_exact_late_only(self):
        cfg = A.load_config(prereg_path="/nonexistent")
        items, tasks, wins, exact = A.analyzer_plan(cfg, "setA", "qrow")
        self.assertEqual((tasks, wins, exact), (["niah", "vt", "fwe"], ("late",), True))
        self.assertEqual(A.expected_windows("llama", items, tasks, wins), 2688)

    def test_lenient_mode(self):
        rows = make_rows("llama", [1], ["niah"], windows=("late",))[:10]
        v = validate(rows, "llama", [1], ["niah"], windows=("late",), exact=False)
        self.assertIsNone(v["expected"])
        with self.assertRaises(A.AggError):
            validate(rows + [dict(rows[0])], "llama", [1], ["niah"], windows=("late",), exact=False)


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


class Discovery(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.cfg = A.load_config(prereg_path="/nonexistent")
        self.cfg["custom"] = {"setA": dict(items=[1, 2], tasks=["niah", "fwe"])}
        self.layout = "{root}/{collection}/{analyzer}/{model}"

    def tearDown(self):
        self.tmp.cleanup()

    def load(self, analyzers, allow_absent=True):
        return A.load_collection_model(self.cfg, "setA", "llama", str(self.root), self.layout, {}, analyzers, allow_absent)

    def test_group_layout_and_shards(self):
        rows = make_rows("llama", [1, 2], ["niah", "fwe"])
        write_jsonl(self.root / "setA" / "gpu32" / "h2lab" / "llama" / "summary.jsonl", rows)       # capsweep group dir
        write_jsonl(self.root / "setA" / "b4" / "llama" / "summary_shard0.jsonl", rows[:200])        # two shards
        write_jsonl(self.root / "setA" / "b4" / "llama" / "summary_shard1.jsonl", rows[200:])
        D = self.load(["h2lab", "b4"])
        self.assertEqual(D["validation"]["h2lab"]["windows"], 448)
        self.assertEqual(D["validation"]["b4"]["windows"], 448)
        self.assertFalse(D["npz"]["h2lab"])

    def test_duplicate_across_shards(self):
        rows = make_rows("llama", [1, 2], ["niah", "fwe"])
        write_jsonl(self.root / "setA" / "b4" / "llama" / "summary_shard0.jsonl", rows)
        write_jsonl(self.root / "setA" / "b4" / "llama" / "summary_shard1.jsonl", rows[:1])
        with self.assertRaises(A.AggError):
            self.load(["b4"])

    def test_alias_b6sub(self):
        write_jsonl(self.root / "setA" / "b6sub" / "llama" / "summary.jsonl", make_rows("llama", [1, 2], ["niah", "fwe"]))
        D = self.load(["b6"])
        self.assertIn("b6", D["rows"])

    def test_absent_core_fails_unless_allowed(self):
        write_jsonl(self.root / "setA" / "b4" / "llama" / "summary.jsonl", make_rows("llama", [1, 2], ["niah", "fwe"]))
        with self.assertRaises(A.AggError):
            self.load(["b4", "h2lab"], allow_absent=False)
        D = self.load(["b4", "h2lab"], allow_absent=True)
        self.assertEqual(D["absent"], ["h2lab"])

    def test_same_windows_across_analyzers(self):
        """Under exact validation two analyzers can only pass with identical (unit, window) sets (row order free)."""
        rows = make_rows("llama", [1, 2], ["niah", "fwe"])
        write_jsonl(self.root / "setA" / "b4" / "llama" / "summary.jsonl", rows)
        write_jsonl(self.root / "setA" / "h2lab" / "llama" / "summary.jsonl", rows[::-1])
        D = self.load(["b4", "h2lab"])
        self.assertEqual({(r["unit"], r["window"]) for r in D["rows"]["b4"]}, {(r["unit"], r["window"]) for r in D["rows"]["h2lab"]})

    def test_b6_subset_of_other_analyzers(self):
        """setA b6 rows cover the b6sub items only (1, 2, 4, 5, 6, 8, 9, 11); other items fail."""
        cfg = A.load_config(prereg_path="/nonexistent")
        write_jsonl(self.root / "setA" / "b6sub" / "llama" / "summary.jsonl", make_rows("llama", [1, 2, 4, 5, 6, 8, 9, 11], list(A.TASKS5)))
        D = A.load_collection_model(cfg, "setA", "llama", str(self.root), self.layout, {}, ["b6"], True)
        self.assertEqual(D["validation"]["b6"]["windows"], 8 * 5 * 112)
        write_jsonl(self.root / "setA" / "b6sub" / "llama" / "summary.jsonl", make_rows("llama", [1, 2, 4, 5, 6, 8, 9, 12], list(A.TASKS5)))
        with self.assertRaises(A.AggError):
            A.load_collection_model(cfg, "setA", "llama", str(self.root), self.layout, {}, ["b6"], True)

    def test_partial_npz(self):
        rows = make_rows("llama", [1, 2], ["niah", "fwe"])
        d = self.root / "setA" / "b4" / "llama"
        write_jsonl(d / "summary.jsonl", rows)
        np.savez(d / f"{rows[0]['unit']}.{rows[0]['window']}.npz", x=np.zeros(3))
        with self.assertRaises(A.AggError) as cm:
            self.load(["b4"])
        self.assertIn("partial npz", str(cm.exception))

    def test_ambiguous_group_dirs(self):
        rows = make_rows("llama", [1, 2], ["niah", "fwe"])
        write_jsonl(self.root / "setA" / "g1" / "h2lab" / "llama" / "summary.jsonl", rows)
        write_jsonl(self.root / "setA" / "g2" / "h2lab" / "llama" / "summary.jsonl", rows)
        with self.assertRaises(A.AggError) as cm:
            self.load(["h2lab"])
        self.assertIn("several candidate", str(cm.exception))

    def test_prereg_expected_count_mismatch(self):
        cfg = A.load_config(prereg_path="/nonexistent")
        cfg["setA"] = dict(items=[1, 2], tasks=["niah", "fwe"])
        cfg["expected"] = {"b4.setA.llama": dict(windows=999, exact=True)}
        write_jsonl(self.root / "setA" / "b4" / "llama" / "summary.jsonl", make_rows("llama", [1, 2], ["niah", "fwe"]))
        with self.assertRaises(A.AggError) as cm:
            A.load_collection_model(cfg, "setA", "llama", str(self.root), self.layout, {}, ["b4"], True)
        self.assertIn("prereg expected", str(cm.exception))


class Statistics(unittest.TestCase):
    def test_printed(self):
        self.assertEqual(A.printed(-0.022479, 4), "-.0225")
        self.assertEqual(A.printed(0.95357, 3), ".954")
        self.assertEqual(A.printed(1.0831, 2), "1.08")

    def test_s69_branch(self):
        self.assertEqual(A.S69_branch(dict(value=-0.01, ci95=[-0.02, -0.001])), "A")
        self.assertEqual(A.S69_branch(dict(value=0.01, ci95=[0.001, 0.02])), "B")
        self.assertEqual(A.S69_branch(dict(value=-0.01, ci95=[-0.02, 0.001])), "C")
        self.assertEqual(A.S69_branch(dict(value=-0.01, ci95=None)), "undetermined")

    def test_pair_values_s12_weighting(self):
        # pair (0, 0): task a has clusters a:1 (windows 1, 3 -> 2) and a:2 (4); task b has b:1 (10). a -> 3, b -> 10, pair 6.5
        rows = [dict(layer=0, head=0, cluster="a:1", v=1.0), dict(layer=0, head=0, cluster="a:1", v=3.0),
                dict(layer=0, head=0, cluster="a:2", v=4.0), dict(layer=0, head=0, cluster="b:1", v=10.0)]
        self.assertAlmostEqual(A.pair_values(rows, lambda r: r["v"])[(0, 0)], 6.5)

    def test_fit_threshold(self):
        x = np.array([0.1, 0.2, 0.3, 0.6, 0.7, 0.9])
        y = x > 0.5
        r = A.fit_threshold(x, y)
        self.assertEqual(r["direction"], "ge")
        self.assertTrue(0.3 < r["threshold"] < 0.6)
        self.assertEqual(r["balanced_accuracy_fit"], 1.0)
        r = A.fit_threshold(x, x < 0.5)
        self.assertEqual(r["direction"], "le")
        self.assertIsNone(A.fit_threshold(x, np.ones(6, bool)))
        c = A.confusion([True, True, False, False], [True, False, True, False])
        self.assertEqual((c["tp"], c["fp"], c["fn"], c["tn"]), (1, 1, 1, 1))
        self.assertEqual(c["agreement"], 0.5)

    def test_item_summary(self):
        s = A.item_summary({"a:1": -0.01, "a:2": 0.02, "b:1": 0.03}, 0.01, "d_rf")
        self.assertEqual(s["n"], 3)
        self.assertEqual(s["n_same_sign_as_estimate"], 2)
        self.assertEqual(s["n_le_0.003"], 1)

    def test_reading_labels(self):
        """Every T6 reading text maps to its own short label (the 'more than half' text also contains 'nearly all')."""
        self.assertEqual(A._short("sinks account for more than half but not nearly all of the gate's reduction"),
                         "more than half, not nearly all")
        self.assertEqual(A._short("sink-only correction captures nearly all of the gate's reduction"), "nearly all")
        self.assertEqual(A._short("sinks account for at most half of the gate's reduction"), "at most half")
        self.assertEqual(A._short("both parts contribute"), "both parts contribute")

    def test_verdict_extraction(self):
        rl = {"S69_branch": dict(dE_P2=dict(value=-0.01, ci95=[-0.02, -0.005]), branch="A"),
              "T6": {"T6b1_3_reading": dict(sink_share=0.505, ci95=[0.488, 0.522],
                                            reading="sinks account for more than half but not nearly all of the gate's reduction")}}
        v = A.rule_verdicts(rl)
        self.assertEqual(v["S69_branch"]["verdict"], "A")
        self.assertEqual(v["T6b1_3_reading"]["verdict"], "more than half, not nearly all")
        self.assertTrue(v["T6b1_3_reading"]["ci_spans_cut"])

    def test_spec_parsing(self):
        self.assertEqual(A.parse_spec("d_rf"), ("t6b", "err_mean", "f0.007812.restricted.r8", "local.r8.exactexp"))
        self.assertEqual(A.parse_spec("b4:scalars:f0.007812.tail_mass"), ("b4", "scalars", "f0.007812.tail_mass", None))
        self.assertEqual(A.parse_spec("t6a:err_mean:p2 - gate128_p2"), ("t6a", "err_mean", "p2", "gate128_p2"))


if __name__ == "__main__":
    unittest.main()
