"""统计器的独立 CPU 回归：python3 code/tests_fulldepth_stats.py。"""
import contextlib
import copy
import io
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

import fulldepth as fd
import fulldepth_stats as stats
from tests_fulldepth_models import fake_manifest


class StatsFixture(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.args = SimpleNamespace(base=self.temp.name, run="fd_smoke", rule="err",
                                    arms=["exact", "0.01", "0.03"], no_subset=True,
                                    model_revision="a" * 40, tokenizer_revision=None)
        self.dirs = fd.fd_dirs(self.args.base, self.args.run, self.args.rule)
        self.out = Path(self.dirs["out"])
        self.wl = Path(self.dirs["wl"])
        identity = fake_manifest(fd.FD_RUNS[self.args.run]["model"])
        fd._save_json(str(self.wl / "model_manifest.json"), identity)
        fd._save_json(str(self.wl / "workload_manifest.json"),
                      dict(model_manifest_sha256=fd._object_sha256(identity)))
        self.metadata = []
        self.plan = None

    def build(self, n=40, tasks=("niah",), arms=None):
        if arms is not None:
            self.args.arms = arms
        for task in tasks:
            for i in range(n):
                sid = f"{task}_{i}"
                self.metadata.append(dict(seq_id=sid, workload=task, N=4,
                                          model=fd.FD_RUNS[self.args.run]["model"]))
                np.save(self.wl / f"{sid}.npy", np.array([1, 2, 3, i], dtype=np.int64))
        (self.wl / "meta.json").write_text(json.dumps(self.metadata), encoding="utf-8")
        meta = {r["seq_id"]: r for r in self.metadata}
        units = fd.unit_list(self.metadata, self.args.arms, [], fd.SUBSET_N)
        self.plan = fd.build_plan(self.args, meta, units)
        self.save_plan()

    def save_plan(self):
        payload = {k: v for k, v in self.plan.items() if k != "protocol_hash"}
        self.plan["protocol_hash"] = fd._object_sha256(payload)
        (self.out / "plan.json").write_text(json.dumps(self.plan), encoding="utf-8")

    def result(self, sid, arm, correct=True, partial=None, tail=0.2):
        task = next(r["workload"] for r in self.metadata if r["seq_id"] == sid)
        layer = dict(layer=0, k=[2, 2], eps_del=[0.001, 0.003], eps_sel=[0.001, 0.003],
                     p50=[0.01, 0.02], p90=[0.03, 0.1], p99=[0.3, 0.8],
                     relF_head=[0.001, 0.01], rel_F=0.005, post_rel_F=0.01, resid_rel_F=0.001,
                     attn_share_F=0.1, resid_row_mean=0.002, resid_row_p50=0.001,
                     resid_row_p90=0.01, resid_row_p99=tail, verify_rel=1e-5,
                     cost_pairs=4, exact_pairs=8, cost_frac=0.5, fallback_frac=0.0)
        log = [] if arm == "exact" else [layer]
        return dict(seq_id=sid, workload=task, arm=arm, correct=correct,
                    partial=float(correct) if partial is None else partial,
                    per_layer=log, n_layers_logged=len(log), cost_ratio=2.0,
                    fallback_frac=0.0, verify_rel_max=1e-5,
                    validation=dict(passed=True, n_expected_layers=1, prefill_layers=[0],
                                    decode_layers=[], own_prefill_cache=True, decode_exact=True),
                    provenance=dict(protocol_hash=self.plan["protocol_hash"],
                                    model_manifest_sha256=self.plan["model_manifest_sha256"],
                                    input_sha256=self.plan["input_sha256"][sid],
                                    metadata_sha256=self.plan["metadata_sha256"][sid],
                                    source_sha256=self.plan["source_sha256"]))

    def save_result(self, sid, arm, **kwargs):
        row = self.result(sid, arm, **kwargs)
        (self.out / f"{sid}.{arm}.json").write_text(json.dumps(row), encoding="utf-8")
        return row

    def fill(self, **kwargs):
        for unit in self.plan["units"]:
            self.save_result(unit["seq_id"], unit["arm"], **kwargs)

    def run_stats(self):
        with contextlib.redirect_stdout(io.StringIO()):
            result = stats.stage_stats(self.args)
        # Python 默认 json 解析器接受 NaN，单独设置 parse_constant 才能发现非法 JSON。
        def invalid(x):
            raise AssertionError(f"输出出现非法 JSON 常量：{x}")
        json.loads((self.out / "stats.json").read_text(), parse_constant=invalid)
        return result

    def test_partial_pair_is_never_noninferior(self):
        self.build()
        self.save_result("niah_0", "exact")
        self.save_result("niah_0", "0.01")
        out = self.run_stats()
        row = out["tasks"]["niah"]["arms"]["0.01"]
        self.assertEqual(row["n"], 1)
        self.assertEqual(row["ci"], [0.0, 0.0])
        self.assertEqual(row["conclusion"], "inconclusive")
        self.assertFalse(out["completeness"]["complete"])
        self.assertEqual(len(out["completeness"]["missing_units"]), 118)
        self.assertIsNone(out["boundary"]["all_tasks"]["arm"])

    def test_all_zero_exact_is_not_quality_retention(self):
        self.build()
        self.fill(correct=False)
        out = self.run_stats()
        self.assertTrue(out["completeness"]["complete"])
        row = out["tasks"]["niah"]["arms"]["0.01"]
        self.assertFalse(row["inference_eligible"])
        self.assertFalse(row["noninferior"])
        self.assertTrue(any("地板" in s for s in row["gate_reasons"]))
        self.assertEqual(len(out["observations"]), 120)

    def test_full_pilot_zero_difference_cannot_confirm_three_points(self):
        self.build()
        self.fill()
        out = self.run_stats()
        row = out["tasks"]["niah"]["arms"]["0.01"]
        self.assertTrue(row["inference_eligible"])
        self.assertEqual(row["ci"], [0.0, 0.0])
        self.assertLess(row["simultaneous_ci"]["lower"], -0.03)
        self.assertEqual(row["conclusion"], "inconclusive")

    def test_missing_exact_produces_null_not_nan(self):
        self.build(n=2)
        self.save_result("niah_0", "0.01")
        out = self.run_stats()
        row = out["tasks"]["niah"]["arms"]["0.01"]
        self.assertEqual(row["n"], 0)
        self.assertEqual(row["ci"], [None, None])
        self.assertIsNone(row["diff"])
        self.assertEqual(row["conclusion"], "inconclusive")

    def test_no_results_still_writes_complete_missing_list(self):
        self.build(n=2)
        out = self.run_stats()
        self.assertEqual(out["completeness"]["valid_units"], 0)
        self.assertEqual(len(out["completeness"]["missing_units"]), 6)
        self.assertTrue((self.out / "stats.md").is_file())

    def test_corrupt_duplicate_unexpected_and_error_artifacts_are_separate(self):
        self.build(n=2)
        self.fill()
        (self.out / "broken.json").write_text("{bad")
        duplicate = self.result("niah_0", "0.01")
        (self.out / "copy.json").write_text(json.dumps(duplicate))
        unexpected = dict(duplicate, seq_id="not_in_plan")
        (self.out / "unexpected.json").write_text(json.dumps(unexpected))
        (self.out / "errors.json").write_text("not a result and not valid JSON")
        (self.out / "niah_0.0.03.failed").write_text("prior failed attempt")
        out = self.run_stats()
        audit = out["completeness"]
        self.assertEqual(len(audit["invalid_results"]), 1)
        self.assertEqual(len(audit["duplicate_results"]), 1)
        self.assertEqual(len(audit["unexpected_results"]), 1)
        self.assertEqual(len(audit["error_artifacts"]), 2)
        self.assertEqual(audit["valid_units"], 5)
        self.assertFalse(audit["complete"])

    def test_nonfinite_or_malformed_layer_is_quarantined(self):
        self.build(n=2)
        self.fill()
        path = self.out / "niah_0.0.01.json"
        row = self.result("niah_0", "0.01")
        row["partial"] = float("nan")
        path.write_text(json.dumps(row))
        row = self.result("niah_1", "0.01")
        row["per_layer"] = [None]
        (self.out / "niah_1.0.01.json").write_text(json.dumps(row))
        out = self.run_stats()
        self.assertEqual(len(out["completeness"]["invalid_results"]), 2)

    def test_absent_plan_blocks_inference_but_retains_raw_scores(self):
        self.build()
        self.fill()
        (self.out / "plan.json").unlink()
        out = self.run_stats()
        self.assertFalse(out["completeness"]["complete"])
        self.assertIsNone(out["protocol_hash"])
        self.assertEqual(out["tasks"]["niah"]["n_exact"], 40)
        self.assertEqual(out["tasks"]["niah"]["arms"]["0.01"]["conclusion"], "inconclusive")

    def test_protocol_and_metadata_drift_blocks_inference(self):
        self.build(n=2)
        self.fill()
        self.metadata[0]["N"] = 5
        (self.wl / "meta.json").write_text(json.dumps(self.metadata))
        out = self.run_stats()
        self.assertTrue(any("元数据哈希" in x for x in out["completeness"]["plan_issues"]))
        self.assertFalse(out["completeness"]["complete"])

    def test_source_drift_blocks_inference(self):
        self.build(n=2)
        self.plan["source_sha256"]["fulldepth_stats.py"] = "0" * 64
        self.save_plan()
        self.fill()
        out = self.run_stats()
        self.assertFalse(out["completeness"]["complete"])
        self.assertTrue(any("冻结源码" in x for x in out["completeness"]["plan_issues"]))

    def test_null_cost_diagnostic_is_quarantined_instead_of_crashing(self):
        self.build(n=2)
        self.fill()
        row = self.result("niah_0", "0.01")
        row["per_layer"][0]["cost_pairs"] = None
        (self.out / "niah_0.0.01.json").write_text(json.dumps(row))
        out = self.run_stats()
        self.assertEqual(len(out["completeness"]["invalid_results"]), 1)
        self.assertFalse(out["completeness"]["complete"])

    def test_previously_unfrozen_statistics_are_not_preregistered(self):
        self.build(n=2)
        del self.plan["stats_protocol"]
        self.save_plan()
        self.fill()
        out = self.run_stats()
        self.assertTrue(any("统计协议" in x for x in out["completeness"]["plan_issues"]))
        self.assertFalse(out["completeness"]["complete"])

    def test_fwe_markdown_shows_primary_exact_match_not_partial(self):
        self.build(n=2, tasks=("fwe",))
        self.fill(correct=False, partial=2 / 3)
        out = self.run_stats()
        row = out["tasks"]["fwe"]["arms"]["0.01"]
        self.assertEqual(row["primary_exact"], 0)
        self.assertAlmostEqual(row["score_exact"], 2 / 3)
        markdown = (self.out / "stats.md").read_text()
        self.assertIn("| fwe | 0.01 | correct | 2 / 2 | 0.0000 | 0.0000 |", markdown)

    def test_tails_are_not_replaced_by_mean(self):
        self.build(n=2)
        self.fill(tail=0.2)
        self.save_result("niah_1", "0.01", tail=10.0)
        out = self.run_stats()
        distortion = out["distortion"]["0.01"]
        self.assertEqual(distortion["resid_row_p99_distribution"]["max"], 10.0)
        self.assertAlmostEqual(distortion["resid_row_p99_distribution"]["mean"], 5.1)
        self.assertEqual(distortion["head_row_p99_distribution"]["max"], 0.8)
        self.assertEqual(distortion["per_layer"][0]["scalar_distributions"]["resid_row_p99"]["max"], 10)

    def test_missing_task_does_not_disappear_from_denominator(self):
        self.build(n=2, tasks=("niah", "vt"))
        for unit in self.plan["units"]:
            if unit["workload"] == "niah":
                self.save_result(unit["seq_id"], unit["arm"])
        out = self.run_stats()
        self.assertIn("vt", out["tasks"])
        self.assertEqual(out["tasks"]["vt"]["expected_exact"], 2)
        self.assertEqual(out["pooled"]["0.01"]["expected_n"], 4)
        self.assertEqual(out["family_size"], 6)
        self.assertFalse(out["pooled"]["0.01"]["noninferior"])

    def test_collapse_is_detectable_only_after_complete_frozen_plan(self):
        self.build()
        for unit in self.plan["units"]:
            self.save_result(unit["seq_id"], unit["arm"], correct=unit["arm"] == "exact")
        out = self.run_stats()
        self.assertEqual(out["tasks"]["niah"]["arms"]["0.01"]["conclusion"], "inferior")

    def test_statistics_ignores_posthoc_cli_task_arm_selection(self):
        self.build(n=2, tasks=("niah", "vt"))
        self.fill()
        self.args.tasks = ["niah"]
        self.args.arms = ["exact", "0.01"]
        out = self.run_stats()
        self.assertIn("vt", out["tasks"])
        self.assertIn("0.03", out["pooled"])
        self.assertEqual(out["completeness"]["expected_units"], 12)


class StatisticalMath(unittest.TestCase):
    def test_bootstrap_empty_zero_reproducibility_and_bad_input(self):
        self.assertEqual(stats.paired_bootstrap([]), (None, None, None))
        self.assertEqual(stats.paired_bootstrap([np.zeros(10)], B=50), (0.0, 0.0, 0.0))
        values = [[-1, 0, 1, 0, 0], [0, 1, 0]]
        self.assertEqual(stats.paired_bootstrap(values), stats.paired_bootstrap(values))
        with self.assertRaises(ValueError):
            stats.paired_bootstrap([[float("inf")]])
        with self.assertRaises(ValueError):
            stats.paired_bootstrap([[0]], B=0)

    def test_mcnemar_large_counts_no_overflow(self):
        self.assertEqual(stats.mcnemar_exact(0, 0), 1)
        self.assertEqual(stats.mcnemar_exact(3, 0), 0.25)
        self.assertEqual(stats.mcnemar_exact(1000, 1000), 1)
        self.assertTrue(math.isfinite(stats.mcnemar_exact(0, 2000)))
        with self.assertRaises(ValueError):
            stats.mcnemar_exact(-1, 2)

    def test_hoeffding_simultaneous_bound_and_sample_scale(self):
        h = stats.hoeffding_interval(np.zeros(40), 30)
        self.assertAlmostEqual(h["radius"], math.sqrt(2 * math.log(1200) / 40))
        self.assertLess(h["lower"], -0.03)
        self.assertLessEqual(stats.hoeffding_interval([1] * 40, 30)["upper"], 1)
        self.assertGreater(stats.hoeffding_interval(np.zeros(100000), 30)["lower"], -0.03)
        with self.assertRaises(ValueError):
            stats.hoeffding_interval([1.01], 1)

    def test_contiguous_boundary_and_right_censoring(self):
        arms = ["0.01", "0.03", "0.05", "0.10"]
        verdicts = dict.fromkeys(arms, "noninferior")
        boundary = stats.contiguous_boundary(arms, verdicts)
        self.assertEqual(boundary["arm"], "0.10")
        self.assertTrue(boundary["right_censored"])
        verdicts["0.03"] = "inconclusive"
        boundary = stats.contiguous_boundary(arms, verdicts)
        self.assertEqual(boundary["arm"], "0.01")
        self.assertEqual(boundary["nonmonotone_passes"], ["0.05", "0.10"])
        self.assertFalse(boundary["right_censored"])
        verdicts["0.01"] = "inconclusive"
        self.assertIsNone(stats.contiguous_boundary(arms, verdicts)["arm"])
        self.assertFalse(stats.contiguous_boundary([], {})["right_censored"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
