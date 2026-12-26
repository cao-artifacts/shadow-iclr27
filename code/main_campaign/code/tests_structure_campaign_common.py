"""完整战役清单与顺序门的回归测试。"""

import os
from pathlib import Path
import tempfile
import unittest

import structure_campaign_common as common


class CommonTests(unittest.TestCase):
    def test_metadata_only_positions(self):
        for n in (6359, 6819, 11346, 16384):
            q, s, windows = common.positions(n)
            self.assertEqual(len(q), 16)
            self.assertEqual(len(set(q)), 16)
            self.assertTrue(all(0 <= p < n for p in q))
            self.assertEqual(s.count(0), 4)
            self.assertTrue(all(w["q_start"] % 32 == 0 and w["q_start"] + 32 <= n for w in windows))

    def test_splits(self):
        self.assertEqual([common.split_for(i) for i in range(8)],
                         ["train"] * 2 + ["calibration"] * 2 + ["test"] * 4)

    def test_budget_holdout(self):
        p = common.protocol()["h1"]
        self.assertFalse(set(p["fit_fractions"]) & set(p["held_budget_fractions"]))

    def test_gate_order_and_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            common.freeze_json(root / "protocol.json", {"v": 1})
            common.freeze_json(root / "manifest.json", {"v": 1})
            common.check_gate(root, "h1")
            with self.assertRaises(RuntimeError):
                common.check_gate(root, "h2")
            gate = {"status": "complete_verified", "scientific_status": "negative",
                    "protocol_sha256": common.digest(root / "protocol.json"),
                    "manifest_sha256": common.digest(root / "manifest.json")}
            common.atomic_json(root / "h1/GATE.json", gate)
            common.check_gate(root, "h2")
            with self.assertRaises(RuntimeError):
                common.check_gate(root, "h3")
            common.atomic_json(root / "manifest.json", {"v": 2})
            with self.assertRaises(RuntimeError):
                common.check_gate(root, "h2")

    def test_frozen_protocol_cannot_change(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.json"
            common.freeze_json(path, {"a": 1})
            common.freeze_json(path, {"a": 1})
            with self.assertRaises(ValueError):
                common.freeze_json(path, {"a": 2})

    def test_same_question_cluster_across_models(self):
        manifest_path = common.OUT / "manifest.json"
        if not manifest_path.exists():
            self.skipTest("仅在真实清单存在时执行来源结构检查")
        units = common.read_json(manifest_path)["units"]
        self.assertEqual(len(units), 5120)
        test = [u for u in units if u["split"] == "test"]
        self.assertEqual(len(test), 2560)
        self.assertEqual(len({u["cluster_id"] for u in test}), 20)


if __name__ == "__main__":
    unittest.main()
