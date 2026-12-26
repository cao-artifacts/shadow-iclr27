#!/usr/bin/env python3
"""RunPod 载荷的纯 CPU 回归；不下载模型、不创建 pod、不执行 GPU 推断。"""
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import runpod_stage as rs


class PayloadTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "phase"
        self.root.mkdir()
        self.env = mock.patch.dict(os.environ, {"HF_HOME": str(Path(self.tmp.name) / "hf")})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def payload(self, stage="full"):
        return rs.Payload(rs.parse_args(["--stage", stage, "--phase-root", str(self.root)]))

    def test_default_limits_and_gpu_mapping(self):
        full = self.payload()
        self.assertEqual(full.args.gpus, "0,1,2,3")
        self.assertEqual(full.args.wall_hours, 23)
        self.assertEqual(self.payload("calibrate").base, self.root / "calibration/exp")
        self.assertEqual(self.payload("calibrate").args.gpus, "0")

    def test_gpu_and_budget_errors(self):
        bad = [
            ["--stage", "full", "--gpus", "0,0,1,2"],
            ["--stage", "full", "--gpus", "0,1"],
            ["--stage", "calibrate", "--wall-hours", "1.01"],
            ["--stage", "full", "--wall-hours", "nan"],
            ["--stage", "full", "--unit-budget", "0"],
        ]
        for flags in bad:
            with self.subTest(flags=flags), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                rs.parse_args([*flags, "--phase-root", str(self.root)])

    def test_weights_must_be_external(self):
        with mock.patch.dict(os.environ, {"HF_HOME": str(self.root / "weights")}):
            with self.assertRaises(ValueError):
                rs.assert_external_cache(self.root)

    def test_copy_never_overwrites_and_no_links(self):
        src, dst = self.root / "src", self.root / "dst"
        src.mkdir()
        (src / "a").write_text("原始")
        rs.copy_tree_verified(src, dst)
        rs.copy_tree_verified(src, dst)
        (src / "a").write_text("改变")
        with self.assertRaises(ValueError):
            rs.copy_tree_verified(src, dst)
        self.assertEqual((dst / "a").read_text(), "原始")
        (src / "a").write_text("原始")
        (src / "link").symlink_to(src / "a")
        with self.assertRaises(ValueError):
            rs.copy_tree_verified(src, dst)

    def test_plan_rejects_same_count_wrong_units(self):
        import fulldepth as fd
        run = rs.RUNS[0]
        meta = [dict(seq_id=f"{task}_{i}", workload=task) for task in sorted(rs.TASKS) for i in range(40)]
        units = [dict(seq_id=sid, arm=arm, workload=sid.rsplit("_", 1)[0]) for sid, arm in fd.unit_list(meta)]
        root = self.root / "exp"
        rs.atomic_json(root / "wl" / run / "meta.json", meta)
        rs.atomic_json(root / "fd" / run / "plan.json", dict(units=units))
        self.assertEqual(len(rs.validate_plan_scope(root, run)["units"]), 1100)
        units[0]["seq_id"] = "niah_404"
        rs.atomic_json(root / "fd" / run / "plan.json", dict(units=units))
        with self.assertRaises(ValueError):
            rs.validate_plan_scope(root, run)

    def test_duplicate_plan_rejected(self):
        with self.assertRaises(ValueError):
            rs.frozen_unit_keys(dict(units=[dict(seq_id="a", arm="exact")] * 2))

    def test_long_lived_worker_has_stop_memory_and_no_unit_cap(self):
        payload = self.payload()
        command = payload.evaluation_command(rs.RUNS[0])
        self.assertEqual(command[command.index("--max-units") + 1], "0")
        self.assertIn("--measure-memory", command)
        self.assertEqual(command[command.index("--stop-file") + 1], str(self.root / "STOP"))
        self.assertNotIn("--seq-ids", command)
        diagnostic = self.payload("calibrate").evaluation_command(rs.RUNS[0])
        self.assertIn("--seq-ids", diagnostic)
        self.assertIn("--no-subset", diagnostic)

    def test_stop_never_starts_new_child(self):
        payload = self.payload()
        rs.atomic_json(self.root / "STOP", dict(reason="测试"))
        with self.assertRaises(RuntimeError), mock.patch("subprocess.Popen") as spawn:
            payload.start(["this-must-not-run"], "test")
        spawn.assert_not_called()
        self.assertTrue(payload.stopping)

    def test_failure_writes_json_without_success(self):
        payload = self.payload()
        payload.failure(ValueError("测试失败"))
        self.assertEqual(rs.read_json(self.root / "FAILED")["stage"], "full")
        self.assertFalse((self.root / "ALL_DONE").exists())

    def finish_fixture(self, payload, complete):
        for run in rs.RUNS:
            rs.atomic_json(payload.base / "fd" / run / "stats.json",
                           dict(completeness=dict(complete=complete, missing_units=[] if complete else ["缺失"]),
                                n_results=1100 if payload.args.stage == "full" else 8))
        return mock.patch.object(rs, "validate_plan_scope", return_value=dict(protocol_hash="a", units=[]))

    def test_incomplete_stats_never_signal_all_done(self):
        payload = self.payload()
        with self.finish_fixture(payload, False), mock.patch.object(payload, "summarize_timing"), \
                mock.patch("subprocess.run", return_value=mock.Mock(returncode=0)), self.assertRaises(RuntimeError):
            payload.finish_validation()
        self.assertFalse((self.root / "ALL_DONE").exists())
        self.assertTrue((self.root / "full_validation.json").exists())

    def test_complete_stats_signal_only_correct_stage(self):
        for stage, sentinel in (("calibrate", "CALIBRATION_DONE"), ("full", "ALL_DONE")):
            payload = self.payload(stage)
            with self.finish_fixture(payload, True), mock.patch.object(payload, "summarize_timing"), \
                    mock.patch("subprocess.run", return_value=mock.Mock(returncode=0)):
                payload.finish_validation()
            self.assertTrue((self.root / sentinel).exists())
            if stage == "calibrate":
                self.assertFalse((self.root / "ALL_DONE").exists())

    def test_runtime_budget_stops_before_hard_deadline(self):
        payload = self.payload()
        payload.deadline = 100
        with mock.patch("runpod_stage.time.monotonic", return_value=99):
            self.assertTrue(payload.check_stop())
        self.assertTrue((self.root / "STOP").is_file())

    def test_wait_tracks_replacement_process_to_completion(self):
        import sys
        payload = self.payload()
        initial = payload.start([sys.executable, "-c", "pass"], "initial")
        initial.wait()
        calls = []
        def replacement(child):
            calls.append(child.pid)
            if child is initial:
                return payload.start([sys.executable, "-c", "import time; time.sleep(0.05)"], "replacement")
            return None
        workers = [initial]
        payload.wait(workers, on_success=replacement)
        self.assertEqual(len(workers), 2)
        self.assertEqual(len(calls), 2)
        self.assertTrue(all(child.returncode == 0 for child in workers))

    def test_child_keeps_registered_session_and_owns_new_process_group(self):
        import sys
        payload = self.payload()
        code = "import os,time; print(str(os.getsid(0))+' '+str(os.getpgrp()),flush=True); time.sleep(0.01)"
        child = payload.start([sys.executable, "-c", code], "session-check")
        payload.wait([child])
        line = (payload.logdir / "session-check.log").read_text().splitlines()[-1]
        sid, group = map(int, line.split())
        self.assertEqual(sid, os.getsid(0))
        self.assertEqual(group, child.pid)

    def test_rebalance_only_one_switch_and_no_budget_exit(self):
        payload = self.payload()
        log = payload.logdir / "worker.log"
        log.write_text("WORKER-DONE local units=500\n")
        assignment = dict(run=rs.RUNS[0], gpu="0", switched=False, log=log)
        with mock.patch.object(rs, "available_plan_units", side_effect=[[], [("niah_1", "0.03")]]):
            self.assertTrue(payload.can_rebalance(assignment)[0])
        assignment["switched"] = True
        self.assertFalse(payload.can_rebalance(assignment)[0])
        assignment["switched"] = False
        log.write_text("[fd] 预留单元耗时与退出余量后预算不足，停止领取\n")
        self.assertFalse(payload.can_rebalance(assignment)[0])

    def test_rebalance_rejects_source_incomplete_and_target_claimed(self):
        payload = self.payload()
        log = payload.logdir / "worker.log"
        log.write_text("WORKER-DONE local units=100\n")
        assignment = dict(run=rs.RUNS[0], gpu="0", switched=False, log=log)
        with mock.patch.object(rs, "available_plan_units", return_value=[("niah_1", "0.03")]):
            self.assertFalse(payload.can_rebalance(assignment)[0])
        with mock.patch.object(rs, "available_plan_units", side_effect=[[], []]):
            self.assertFalse(payload.can_rebalance(assignment)[0])
        (payload.base / "fd" / rs.RUNS[0]).mkdir(parents=True)
        (payload.base / "fd" / rs.RUNS[0] / "niah_0.0.03.failed").write_text("{}")
        self.assertFalse(payload.can_rebalance(assignment)[0])

    def test_available_units_do_not_take_existing_claims(self):
        base = self.root / "exp"
        out = base / "fd" / rs.RUNS[0]
        rs.atomic_json(out / "plan.json", dict(units=[dict(seq_id="niah_0", arm="exact"),
                                                      dict(seq_id="niah_0", arm="0.03")]))
        (out / "niah_0.exact.claim").write_text("原worker")
        self.assertEqual(rs.available_plan_units(base, rs.RUNS[0]), [("niah_0", "0.03")])
        self.assertEqual((out / "niah_0.exact.claim").read_text(), "原worker")

    def test_projection_requires_both_models_and_all_measured_arms(self):
        report = rs.project_full_pilot(self.root, [])
        self.assertFalse(report["available"])
        self.assertIsNone(report["total_core_gpu_hours"])
        import fulldepth as fd
        meta = [dict(seq_id=f"{task}_{i}", workload=task, N=16384)
                for task in sorted(rs.TASKS) for i in range(40)]
        rows = [dict(run=run, seq_id=sid, arm=arm, tokens=16384, timing=dict(total_s=1.0))
                for run in rs.RUNS for sid in rs.CALIBRATION_IDS for arm in rs.CALIBRATION_ARMS]
        with mock.patch.object(fd, "load_meta", return_value=meta):
            report = rs.project_full_pilot(self.root, rows)
        self.assertTrue(report["available"])
        self.assertAlmostEqual(report["total_core_gpu_hours"], 2200 / 3600)
        self.assertAlmostEqual(report["planning_gpu_hours_1p5"], 3300 / 3600)

    def test_json_nonfinite_and_redaction(self):
        path = self.root / "test.json"
        path.write_text('{"x": NaN}')
        with self.assertRaises(ValueError):
            rs.read_json(path)
        with mock.patch.dict(os.environ, {"HF_TOKEN": "some-secret-value"}):
            self.assertNotIn("some-secret-value", rs.redact("错误 some-secret-value"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
