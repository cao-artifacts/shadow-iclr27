#!/usr/bin/env python3
"""辅助战役纯 CPU 契约回归；只使用微型字节文件，不下载、不建 pod、不跑 GPU。"""
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import runpod_auxiliary as aux


class AuxiliaryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "campaign" / "auxiliary"
        self.root.mkdir(parents=True)

    def tearDown(self):
        self.tmp.cleanup()

    def manifest(self, family="llama", ids=("niah_10", "niah_2"), layers=(16, 4, 0, 12, 8)):
        directory = self.root / "captures" / family
        directory.mkdir(parents=True, exist_ok=True)
        rows = []
        for sid in ids:
            for layer in layers:
                name = f"{sid}.L{layer}.pt"
                (directory / name).write_bytes(f"真实捕获占位测试字节 {family} {sid} {layer}".encode())
                rows.append(dict(path=name, model_family=family, seq_id=sid, layer=layer, heads=[0, 1]))
        path = directory / "manifest.json"
        path.write_text(json.dumps(rows))
        return path

    def test_select_is_numeric_first_sequence_and_sorted_three_layers(self):
        manifest = self.manifest()
        combined = aux.select_audit_inputs({"llama": manifest}, self.root)
        selection = json.loads((self.root / "real_selection.json").read_text())["selected"]["llama"]
        self.assertEqual([(row["seq_id"], row["layer"]) for row in selection],
                         [("niah_2", 0), ("niah_2", 8), ("niah_2", 16)])
        self.assertEqual(len(combined), 10)
        targets = sorted((self.root / "real_inputs" / "llama").glob("*.pt"))
        self.assertEqual(len(targets), 3)
        self.assertTrue(all(target.is_file() and not target.is_symlink() for target in targets))
        self.assertTrue(all(Path(row["path"]).is_absolute() for row in combined))

    def test_input_order_does_not_change_fixed_real_selection(self):
        manifest = self.manifest()
        aux.select_audit_inputs({"llama": manifest}, self.root)
        first = json.loads((self.root / "real_selection.json").read_text())["selected"]
        rows = json.loads(manifest.read_text())
        manifest.write_text(json.dumps(list(reversed(rows))))
        aux.select_audit_inputs({"llama": manifest}, self.root)
        second = json.loads((self.root / "real_selection.json").read_text())["selected"]
        self.assertEqual(first, second)

    def test_missing_selected_capture_fails_without_manufacturing_data(self):
        manifest = self.manifest(ids=("niah_0",), layers=(0, 1, 2))
        (manifest.parent / "niah_0.L0.pt").unlink()
        with self.assertRaises((FileNotFoundError, ValueError)):
            aux.select_audit_inputs({"llama": manifest}, self.root)
        self.assertFalse((self.root / "real_inputs/llama/niah_0.L0.pt").exists())

    def test_missing_manifest_fails(self):
        with self.assertRaises((FileNotFoundError, ValueError)):
            aux.select_audit_inputs({"llama": self.root / "missing.json"}, self.root)

    def test_existing_different_selected_capture_is_rejected(self):
        manifest = self.manifest(ids=("niah_0",), layers=(0, 1, 2))
        target = self.root / "real_inputs/llama/niah_0.L0.pt"
        target.parent.mkdir(parents=True)
        target.write_bytes("旧的不同实验".encode())
        with self.assertRaises((ValueError, RuntimeError, FileExistsError)):
            aux.select_audit_inputs({"llama": manifest}, self.root)
        self.assertEqual(target.read_bytes(), "旧的不同实验".encode())

    def test_capture_path_cannot_escape_manifest_directory(self):
        manifest = self.manifest(ids=("niah_0",), layers=(0,))
        outside = self.root / "outside.pt"
        outside.write_bytes("不属于manifest目录".encode())
        rows = json.loads(manifest.read_text())
        rows[0]["path"] = str(outside)
        manifest.write_text(json.dumps(rows))
        with self.assertRaises((ValueError, RuntimeError)):
            aux.select_audit_inputs({"llama": manifest}, self.root)

    def test_duplicate_capture_identity_is_rejected(self):
        manifest = self.manifest(ids=("niah_0",), layers=(0, 1, 2))
        rows = json.loads(manifest.read_text())
        rows.append(rows[0])
        manifest.write_text(json.dumps(rows))
        with self.assertRaises((ValueError, RuntimeError)):
            aux.select_audit_inputs({"llama": manifest}, self.root)

    def test_stop_before_start_runs_no_subprocess_and_records_failure(self):
        (self.root.parent / "STOP").write_text("用户请求停止")
        argv = ["runpod_auxiliary.py", "--root", str(self.root), "--prepared-root", str(self.root.parent / "prepared"),
                "--source", str(Path(__file__).resolve().parent.parent), "--wall-hours", "0.1"]
        with mock.patch.object(sys, "argv", argv), mock.patch.object(subprocess, "run") as run, \
                mock.patch.object(subprocess, "Popen") as popen:
            code = aux.main()
        self.assertNotEqual(code, 0)
        run.assert_not_called()
        popen.assert_not_called()
        stages = json.loads((self.root / "stages.json").read_text())
        self.assertEqual(len(stages), 2)
        self.assertTrue(all(row["status"] != "completed" for row in stages))
        self.assertFalse((self.root / "ALL_DONE").exists())

    def test_stop_during_stage_terminates_owned_process_group(self):
        class FakeProcess:
            pid = 543210
            returncode = None
            def poll(self):
                return self.returncode
            def wait(self, timeout=None):
                self.returncode = -15
                return self.returncode
        def start(*args, **kwargs):
            self.assertEqual(kwargs["process_group"], 0)
            (self.root.parent / "STOP").write_text("执行中收到停止")
            return FakeProcess()
        argv = ["runpod_auxiliary.py", "--root", str(self.root), "--prepared-root", str(self.root.parent / "prepared"),
                "--source", str(Path(__file__).resolve().parent.parent), "--wall-hours", "0.1"]
        with mock.patch.object(sys, "argv", argv), mock.patch.object(subprocess, "Popen", side_effect=start),                 mock.patch.object(aux.os, "killpg") as kill:
            code = aux.main()
        self.assertNotEqual(code, 0)
        self.assertGreaterEqual(kill.call_count, 2)
        self.assertTrue(all(call.args[0] == FakeProcess.pid for call in kill.call_args_list))
        statuses = [row["status"] for row in json.loads((self.root / "stages.json").read_text())]
        self.assertIn("stopped", statuses)
        self.assertNotIn("completed", statuses)

    def test_information_order_interleaves_families(self):
        manifests = {family: self.manifest(family) for family in ("llama", "qwen")}
        rows = aux.select_audit_inputs(manifests, self.root)
        self.assertEqual([row["model_family"] for row in rows[:6]], ["llama", "qwen"] * 3)

    def test_wrapper_aux_failure_is_terminal_not_main_failure(self):
        import shlex
        wrapper = Path(__file__).resolve().parent.parent / "commands/runpod_full_campaign.sh"
        text = wrapper.read_text()
        tail = text[text.index("# 辅助阶段失败"):]
        trap_line = next(line for line in text.splitlines() if line.startswith("trap ") and line.endswith(" ERR"))
        (self.root / "logs").mkdir()
        script = ("set -euo pipefail\nROOT=" + shlex.quote(str(self.root)) + "\nSOURCE=/unused\n" + trap_line
                  + "\npython() { return 7; }\n" + tail)
        result = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        summary = json.loads((self.root / "campaign_summary.json").read_text())
        self.assertEqual(summary["auxiliary_exit_code"], 7)
        self.assertTrue((self.root / "CAMPAIGN_DONE").is_file())
        self.assertFalse((self.root / "FAILED").exists())

    def test_invalid_wall_budget_is_rejected(self):
        for budget in ("0", "5", "nan", "inf"):
            argv = ["runpod_auxiliary.py", "--root", str(self.root), "--prepared-root", str(self.root.parent / "prepared"),
                    "--source", str(Path(__file__).resolve().parent.parent), "--wall-hours", budget]
            with self.subTest(budget=budget), mock.patch.object(sys, "argv", argv), self.assertRaises(ValueError):
                aux.main()


if __name__ == "__main__":
    unittest.main(verbosity=2)
