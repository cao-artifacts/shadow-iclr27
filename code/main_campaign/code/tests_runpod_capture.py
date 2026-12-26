#!/usr/bin/env python3
"""RunPod 捕获的纯 CPU 回归；不下载权重，也不创建或访问 GPU。

伪模型的原生 attention 独立实现投影、RoPE 与逐行因果 softmax，绝不调用
被测的 recompute_qkv 或 verify_attention，防止自我比较让错误捕获蒙混过关。
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
import torch
from torch import nn

import runpod_capture as rc


TASKS = ("niah", "vt", "fwe", "lb_hotpotqa", "lb_2wikimqa")


def _file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _rope(tensor, cos, sin):
    """独立公式，不借用 transformers 或捕获模块的旋转实现。"""
    half = tensor.shape[-1] // 2
    first, second = tensor[..., :half], tensor[..., half:]
    rotated = torch.cat((-second, first), dim=-1)
    return tensor * cos[:, None, :, :] + rotated * sin[:, None, :, :]


class LlamaAttention(nn.Module):
    """保持真实模块命名与 hook 接口的微型 GQA 分支。"""

    def __init__(self, *, corrupt=False):
        super().__init__()
        self.head_dim = 4
        self.num_heads = 4
        self.num_key_value_heads = 2
        self.num_key_value_groups = 2
        self.config = types.SimpleNamespace(head_dim=4, num_attention_heads=4,
                                            num_key_value_heads=2)
        self.scaling = self.head_dim ** -0.5
        self.q_proj = nn.Linear(16, 16, bias=False)
        self.k_proj = nn.Linear(16, 8, bias=False)
        self.v_proj = nn.Linear(16, 8, bias=False)
        self.o_proj = nn.Linear(16, 16, bias=False)
        self.corrupt = corrupt
        self.native_qkv = None
        self.forward_calls = 0

    def forward(self, hidden_states, position_embeddings, **kwargs):
        self.forward_calls += 1
        batch, n, _ = hidden_states.shape
        # 直接展开原生投影。参考分支与捕获分支没有共用数值函数。
        q = self.q_proj(hidden_states).reshape(batch, n, 4, 4).permute(0, 2, 1, 3)
        k = self.k_proj(hidden_states).reshape(batch, n, 2, 4).permute(0, 2, 1, 3)
        v = self.v_proj(hidden_states).reshape(batch, n, 2, 4).permute(0, 2, 1, 3)
        cos, sin = position_embeddings
        q, k = _rope(q, cos, sin), _rope(k, cos, sin)
        self.native_qkv = tuple(t.detach().clone()[0] for t in (q, k, v))
        # 独立逐行实现，没有 tile、SDPA，也没有调用被测验证函数。
        heads = []
        for h in range(4):
            rows = []
            for i in range(n):
                logits = (q[:, h, i:i + 1] @ k[:, h // 2, :i + 1].transpose(-1, -2)) * self.scaling
                rows.append(torch.softmax(logits, dim=-1) @ v[:, h // 2, :i + 1])
            heads.append(torch.cat(rows, dim=1))
        output = torch.stack(heads, dim=2).reshape(batch, n, 16)
        if self.corrupt:
            # 改变 o_proj 的真正输入，不能仅篡改捕获报告里的误差字段。
            output = output + 10.0
        return self.o_proj(output)


class FakeLayer(nn.Module):
    def __init__(self, *, corrupt=False):
        super().__init__()
        self.self_attn = LlamaAttention(corrupt=corrupt)

    def forward(self, hidden, position_embeddings):
        return hidden + self.self_attn(hidden_states=hidden,
                                       position_embeddings=position_embeddings)


class FakeDecoder(nn.Module):
    def __init__(self, *, corrupt_layer=None):
        super().__init__()
        self.embed_tokens = nn.Embedding(64, 16)
        self.layers = nn.ModuleList([FakeLayer(corrupt=i == corrupt_layer) for i in range(2)])
        self.forward_calls = 0

    def forward(self, input_ids, **kwargs):
        self.forward_calls += 1
        hidden = self.embed_tokens(input_ids)
        positions = torch.arange(input_ids.shape[1], device=hidden.device, dtype=hidden.dtype)
        angles = positions[:, None] * torch.tensor([0.31, 0.07], device=hidden.device)
        angles = torch.cat((angles, angles), dim=-1).unsqueeze(0)
        pe = (angles.cos(), angles.sin())
        for layer in self.layers:
            hidden = layer(hidden, pe)
        return types.SimpleNamespace(last_hidden_state=hidden)


class FakeModel(nn.Module):
    def __init__(self, *, corrupt_layer=None):
        super().__init__()
        self.model = FakeDecoder(corrupt_layer=corrupt_layer)
        self.config = types.SimpleNamespace(num_hidden_layers=2, model_type="llama",
                                            num_attention_heads=4, num_key_value_heads=2)
        self.eval()

    @property
    def device(self):
        return self.model.embed_tokens.weight.device

    def forward(self, input_ids, **kwargs):
        return self.model(input_ids=input_ids, **kwargs)


class CpuTestCase(unittest.TestCase):
    def setUp(self):
        self.old_threads = torch.get_num_threads()
        self.old_rng = torch.random.get_rng_state()
        torch.set_num_threads(1)
        torch.manual_seed(20260909)
        self.tmp = tempfile.TemporaryDirectory(prefix="capture-cpu-test-")
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(torch.random.set_rng_state, self.old_rng)
        self.addCleanup(torch.set_num_threads, self.old_threads)
        # 如有任何测试意外走到正式加载器，立即失败，而不是尝试联网。
        for name in ("transformers.AutoModelForCausalLM.from_pretrained",
                     "transformers.AutoTokenizer.from_pretrained"):
            patcher = mock.patch(name, side_effect=AssertionError("CPU 测试禁止下载或加载真实模型"))
            patcher.start()
            self.addCleanup(patcher.stop)


class SelectHeadsTests(CpuTestCase):
    def tensors(self, hq=8, hkv=2):
        q = torch.arange(hq * 11 * 4).reshape(hq, 11, 4).float()
        k = 10000 + torch.arange(hkv * 11 * 4).reshape(hkv, 11, 4).float()
        v = -k
        return q, k, v

    def test_default_selects_actual_distinct_gqa_groups(self):
        q, k, v = self.tensors()
        q2, k2, v2, heads, kv_heads = rc.selected_qkv(q, k, v)
        self.assertEqual(list(heads), [0, 4])
        self.assertEqual(list(kv_heads), [0, 1])
        torch.testing.assert_close(q2, q[[0, 4]])
        torch.testing.assert_close(k2, k[[0, 1]])
        torch.testing.assert_close(v2, v[[0, 1]])

    def test_explicit_heads_preserve_original_gqa_mapping(self):
        q, k, v = self.tensors()
        q2, k2, v2, heads, kv_heads = rc.selected_qkv(q, k, v, [7, 2])
        self.assertEqual(list(heads), [7, 2])
        self.assertEqual(list(kv_heads), [1, 0])
        torch.testing.assert_close(q2, q[[7, 2]])
        torch.testing.assert_close(k2, k[[1, 0]])
        torch.testing.assert_close(v2, v[[1, 0]])

    def test_invalid_head_or_gqa_shapes_are_rejected(self):
        q, k, v = self.tensors()
        cases = [(q, k, v, [-1, 4]), (q, k, v, [0, 8]),
                 (q[:7], k, v, None), (q, k, v[:, :-1], None)]
        for qs, ks, vs, heads in cases:
            with self.subTest(shape=tuple(qs.shape), heads=heads), \
                    self.assertRaises((ValueError, RuntimeError, IndexError, AssertionError)):
                rc.selected_qkv(qs, ks, vs, heads)


class SequenceSelectionTests(CpuTestCase):
    def rows(self):
        return [dict(seq_id=f"{task}_{i}", workload=task, N=11)
                for task in reversed(TASKS) for i in range(10)]

    def test_fixed_task_round_robin_and_eight_per_task(self):
        rows = self.rows()
        original = copy.deepcopy(rows)
        selected = rc.select_sequences(rows)
        expected = [f"{task}_{i}" for i in range(8) for task in TASKS]
        self.assertEqual([row["seq_id"] for row in selected], expected)
        self.assertEqual(rows, original, "筛选不能改变原始输入清单")

    def test_maximum_is_prefix_of_frozen_round_robin(self):
        selected = rc.select_sequences(self.rows(), max_seqs=7)
        self.assertEqual([row["seq_id"] for row in selected],
                         [f"{task}_0" for task in TASKS] + ["niah_1", "vt_1"])


class FrozenInputsTests(CpuTestCase):
    def setUp(self):
        super().setUp()
        from tests_fulldepth_models import fake_manifest
        import fulldepth_workloads as fw
        self.model_name = "offline/fake-llama"
        self.model_manifest = fake_manifest(self.model_name)
        self.model_sha = rc.object_digest(self.model_manifest)
        self.synthetic, self.longbench = [], []
        for task in TASKS:
            ids = np.arange(11, dtype=np.int64)
            sid = task + "_0"
            np.save(self.root / (sid + ".npy"), ids)
            row = dict(seq_id=sid, workload=task, model=self.model_name, N=11, seq_len=11)
            if task.startswith("lb_"):
                self.longbench.append(row)
            else:
                row.update(seed=17, builder_schema=fw.SCHEMA, body_start=0, body_stop=8,
                           question_start=8, question_token_count=3,
                           input_sha256=hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest(),
                           question_sha256=hashlib.sha256(ids[8:].astype("<i8").tobytes()).hexdigest())
                self.synthetic.append(row)
        self.write("model_manifest.json", self.model_manifest)
        self.write("meta.json", self.synthetic)
        self.write("meta_lb.json", self.longbench)
        self.workloads = dict(schema=fw.SCHEMA, config=dict(model=self.model_name, seq_len=11, seed=17, n=1),
                              model_manifest_sha256=self.model_sha,
                              files={name: _file_sha(self.root / name) for name in
                                     ["meta.json"] + [row["seq_id"] + ".npy" for row in self.synthetic]})
        self.lb_manifest = dict(model=self.model_name, seq_len=11, model_manifest_sha256=self.model_sha,
                                meta_sha256=_file_sha(self.root / "meta_lb.json"),
                                input_sha256={row["seq_id"]: _file_sha(self.root / (row["seq_id"] + ".npy"))
                                              for row in self.longbench})
        self.write("workload_manifest.json", self.workloads)
        self.write("longbench_manifest.json", self.lb_manifest)

    def write(self, name, data):
        (self.root / name).write_text(json.dumps(data, ensure_ascii=False, sort_keys=True))

    def test_reads_all_five_tasks_and_byte_hashes_without_filtering(self):
        model, rows, files = rc.load_inputs(self.root)
        self.assertEqual(model, self.model_manifest)
        self.assertEqual(rows, self.synthetic + self.longbench)
        self.assertEqual(len(files), 10)
        for name, digest in files.items():
            self.assertEqual(digest, _file_sha(self.root / name))

    def test_changed_token_bytes_rejected_for_both_input_sources(self):
        for sid in ("niah_0", "lb_hotpotqa_0"):
            path = self.root / (sid + ".npy")
            original = path.read_bytes()
            np.save(path, np.arange(11, dtype=np.int64) + 1)
            with self.subTest(sid=sid), self.assertRaises((ValueError, RuntimeError)):
                rc.load_inputs(self.root)
            path.write_bytes(original)

    def test_model_identity_binding_and_unsealed_metadata_rejected(self):
        for name in ("workload_manifest.json", "longbench_manifest.json"):
            path = self.root / name
            original = path.read_bytes()
            content = json.loads(original)
            content["model_manifest_sha256"] = "f" * 64
            self.write(name, content)
            with self.subTest(name=name), self.assertRaises((ValueError, RuntimeError)):
                rc.load_inputs(self.root)
            path.write_bytes(original)
        self.longbench[0]["N"] = 12
        self.write("meta_lb.json", self.longbench)
        with self.assertRaises((ValueError, RuntimeError)):
            rc.load_inputs(self.root)

    def test_longbench_dtype_invalid_even_when_hashes_are_consistent(self):
        sid = self.longbench[0]["seq_id"]
        np.save(self.root / (sid + ".npy"), np.arange(11, dtype=np.float64))
        self.lb_manifest["input_sha256"][sid] = _file_sha(self.root / (sid + ".npy"))
        self.write("longbench_manifest.json", self.lb_manifest)
        with self.assertRaisesRegex(ValueError, "dtype"):
            rc.load_inputs(self.root)

    def test_token_symlink_is_not_accepted_as_frozen_source(self):
        path = self.root / "lb_hotpotqa_0.npy"
        real = self.root / "elsewhere.npy"
        path.rename(real)
        path.symlink_to(real)
        with self.assertRaisesRegex(ValueError, "符号链接"):
            rc.load_inputs(self.root)


class CaptureTests(CpuTestCase):
    def setUp(self):
        super().setUp()
        self.ids = np.arange(11, dtype=np.int64)
        self.input_path = self.root / "niah_0.npy"
        np.save(self.input_path, self.ids)
        self.row = dict(seq_id="niah_0", workload="niah", N=len(self.ids), seq_len=len(self.ids),
                        input_sha256=hashlib.sha256(self.ids.astype("<i8").tobytes()).hexdigest())
        self.identity = dict(model_family="llama", model="offline/fake-llama", model_revision="a" * 40,
                             model_manifest_sha256="b" * 64, source_sha256={"capture.py": "c" * 64},
                             input_sha256={"niah_0": _file_sha(self.input_path)}, protocol_hash="d" * 64)
        self.out = self.root / "cap"

    def capture(self, model, identity=None, **kwargs):
        return rc.capture_sequence(model, self.ids, self.row, [0, 1], self.out,
                                   identity or self.identity, verify_tile=3, **kwargs)

    def artifacts(self):
        return sorted(self.out.glob("*.pt"))

    def test_two_layers_match_independent_native_attention(self):
        model = FakeModel()
        saved = self.capture(model)
        self.assertEqual(len(saved), 2)
        paths = self.artifacts()
        self.assertEqual(len(paths), 2)
        self.assertEqual(model.model.forward_calls, 1)
        for layer, path in enumerate(paths):
            record = torch.load(path, map_location="cpu", weights_only=False)
            q, k, v = model.model.layers[layer].self_attn.native_qkv
            self.assertLess(record["verify_rel_err"], 1e-5)
            torch.testing.assert_close(record["Q"].float(), q[[0, 2]], rtol=0.005, atol=0.01)
            torch.testing.assert_close(record["K"].float(), k, rtol=0.005, atol=0.01)
            torch.testing.assert_close(record["V"].float(), v, rtol=0.005, atol=0.01)

    def test_corrupted_native_branch_is_rejected_not_self_verified(self):
        model = FakeModel(corrupt_layer=0)
        with self.assertRaises((RuntimeError, ValueError)):
            self.capture(model)
        self.assertFalse(self.artifacts(), "门禁失败的层不能写成可信捕获数据")

    def test_hooks_removed_after_success_and_failure(self):
        for corrupt_layer in (None, 0):
            model = FakeModel(corrupt_layer=corrupt_layer)
            out = self.root / f"hooks-{corrupt_layer}"
            try:
                rc.capture_sequence(model, self.ids, self.row, [0, 1], out,
                                    self.identity, verify_tile=3)
            except (RuntimeError, ValueError):
                self.assertIsNotNone(corrupt_layer)
            for module in model.modules():
                self.assertFalse(module._forward_pre_hooks)
                self.assertFalse(module._forward_hooks)

    def test_matching_identity_resume_does_not_forward_or_overwrite(self):
        model = FakeModel()
        self.capture(model)
        before = {path.name: (path.read_bytes(), path.stat().st_mtime_ns) for path in self.out.iterdir()}
        self.capture(model)
        self.assertEqual(model.model.forward_calls, 1)
        for name, (content, mtime) in before.items():
            path = self.out / name
            self.assertEqual(path.read_bytes(), content)
            self.assertEqual(path.stat().st_mtime_ns, mtime)

    def test_changed_identity_cannot_relabel_existing_capture(self):
        model = FakeModel()
        self.capture(model)
        before = {path.name: path.read_bytes() for path in self.artifacts()}
        for field, value in (("source_sha256", {"capture.py": "e" * 64}),
                             ("input_sha256", {"niah_0": "f" * 64}),
                             ("model_revision", "e" * 40),
                             ("model_manifest_sha256", "f" * 64),
                             ("protocol_hash", "e" * 64)):
            changed = dict(self.identity, **{field: value})
            with self.subTest(field=field), self.assertRaises((RuntimeError, ValueError)):
                self.capture(model, identity=changed)
            self.assertEqual({path.name: path.read_bytes() for path in self.artifacts()}, before)
        self.assertEqual(model.model.forward_calls, 1)

    def test_partial_capture_resumes_only_unsaved_layer(self):
        model = FakeModel()
        def interrupt_after_save(entry):
            raise rc.CaptureStopped("测试在第一层落盘后中断")
        with self.assertRaises(rc.CaptureStopped):
            self.capture(model, on_saved=interrupt_after_save)
        self.assertEqual([path.name for path in self.artifacts()], ["niah_0.L0.pt"])
        first = self.artifacts()[0].read_bytes()
        self.assertFalse((self.out / "niah_0.done.json").exists())
        with mock.patch.object(rc, "recompute_qkv", wraps=rc.recompute_qkv) as recompute:
            saved = self.capture(model)
        self.assertEqual(len(saved), 2)
        self.assertEqual(recompute.call_count, 1, "已经可信落盘的层不得重算")
        self.assertEqual(self.artifacts()[0].read_bytes(), first)
        self.assertEqual(model.model.forward_calls, 2)
        self.assertTrue((self.out / "niah_0.done.json").exists())

    def test_artifact_corruption_rejected_before_resume_forward(self):
        model = FakeModel()
        self.capture(model)
        path = self.artifacts()[0]
        changed = path.read_bytes() + "改变捕获内容".encode("utf-8")
        path.write_bytes(changed)
        with self.assertRaises((RuntimeError, ValueError)):
            self.capture(model)
        self.assertEqual(model.model.forward_calls, 1)
        self.assertEqual(path.read_bytes(), changed)

    def test_completed_marker_cannot_hide_missing_layer(self):
        model = FakeModel()
        self.capture(model)
        self.artifacts()[0].unlink()
        with self.assertRaises((RuntimeError, ValueError)):
            self.capture(model)
        self.assertEqual(model.model.forward_calls, 1)

    def test_receipt_can_be_rebuilt_from_verified_orphan_without_overwrite(self):
        model = FakeModel()
        self.capture(model)
        path = self.artifacts()[0]
        before = path.read_bytes()
        receipt = path.with_suffix(".ok.json")
        receipt.unlink()
        self.capture(model)
        self.assertTrue(receipt.is_file())
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(model.model.forward_calls, 1)

    def test_receipt_entry_cannot_relabel_path_sequence_or_protocol(self):
        model = FakeModel()
        self.capture(model)
        receipt_path = self.artifacts()[0].with_suffix(".ok.json")
        original = receipt_path.read_bytes()
        for field, value in (("path", "different.L0.pt"), ("seq_id", "niah_99"),
                             ("protocol_hash", "e" * 64)):
            receipt = json.loads(original)
            receipt["entry"][field] = value
            receipt_path.write_text(json.dumps(receipt))
            with self.subTest(field=field), self.assertRaises((RuntimeError, ValueError)):
                self.capture(model)
            receipt_path.write_bytes(original)
        self.assertEqual(model.model.forward_calls, 1)

    def test_tiny_transformers_bf16_llama_and_qwen3_native_sdpa(self):
        from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM
        for family, config_type, model_type in (
                ("llama", LlamaConfig, LlamaForCausalLM),
                ("qwen", Qwen3Config, Qwen3ForCausalLM)):
            config = config_type(hidden_size=16, intermediate_size=32, num_attention_heads=4,
                                 num_key_value_heads=2, head_dim=4, num_hidden_layers=2,
                                 vocab_size=64, max_position_embeddings=64, attention_dropout=0.0)
            config._attn_implementation = "sdpa"
            # 从微型随机配置直接构造，不调用 from_pretrained，不存在权重下载路径。
            model = model_type(config).to(dtype=torch.bfloat16).eval()
            output = self.root / ("tiny-" + family)
            identity = dict(self.identity, model_family=family)
            with self.subTest(family=family):
                saved = rc.capture_sequence(model, self.ids, self.row, [0, 1], output,
                                            identity, verify_tile=3)
                self.assertEqual(len(saved), 2)
                for path in output.glob("*.pt"):
                    blob = torch.load(path, map_location="cpu", weights_only=True)
                    self.assertLess(blob["verify_rel_err"], rc.FAIL_TOL)
                    self.assertEqual(blob["Q"].dtype, torch.bfloat16)
                    self.assertEqual(blob["original_head_ids"], [0, 2])
                    self.assertEqual(blob["original_kv_ids"], [0, 1])

    def test_modified_metadata_and_compression_attached_model_are_rejected(self):
        model = FakeModel()
        model._fulldepth_attached = True
        with self.assertRaisesRegex(ValueError, "原生模型"):
            self.capture(model)
        self.assertEqual(model.model.forward_calls, 0)
        model._fulldepth_attached = False
        self.capture(model)
        self.row["answer"] = "不允许恢复时改变的答案"
        with self.assertRaises((RuntimeError, ValueError)):
            self.capture(model)
        self.assertEqual(model.model.forward_calls, 1)

    def test_stop_before_capture_leaves_no_outputs(self):
        model = FakeModel()
        def stop():
            raise RuntimeError("测试预算已到，禁止开始新捕获")
        with self.assertRaisesRegex(RuntimeError, "预算"):
            self.capture(model, check_stop=stop)
        self.assertEqual(model.model.forward_calls, 0)
        self.assertFalse(self.artifacts())


if __name__ == "__main__":
    unittest.main(verbosity=2)
