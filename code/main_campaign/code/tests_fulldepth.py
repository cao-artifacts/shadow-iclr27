"""全深度注意力压缩的离线 CPU 回归测试。

运行：python3 code/tests_fulldepth.py
所有模型均由微型随机配置构造，不下载权重，不访问 GPU 或远程资源。
"""

import copy
import io
import json
import math
import os
import tempfile
import types
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from transformers import (
    AttentionInterface,
    LlamaConfig,
    LlamaForCausalLM,
    Qwen3Config,
    Qwen3ForCausalLM,
)
from transformers.integrations import sdpa_attention

import fulldepth as fd
from tests_fulldepth_models import fake_manifest


class NumericTokenizer:
    """测试用确定性解码器，不产生换行或提前终止标记。"""

    bos_token_id = None
    eos_token_id = None

    def decode(self, ids, **kwargs):
        return " ".join(str(int(token)) for token in ids)


def dense_reference(q, k, v, scale, kept):
    """独立逐行实现；仅排序真实的因果前缀，不使用被测的分块代码。"""
    exact, cut, masses = [], [], []
    for row in range(len(q)):
        weights = torch.softmax((q[row] @ k[:row + 1].T) * scale, dim=0)
        exact.append(weights @ v[:row + 1])
        indices = torch.argsort(weights, descending=True)[:min(kept, row + 1)]
        selected = weights[indices]
        cut.append((selected @ v[indices]) / selected.sum())
        masses.append(selected.sum())
    return torch.stack(exact), torch.stack(cut), torch.stack(masses)


def reset_state(mode="cut", eps=100.0, rule="err"):
    fd.STATE.update(mode=mode, eps=eps, rule=rule, log=[], resid=None,
                    resid_layer=None, saw_mask=False, tile=4, profile=False,
                    prefill_layers=[], decode_layers=[])


class IsolatedStateTest(unittest.TestCase):
    def setUp(self):
        self.old_state = {key: value[:] if isinstance(value, list) else value
                          for key, value in fd.STATE.items()}
        self.old_grid = fd.K_GRID[:]
        self.old_threads = torch.get_num_threads()
        self.old_rng = torch.random.get_rng_state()
        self.old_numpy_rng = np.random.get_state()
        torch.set_num_threads(1)
        torch.manual_seed(20260908)
        reset_state()

    def tearDown(self):
        fd.STATE.clear()
        fd.STATE.update(self.old_state)
        fd.K_GRID[:] = self.old_grid
        AttentionInterface.register("oracle_cut", fd.oracle_cut_attention)
        torch.random.set_rng_state(self.old_rng)
        np.random.set_state(self.old_numpy_rng)
        torch.set_num_threads(self.old_threads)


class CutHeadTests(IsolatedStateTest):
    def test_dense_reference_and_candidate_selection(self):
        n, dim = 17, 7
        q, k, v = (torch.randn(n, dim) for _ in range(3))
        candidates = [1, 3, 6, 11]
        scale = dim ** -0.5
        refs = [dense_reference(q, k, v, scale, kept) for kept in candidates]
        means = [float(((cut - exact).norm(dim=1)
                       / exact.norm(dim=1).clamp_min(fd.ROW_CLAMP)).mean())
                 for exact, cut, mass in refs]
        mass_means = [float(mass.mean()) for exact, cut, mass in refs]
        for rule, eps in (("err", (means[1] + means[2]) / 2),
                          ("mass", 1 - (mass_means[1] + mass_means[2]) / 2)):
            with self.subTest(rule=rule):
                accepted = [index for index in range(len(candidates))
                            if (means[index] <= eps if rule == "err"
                                else mass_means[index] >= 1 - eps)]
                self.assertTrue(accepted)
                picked = accepted[0]
                out, exact, stats = fd._cut_head(q, k, v, scale, eps, rule,
                                                candidates, tile=4)
                torch.testing.assert_close(exact, refs[picked][0], atol=2e-6, rtol=2e-6)
                torch.testing.assert_close(out, refs[picked][1], atol=2e-6, rtol=2e-6)
                self.assertEqual(stats["k"], candidates[picked])
                self.assertFalse(stats["fallback"])
                self.assertAlmostEqual(stats["eps_sel"], means[picked], delta=2e-5)
                self.assertAlmostEqual(stats["kept_mass"], mass_means[picked], delta=2e-5)
                self.assertEqual(stats["exact_pairs"], n * (n + 1) / 2)
                self.assertEqual(stats["cost_pairs"],
                                 sum(min(candidates[picked], row + 1) for row in range(n)))
                for actual, expected in zip(stats["curve_rel"], means):
                    self.assertAlmostEqual(actual, expected, delta=6e-4)
                for actual, expected in zip(stats["curve_mass"], mass_means):
                    self.assertAlmostEqual(actual, expected, delta=6e-4)

    def test_ties_keep_exactly_k_real_keys(self):
        # 单位阵 V 让输出的正坐标数直接等于保留的真实键数，避免依赖并列排序规则。
        n, kept = 13, 3
        q = torch.zeros(n, n)
        k = torch.zeros_like(q)
        v = torch.eye(n)
        out, exact, stats = fd._cut_head(q, k, v, 1.0, 100.0, "err", [kept], 5)
        self.assertFalse(stats["fallback"])
        for row in range(n):
            count = min(kept, row + 1)
            self.assertEqual(int((out[row] > 0).sum()), count)
            self.assertTrue(torch.equal(out[row, row + 1:], torch.zeros(n - row - 1)))
            torch.testing.assert_close(out[row][out[row] > 0],
                                       torch.full((count,), 1 / count))
            torch.testing.assert_close(exact[row, :row + 1],
                                       torch.full((row + 1,), 1 / (row + 1)))
        expected_mass = sum(min(kept, row + 1) / (row + 1) for row in range(n)) / n
        self.assertAlmostEqual(stats["kept_mass"], expected_mass, delta=2e-5)
        self.assertEqual(stats["cost_pairs"], sum(min(kept, row + 1) for row in range(n)))

    def test_ragged_tiles_are_causal_and_tile_independent(self):
        n, dim, kept = 11, 6, 3
        q, k, v = (torch.randn(n, dim) for _ in range(3))
        expected_exact, expected_cut, _ = dense_reference(q, k, v, dim ** -0.5, kept)
        for tile in (1, 4, 7, 32):
            with self.subTest(tile=tile):
                out, exact, _ = fd._cut_head(q, k, v, dim ** -0.5,
                                            100.0, "err", [kept], tile)
                torch.testing.assert_close(out, expected_cut, atol=2e-6, rtol=2e-6)
                torch.testing.assert_close(exact, expected_exact, atol=2e-6, rtol=2e-6)
        changed_k, changed_v = k.clone(), v.clone()
        changed_k[5:] += 1000
        changed_v[5:] -= 1000
        changed, changed_exact, _ = fd._cut_head(q, changed_k, changed_v,
                                                dim ** -0.5, 1e9, "err", [kept], 4)
        torch.testing.assert_close(changed[:5], expected_cut[:5], atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(changed_exact[:5], expected_exact[:5],
                                   atol=2e-6, rtol=2e-6)

    def test_eps_zero_forces_dense_control(self):
        n, dim = 11, 5
        q, k, v = (torch.randn(n, dim) for _ in range(3))
        for rule in ("err", "mass"):
            with self.subTest(rule=rule):
                out, exact, stats = fd._cut_head(q, k, v, dim ** -0.5,
                                                0.0, rule, [1, 3, 5], 4)
                self.assertTrue(torch.equal(out, exact))
                self.assertTrue(stats["fallback"])
                self.assertEqual(stats["k"], n)
                self.assertEqual(stats["cost_pairs"], stats["exact_pairs"])
                self.assertEqual(stats["eps_sel"], 0)

    def test_eps_zero_remains_dense_for_identical_values(self):
        # 即使所有 V 相同、稀疏输出碰巧无误差，零误差控制仍必须保留全部因果对。
        q = torch.zeros(7, 4)
        out, exact, stats = fd._cut_head(q, q, torch.ones_like(q),
                                        0.5, 0.0, "err", [1, 3], 3)
        self.assertTrue(torch.equal(out, exact))
        self.assertTrue(stats["fallback"])
        self.assertEqual(stats["cost_pairs"], 28)

    def test_delivered_dtype_rounding_is_checked_before_sparse_selection(self):
        # fp32 候选几乎无误差，但转成 bf16 后超界，不能把该候选记成合格稀疏头。
        q = torch.zeros(9, 4)
        value = torch.full_like(q, 1.001)
        eps = 1e-4
        _, _, fp32_stats = fd._cut_head(q, q, value, 0.5, eps, "err", [1, 3], 4)
        _, _, bf16_stats = fd._cut_head(q, q, value, 0.5, eps, "err", [1, 3], 4,
                                       output_dtype=torch.bfloat16)
        self.assertFalse(fp32_stats["fallback"])
        self.assertTrue(bf16_stats["fallback"])
        self.assertTrue(all(error < eps for error in bf16_stats["curve_rel"]))
        self.assertTrue(all(error > eps for error in bf16_stats["curve_rel_delivered"]))
        self.assertEqual(bf16_stats["cost_pairs"], bf16_stats["exact_pairs"])


class MaskTests(IsolatedStateTest):
    def inputs(self):
        n, heads, dim = 7, 2, 4
        module = types.SimpleNamespace(layer_idx=0, num_key_value_groups=2,
                                       is_causal=True,
                                       o_proj=torch.nn.Linear(heads * dim, heads * dim,
                                                              bias=False))
        query = torch.randn(1, heads, n, dim)
        key = torch.randn(1, 1, n, dim)
        value = torch.randn_like(key)
        fd.STATE.update(resid=torch.randn(1, n, heads * dim), resid_layer=0)
        return module, query, key, value

    def test_unknown_or_noncausal_masks_fail_closed(self):
        module, query, key, value = self.inputs()
        n = query.shape[2]
        causal = torch.tril(torch.ones(n, n, dtype=torch.bool))[None, None]
        padding = causal.clone()
        padding[:, :, :, 0] = False
        biased = torch.zeros(1, 1, n, n).masked_fill(~causal, float("-inf"))
        biased[:, :, :, 0] = -0.25
        for mask in (torch.zeros(1, 1, n, n), torch.ones_like(causal),
                     padding, biased, torch.ones(1, n)):
            with self.subTest(shape=tuple(mask.shape), dtype=mask.dtype):
                with self.assertRaises(ValueError):
                    fd.oracle_cut_attention(module, query, key, value, mask, scaling=0.5)
        self.assertEqual(fd.STATE["log"], [])

    def test_explicit_causal_masks_match_implicit_causal(self):
        module, query, key, value = self.inputs()
        n = query.shape[2]
        causal = torch.tril(torch.ones(n, n, dtype=torch.bool))[None, None]
        expected, _ = fd.oracle_cut_attention(module, query, key, value, None, scaling=0.5)
        for mask in (causal, torch.zeros(1, 1, n, n).masked_fill(~causal, float("-inf"))):
            with self.subTest(dtype=mask.dtype):
                actual, _ = fd.oracle_cut_attention(module, query, key, value, mask, scaling=0.5)
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)


class TinyModelTests(IsolatedStateTest):
    model_types = (("llama", LlamaConfig, LlamaForCausalLM),
                   ("qwen3", Qwen3Config, Qwen3ForCausalLM))

    def model_pair(self, config_type, model_type):
        config = config_type(vocab_size=97, hidden_size=32, intermediate_size=64,
                             num_hidden_layers=3, num_attention_heads=4,
                             num_key_value_heads=2, head_dim=8,
                             max_position_embeddings=128, attention_dropout=0.0)
        config._attn_implementation = "sdpa"
        # attach 会修改配置，两个模型不能共享同一个配置对象。
        reference = model_type(copy.deepcopy(config)).eval()
        candidate = model_type(copy.deepcopy(config)).eval()
        candidate.load_state_dict(reference.state_dict())
        self.assertIsNot(reference.config, candidate.config)
        return reference, candidate

    def prompt(self, name):
        ids = np.random.RandomState(37).randint(0, 97, 19).astype(np.int64)
        row = dict(seq_id="cpu_regression", workload="niah", answer=5, model=name)
        return ids, row

    def test_exact_logits_decode_and_generation_match_native_sdpa(self):
        for name, config_type, model_type in self.model_types:
            with self.subTest(model=name), torch.no_grad():
                reference, candidate = self.model_pair(config_type, model_type)
                fd.attach(candidate)
                self.assertEqual(reference.config._attn_implementation, "sdpa")

                ids, row = self.prompt(name)
                inputs = torch.from_numpy(ids).unsqueeze(0)
                reset_state(mode="sdpa")
                expected = reference(input_ids=inputs, use_cache=True)
                actual = candidate(input_ids=inputs, use_cache=True)
                torch.testing.assert_close(actual.logits, expected.logits, atol=0, rtol=0)
                token = expected.logits[:, -1].argmax(dim=-1, keepdim=True)
                expected_next = reference(input_ids=token, past_key_values=expected.past_key_values,
                                          use_cache=True)
                actual_next = candidate(input_ids=token, past_key_values=actual.past_key_values,
                                        use_cache=True)
                torch.testing.assert_close(actual_next.logits, expected_next.logits, atol=0, rtol=0)
                native = fd.run_unit(reference, NumericTokenizer(), ids, row, "exact", max_new=4)
                exact = fd.run_unit(candidate, NumericTokenizer(), ids, row, "exact", max_new=4)
                eps0 = fd.run_unit(candidate, NumericTokenizer(), ids, row, "eps0", max_new=4)
                self.assertEqual(native["gen_ids"], exact["gen_ids"])
                self.assertEqual(native["gen_ids"], eps0["gen_ids"])
                self.assertEqual(exact["per_layer"], [])
                self.assertEqual(eps0["n_layers_logged"], 3)
                self.assertEqual([layer["layer"] for layer in eps0["per_layer"]], [0, 1, 2])
                self.assertEqual(eps0["cost_frac"], 1)
                self.assertEqual(eps0["fallback_frac"], 1)
                self.assertLess(eps0["verify_rel_max"], 2e-6)
                self.assertTrue(all(layer["rel_F"] < 2e-6 for layer in eps0["per_layer"]))
                self.assertEqual(reference.config._attn_implementation, "sdpa")

    def test_model_padding_mask_is_not_silently_dropped(self):
        for name, config_type, model_type in self.model_types:
            with self.subTest(model=name), torch.no_grad():
                reference, candidate = self.model_pair(config_type, model_type)
                fd.attach(candidate)
                ids, _ = self.prompt(name)
                inputs = torch.from_numpy(ids).unsqueeze(0)
                padding = torch.ones_like(inputs)
                padding[:, 3] = 0
                reset_state(mode="sdpa")
                expected = reference(input_ids=inputs, attention_mask=padding).logits
                actual = candidate(input_ids=inputs, attention_mask=padding).logits
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                reset_state(mode="cut")
                with self.assertRaises(ValueError):
                    candidate(input_ids=inputs, attention_mask=padding)
                self.assertEqual(fd.STATE["log"], [])

    def test_missing_layer_log_is_rejected_and_state_is_cleaned(self):
        _, candidate = self.model_pair(LlamaConfig, LlamaForCausalLM)
        fd.attach(candidate)
        ids, row = self.prompt("llama")
        original_stats = fd._layer_stats

        def corrupted_stats(*args, **kwargs):
            stats = original_stats(*args, **kwargs)
            if stats["layer"] == 1:
                stats["layer"] = 0
            return stats

        with mock.patch.object(fd, "_layer_stats", corrupted_stats):
            with self.assertRaises(RuntimeError):
                fd.run_unit(candidate, NumericTokenizer(), ids, row, "100", max_new=2)
        self.assertEqual(fd.STATE["log"], [])
        self.assertIsNone(fd.STATE["resid"])

    def test_unattached_compression_arm_is_rejected(self):
        reference, _ = self.model_pair(LlamaConfig, LlamaForCausalLM)
        ids, row = self.prompt("llama")
        with self.assertRaises(RuntimeError):
            fd.run_unit(reference, NumericTokenizer(), ids, row, "100", max_new=2)

    def test_all_layers_propagate_and_decode_reuses_own_prefill_cache(self):
        for name, config_type, model_type in self.model_types:
            with self.subTest(model=name), torch.no_grad():
                _, candidate = self.model_pair(config_type, model_type)
                ids, row = self.prompt(name)
                fd.K_GRID[:] = [1, 2, 4]
                records = {"exact": [], "cut": []}
                decodes = {"exact": [], "cut": []}
                phase = "exact"
                original_attention = fd.oracle_cut_attention
                original_sdpa = sdpa_attention.sdpa_attention_forward

                def trace_attention(module, query, key, value, attention_mask, **kwargs):
                    records[phase].append(dict(layer=module.layer_idx, q=query.clone(),
                                               k=key.clone(), v=value.clone()))
                    return original_attention(module, query, key, value, attention_mask, **kwargs)

                def trace_sdpa(module, query, key, value, attention_mask, **kwargs):
                    if query.shape[2] == 1:
                        decodes[phase].append(dict(layer=module.layer_idx, q=query.clone(),
                                                  k=key.clone(), v=value.clone()))
                    return original_sdpa(module, query, key, value, attention_mask, **kwargs)

                with mock.patch.object(fd, "oracle_cut_attention", trace_attention), \
                     mock.patch.object(sdpa_attention, "sdpa_attention_forward", trace_sdpa):
                    fd.attach(candidate)
                    fd.run_unit(candidate, NumericTokenizer(), ids, row, "exact", max_new=4)
                    phase = "cut"
                    result = fd.run_unit(candidate, NumericTokenizer(), ids, row,
                                         "100", max_new=4)
                layers = result["per_layer"]
                self.assertEqual([layer["layer"] for layer in layers], [0, 1, 2])
                self.assertEqual(result["n_layers_logged"], 3)
                self.assertEqual(len(result["gen_ids"]), 4)
                self.assertLess(result["cost_frac"], 1)
                self.assertEqual(result["fallback_frac"], 0)
                for layer in layers:
                    self.assertEqual(layer["N"], len(ids))
                    self.assertEqual(layer["k"], [1] * 4)
                    self.assertGreater(layer["rel_F"], 0)
                    self.assertGreater(layer["resid_rel_F"], 0)
                    self.assertLess(layer["verify_rel"], 2e-6)
                    for field in ("rel_F", "post_rel_F", "resid_rel_F", "verify_rel"):
                        self.assertTrue(math.isfinite(layer[field]), (field, layer[field]))
                prefills = {arm: [entry for entry in records[arm] if entry["q"].shape[2] == len(ids)]
                            for arm in ("exact", "cut")}
                self.assertEqual(len(prefills["exact"]), 3)
                self.assertEqual(len(prefills["cut"]), 3)
                for field in ("q", "k", "v"):
                    self.assertTrue(torch.equal(prefills["exact"][0][field],
                                                prefills["cut"][0][field]))
                    for layer in (1, 2):
                        self.assertGreater(float((prefills["exact"][layer][field]
                                                  - prefills["cut"][layer][field]).norm()), 1e-7,
                                           f"{name} 第 {layer} 层 {field} 未受到上游扰动")
                self.assertEqual(len(decodes["cut"]), 3 * 3)
                interface_decodes = [entry for entry in records["cut"] if entry["q"].shape[2] == 1]
                self.assertEqual(len(interface_decodes), len(decodes["cut"]))
                for index, (backend, interface) in enumerate(zip(decodes["cut"], interface_decodes)):
                    layer = backend["layer"]
                    self.assertEqual(layer, index % 3)
                    self.assertEqual(backend["k"].shape[2], len(ids) + index // 3 + 1)
                    for field in ("q", "k", "v"):
                        self.assertTrue(torch.equal(backend[field], interface[field]))
                    for field in ("k", "v"):
                        self.assertTrue(torch.equal(backend[field][:, :, :len(ids)],
                                                    prefills["cut"][layer][field]),
                                        f"{name} 第 {layer} 层解码未复用自身预填充 {field}")
                        if layer > 0:
                            self.assertFalse(torch.equal(backend[field][:, :, :len(ids)],
                                                         prefills["exact"][layer][field]))


class QueuePlanTests(IsolatedStateTest):
    def setUp(self):
        super().setUp()
        temporary = tempfile.TemporaryDirectory(prefix="fulldepth-queue-test-")
        self.addCleanup(temporary.cleanup)
        self.args = types.SimpleNamespace(base=temporary.name, run="fd_smoke", rule="err",
                                          arms=["0.03"], no_subset=True, ignore_claims=False,
                                          budget=0, max_units=1, unit_budget=1,
                                          safety_margin=0, tasks=None, seq_ids=None,
                                          plan_only=False, profile=False, model_revision="a" * 40,
                                          tokenizer_revision=None)
        self.directories = fd.fd_dirs(self.args.base, self.args.run, self.args.rule)
        self.model_manifest = fake_manifest(fd.FD_RUNS[self.args.run]["model"])
        fd._save_json(str(Path(self.directories["wl"]) / "model_manifest.json"), self.model_manifest)
        fd._save_json(str(Path(self.directories["wl"]) / "workload_manifest.json"),
                      dict(model_manifest_sha256=fd._object_sha256(self.model_manifest)))
        self.meta = {"niah_0": dict(seq_id="niah_0", workload="niah", answer=42),
                     "vt_0": dict(seq_id="vt_0", workload="vt", answer=17)}
        for sid in self.meta:
            np.save(Path(self.directories["wl"]) / f"{sid}.npy",
                    np.arange(7, dtype=np.int64))
        self.units = fd.unit_list(list(self.meta.values()), self.args.arms, [])
        self.sources = {name: f"test-source-digest-{name}"
                        for name in ("fulldepth.py", "fulldepth_models.py", "fulldepth_stats.py",
                                     "fulldepth_workloads.py", "capture.py")}
        original_hash = fd._file_sha256

        def isolated_source_hash(path):
            # 源码指纹固定为替身，避免其他 worker 同时编辑实现干扰队列确定性测试。
            return self.sources.get(os.path.basename(path)) or original_hash(path)

        patcher = mock.patch.object(fd, "_file_sha256", side_effect=isolated_source_hash)
        patcher.start()
        self.addCleanup(patcher.stop)

    def plan(self):
        # 断开计划与全局列表的引用，模拟计划序列化后再读取的不可变快照。
        return copy.deepcopy(fd.build_plan(self.args, self.meta, self.units))

    def result(self, plan):
        sid, arm = self.units[0]
        return dict(seq_id=sid, arm=arm, validation=dict(passed=True),
                    provenance=dict(protocol_hash=plan["protocol_hash"],
                                    model_manifest_sha256=plan["model_manifest_sha256"],
                                    input_sha256=plan["input_sha256"][sid],
                                    metadata_sha256=plan["metadata_sha256"][sid],
                                    source_sha256=copy.deepcopy(plan["source_sha256"])))

    def test_explicit_arms_do_not_insert_exact(self):
        meta = [dict(seq_id=f"{task}_{index}", workload=task)
                for index in range(3) for task in ("niah", "vt")]
        for arms, subsets in ((["0.03"], []), (["0.03", "0.10"], ["eps0"]),
                              ([], ["eps0"]), ([], [])):
            with self.subTest(arms=arms, subsets=subsets):
                units = fd.unit_list(meta, arms, subsets, subset_n=1)
                self.assertFalse(any(arm == "exact" for sid, arm in units))
                self.assertEqual(len(units), len(meta) * len(arms) + 2 * len(subsets))
        explicit = fd.unit_list(meta, ["0.03", "exact", "0.03"], ["eps0"], subset_n=1)
        self.assertTrue(all(arm == "exact" for sid, arm in explicit[:len(meta)]))
        self.assertEqual(len(explicit), len(set(explicit)))
        filtered = fd.unit_list(meta, ["0.03"], [], tasks=["vt"])
        self.assertEqual(filtered, [(f"vt_{index}", "0.03") for index in range(3)])

    def test_same_plan_and_success_result_can_be_reused(self):
        first, second = self.plan(), self.plan()
        self.assertEqual(first, second)
        self.assertTrue(fd.result_matches(self.result(first), second, *self.units[0]))
        fd._freeze_plan(self.directories["out"], first)
        path = Path(self.directories["out"]) / "plan.json"
        stamp = path.stat().st_mtime_ns
        fd._freeze_plan(self.directories["out"], second)
        self.assertEqual(path.stat().st_mtime_ns, stamp)
        self.assertEqual(json.loads(path.read_text()), first)

    def test_source_input_metadata_and_protocol_changes_change_plan_hash(self):
        baseline = self.plan()
        self.sources["fulldepth.py"] = "changed-source"
        changed_source = self.plan()
        self.assertNotEqual(changed_source["source_sha256"], baseline["source_sha256"])
        self.assertNotEqual(changed_source["protocol_hash"], baseline["protocol_hash"])
        self.sources["fulldepth.py"] = baseline["source_sha256"]["fulldepth.py"]
        sid = self.units[0][0]
        input_path = Path(self.directories["wl"]) / f"{sid}.npy"
        np.save(input_path, np.arange(7, dtype=np.int64) + 1)
        changed_input = self.plan()
        self.assertNotEqual(changed_input["input_sha256"][sid], baseline["input_sha256"][sid])
        self.assertNotEqual(changed_input["protocol_hash"], baseline["protocol_hash"])
        np.save(input_path, np.arange(7, dtype=np.int64))
        self.meta[sid]["answer"] += 1
        changed_meta = self.plan()
        self.assertNotEqual(changed_meta["metadata_sha256"][sid], baseline["metadata_sha256"][sid])
        self.assertNotEqual(changed_meta["protocol_hash"], baseline["protocol_hash"])
        self.meta[sid]["answer"] -= 1
        import fulldepth_stats
        protocol = dict(fulldepth_stats.protocol_constants(), version="changed-test-protocol")
        with mock.patch.object(fulldepth_stats, "protocol_constants", return_value=protocol):
            changed_protocol = self.plan()
        self.assertNotEqual(changed_protocol["stats_protocol"], baseline["stats_protocol"])
        self.assertNotEqual(changed_protocol["protocol_hash"], baseline["protocol_hash"])
        fd.STATE["tile"] += 1
        changed_inference = self.plan()
        self.assertNotEqual(changed_inference["inference"], baseline["inference"])
        self.assertNotEqual(changed_inference["protocol_hash"], baseline["protocol_hash"])
        result = self.result(baseline)
        for changed in (changed_source, changed_input, changed_meta,
                        changed_protocol, changed_inference):
            self.assertFalse(fd.result_matches(result, changed, *self.units[0]))

    def test_each_provenance_component_is_checked_independently(self):
        plan = self.plan()
        result = self.result(plan)
        for field in ("protocol_hash", "model_manifest_sha256", "input_sha256", "metadata_sha256", "source_sha256"):
            with self.subTest(field=field):
                altered = copy.deepcopy(result)
                altered["provenance"][field] = "mismatch"
                self.assertFalse(fd.result_matches(altered, plan, *self.units[0]))
        self.assertFalse(fd.result_matches(result, plan, "missing_seq", self.units[0][1]))
        self.assertFalse(fd.result_matches(result, plan, self.units[0][0], "exact"))

    def test_failed_validation_and_legacy_results_never_match(self):
        plan = self.plan()
        for passed in (False, None, 0, 1, "true"):
            with self.subTest(passed=passed):
                result = self.result(plan)
                result["validation"]["passed"] = passed
                self.assertFalse(fd.result_matches(result, plan, *self.units[0]))
        for missing in ("validation", "provenance"):
            result = self.result(plan)
            del result[missing]
            self.assertFalse(fd.result_matches(result, plan, *self.units[0]))
        for invalid in (None, [], "legacy", {}):
            self.assertFalse(fd.result_matches(invalid, plan, *self.units[0]))

    def test_different_plan_cannot_reuse_existing_output_directory(self):
        original = self.plan()
        fd._freeze_plan(self.directories["out"], original)
        for field in ("source_sha256", "input_sha256", "stats_protocol", "protocol_hash"):
            with self.subTest(field=field):
                altered = copy.deepcopy(original)
                altered[field] = "different"
                with self.assertRaises(RuntimeError):
                    fd._freeze_plan(self.directories["out"], altered)
        saved = json.loads((Path(self.directories["out"]) / "plan.json").read_text())
        self.assertEqual(saved, original)

    def test_legacy_json_without_frozen_plan_blocks_reuse(self):
        legacy = Path(self.directories["out"]) / "niah_0.0.03.json"
        legacy.write_text(json.dumps(dict(seq_id="niah_0", arm="0.03", correct=True)))
        with self.assertRaises(RuntimeError):
            fd._freeze_plan(self.directories["out"], self.plan())
        self.assertFalse((Path(self.directories["out"]) / "plan.json").exists())
        self.assertTrue(legacy.exists())

    def test_claim_can_be_acquired_only_once_even_concurrently(self):
        path = Path(self.directories["out"]) / "niah_0.0.03.claim"
        with ThreadPoolExecutor(max_workers=12) as executor:
            acquired = list(executor.map(lambda _: fd._try_claim(path), range(36)))
        self.assertEqual(sum(acquired), 1)
        self.assertFalse(fd._try_claim(path))
        claim = json.loads(path.read_text())
        self.assertEqual(claim["pid"], os.getpid())
        self.assertTrue(claim["host"])
        self.assertGreater(claim["started"], 0)

    def test_plan_only_filters_seq_ids_without_loading_model_or_claiming(self):
        import fulldepth_workloads
        self.args.plan_only = True
        self.args.seq_ids = ["vt_0"]
        with mock.patch.object(fulldepth_workloads, "validate_manifest"), \
             mock.patch.object(fd, "load_meta", return_value=list(self.meta.values())), \
             mock.patch.object(fd, "setup_model") as loader, \
             mock.patch("huggingface_hub.snapshot_download", side_effect=AssertionError("计划不得下载")), \
             mock.patch.object(fd, "run_unit") as runner, \
             mock.patch("sys.stdout", new_callable=io.StringIO):
            fd.stage_eval(self.args)
        loader.assert_not_called()
        runner.assert_not_called()
        saved = json.loads((Path(self.directories["out"]) / "plan.json").read_text())
        self.assertEqual(saved["units"], [dict(seq_id="vt_0", arm="0.03", workload="vt")])
        self.assertEqual(set(saved["input_sha256"]), {"vt_0"})
        self.assertEqual(saved["arms_full"], ["0.03"])
        self.assertEqual(list(Path(self.directories["out"]).glob("*.claim")), [])
        self.assertEqual(list(Path(self.directories["out"]).glob("*.json")),
                         [Path(self.directories["out"]) / "plan.json"])

    def test_model_tokenizer_revisions_and_files_change_plan_hash(self):
        baseline = self.plan()
        for field in ("model_revision", "tokenizer_revision", "model_files_sha256", "tokenizer_files_sha256"):
            with self.subTest(field=field):
                altered = copy.deepcopy(self.model_manifest)
                self.args.model_revision, self.args.tokenizer_revision = "a" * 40, "a" * 40
                if field.endswith("revision"):
                    altered[field] = "b" * 40
                    setattr(self.args, field, altered[field])
                    snapshot_key = "model_snapshot" if field == "model_revision" else "tokenizer_snapshot"
                    altered[snapshot_key] = altered["model"] + "@" + altered[field]
                else:
                    altered[field][next(iter(altered[field]))] = "9" * 64
                fd._save_json(str(Path(self.directories["wl"]) / "model_manifest.json"), altered)
                fd._save_json(str(Path(self.directories["wl"]) / "workload_manifest.json"),
                              dict(model_manifest_sha256=fd._object_sha256(altered)))
                plan = self.plan()
                self.assertNotEqual(plan["protocol_hash"], baseline["protocol_hash"])
                self.assertNotEqual(plan["model_manifest_sha256"], baseline["model_manifest_sha256"])
                self.assertFalse(fd.result_matches(self.result(baseline), plan, *self.units[0]))

    def test_legacy_inputs_without_fixed_model_manifest_fail_closed(self):
        (Path(self.directories["wl"]) / "model_manifest.json").unlink()
        with self.assertRaisesRegex(RuntimeError, "新 --base"):
            self.plan()

    def test_model_identity_cannot_be_replaced_without_input_binding(self):
        changed = copy.deepcopy(self.model_manifest)
        changed["tokenizer_files_sha256"]["tokenizer.json"] = "9" * 64
        fd._save_json(str(Path(self.directories["wl"]) / "model_manifest.json"), changed)
        with self.assertRaisesRegex(RuntimeError, "未绑定"):
            self.plan()

    def test_failed_model_identity_check_leaves_no_claim(self):
        import fulldepth_workloads
        with mock.patch.object(fulldepth_workloads, "validate_manifest"), \
             mock.patch.object(fd, "load_meta", return_value=list(self.meta.values())), \
             mock.patch.object(fd, "setup_model", side_effect=RuntimeError("模型 commit 不匹配")), \
             mock.patch("sys.stdout", new_callable=io.StringIO):
            with self.assertRaisesRegex(RuntimeError, "commit"):
                fd.stage_eval(self.args)
        self.assertEqual(list(Path(self.directories["out"]).glob("*.claim")), [])

    def test_stop_file_prevents_initial_load_without_changing_plan(self):
        import fulldepth_workloads
        original = self.plan()
        stop = Path(self.args.base) / "STOP"
        stop.touch()
        self.args.stop_file = str(stop)
        self.args.measure_memory = True
        self.assertEqual(self.plan(), original)
        with mock.patch.object(fulldepth_workloads, "validate_manifest"), \
             mock.patch.object(fd, "load_meta", return_value=list(self.meta.values())), \
             mock.patch.object(fd, "setup_model") as loader, \
             mock.patch("sys.stdout", new_callable=io.StringIO):
            fd.stage_eval(self.args)
        loader.assert_not_called()
        self.assertEqual(list(Path(self.directories["out"]).glob("*.claim")), [])

    def test_stop_file_after_one_unit_preserves_result_and_does_not_claim_next(self):
        import fulldepth_workloads
        self.args.max_units = 0
        stop = Path(self.args.base) / "STOP"
        self.args.stop_file = str(stop)
        fake_model = types.SimpleNamespace(config=types.SimpleNamespace(_commit_hash="a" * 40))

        def fake_unit(model, tok, ids, row, arm, **kwargs):
            stop.touch()
            return dict(seq_id=row["seq_id"], arm=arm, correct=True, partial=1.0,
                        cost_ratio=1.0, validation=dict(passed=True))

        with mock.patch.object(fulldepth_workloads, "validate_manifest"), \
             mock.patch.object(fd, "load_meta", return_value=list(self.meta.values())), \
             mock.patch.object(fd, "setup_model", return_value=(fake_model, NumericTokenizer())), \
             mock.patch.object(fd, "run_unit", side_effect=fake_unit) as runner, \
             mock.patch("sys.stdout", new_callable=io.StringIO):
            fd.stage_eval(self.args)
        self.assertEqual(runner.call_count, 1)
        sid, arm = self.units[0]
        self.assertTrue((Path(self.directories["out"]) / f"{sid}.{arm}.json").is_file())
        self.assertEqual(list(Path(self.directories["out"]).glob("*.claim")), [])

    def test_build_uses_pinned_tokenizer_for_synthetic_and_longbench(self):
        import fulldepth_models
        import fulldepth_workloads
        with tempfile.TemporaryDirectory(prefix="fd-build-chain-test-") as base:
            args = types.SimpleNamespace(base=base, run="fd_llama3b_16k", no_lb=False)
            dirs = fd.fd_dirs(base, args.run)
            revision = fulldepth_models.PINNED_REVISIONS[fd.FD_RUNS[args.run]["model"]]
            identity = fake_manifest(fd.FD_RUNS[args.run]["model"], revision)
            tokenizer = object()

            def synthetic(*positional, **kwargs):
                self.assertIs(kwargs["tokenizer"], tokenizer)
                fd._save_json(str(Path(dirs["wl"]) / "workload_manifest.json"), {})

            def longbench(*positional, **kwargs):
                self.assertIs(kwargs["tokenizer"], tokenizer)
                fd._save_json(str(Path(dirs["wl"]) / "meta_lb.json"), [])
                return []

            with mock.patch.object(fulldepth_models, "create_manifest", return_value=identity) as creator, \
                 mock.patch.object(fulldepth_models, "load_tokenizer", return_value=tokenizer) as loader, \
                 mock.patch.object(fulldepth_workloads, "build_synthetic", side_effect=synthetic) as builder, \
                 mock.patch.object(fd, "build_longbench", side_effect=longbench) as lb_builder:
                fd.stage_build(args)
            creator.assert_called_once()
            builder.assert_called_once()
            lb_builder.assert_called_once()
            for call in loader.call_args_list:
                self.assertEqual(call.args, (identity,))
            self.assertEqual(fd.read_model_manifest(args), identity)
            lb_manifest = fd._read_json(str(Path(dirs["wl"]) / "longbench_manifest.json"))
            self.assertEqual(lb_manifest["model_manifest_sha256"], fd._object_sha256(identity))

    def test_max_units_then_resume_reuses_same_plan_and_skips_completed(self):
        import fulldepth_workloads
        fake_model = types.SimpleNamespace(config=types.SimpleNamespace(_commit_hash=None))
        completed = []

        def fake_unit(model, tokenizer, ids, row, arm, **kwargs):
            completed.append((row["seq_id"], arm))
            return dict(seq_id=row["seq_id"], arm=arm, correct=True, partial=1.0,
                        cost_ratio=2.0, validation=dict(passed=True))

        with mock.patch.object(fulldepth_workloads, "validate_manifest"), \
             mock.patch.object(fd, "load_meta", return_value=list(self.meta.values())), \
             mock.patch.object(fd, "setup_model", return_value=(fake_model, NumericTokenizer())) as loader, \
             mock.patch.object(fd, "run_unit", side_effect=fake_unit), \
             mock.patch("sys.stdout", new_callable=io.StringIO):
            fd.stage_eval(self.args)
            self.assertEqual(completed, self.units[:1])
            path = Path(self.directories["out"]) / "plan.json"
            first_plan = path.read_bytes()
            self.args.max_units = 0
            fd.stage_eval(self.args)
            self.assertEqual(completed, self.units)
            self.assertEqual(path.read_bytes(), first_plan)
            self.assertEqual(loader.call_count, 2)
            fd.stage_eval(self.args)
            self.assertEqual(completed, self.units)
            self.assertEqual(loader.call_count, 2)
        self.assertEqual(list(Path(self.directories["out"]).glob("*.claim")), [])
        plan = json.loads(first_plan)
        for sid, arm in self.units:
            result = json.loads((Path(self.directories["out"]) / f"{sid}.{arm}.json").read_text())
            self.assertTrue(fd.result_matches(result, plan, sid, arm))


class ScoringTests(unittest.TestCase):
    def test_fwe_requires_exactly_three_distinct_gold_words(self):
        row = dict(workload="fwe", top3=["question", "money", "kind"])
        for text in ("question, money, kind", "Question, money and kind.",
                     "kind money question"):
            with self.subTest(text=text):
                result = fd.score(row, text)
                self.assertTrue(result["correct"])
                self.assertEqual(result["partial"], 1.0)
        vocabulary = ("question money kind apple banana cherry dragon eagle forest garden hotel "
                      "island jacket kitten lemon mountain notebook orange pencil queen river "
                      "summer tiger umbrella violin window yellow zebra anchor bridge cloud "
                      "dinner engine feather golden harbor insect jungle kettle ladder")
        self.assertEqual(len(vocabulary.split()), 40)
        for text in ("question money kind extra", vocabulary,
                     "question money kind kind", "question question money", "question money"):
            with self.subTest(text=text):
                self.assertFalse(fd.score(row, text)["correct"])
        for text in ("question money kind extra", vocabulary, "question money kind kind"):
            # gold recall 为 1 只是描述性覆盖率，不能作为完整答案正确性的替身。
            self.assertEqual(fd.score(row, text)["partial"], 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
