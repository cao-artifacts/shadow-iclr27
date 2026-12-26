#!/usr/bin/env python3
"""CPU tests of runpod_capture_r3m.py (rebuttal fresh_struct): the S28 capturer + the Mistral family mapping.

No weights are downloaded, no GPU is used, nothing is written outside a temporary directory.

Groups
  s28_suite   the complete archived S28 test module (code/round1/S28/tests_runpod_capture_r3.py, which itself
              contains the archived main-campaign suite) with its module globals swapped to runpod_capture_r3m.
              The single assertion on the source-file *name* ("runpod_capture_r3.py") is the one expected
              difference; it is re-asserted here with the r3m name (MistralPlanTests.test_source_key_names).
  mistral     tiny random MistralForCausalLM (bf16, sdpa): plan family mapping (r3m accepts, archived r3 refuses);
              capture_sequence + the independent fp32 verify_attention; recomputed post-RoPE Q/K/V equal to the
              tensors the model itself passes to its attention function (bit for bit, also for Llama and Qwen3);
              a corrupted recompute (no RoPE) and a sliding-window model are rejected by the verification;
              run() end to end through the frozen-input loader with model_type "mistral"; the resulting files
              are read by h2lab.load_capture and swept by capsweep with the four archived analyzers.
Usage: python3 tests_runpod_capture_r3m.py [--json OUT.json] [--skip-s28]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

_HERE = Path(__file__).resolve().parent
_CODE = _HERE.parents[1]
for _p in (_HERE, _CODE / "round1" / "S28", _CODE / "main_campaign" / "code", _CODE / "anchor"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
import torch

import runpod_capture as rc0
import runpod_capture_r3 as r3
import runpod_capture_r3m as r3m
import tests_runpod_capture as T0
import tests_runpod_capture_r3 as S28T

# --- swap the archived S28 suite onto r3m (as S28 itself swapped the main-campaign suite onto r3)
S28T.r3 = r3m
T0.rc = r3m


def tiny_mistral(hidden=64, heads=8, kv=2, head_dim=16, layers=2, vocab=64, sliding_window=None, seed=20261111,
                 sharpen=1.0):
    from transformers import MistralConfig, MistralForCausalLM
    torch.manual_seed(seed)
    cfg = MistralConfig(hidden_size=hidden, intermediate_size=2 * hidden, num_attention_heads=heads,
                        num_key_value_heads=kv, head_dim=head_dim, num_hidden_layers=layers, vocab_size=vocab,
                        max_position_embeddings=512, sliding_window=sliding_window, attention_dropout=0.0,
                        rope_theta=1_000_000.0)
    cfg._attn_implementation = "sdpa"
    model = MistralForCausalLM(cfg)
    if sharpen != 1.0:   # larger q/k weights -> peaked attention, so that RoPE / mask errors change the output a lot
        with torch.no_grad():
            for layer in model.model.layers:
                layer.self_attn.q_proj.weight.mul_(sharpen)
                layer.self_attn.k_proj.weight.mul_(sharpen)
    return model.to(dtype=torch.bfloat16).eval()


def tiny_family(family, seed=20261111):
    from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(seed)
    ct, mt = {"llama": (LlamaConfig, LlamaForCausalLM), "qwen": (Qwen3Config, Qwen3ForCausalLM)}[family]
    cfg = ct(hidden_size=64, intermediate_size=128, num_attention_heads=8, num_key_value_heads=2, head_dim=16,
             num_hidden_layers=2, vocab_size=64, max_position_embeddings=512, attention_dropout=0.0)
    cfg._attn_implementation = "sdpa"
    return mt(cfg).to(dtype=torch.bfloat16).eval()


class Base(T0.CpuTestCase):
    def setUp(self):
        super().setUp()
        self.n = 160
        self.ids = (np.arange(self.n, dtype=np.int64) * 7 + 3) % 64
        self.row = dict(seq_id="niah_0", workload="niah", N=self.n, seq_len=self.n,
                        input_sha256=hashlib.sha256(self.ids.astype("<i8").tobytes()).hexdigest())
        self.identity = dict(model_family="mistral", model="offline/fake-mistral", model_revision="a" * 40,
                             model_manifest_sha256="b" * 64, source_sha256={"capture.py": "c" * 64},
                             input_sha256={"niah_0": "e" * 64}, protocol_hash="d" * 64)


class MistralPlanTests(Base):
    def _plan(self, module, model_type):
        args = module.build_parser().parse_args(["--wl-dir", "x", "--out-dir", "y"])
        manifest = dict(model="offline/fake", model_revision="a" * 40,
                        config=dict(model_type=model_type, num_hidden_layers=3, num_attention_heads=32,
                                    num_key_value_heads=8))
        selected = [dict(seq_id="niah_1")]
        inputs = {"niah_1.npy": "f" * 64}
        return module.build_plan(args, manifest, selected, inputs, dict(torch="t"), dict(n="n"))

    def test_family_mapping_r3m_accepts_archived_refuses(self):
        plan, layers, head_plan = self._plan(r3m, "mistral")
        self.assertEqual(plan["model_family"], "mistral")
        self.assertEqual(plan["original_head_ids"], [0, 16])           # Hq = 32 -> heads 0 and Hq/2
        self.assertEqual(layers, [0, 1, 2])
        with self.assertRaises(ValueError):
            self._plan(r3, "mistral")                                 # the archived S28 file refuses Mistral
        for mt, fam in (("llama", "llama"), ("qwen3", "qwen")):
            p_new, _, _ = self._plan(r3m, mt)
            p_old, _, _ = self._plan(r3, mt)
            self.assertEqual(p_new["model_family"], fam)
            drop = ("source_sha256", "capture_tool", "protocol_hash")
            self.assertEqual({k: v for k, v in p_new.items() if k not in drop},
                             {k: v for k, v in p_old.items() if k not in drop})
        with self.assertRaises(ValueError):
            self._plan(r3m, "gemma2")

    def test_source_key_names(self):
        keys = set(r3m.source_digests())
        self.assertEqual(keys, {"runpod_capture_r3m.py", "runpod_capture.py", "capture.py", "fulldepth_models.py",
                                "fulldepth_workloads.py"})
        self.assertTrue(r3m.TOOL.startswith("runpod_capture_r3m"))


class MistralCaptureTests(Base):
    def test_capture_sequence_and_verify(self):
        errs = []
        for tag, sharpen in (("default", 1.0), ("sharp", 12.0)):
          model = tiny_mistral(sharpen=sharpen)
          out = self.root / f"mistral_{tag}"
          saved = r3m.capture_sequence(model, self.ids, self.row, [0, 1], out, self.identity, verify_tile=37)
          self.assertEqual(len(saved), 2)
          for li in (0, 1):
            blob = torch.load(out / f"niah_0.L{li}.pt", map_location="cpu", weights_only=True)
            errs.append((tag, li, blob["verify_rel_err"]))
            self.assertLess(blob["verify_rel_err"], r3m.FAIL_TOL)
            self.assertEqual(blob["original_head_ids"], [0, 4])        # Hq = 8
            self.assertEqual(blob["original_kv_ids"], [0, 1])          # 4 // (8 // 2)
            self.assertEqual(blob["model_family"], "mistral")
            for name in ("Q", "K", "V"):
                self.assertEqual(blob[name].dtype, torch.bfloat16)
                self.assertEqual(tuple(blob[name].shape), (2, self.n, 16))
          done = json.loads((out / "niah_0.done.json").read_text())
          self.assertEqual(done["status"], "complete")
        self.__class__.verify_errors = errs

    def _record_attention_inputs(self, model):
        """Register a recording attention function: it stores the post-RoPE q/k/v the model passes to its
        attention interface and then calls sdpa unchanged."""
        from transformers import AttentionInterface
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        records = []
        base = ALL_ATTENTION_FUNCTIONS["sdpa"]

        def recording(module, query, key, value, attention_mask, **kwargs):
            records.append((module.layer_idx, query.detach().clone(), key.detach().clone(), value.detach().clone()))
            return base(module, query, key, value, attention_mask, **kwargs)
        AttentionInterface.register("rec_sdpa_r3m_test", recording)
        if hasattr(model, "set_attn_implementation"):
            model.set_attn_implementation("rec_sdpa_r3m_test")
        else:
            model.config._attn_implementation = "rec_sdpa_r3m_test"
        return records

    def test_recompute_equals_model_internal_qkv(self):
        from capture import recompute_qkv
        for family, model in (("mistral", tiny_mistral()), ("llama", tiny_family("llama")), ("qwen", tiny_family("qwen"))):
            with self.subTest(family=family):
                inputs = {}
                hooks = []
                for li, layer in enumerate(model.model.layers):
                    def pre(module, args, kwargs, li=li):
                        hs = kwargs.get("hidden_states", args[0] if args else None)
                        pe = kwargs.get("position_embeddings")
                        inputs[li] = recompute_qkv(module, hs, pe)
                    hooks.append(layer.self_attn.register_forward_pre_hook(pre, with_kwargs=True))
                records = self._record_attention_inputs(model)
                with torch.inference_mode():
                    model(input_ids=torch.from_numpy(self.ids).unsqueeze(0), use_cache=False, logits_to_keep=1)
                for h in hooks:
                    h.remove()
                self.assertEqual(len(records), len(model.model.layers))
                for li, q, k, v in records:
                    rq, rk, rv = inputs[li]
                    self.assertTrue(torch.equal(q[0], rq), (family, li, "Q"))
                    self.assertTrue(torch.equal(k[0], rk), (family, li, "K"))
                    self.assertTrue(torch.equal(v[0], rv), (family, li, "V"))

    def test_corrupted_recompute_is_rejected(self):
        def no_rope(attn, hidden_states, position_embeddings):
            d = attn.head_dim
            n = hidden_states.shape[1]
            q = attn.q_proj(hidden_states).view(1, n, -1, d).transpose(1, 2)[0]
            k = attn.k_proj(hidden_states).view(1, n, -1, d).transpose(1, 2)[0]
            v = attn.v_proj(hidden_states).view(1, n, -1, d).transpose(1, 2)[0]
            return q, k, v
        model = tiny_mistral(sharpen=12.0)
        with mock.patch.object(r3m, "recompute_qkv", side_effect=no_rope):
            with self.assertRaisesRegex(RuntimeError, "核验失败"):
                r3m.capture_sequence(model, self.ids, self.row, [0, 1], self.root / "bad", self.identity, verify_tile=37)
        self.assertFalse(list((self.root / "bad").glob("*.pt")))

    def test_sliding_window_model_is_rejected_by_verification(self):
        model = tiny_mistral(sliding_window=16)          # N = 160 >> window: the native mask is not the full causal one
        with self.assertRaisesRegex(RuntimeError, "核验失败"):
            r3m.capture_sequence(model, self.ids, self.row, [0, 1], self.root / "sw", self.identity, verify_tile=37)


class MistralRunAndSweepTests(T0.FrozenInputsTests):
    """run() end to end (frozen inputs, model_type mistral, mocked CUDA probes, tiny random Mistral), then the
    captured files go through h2lab.load_capture and capsweep (b4, h2lab, t6a, t6b) with an identity geometry."""

    def setUp(self):
        super().setUp()
        self.model_manifest["config"] = dict(model_type="mistral", num_hidden_layers=2, num_attention_heads=8,
                                             num_key_value_heads=2)
        self.model_sha = rc0.object_digest(self.model_manifest)
        self.write("model_manifest.json", self.model_manifest)
        self.workloads["model_manifest_sha256"] = self.model_sha
        self.lb_manifest["model_manifest_sha256"] = self.model_sha
        self.write("workload_manifest.json", self.workloads)
        self.write("longbench_manifest.json", self.lb_manifest)
        tmp_out = tempfile.TemporaryDirectory(prefix="capture-r3m-run-")
        self.addCleanup(tmp_out.cleanup)
        self.out = Path(tmp_out.name)
        self.loads = 0

    def _loader(self, manifest):
        self.loads += 1
        return tiny_mistral(), None

    def run_r3m(self, out, **kw):
        args = r3m.build_parser().parse_args(["--wl-dir", str(self.root), "--out-dir", str(out), "--verify-tile", "5"])
        for key, value in kw.items():
            setattr(args, key, value)
        with mock.patch.object(torch.cuda, "is_available", return_value=True), \
                mock.patch.object(torch.cuda, "get_device_name", return_value="cpu-test"), \
                mock.patch.object(torch.cuda, "get_device_capability", return_value=(0, 0)), \
                mock.patch.object(torch.cuda, "empty_cache", return_value=None), \
                mock.patch.object(r3m.fm, "load_model", side_effect=self._loader):
            return r3m.run(args)

    def test_run_mistral_items(self):
        out = self.out / "mistral"
        self.assertEqual(self.run_r3m(out, items=[0]), 0)
        plan = json.loads((out / "capture_plan.json").read_text())
        self.assertEqual(plan["model_family"], "mistral")
        self.assertEqual(plan["original_head_ids"], [0, 4])
        self.assertEqual(plan["items"], [0])
        self.assertEqual(plan["selected_sequences"], ["niah_0", "vt_0", "fwe_0", "lb_hotpotqa_0", "lb_2wikimqa_0"])
        state = json.loads((out / "capture_state.json").read_text())
        self.assertEqual((state["status"], state["completed_layer_files"]), ("complete", 10))
        self.assertEqual(self.run_r3m(out, items=[0]), 0)            # complete: resume does not load again
        self.assertEqual(self.loads, 1)
        import h2lab
        q, k, v, scale, meta = h2lab.load_capture(out / "niah_0.L1.pt", 1, "cpu")
        self.assertEqual(meta["model_family"], "mistral")
        self.assertEqual(meta["original_head_id"], 4)

    def test_capsweep_accepts_mistral_captures(self):
        import capsweep
        cap_root = self.out / "caps"
        model = tiny_mistral()
        n = 160
        ids = (np.arange(n, dtype=np.int64) * 5 + 1) % 64
        ident = dict(model_family="mistral", model="offline/fake-mistral", model_revision="a" * 40,
                     model_manifest_sha256="b" * 64, source_sha256={"capture.py": "c" * 64},
                     input_sha256={"niah_1": "e" * 64}, protocol_hash="d" * 64)
        row = dict(seq_id="niah_1", workload="niah", N=n, seq_len=n,
                   input_sha256=hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest())
        r3m.capture_sequence(model, ids, row, [0, 1], cap_root / "mistral", ident, verify_tile=37)
        geo = {}
        for li in (0, 1):
            for h in (0, 1):
                key = f"mistral.L{li}.h{h}"
                geo[f"{key}.root"] = np.eye(16)
                geo[f"{key}.invroot"] = np.eye(16)
                geo[f"{key}.global_basis"] = np.eye(16)
                geo[f"{key}.global_spectrum"] = np.ones(16)
        np.savez(self.out / "geo.npz", **geo)
        code = Path(capsweep.__file__).resolve().parents[1]
        specs = {"b4": "b4", "h2lab": "h2lab",
                 "t6a": f"t6a={code / 'round2' / 'T6' / 't6a_projected.py'}:analyze",
                 "t6b": f"t6b={code / 'round2' / 'T6' / 't6b_basis.py'}:analyze"}
        for name, spec in specs.items():
            with self.subTest(analyzer=name):
                outd = self.out / f"sweep_{name}"
                argv = ["sweep", "--analyzer", spec, "--captures", str(cap_root), "--geometry", str(self.out / "geo.npz"),
                        "--models", "mistral", "--seqs", "1", "--windows", "quarter,late", "--device", "cpu",
                        "--dtype", "float64" if name == "t6a" else "float32", "--threads", "1", "--out", str(outd)]
                capsweep.main(argv)
                rows = [json.loads(l) for l in open(outd / "mistral" / "summary.jsonl")]
                self.assertEqual(len(rows), 2 * 2 * 2)                 # layers x heads x windows
                for r in rows:
                    self.assertEqual(r["model"], "mistral")
                    self.assertTrue(all(np.isfinite(x) for x in r["err_mean"].values()), name)


class JsonResult(unittest.TextTestResult):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.records = []

    def addSuccess(self, test):
        super().addSuccess(test)
        self.records.append(dict(test=test.id(), status="pass"))

    def addFailure(self, test, err):
        super().addFailure(test, err)
        self.records.append(dict(test=test.id(), status="fail", detail=self._exc_info_to_string(err, test)[-1500:]))

    def addError(self, test, err):
        super().addError(test, err)
        self.records.append(dict(test=test.id(), status="error", detail=self._exc_info_to_string(err, test)[-1500:]))

    def addSubTest(self, test, subtest, err):
        super().addSubTest(test, subtest, err)
        if err is not None:
            self.records.append(dict(test=str(subtest), status="fail", detail=self._exc_info_to_string(err, test)[-1500:]))


EXPECTED_DIFFERENCE = "tests_runpod_capture_r3.InputsAndPlanTests.test_plan_fields_and_protocol_hash"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    ap.add_argument("--skip-s28", action="store_true")
    args = ap.parse_args()
    loader = unittest.TestLoader()
    s28 = unittest.TestSuite()
    if not args.skip_s28:
        s28.addTests(loader.loadTestsFromModule(T0))
        for case in (S28T.HeadPlanTests, S28T.DefaultIdentityTests, S28T.AllHeadTests, S28T.SinkTests,
                     S28T.InputsAndPlanTests, S28T.RunTests, S28T.GeometryTests, S28T.PodCheckTests):
            s28.addTests(loader.loadTestsFromTestCase(case))
    new = unittest.TestSuite()
    for case in (MistralPlanTests, MistralCaptureTests, MistralRunAndSweepTests):
        new.addTests(loader.loadTestsFromTestCase(case))
    runner = unittest.TextTestRunner(verbosity=2, resultclass=JsonResult)
    r_s28 = runner.run(s28)
    r_new = runner.run(new)
    import transformers
    s28_bad = [r for r in r_s28.records if r["status"] != "pass"]
    s28_unexpected = [r for r in s28_bad if not r["test"].endswith(EXPECTED_DIFFERENCE.split(".", 1)[1])]
    new_bad = [r for r in r_new.records if r["status"] != "pass"]
    summary = dict(torch=torch.__version__, transformers=transformers.__version__, numpy=np.__version__,
                   s28_suite=dict(run=r_s28.testsRun, not_passed=[r["test"] for r in s28_bad],
                                  expected_difference=EXPECTED_DIFFERENCE,
                                  expected_difference_reason="asserts the S28 source key name 'runpod_capture_r3.py'; "
                                  "r3m records 'runpod_capture_r3m.py' (re-asserted by MistralPlanTests.test_source_key_names)",
                                  unexpected=s28_unexpected),
                   mistral_suite=dict(run=r_new.testsRun, not_passed=new_bad,
                                      tiny_mistral_verify_rel_err=getattr(MistralCaptureTests, "verify_errors", None)),
                   ok=not s28_unexpected and not new_bad,
                   sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(_HERE.glob("*.py"))})
    if args.json:
        Path(args.json).write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({k: summary[k] for k in ("torch", "transformers", "ok")} |
                     {"s28_run": r_s28.testsRun, "s28_not_passed": len(s28_bad), "s28_unexpected": len(s28_unexpected),
                      "mistral_run": r_new.testsRun, "mistral_not_passed": len(new_bad),
                      "verify_rel_err": summary["mistral_suite"]["tiny_mistral_verify_rel_err"]}))
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
