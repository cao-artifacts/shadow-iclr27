"""固定模型身份的完全离线回归：伪 HF snapshot 与 mock 加载器，不下载权重。"""
import copy
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest import mock

import fulldepth_models as fm


def fake_manifest(model_name, mr="a" * 40, tr=None):
    """其他 CPU 测试可复用的合法占位身份；绝不能用于真实推断。"""
    tr = tr or mr
    return dict(schema_version=1, model=model_name, model_revision=mr, tokenizer_revision=tr,
                model_snapshot=model_name + "@" + mr, tokenizer_snapshot=model_name + "@" + tr,
                model_files_sha256={"config.json": "1" * 64},
                tokenizer_files_sha256={"tokenizer_config.json": "2" * 64, "tokenizer.json": "3" * 64},
                config=dict(model_type="llama"), load=copy.deepcopy(fm.LOAD_PROTOCOL))


class ModelIdentityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="fd-model-cache-test-")
        self.addCleanup(self.tmp.cleanup)
        self.model = "offline/test-model"
        self.mr, self.tr = "a" * 40, "b" * 40
        self.mp, self.tp = [Path(self.tmp.name) / "snapshots" / revision
                            for revision in (self.mr, self.tr)]
        for path in (self.mp, self.tp):
            path.mkdir(parents=True)
        (self.mp / "config.json").write_text(json.dumps(dict(model_type="llama", hidden_size=16)))
        (self.mp / "model.safetensors.index.json").write_text('{"weight_map": {}}')
        (self.tp / "tokenizer_config.json").write_text('{"tokenizer_class": "PreTrainedTokenizerFast"}')
        (self.tp / "tokenizer.json").write_text('{}')

        def snapshot(*, repo_id, revision, allow_patterns, local_files_only):
            self.assertEqual(repo_id, self.model)
            self.assertTrue(local_files_only, "离线测试禁止网络下载")
            self.assertFalse(any(name.endswith(".safetensors") for name in allow_patterns))
            return str({self.mr: self.mp, self.tr: self.tp}[revision])

        patcher = mock.patch("huggingface_hub.snapshot_download", side_effect=snapshot)
        self.snapshot = patcher.start()
        self.addCleanup(patcher.stop)

    def manifest(self):
        return fm.create_manifest(self.model, self.mr, self.tr, local_files_only=True)

    def test_default_revisions_are_exact_gpu_gate_commits(self):
        self.assertEqual(fm.revisions("unsloth/Llama-3.2-3B"),
                         ("d4446454d87d51aa42e1fb174f25acc5f8762331",) * 2)
        self.assertEqual(fm.revisions("Qwen/Qwen3-8B-Base"),
                         ("49e3418fbbbca6ecbdf9608b4d22e5a407081db4",) * 2)
        for revision in (None, "main", "v1", "a" * 7, "a" * 39, "A" * 40):
            with self.subTest(revision=revision), self.assertRaises(ValueError):
                fm.revisions(self.model, revision)

    def test_manifest_has_logical_snapshots_and_raw_config_hashes(self):
        manifest = self.manifest()
        self.assertEqual(manifest["model_revision"], self.mr)
        self.assertEqual(manifest["tokenizer_revision"], self.tr)
        self.assertEqual(manifest["model_files_sha256"]["config.json"], fm._sha(self.mp / "config.json"))
        self.assertEqual(manifest["config"]["hidden_size"], 16)
        self.assertNotIn(self.tmp.name, json.dumps(manifest))
        fm.verify_cached_manifest(manifest)

    def test_each_changed_snapshot_file_is_rejected(self):
        manifest = self.manifest()
        for path in (self.mp / "config.json", self.mp / "model.safetensors.index.json",
                     self.tp / "tokenizer_config.json", self.tp / "tokenizer.json"):
            with self.subTest(path=path.name):
                original = path.read_bytes()
                path.write_bytes(original + b" ")
                with self.assertRaisesRegex(RuntimeError, "指纹"):
                    fm.verify_cached_manifest(manifest)
                path.write_bytes(original)

    def test_missing_or_quantized_config_is_rejected(self):
        (self.mp / "config.json").write_text('{"quantization_config": {"bits": 4}}')
        with self.assertRaisesRegex(RuntimeError, "量化"):
            self.manifest()
        (self.mp / "config.json").unlink()
        with self.assertRaisesRegex(RuntimeError, "缺少"):
            self.manifest()

    def test_missing_tokenizer_vocabulary_is_rejected(self):
        (self.tp / "tokenizer.json").unlink()
        with self.assertRaisesRegex(RuntimeError, "词表"):
            self.manifest()

    def test_identity_and_load_protocol_cannot_be_relabelled(self):
        manifest = self.manifest()
        for field, value in (("model_revision", self.tr), ("tokenizer_revision", self.mr),
                             ("model_snapshot", "elsewhere@" + self.mr),
                             ("load", dict(fm.LOAD_PROTOCOL, dtype="float16"))):
            altered = copy.deepcopy(manifest)
            altered[field] = value
            with self.subTest(field=field), self.assertRaises(RuntimeError):
                fm.validate_manifest(altered, self.model, self.mr, self.tr)

    def test_tokenizer_load_uses_frozen_commit_and_local_only(self):
        manifest = self.manifest()
        with mock.patch("transformers.__version__", "4.57.6"), \
             mock.patch("transformers.AutoTokenizer.from_pretrained") as loader:
            fm.load_tokenizer(manifest)
        loader.assert_called_once_with(self.model, revision=self.tr, local_files_only=True,
                                       trust_remote_code=False)
        with mock.patch("transformers.__version__", "5.13.0"), \
             mock.patch("transformers.AutoTokenizer.from_pretrained") as loader:
            with self.assertRaisesRegex(RuntimeError, "4.57.6"):
                fm.load_tokenizer(manifest)
            loader.assert_not_called()

    def test_model_load_enforces_commit_dtype_quantization_and_version(self):
        import torch
        manifest = self.manifest()
        model = mock.Mock()
        model.config = types.SimpleNamespace(_commit_hash=self.mr)
        model.is_quantized = model.is_loaded_in_4bit = model.is_loaded_in_8bit = False
        model.parameters.return_value = [torch.ones(1, dtype=torch.bfloat16)]
        model.to.return_value = model
        with mock.patch("transformers.__version__", "4.57.6"), \
             mock.patch("transformers.AutoTokenizer.from_pretrained") as tokenizer, \
             mock.patch("transformers.AutoModelForCausalLM.from_pretrained", return_value=model) as loader:
            self.assertEqual(fm.load_model(manifest), (model, tokenizer.return_value))
            loader.assert_called_once_with(self.model, revision=self.mr, local_files_only=True,
                                           trust_remote_code=False, use_safetensors=True,
                                           torch_dtype=torch.bfloat16, attn_implementation="sdpa")
            model.config._commit_hash = self.tr
            with self.assertRaisesRegex(RuntimeError, "commit"):
                fm.load_model(manifest)
            model.config._commit_hash = self.mr
            model.is_quantized = True
            with self.assertRaisesRegex(RuntimeError, "量化"):
                fm.load_model(manifest)
            model.is_quantized = False
            model.parameters.return_value = [torch.ones(1, dtype=torch.float32)]
            with self.assertRaisesRegex(RuntimeError, "bf16"):
                fm.load_model(manifest)
        with mock.patch("transformers.__version__", "5.13.0"), \
             mock.patch("transformers.AutoModelForCausalLM.from_pretrained") as loader:
            with self.assertRaisesRegex(RuntimeError, "4.57.6"):
                fm.load_model(manifest)
            loader.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)
