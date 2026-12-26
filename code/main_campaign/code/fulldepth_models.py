"""全深度实验的固定模型身份；计划阶段只读清单，不隐式联网或下载权重。

commit 来自 Anvil 门禁 20500233。文件指纹覆盖原始配置、权重索引与 tokenizer，
不冒充完整权重字节校验；权重通过同一不可变 HF commit、本地 safetensors 加载。
清单只存可跨机器复用的逻辑 snapshot 身份，不写宿主机缓存绝对路径。
"""
import copy
import hashlib
import json
from pathlib import Path
import re


PINNED_REVISIONS = {
    "unsloth/Llama-3.2-3B": "d4446454d87d51aa42e1fb174f25acc5f8762331",
    "Qwen/Qwen3-8B-Base": "49e3418fbbbca6ecbdf9608b4d22e5a407081db4",
}
MODEL_FILES = ("config.json", "generation_config.json", "model.safetensors.index.json")
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                   "added_tokens.json", "vocab.json", "merges.txt", "tokenizer.model",
                   "sentencepiece.bpe.model", "spiece.model", "chat_template.jinja")
CONFIG_KEYS = ("model_type", "architectures", "hidden_size", "intermediate_size",
               "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
               "head_dim", "vocab_size", "max_position_embeddings", "rope_scaling",
               "rope_theta", "sliding_window", "torch_dtype", "dtype")
LOAD_PROTOCOL = dict(dtype="bfloat16", quantization=None, attention="sdpa",
                     transformers="4.57.6", use_safetensors=True)


def revisions(model_name, model_revision=None, tokenizer_revision=None):
    """拒绝 main、tag、短 SHA；无默认版本的诊断模型必须显式指定 commit。"""
    model_revision = model_revision or PINNED_REVISIONS.get(model_name)
    tokenizer_revision = tokenizer_revision or model_revision
    for value in (model_revision, tokenizer_revision):
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{40}", value):
            raise ValueError("模型与 tokenizer 必须指定完整 40 位 commit SHA：--model-revision")
    return model_revision, tokenizer_revision


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _snapshot(model_name, revision, files, local_files_only):
    from huggingface_hub import snapshot_download
    path = Path(snapshot_download(repo_id=model_name, revision=revision,
                                 allow_patterns=list(files), local_files_only=local_files_only))
    if path.name != revision or path.parent.name != "snapshots":
        raise RuntimeError("HF 缓存路径不是请求的固定 snapshot")
    return path


def create_manifest(model_name, model_revision=None, tokenizer_revision=None, *,
                    local_files_only=False):
    """构建阶段仅可下载轻量配置/tokenizer；绝不请求权重。"""
    mr, tr = revisions(model_name, model_revision, tokenizer_revision)
    mp = _snapshot(model_name, mr, MODEL_FILES, local_files_only)
    tp = _snapshot(model_name, tr, TOKENIZER_FILES, local_files_only)
    if not (mp / "config.json").is_file() or not (tp / "tokenizer_config.json").is_file():
        raise RuntimeError("固定 snapshot 缺少 config.json 或 tokenizer_config.json")
    if not any((tp / name).is_file() for name in
               ("tokenizer.json", "tokenizer.model", "sentencepiece.bpe.model", "spiece.model", "vocab.json")):
        raise RuntimeError("固定 snapshot 缺少 tokenizer 词表文件")
    config = json.loads((mp / "config.json").read_text())
    if config.get("quantization_config") is not None:
        raise RuntimeError("本实验禁止量化模型配置")
    return dict(schema_version=1, model=model_name, model_revision=mr, tokenizer_revision=tr,
                model_snapshot=model_name + "@" + mr, tokenizer_snapshot=model_name + "@" + tr,
                model_files_sha256={name: _sha(mp / name) for name in MODEL_FILES if (mp / name).is_file()},
                tokenizer_files_sha256={name: _sha(tp / name) for name in TOKENIZER_FILES
                                         if (tp / name).is_file()},
                config={key: config[key] for key in CONFIG_KEYS if key in config},
                load=copy.deepcopy(LOAD_PROTOCOL))


def validate_manifest(manifest, model_name=None, model_revision=None, tokenizer_revision=None):
    """纯本地结构校验；真实缓存身份在加载之前另外核对。"""
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
        raise RuntimeError("缺少有效固定模型清单，请使用新输出目录重新构建输入")
    model_name = model_name or manifest["model"]
    mr, tr = revisions(model_name, model_revision, tokenizer_revision)
    expected = dict(model=model_name, model_revision=mr, tokenizer_revision=tr,
                    model_snapshot=model_name + "@" + mr, tokenizer_snapshot=model_name + "@" + tr,
                    load=LOAD_PROTOCOL)
    if any(manifest.get(key) != value for key, value in expected.items()):
        raise RuntimeError("固定模型/tokenizer 版本或加载协议与输入清单不匹配")
    for field, allowed, required in (("model_files_sha256", MODEL_FILES, "config.json"),
                                    ("tokenizer_files_sha256", TOKENIZER_FILES, "tokenizer_config.json")):
        files = manifest.get(field, {})
        if not isinstance(files, dict) or required not in files or not set(files) <= set(allowed):
            raise RuntimeError("模型清单缺少必要文件或含未知文件")
        if any(not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)
               for digest in files.values()):
            raise RuntimeError("模型清单文件 SHA256 无效")
    if not isinstance(manifest.get("config"), dict):
        raise RuntimeError("模型清单缺少关键配置")
    return manifest


def verify_cached_manifest(manifest):
    """缺文件或内容被替换即拒绝；绝不联网修复，以免悄然改变实验装置。"""
    validate_manifest(manifest, manifest["model"], manifest["model_revision"], manifest["tokenizer_revision"])
    actual = create_manifest(manifest["model"], manifest["model_revision"],
                             manifest["tokenizer_revision"], local_files_only=True)
    if actual != manifest:
        raise RuntimeError("本地固定 snapshot 的配置/tokenizer 指纹与冻结计划不符")


def load_tokenizer(manifest):
    import transformers
    from transformers import AutoTokenizer
    if transformers.__version__ != manifest["load"]["transformers"]:
        raise RuntimeError("正式 tokenizer 构建/加载必须使用冻结的 transformers 4.57.6")
    verify_cached_manifest(manifest)
    return AutoTokenizer.from_pretrained(manifest["model"], revision=manifest["tokenizer_revision"],
                                         local_files_only=True, trust_remote_code=False)


def load_model(manifest):
    """严格依计划加载；版本、原始缓存、实际 commit、dtype 与非量化均为硬门禁。"""
    import torch
    import transformers
    if transformers.__version__ != manifest["load"]["transformers"]:
        raise RuntimeError("正式模型加载必须使用冻结的 transformers 4.57.6")
    tok = load_tokenizer(manifest)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        manifest["model"], revision=manifest["model_revision"], local_files_only=True,
        trust_remote_code=False, use_safetensors=True, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa")
    if getattr(model.config, "_commit_hash", None) != manifest["model_revision"]:
        raise RuntimeError("实际加载的模型 commit 与冻结计划不符")
    if (getattr(model, "is_quantized", False) or getattr(model, "is_loaded_in_4bit", False)
            or getattr(model, "is_loaded_in_8bit", False)
            or getattr(model.config, "quantization_config", None) is not None):
        raise RuntimeError("实际加载的模型有量化，禁止正式实验")
    if any(parameter.is_floating_point() and parameter.dtype != torch.bfloat16
           for parameter in model.parameters()):
        raise RuntimeError("实际模型参数不是冻结的 bf16")
    verify_cached_manifest(manifest)
    model = model.to("cuda")
    model.eval()
    return model, tok
