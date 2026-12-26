"""完整深度 pilot 的独立合成题构建器；不改写历史 workloads.py 的产物。

NIAH 是多针干扰下的单目标检索，不是官方 RULER 多答案任务。FWE 只统计
显式标记的正文；答案从最终呈现的完整词重新计数。VT 使用唯一变量的声明式
等式，允许前向引用，不把乱序定义解释成顺序执行的程序。所有长度都包含 BOS，
问题后缀永不截断。离线测试通过 tokenizer 与 filler_text 注入，不下载模型或书。
"""

import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import tempfile
from collections import Counter

import numpy as np

from workloads import FILLER_BOOKS, NOUNS, WORD_POOL, _fetch_book


SCHEMA = "fulldepth-synthetic-v1"
WORKLOADS = ("niah", "fwe", "vt")
MAX_FWE_ATTEMPTS = 64


def _json_bytes(obj):
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _token_sha(ids):
    """固定小端 int64 表示，避免宿主机端序改变 token 哈希。"""
    return _sha(np.asarray(ids, dtype="<i8").tobytes())


def _encode(tok, text):
    return list(tok(text, add_special_tokens=False)["input_ids"])


def _decode(tok, ids):
    return tok.decode(list(ids), skip_special_tokens=False, clean_up_tokenization_spaces=False)


def _bos(tok):
    bos = getattr(tok, "bos_token_id", None)
    return [] if bos is None else [int(bos)]


def _repeat_slice(ids, offset, length):
    if not ids:
        raise ValueError("填充文本的 token 列表不能为空")
    return [ids[(offset + i) % len(ids)] for i in range(length)]


def _interleave(filler_ids, pieces, budget):
    """只截取无关填充，不截取任何语义片段；返回正文及片段的 token 区间。"""
    ordered = sorted(pieces, key=lambda p: p[0])
    fill_needed = budget - sum(len(ids) for _, ids, _ in ordered)
    if fill_needed < 0:
        raise ValueError("目标长度太短，无法完整容纳题目定义与问题")
    body, spans, used = [], [], 0
    for depth, ids, label in ordered:
        if not 0 <= depth <= 1:
            raise ValueError("插入深度必须位于 [0, 1]")
        wanted = int(fill_needed * depth)
        body.extend(_repeat_slice(filler_ids, used, wanted - used))
        used = wanted
        start = len(body)
        body.extend(ids)
        spans.append(dict(label=label, start=start, stop=len(body)))
    body.extend(_repeat_slice(filler_ids, used, fill_needed - used))
    if len(body) != budget:
        raise AssertionError("填充长度与预算不一致")
    return body, spans


def _package(tok, seq_len, prefix, body, question, extra):
    """预先给 BOS 与完整后缀分配预算，禁止先拼接再静默截断。"""
    head, tail = _encode(tok, prefix), _encode(tok, question)
    ids = _bos(tok) + head + body + tail
    if len(ids) != seq_len:
        raise ValueError(f"实际 token 数 {len(ids)} 不等于目标 {seq_len}")
    if _decode(tok, tail) != question:
        raise ValueError("tokenizer 无法无损保留问题后缀")
    start = len(_bos(tok)) + len(head)
    row = dict(extra, seq_len=seq_len, N=seq_len, bos_tokens=len(_bos(tok)),
               body_start=start, body_stop=start + len(body),
               question=question, question_start=len(ids) - len(tail),
               question_token_count=len(tail), question_sha256=_token_sha(tail),
               input_sha256=_token_sha(ids), builder_schema=SCHEMA)
    return np.asarray(ids, dtype=np.int64), row


def _body_budget(tok, seq_len, prefix, question):
    budget = seq_len - len(_bos(tok)) - len(_encode(tok, prefix)) - len(_encode(tok, question))
    if budget <= 0:
        raise ValueError("目标长度太短，连完整问题与说明都无法容纳")
    return budget


def _niah(tok, filler_ids, seq_len, rng):
    nouns = rng.sample(NOUNS, 8)
    values = rng.sample(range(1_000_000, 10_000_000), len(nouns))
    answers = dict(zip(nouns, values))
    target = rng.choice(nouns)
    prefix = ("Read the passage and retrieve the number for the requested key. "
              "Other keys are distractors. Give only the number.\n\nPassage:\n")
    question = (f"\n\nQuestion: What is the special magic number for {target}?\nAnswer:")
    pieces = []
    for j, noun in enumerate(nouns):
        depth = 0.08 + 0.84 * (j + rng.random() * 0.5) / len(nouns)
        statement = f"\nThe special magic number for {noun} is {answers[noun]}.\n"
        pieces.append((depth, _encode(tok, statement), noun))
    body, spans = _interleave(filler_ids, pieces, _body_budget(tok, seq_len, prefix, question))
    found = re.findall(r"The special magic number for ([a-z]+) is (\d+)\.", _decode(tok, body))
    if len(found) != len(answers) or {k: int(v) for k, v in found} != answers:
        raise ValueError("最终 NIAH 正文的检索定义缺失、重复或与答案不符")
    return _package(tok, seq_len, prefix, body, question,
                    dict(workload="niah", variant="multi_needle_single_target", target=target,
                         answer=answers[target], needles=answers, definition_spans=spans))


def _strict_top3(counts):
    """集合答案只允许前三名与第四名之间严格分离；前三名内部平票无歧义。"""
    ranked = sorted(counts.items(), key=lambda p: (-p[1], p[0]))
    if len(ranked) < 4 or ranked[2][1] <= ranked[3][1]:
        raise ValueError("FWE 的第三、第四名没有严格频数间隔")
    return [word for word, _ in ranked[:3]], ranked[2][1] - ranked[3][1]


def _dot_token(tok):
    """精确补齐剩余 token 时只能加入标点，不能截出半个待计数词。"""
    special = set(getattr(tok, "all_special_ids", []))
    for text in (".", " .", " . "):
        for token in _encode(tok, text):
            rendered = _decode(tok, [token])
            if token not in special and "." in rendered and re.fullmatch(r"[.\s]+", rendered):
                return token
    raise ValueError("tokenizer 没有可安全补齐长度的单标点 token")


def _fwe(tok, seq_len, rng):
    prefix = ("Count words only inside CODED TEXT. Dots and whitespace are separators, "
              "not words. Report the three most frequent words, in any order; "
              "do not include explanations.\n\nCODED TEXT:\n")
    question = ("\nEND CODED TEXT\n\nQuestion: Which three words occur most frequently "
                "inside CODED TEXT? Give only those three words.\nAnswer:")
    budget = _body_budget(tok, seq_len, prefix, question)
    words = rng.sample(WORD_POOL, 40)
    weights = [(1.0 / (k + 2) ** 1.15) * (3.0 if k < 3 else 1.0) for k in range(len(words))]
    # 单词片段包含完整分隔符；只接受整片段，绝不截到下一个词内部。
    encodings = [_encode(tok, f" {word} . ") for word in words]
    if any(not ids for ids in encodings):
        raise ValueError("tokenizer 产生空单词片段")
    dot = _dot_token(tok)
    for attempt in range(MAX_FWE_ATTEMPTS):
        body, scheduled = [], Counter()
        while True:
            index = rng.choices(range(len(words)), weights=weights, k=1)[0]
            piece = encodings[index]
            if len(body) + len(piece) > budget:
                break
            body.extend(piece)
            scheduled[words[index]] += 1
        padding = budget - len(body)
        body.extend([dot] * padding)
        rendered = _decode(tok, body)
        if re.search(r"[^a-z.\s]", rendered):
            raise ValueError("FWE 最终正文含有非预期字符，不能可靠计数")
        counts = Counter(re.findall(r"[a-z]+", rendered))
        if counts != scheduled:
            raise ValueError("token 拼接改变了 FWE 呈现的完整词，拒绝使用预期频率作答案")
        try:
            top3, gap = _strict_top3(counts)
        except ValueError:
            continue
        return _package(tok, seq_len, prefix, body, question,
                        dict(workload="fwe", top3=top3, word_counts=dict(sorted(counts.items())),
                             word_pool=words, top3_boundary_gap=gap,
                             complete_word_count=sum(counts.values()), padding_tokens=padding,
                             sampling_attempt=attempt + 1))
    raise ValueError(f"FWE 在 {MAX_FWE_ATTEMPTS} 次确定性重采样后仍无法产生无歧义前三名")


def _parse_definitions(text):
    found = re.findall(r"VAR ([A-Z0-9_]+) = (?:VAR ([A-Z0-9_]+)|(\d+)) \.", text)
    names = [name for name, _, _ in found]
    if len(names) != len(set(names)):
        raise ValueError("VT 正文有重复变量定义")
    return {name: ref if ref else int(value) for name, ref, value in found}


def _resolve(definitions, target):
    """按声明式引用图独立求解；缺失引用或环都视为构建错误。"""
    seen, hops, current = set(), 0, target
    while isinstance(current, str):
        if current in seen or current not in definitions:
            raise ValueError("VT 定义有环或引用了未定义变量")
        seen.add(current)
        value = definitions[current]
        hops += int(isinstance(value, str))
        current = value
    return current, hops


def _vt(tok, filler_ids, seq_len, rng):
    n_chains, nodes_per_chain = 12, 4
    names = [f"X_{i}" for i in rng.sample(range(100_000, 1_000_000), n_chains * nodes_per_chain)]
    values = rng.sample(range(10_000, 100_000), n_chains)
    definitions, pieces = {}, []
    for chain in range(n_chains):
        symbols = names[chain * nodes_per_chain:(chain + 1) * nodes_per_chain]
        for i, name in enumerate(symbols):
            value = values[chain] if i == 0 else symbols[i - 1]
            definitions[name] = value
            rhs = f"VAR {value}" if isinstance(value, str) else str(value)
            statement = f"\nVAR {name} = {rhs} .\n"
            pieces.append((0.05 + 0.9 * rng.random(), _encode(tok, statement), name))
    target = names[nodes_per_chain - 1]
    prefix = ("The passage contains mathematical definitions, NOT a sequential program. "
              "Each VAR symbol has exactly one definition. Definitions may appear in any "
              "order; references to definitions later in the passage are valid. "
              "Follow equality references until reaching a number. Ignore unrelated prose.\n\nPassage:\n")
    question = (f"\n\nQuestion: What number does VAR {target} equal? "
                "Give only the number.\nAnswer:")
    body, spans = _interleave(filler_ids, pieces, _body_budget(tok, seq_len, prefix, question))
    parsed = _parse_definitions(_decode(tok, body))
    if parsed != definitions:
        raise ValueError("VT 最终呈现的定义与生成的无歧义引用图不一致")
    answer, hops = _resolve(parsed, target)
    if answer != values[0] or hops != nodes_per_chain - 1:
        raise ValueError("VT 最终题目的多跳答案校验失败")
    return _package(tok, seq_len, prefix, body, question,
                    dict(workload="vt", var=target, answer=answer,
                         semantics="declarative_equalities_forward_references_allowed",
                         definitions=definitions, definition_spans=spans,
                         n_chains=n_chains, nodes_per_chain=nodes_per_chain, hop_count=hops))


def build_synthetic(model_name, seq_len, out_dir, cache_dir, seed=1234, n=40, *,
                    tokenizer=None, filler_text=None):
    """构建三个任务各 n 道题；只接受空输出目录，成功后原子发布完整数据集。

    tokenizer/filler_text 仅用于离线注入；正常运行使用指定模型 tokenizer 和独立
    cache_dir 内的 Gutenberg 缓存。不会读取或覆盖历史 prompt 文件。
    """
    if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
        raise ValueError("n 必须是正整数")
    if isinstance(seq_len, bool) or not isinstance(seq_len, int) or seq_len <= 0:
        raise ValueError("seq_len 必须是正整数")
    target = Path(out_dir)
    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        raise FileExistsError(f"拒绝覆盖非空输出路径：{target}")
    if tokenizer is None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_name)
    if filler_text is None:
        filler_text = " ".join(_fetch_book(gid, str(cache_dir)) for gid, _ in FILLER_BOOKS[:3])
        filler_source = dict(kind="gutenberg", book_ids=[gid for gid, _ in FILLER_BOOKS[:3]])
    else:
        filler_source = dict(kind="injected_text")
    filler_ids = _encode(tokenizer, filler_text)[:seq_len * 3]
    if not filler_ids:
        raise ValueError("填充文本不能为空")
    filler_source.update(text_sha256=_sha(filler_text.encode("utf-8")),
                         used_token_sha256=_token_sha(filler_ids), used_token_count=len(filler_ids))
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.building-", dir=target.parent))
    try:
        meta = []
        for workload in WORKLOADS:
            for i in range(n):
                # 每一道题独立派生种子，增大 n 不改变已有题，也不依赖其他任务随机消耗。
                sub_seed = int(_sha(f"{SCHEMA}:{seed}:{seq_len}:{workload}:{i}".encode()), 16)
                rng = random.Random(sub_seed)
                if workload == "niah":
                    ids, row = _niah(tokenizer, filler_ids, seq_len, rng)
                elif workload == "fwe":
                    ids, row = _fwe(tokenizer, seq_len, rng)
                else:
                    ids, row = _vt(tokenizer, filler_ids, seq_len, rng)
                sid = f"{workload}_{i}"
                row.update(seq_id=sid, model=model_name, seed=seed)
                np.save(staging / f"{sid}.npy", ids, allow_pickle=False)
                meta.append(row)
        (staging / "meta.json").write_bytes(_json_bytes(meta))
        files = {path.name: _sha(path.read_bytes()) for path in sorted(staging.iterdir())}
        manifest = dict(schema=SCHEMA, config=dict(model=model_name, seq_len=seq_len, seed=seed, n=n),
                        source_sha256=_sha(Path(__file__).read_bytes()),
                        tokenizer_class=type(tokenizer).__name__, filler=filler_source, files=files)
        (staging / "workload_manifest.json").write_bytes(_json_bytes(manifest))
        validate_manifest(staging, model_name=model_name, seq_len=seq_len, seed=seed, n=n)
        os.replace(staging, target)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    print(f"[完整深度题库] 已冻结 {len(meta)} 道题，每题 {seq_len} tokens：{target}")
    return meta


def validate_manifest(out_dir, model_name=None, seq_len=None, seed=None, n=None):
    """恢复前验证配置、完整清单、元数据与所有 token 文件；不信任仅存在的 meta。"""
    root = Path(out_dir)
    manifest = json.loads((root / "workload_manifest.json").read_text())
    if manifest.get("schema") != SCHEMA:
        raise ValueError("题库 schema 与可信构建器不匹配")
    config = manifest["config"]
    for key, value in dict(model=model_name, seq_len=seq_len, seed=seed, n=n).items():
        if value is not None and config.get(key) != value:
            raise ValueError(f"题库配置不匹配：{key}")
    ids_expected = {f"{task}_{i}" for task in WORKLOADS for i in range(config["n"])}
    files_expected = {"meta.json"} | {f"{sid}.npy" for sid in ids_expected}
    if set(manifest["files"]) != files_expected:
        raise ValueError("题库文件清单不完整或包含非预期项")
    for name, expected_hash in manifest["files"].items():
        if _sha((root / name).read_bytes()) != expected_hash:
            raise ValueError(f"题库文件哈希不匹配：{name}")
    meta = json.loads((root / "meta.json").read_text())
    if len(meta) != len(ids_expected) or {row["seq_id"] for row in meta} != ids_expected:
        raise ValueError("题库元数据存在重复或缺失样本")
    for row in meta:
        ids = np.load(root / f"{row['seq_id']}.npy", allow_pickle=False)
        if ids.ndim != 1 or ids.dtype != np.dtype("int64") or len(ids) != config["seq_len"]:
            raise ValueError(f"题库 token 长度或类型无效：{row['seq_id']}")
        if row["model"] != config["model"] or row["seed"] != config["seed"]:
            raise ValueError("逐题配置与 manifest 不一致")
        if row["seq_len"] != len(ids) or row["N"] != len(ids) or row["builder_schema"] != SCHEMA:
            raise ValueError("逐题长度或 schema 与 manifest 不一致")
        if row["workload"] not in WORKLOADS or not row["seq_id"].startswith(row["workload"] + "_"):
            raise ValueError("逐题任务与样本标识不一致")
        start = row["question_start"]
        if not 0 <= row["body_start"] <= row["body_stop"] == start < len(ids):
            raise ValueError("题目正文或问题区间无效")
        if start + row["question_token_count"] != len(ids):
            raise ValueError("完整问题不是样本后缀")
        if _token_sha(ids) != row["input_sha256"] or _token_sha(ids[start:]) != row["question_sha256"]:
            raise ValueError("逐题输入或完整问题的 token 哈希不匹配")
    return meta
