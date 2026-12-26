"""三个结构正式战役的冻结来源、顺序门与通用审计工具。"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import time


ROOT = Path(__file__).resolve().parents[1]
SNAP = ROOT / (
    "results/runpod_20260908/full_recovery/pods/m0yhkkqf8y3o49/"
    "snapshots/d2e324da19464c37a5f26ac09e5d3e99/data"
)
OUT = ROOT / "results/structure_campaign_20260910"
MODELS = {"llama": ("fd_llama3b_16k", 28, [0, 12]), "qwen": ("fd_qwen8b_16k", 36, [0, 16])}
TASKS = ("fwe", "niah", "vt", "lb_hotpotqa", "lb_2wikimqa")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temporary.open("w") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def freeze_json(path, value):
    path = Path(path)
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f"拒绝覆盖已冻结内容：{path}")
    else:
        atomic_json(path, value)


def capture_path(unit):
    """云端仅改变物理挂载位置；文件身份始终由同一 SHA 决定。"""
    override = os.environ.get("STRUCTURE_CAPTURE_ROOT")
    return Path(override) / unit["capture_relpath"] if override else Path(unit["capture_path"])


def model_manifest_path(unit):
    override = os.environ.get("STRUCTURE_MODEL_ROOT")
    return Path(override) / f'{unit["model"]}.json' if override else Path(unit["model_manifest_path"])


def split_for(index):
    return "train" if index < 2 else "calibration" if index < 4 else "test"


def positions(n):
    """按长度元数据确定原始位置，不读取 QKV 或输出后选样。"""
    if n < 512:
        raise ValueError("正式战役要求 N>=512")
    queries, strata = [], []
    for index, fraction in enumerate((.125, .375, .625, .875)):
        start = int(fraction * (n - 32)) // 32 * 32
        queries.extend(start + offset for offset in (0, 8, 16, 24))
        strata.extend([index] * 4)
    windows = [
        {"position": "quarter", "q_start": (n // 4 // 32) * 32, "q_length": 32},
        {"position": "late", "q_start": (n // 32 - 1) * 32, "q_length": 32,
         "unsampled_suffix_queries": n % 32},
    ]
    assert len(set(queries)) == 16 and max(queries) < n
    return queries, strata, windows


def protocol():
    return {
        "schema": "three-structure-confirmatory-archive-v1",
        "status": "完整既有捕获上的预冻结检验；不是全新题目或全模型任务确认",
        "execution_order": ["h1", "h2", "h3"],
        "gate_rule": "前一阶段全部单位、独立数值门及报告有效才运行下一阶段；不要求科学假设为正",
        "seed": 202609101,
        "splits": {"train": [0, 1], "calibration": [2, 3], "test": [4, 5, 6, 7]},
        "expected_head_units": 5120,
        "expected_capture_files": 2560,
        "expected_sequences_per_model": 40,
        "expected_test_sequences_per_model": 20,
        "tasks": list(TASKS),
        "scope": "全部已捕获层、两个固定原始heads、五任务；不代表随机全head抽样",
        "primary_error": "实际 attention 输出绝对 L2，按原始合法前缀 Vmax 归一化；平方误差另列",
        "relative_error": "仅辅助，不与旧3%全层平均相对误差混为同一预算",
        "statistics": {
            "bootstrap_seed": 202609102, "bootstrap_replicates": 2000,
            "cluster_key": "cluster_id（task:seq_index），跨模型同题共同重采样",
            "stratify": "task", "confidence": .95,
            "log_squared_error_floor": 1e-12,
            "prediction_score": "非dense候选的绝对log误差；按query/头/层先聚到sequence，再任务等权",
            "primary_comparisons": "每阶段一个预声明对照；跨三阶段如作联合确认用Holm，不挑显著子组",
            "support_rule": "报告效果与cluster区间；跨模型稳定的预测/同成本改善才支持广泛解释，不以3x/4x判成败",
        },
        "h1": {
            "fractions": [.03125, .0625, .125, .25, .5, .75, 1.0],
            "fit_fractions": [.03125, .125, .5],
            "held_budget_fractions": [.0625, .25, .75],
            "groupings": ["global", "position8", "position8_score4"],
            "fit": "train仅fit_fractions拟合每model/layer/head/位置跨k共用bias/variance两非负系数",
            "selection": "calibration仅fit_fractions选分组并冻结；test不重拟合",
            "primary_baseline": "相同两系数校准的global分组，另报零参数global/position/score模型",
            "control_repetitions": 8,
            "controls": "calibration seq3、每任务早中晚层两heads各2query；随机排列及固定一维正负相干",
            "epsilon_vmax": [.001, .003, .01, .03, .05, .1],
            "decision_scope": "离线预测预算，不声称完整QK/p/V统计免费或严格确定性证书",
        },
        "h2": {
            "ranks": [1, 2, 4, 8], "degree": 2,
            "feature_counts": [3, 6, 15, 45],
            "modes": ["global", "local_tilted", "random"],
            "query_windows_per_head": 2, "queries_per_window": 32,
            "causal_rule": "共同历史前缀摘要，当前query块新增历史逐行精算",
            "primary_baseline": "相同r/degree/状态数的global方向",
            "primary_scope": "结构预测与实际正分离核重建，不把r当kernel rank或O(Nr)成本",
        },
        "h3": {
            "states": [1, 2, 4], "fit_prefix_tokens": 128,
            "carrier_rule": "仅合法早期prefix或开发制品拟合；保留真实RoPE频率和幅度状态",
            "primary_baseline": "相同名义状态/观测成本的rank1与可执行稀疏参照，全部建设计价",
            "scope": "因果prefill算子；不外推decode FFT复用，未适用heads按dense计",
        },
        "resources": {"prior_h100_gpu_hours": 27.691181746986175, "total_h100_gpu_hour_cap": 100,
                      "cloud_provider": "RunPod", "new_anvil_jobs": False,
                      "initial_gpu_allocation": "只有完成实现测试与吞吐校准后才创建/执行正式GPU任务"},
        "prohibitions": ["不改旧结果", "不在test重新选阈值或条件化规则", "不把heads当独立样本",
                         "不把代价公式赋给实测工作", "不省略不适用/失败单位", "不把证书与任务质量混淆"],
    }


def build_manifest():
    units, sources, capture_bytes = [], {}, 0
    for model, (run, layers, original_heads) in MODELS.items():
        cap_root = SNAP / "auxiliary/captures" / model
        source = cap_root / "manifest.json"
        wl = SNAP / "full/exp/wl" / run
        model_path = wl / "model_manifest.json"
        model_config = read_json(model_path)
        metadata = {m["seq_id"]: m for name in ("meta.json", "meta_lb.json") for m in read_json(wl / name)}
        source_entries = read_json(source)
        sources[model] = {"capture_manifest": str(source), "sha256": digest(source),
                          "model_manifest": str(model_path), "model_sha256": digest(model_path)}
        seen = set()
        for entry in sorted(source_entries, key=lambda e: (e["seq_id"], e["layer"])):
            sid, layer = entry["seq_id"], entry["layer"]
            match = re.fullmatch(r"(.+)_(\d+)", sid)
            if not match or match.group(1) not in TASKS or int(match.group(2)) >= 8:
                raise ValueError(f"捕获序列不在声明范围：{sid}")
            task, index = match.group(1), int(match.group(2))
            if (sid, layer) in seen or not 0 <= layer < layers or entry["heads"] != [0, 1]:
                raise ValueError("捕获重复、层或选取头索引不符")
            seen.add((sid, layer))
            capture = cap_root / entry["path"]
            capture_bytes += capture.stat().st_size
            n = metadata[sid]["N"]
            query_indices, strata, windows = positions(n)
            input_file = wl / f"{sid}.npy"
            input_sha = digest(input_file)
            for head_index, original_head in enumerate(original_heads):
                controls = [query_indices[0], query_indices[-1]] if index == 3 and layer in (0, layers // 2, layers - 1) else []
                units.append({
                    "unit_id": f"{model}.{sid}.L{layer}.h{original_head}",
                    "model": model, "model_family": model, "task": task, "seq_id": sid,
                    "seq_index": index, "cluster_id": f"{task}:{index}", "layer": layer,
                    "head_index": head_index, "original_head_id": original_head,
                    "original_kv_id": original_head // (model_config["config"]["num_attention_heads"] // 8),
                    "capture_path": str(capture), "capture_relpath": f"{model}/{entry['path']}",
                    "capture_sha256": entry["artifact_sha256"],
                    "model_manifest_path": str(model_path), "model_manifest_sha256": digest(model_path),
                    "model_revision": model_config["model_revision"], "input_sha256": input_sha,
                    "input_tokens": n, "head_dim": 128, "split": split_for(index),
                    "query_positions": query_indices, "query_strata": strata,
                    "windows": windows, "control_query_positions": controls,
                })
        if len(seen) != 40 * layers:
            raise ValueError("未完整覆盖每模型40序列的全部层")
    assert len(units) == 5120 and len({u["unit_id"] for u in units}) == 5120
    return {"schema": "three-structure-head-manifest-v1", "sources": sources,
            "capture_files": 2560, "capture_bytes": capture_bytes, "units": units,
            "hash_policy": "清单引用完整回收SHA；每个producer加载时必须核对实际字节SHA及捕获身份"}


def check_gate(directory, stage):
    """顺序约束只认完整且核验通过的前序门，不认科学正结果。"""
    order = ["h1", "h2", "h3"]
    if stage not in order:
        raise ValueError("未知阶段")
    index = order.index(stage)
    if index:
        previous = Path(directory) / order[index - 1] / "GATE.json"
        if not previous.exists() or read_json(previous).get("status") != "complete_verified":
            raise RuntimeError(f"前序阶段尚未完成独立核验：{previous}")
        gate = read_json(previous)
        for field, name in (("protocol_sha256", "protocol.json"), ("manifest_sha256", "manifest.json")):
            if gate.get(field) != digest(Path(directory) / name):
                raise RuntimeError(f"前序核验门的 {field} 与当前战役不一致")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["init", "status"])
    parser.add_argument("--out-dir", type=Path, default=OUT)
    args = parser.parse_args()
    if args.command == "init":
        p = protocol()
        freeze_json(args.out_dir / "protocol.json", p)
        m = build_manifest()
        m["protocol_sha256"] = digest(args.out_dir / "protocol.json")
        freeze_json(args.out_dir / "manifest.json", m)
        for model, data in m["sources"].items():
            freeze_json(args.out_dir / "models" / f"{model}.json", read_json(data["model_manifest"]))
        if not (args.out_dir / "STATE.json").exists():
            atomic_json(args.out_dir / "STATE.json", {"status": "implementation_and_validation", "active_stage": "h1",
                        "protocol_sha256": m["protocol_sha256"], "manifest_sha256": digest(args.out_dir / "manifest.json"),
                        "stages": {s: "pending" for s in p["execution_order"]}, "new_gpu_hours": 0,
                        "updated_at": time.time()})
        print(json.dumps({"head_units": len(m["units"]), "capture_files": m["capture_files"],
                          "capture_bytes": m["capture_bytes"], "protocol_sha256": m["protocol_sha256"]}, ensure_ascii=False))
    else:
        print(json.dumps(read_json(args.out_dir / "STATE.json"), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
