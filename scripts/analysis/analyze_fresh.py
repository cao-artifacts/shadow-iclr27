#!/usr/bin/env python3
"""仅在 shadow 的普通副本上核验并重跑冻结的新输入确认分析。"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import redirect_stdout
import hashlib
import io
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
from verify_input_bytes import validate_bytes, SCOPE as INPUT_HASH_SCOPE

ROOT = Path(__file__).resolve().parents[2]
VENDOR = Path(__file__).resolve().parent / "vendor"
SOURCE = ROOT / "results/round1/S56"
OUT = ROOT / "results/shadow_fresh"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def check_inputs():
    """先核验冻结清单，拒绝静默取交集、挑选重复或不完整单位。"""
    input_bytes = validate_bytes()
    binding = json.loads((SOURCE / "binding.json").read_text())
    parts = json.loads((SOURCE / "parts.json").read_text())
    manifest_path = OUT / "protocol/MANIFEST.json"
    manifest = json.loads(manifest_path.read_text())
    bad = []
    if sha(manifest_path) != binding["other_sha256"]["MANIFEST.json (S49)"]:
        bad.append("新输入 MANIFEST.json 冻结哈希不一致")
    for model, md in binding["models"].items():
        for task, count in md["n"].items():
            selected = binding["seq_ids"][model][task]
            expected_ids = manifest["runs"][md["source_run"]]["tasks"][task]["confirm"][:count]
            if selected != expected_ids:
                bad.append(f"确认输入不符合冻结前缀或数量: {model}/{task}")
    if sha(SOURCE / "parts.json") != binding["prereg"]["extra"]["parts_sha256"]:
        bad.append("parts.json 的冻结哈希不一致")
    files = json.loads((VENDOR / "source_sha256.json").read_text())
    for rel, expected in files.items():
        if sha(VENDOR / rel) != expected:
            bad.append(f"原样复制分析依赖哈希改变: {rel}")
    for filename, expected in binding["analysis_code_sha256"].items():
        found = [p for p in VENDOR.rglob(filename) if p.is_file()]
        if len(found) != 1 or sha(found[0]) != expected:
            bad.append(f"分析代码不匹配冻结记录: {filename}")
    for filename, expected in binding["prereg_sha256_in_units"].items():
        if sha(ROOT / "docs/research_notes" / filename) != expected:
            bad.append(f"预注册文档哈希改变: {filename}")

    units, duplicates, seen_hosts, units_manifest = {}, [], defaultdict(set), []
    models_by_run = {v["run_dir_name"]: k for k, v in binding["models"].items()}
    part_counts = Counter()
    failed = sorted(str(p.relative_to(ROOT)) for p in (SOURCE / "pod_pull").glob("*/out/confirm/*/*.failed"))
    bad.extend(f"失败标记: {p}" for p in failed)
    for path in sorted((SOURCE / "pod_pull").glob("*/out/confirm/*/*.json")):
        run, part_s = path.parent.name.rsplit("_p", 1)
        if run not in models_by_run:
            bad.append(f"未登记的模型目录: {path}")
            continue
        model = models_by_run[run]
        md = binding["models"][model]
        row = json.loads(path.read_text())
        seq, arm = row["seq_id"], row["arm"]
        key = (model, seq, arm)
        expected_task = next((t for t, ids in binding["seq_ids"][model].items() if seq in ids), None)
        checks = {
            "model": row["model"] == manifest["runs"][run]["model"],
            "arm": arm in md["arms"],
            "workload": expected_task is not None and row["workload"] == expected_task,
            "part": parts["runs"][run]["assign"].get(seq) == int(part_s),
            "run": row["run"] == path.parent.name,
            "validation": row.get("validation", {}).get("passed") is True,
            "input_sha256": row["provenance"]["input_sha256"] == binding["npy_sha256"][model].get(seq),
            "source_sha256": all(row["provenance"].get("source_sha256", {}).get(k) == v for k, v in binding["code_sha256"].items()),
            "prereg": row["provenance"].get("prereg") == binding["prereg_sha256_in_units"],
            "teacher_force": row.get("teacher_force", {}).get("mode") == "gold",
            "gate_module": row.get("gate_module") == "anchor_gate_r3f",
            "gate_stub": not row.get("gate_stub"),
            "block": row.get("block") == 32,
            "log_reference": row.get("log_reference") is True,
            "decode_exact": row.get("validation", {}).get("decode_exact") is True,
            "own_prefill_cache": row.get("validation", {}).get("own_prefill_cache") is True,
            "score": all(math.isfinite(float(row[k])) and 0 <= float(row[k]) <= 1 for k in ("correct", "partial")),
        }
        for name, passed in checks.items():
            if not passed:
                bad.append(f"{model}/{seq}/{arm}: {name}")
        digest = sha(path)
        if key in units:
            equal = sha(units[key]) == digest
            duplicates.append(dict(key=list(key), identical=equal, path=str(path.relative_to(ROOT))))
            if not equal:
                bad.append(f"非相同重复单位，不允许择优: {key}")
        else:
            units[key] = path
            part_counts[path.parent.name] += 1
        seen_hosts[(model, seq)].add(row["job"].split("/")[0])
        units_manifest.append(dict(model=model, seq_id=seq, arm=arm, sha256=digest, path=str(path.relative_to(ROOT))))
    for pair, hosts in seen_hosts.items():
        if len(hosts) != 1:
            bad.append(f"同一输入的臂跨机器: {pair}: {hosts}")
    expected = {(m, s, a) for m, md in binding["models"].items()
                for ids in binding["seq_ids"][m].values() for s in ids for a in md["arms"]}
    missing, extra = sorted(expected - set(units)), sorted(set(units) - expected)
    if missing or extra:
        bad.append(f"计划单位集合不一致: missing={len(missing)}, extra={len(extra)}")
    report = dict(ok=not bad, expected_units=len(expected), unique_units=len(units),
                  duplicate_units=duplicates, missing=missing, extra=extra, failed_markers=failed,
                  errors=bad, part_counts=dict(part_counts), binding_sha256=sha(SOURCE / "binding.json"),
                  parts_sha256=sha(SOURCE / "parts.json"),
                  input_hash_scope=INPUT_HASH_SCOPE,
                  input_bytes_validation=dict(ok=input_bytes["ok"],
                      manifest_npy_files=input_bytes["manifest_npy_files"],
                      binding_confirm_npy_files=input_bytes["binding_confirm_npy_files"],
                      report="results/shadow_fresh/input_bytes_validation.json"))
    dump(OUT / "validation.json", report)
    dump(OUT / "unit_manifest.json", units_manifest)
    if bad:
        raise RuntimeError("输入核验未通过：" + "; ".join(bad[:8]))
    # 只进行普通复制；已有不同文件会使执行失败。
    for (model, seq, arm), source in units.items():
        target = OUT / "units" / binding["models"][model]["run_dir_name"] / source.name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if sha(target) != sha(source):
                raise RuntimeError(f"本地目标存在不同单位: {target}")
        else:
            shutil.copy2(source, target)
    return binding, report


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    binding, validation = check_inputs()
    # 原样依赖的全部既有测试在 shadow 的已复制开发数据上运行。
    sys.path.insert(0, str(VENDOR / "code/round1/S18"))
    import tests_prereg_analysis as tests
    tests.REPO = str(ROOT)
    tests.FAIL.clear()
    log = io.StringIO()
    with redirect_stdout(log):
        for name in ("test_real", "test_holm", "test_s32", "test_tost", "test_s33_s34_s56", "test_s60_s71"):
            getattr(tests, name)()
    (OUT / "analysis_tests.log").write_text(log.getvalue())
    dump(OUT / "analysis_tests.json", dict(ok=not tests.FAIL, failures=tests.FAIL,
                                          passed_assertions=log.getvalue().count("PASS ")))
    if tests.FAIL:
        raise RuntimeError("冻结分析回归测试未通过")
    # 分析代码保持原样；所有输入与输出参数都指向 shadow。
    proc = subprocess.run([sys.executable, str(VENDOR / "code/round1/S56/analyze_s56.py"),
                           "--units", str(OUT / "units"), "--binding", str(SOURCE / "binding.json"),
                           "--out", str(OUT / "registered")], cwd=ROOT, text=True, capture_output=True)
    (OUT / "registered_analysis.log").write_text(proc.stdout + proc.stderr)
    proc.check_returncode()
    result = json.loads((OUT / "registered/s56_analysis.json").read_text())
    if not result["all_validation_ok"]:
        raise RuntimeError("冻结分析校验未通过，禁止生成论文表格")
    result["shadow_validation"] = validation
    result["frozen_main_arm"] = binding["main_arm"]
    result["frozen_secondary_arm"] = binding["secondary_arm"]
    result["endpoint_name"] = "Fresh task-average (model-specific frozen task set); NOT development E4"
    # 原脚本的模板句对旧模型也说新模型；保留原输出供追溯，不传播这句。
    result["sentences"] = {}
    for model, value in result["models"].items():
        e = value["primary_main_vs_exact"]
        passed = result["ni_holm"][value["label"]]["passes"]
        result["sentences"][model] = dict(model_seen_in_development=model != "mistral",
                delta_points=100 * e["diff"], ci95_points=[100 * x for x in e["ci95"]],
                ni_holm_pass=passed, primary_tasks=value["primary_tasks"])
    dump(OUT / "summary.json", result)
    subprocess.run([sys.executable, str(Path(__file__).with_name("render_fresh.py"))], cwd=ROOT, check=True)
    print(json.dumps(result["sentences"], indent=2))


if __name__ == "__main__":
    main()
