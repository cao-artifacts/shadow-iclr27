#!/usr/bin/env python3
"""独立核验 shadow 本地原始 npy 文件的完整字节哈希，不加载或重新编码数组。"""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/shadow_fresh"
SCOPE = "已独立对本地原始 token npy 的完整文件字节计算 SHA-256：与冻结 MANIFEST 全集和 binding 确认子集均一致；见 input_bytes_validation.json。"


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def validate_bytes():
    binding = json.loads((ROOT / "results/round1/S56/binding.json").read_text())
    manifest_path = ROOT / "data/wl_fresh/MANIFEST.json"
    manifest = json.loads(manifest_path.read_text())
    errors = []
    observed_manifest = sha(manifest_path)
    if observed_manifest != binding["other_sha256"]["MANIFEST.json (S49)"]:
        errors.append("本地 MANIFEST.json 与冻结 binding 中的哈希不同")
    files, by_run, lookup = [], {}, {}
    for run, md in sorted(manifest["runs"].items()):
        count = 0
        for filename, expected in sorted(md["files"].items()):
            if not filename.endswith(".npy"):
                continue
            path = ROOT / "data/wl_fresh" / run / filename
            observed = sha(path) if path.is_file() else None
            ok = observed == expected
            rec = dict(path=str(path.relative_to(ROOT)), expected_sha256=expected,
                       observed_sha256=observed, bytes=path.stat().st_size if path.is_file() else None,
                       matches_manifest=ok)
            files.append(rec)
            lookup[(run, filename)] = observed
            if not ok:
                errors.append(f"MANIFEST 文件字节不匹配或缺失：{run}/{filename}")
            count += 1
        by_run[run] = count
    bound = {}
    for model, md in sorted(binding["models"].items()):
        run = md["source_run"]
        count = 0
        for seq, expected in sorted(binding["npy_sha256"][model].items()):
            filename = seq + ".npy"
            observed = lookup.get((run, filename))
            if observed != expected or manifest["runs"][run]["files"].get(filename) != expected:
                errors.append(f"binding/manifest/实际文件字节不一致：{model}/{seq}")
            count += 1
        bound[model] = count
    result = dict(ok=not errors, errors=errors,
                  hash_semantics="完整 .npy 文件字节的 SHA-256（包含 NumPy 文件头），不是 token payload、数组重新编码或元数据哈希。",
                  semantics_evidence="原冻结 fd_anchor_run_r3f.py:301-307 对文件 rb 分块哈希；:737-741 对 sid.npy 调用 sha256_file(in_path)。",
                  local_manifest_sha256=observed_manifest, manifest_npy_files=len(files),
                  manifest_counts_by_run=by_run, binding_confirm_npy_files=sum(bound.values()),
                  binding_counts_by_model=bound, files=files)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "input_bytes_validation.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    if errors:
        raise RuntimeError("原始 token 文件字节核验失败：" + "; ".join(errors[:5]))
    return result


if __name__ == "__main__":
    report = validate_bytes()
    print(json.dumps({k: v for k, v in report.items() if k != "files"}, indent=2, ensure_ascii=False))
