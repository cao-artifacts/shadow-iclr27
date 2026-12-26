#!/usr/bin/env python3
"""S72: record the code facts of the baseline repositories (commit, date, license, model support,
GQA/head_dim constraints) from local clones, so the specification in baseline_specs.md section 11
cites machine-checked values instead of transcriptions.

Usage: python3 probe_repos.py --repos <dir with clones> --gh <dir with GitHub search JSON> --out <json>
The clones are made with plain `git clone` of the URLs below (not committed: third-party code).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess

REPOS = {
    "FlexPrefill": dict(url="https://github.com/ByteDance-Seed/FlexPrefill", frozen="a24b27bf117fd6ad4ba34b0db82c598e7786fd59",
                        frozen_by="iclr.compress/code/real_method_audit.py UPSTREAM (S35 input)"),
    "MInference": dict(url="https://github.com/microsoft/MInference", frozen="d76b76e89cb59817c89e1777c4c51b1c7f233335",
                       frozen_by="iclr.compress/code/real_method_audit.py UPSTREAM (S35 input)"),
    "SnapKV": dict(url="https://github.com/FasterDecoding/SnapKV", frozen=None, frozen_by=None),
    "ClusterAttention": dict(url="https://github.com/SpoketKasper/ClusterAttention", frozen=None, frozen_by=None),
    "reskv_candidate": dict(url="https://github.com/Liam-L2/reskv", frozen=None,
                            frozen_by="same-named repository found by GitHub search; checked, not the ResKV paper"),
}


def git(root, *args):
    return subprocess.check_output(["git", "-C", root, *args], text=True).strip()


def license_of(root):
    for name in ("LICENSE", "LICENSE.txt", "LICENSE.md"):
        p = os.path.join(root, name)
        if os.path.exists(p):
            head = open(p, errors="replace").read(400)
            for key, spdx in (("Apache License", "Apache-2.0"), ("MIT License", "MIT")):
                if key in head:
                    return dict(file=name, spdx=spdx, first_line=head.strip().splitlines()[0].strip())
            return dict(file=name, spdx="unknown", first_line=head.strip().splitlines()[0].strip())
    return None


def grep(root, pattern, rel_glob, rev=None):
    out = []
    if rev:
        files = [f for f in git(root, "ls-tree", "-r", "--name-only", rev).splitlines() if glob.fnmatch.fnmatch(f, rel_glob)]
        for f in files:
            text = git(root, "show", f"{rev}:{f}")
            for i, line in enumerate(text.splitlines(), 1):
                if re.search(pattern, line):
                    out.append(f"{f}:{i}: {line.strip()}")
    else:
        for f in glob.glob(os.path.join(root, rel_glob), recursive=True):
            for i, line in enumerate(open(f, errors="replace"), 1):
                if re.search(pattern, line):
                    out.append(f"{os.path.relpath(f, root)}:{i}: {line.strip()}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repos", required=True)
    ap.add_argument("--gh", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = dict(step="S72", repos={}, github_search={})
    for name, meta in REPOS.items():
        root = os.path.join(a.repos, name)
        rec = dict(url=meta["url"], head=git(root, "rev-parse", "HEAD"), head_date=git(root, "log", "-1", "--format=%cI"),
                   license=license_of(root))
        if meta["frozen"]:
            rec["frozen_commit"] = meta["frozen"]
            rec["frozen_by"] = meta["frozen_by"]
            rec["frozen_commit_date"] = git(root, "log", "-1", "--format=%cI", meta["frozen"])
            rec["commits_after_frozen"] = int(git(root, "rev-list", "--count", f"{meta['frozen']}..HEAD"))
            rec["runtime_files_changed_after_frozen"] = [x for x in git(root, "diff", "--name-only", meta["frozen"], "HEAD").splitlines()
                                                         if x.endswith(".py") and not x.startswith(("mtraining", "experiments", "scbench", "TriangleMix", "LeanK", "examples", "tests"))][:60]
        res["repos"][name] = rec
    fp = os.path.join(a.repos, "FlexPrefill")
    res["repos"]["FlexPrefill"]["facts"] = dict(
        setup_install_requires=grep(fp, r"install_requires", "setup.py"),
        readme_requirements=[l for l in open(os.path.join(fp, "README.md")) if l.startswith("- `")][:6],
        head_dim_asserts=grep(fp, r"assert head_dim in", "flex_prefill/ops/flex_prefill_attention.py"),
        gqa=grep(fp, r"num_share_q_heads = num_heads // k.shape\[2\]|pid_kh = pid_h // NUM_SHARE_Q_HEADS", "flex_prefill/ops/flex_prefill_attention.py"),
        batch_and_dtype=grep(fp, r"assert batch_size == 1|assert q.dtype == torch.bfloat16", "flex_prefill/ops/flex_prefill_attention.py")[:3],
        flash_attn_optional=grep(fp, r"is_flash_attn_2_available|flash_attn_func = triton_flash_attention", "flex_prefill/ops/flex_prefill_attention.py"),
        dense_short_path=grep(fp, r"if q_len <= max\(2 \* block_size", "flex_prefill/ops/flex_prefill_attention.py"),
        min_budget_to_blocks=grep(fp, r"num_vertical_blocks\[num_vertical_blocks < min_budget\]|math.ceil\(min_budget / block_size\)", "flex_prefill/ops/flex_prefill_attention.py"),
        patch_model_families=sorted(os.path.basename(p) for p in glob.glob(os.path.join(fp, "flex_prefill/modules/*")) if os.path.isdir(p) and not p.endswith("__pycache__")),
        paper_scripts_cfg=sorted(set(re.findall(r"--cfg (\S+)", open(os.path.join(fp, "experiments/scripts/flex_prefill/ruler.sh")).read()))),
    )
    mi = os.path.join(a.repos, "MInference")
    frozen = REPOS["MInference"]["frozen"]
    m2p = lambda rev: re.findall(r'"([^"]+)": os\.path', git(mi, "show", f"{rev}:minference/configs/model2path.py"))
    res["repos"]["MInference"]["facts"] = dict(
        supported_models_frozen=m2p(frozen), supported_models_head=m2p("HEAD"),
        llama32_or_qwen3_supported=any(re.search(r"Llama-3\.2|Qwen3", x) for x in m2p("HEAD") + m2p(frozen)),
        cuda_extension_import=grep(mi, r"from \.\.cuda import convert_vertical_slash_indexes", "minference/ops/pit_sparse_flash_attention_v2.py", rev=frozen),
        cuda_sources=git(mi, "ls-tree", "-r", "--name-only", frozen, "csrc").splitlines(),
        install_requires=grep(mi, r'"transformers>=|"torch"|"triton"', "setup.py", rev=frozen),
        unsupported_model_assert=grep(mi, r"model_name in MODEL2PATH", "minference/minference_configuration.py", rev=frozen),
        head_dim_asserts=grep(mi, r"assert Lk in", "minference/ops/pit_sparse_flash_attention_v2.py", rev=frozen),
        gqa_repeat_kv=grep(mi, r"repeat_kv\(key_states, self.num_key_value_groups\)", "minference/modules/minference_forward.py", rev=frozen)[:2],
        vs_last_q=grep(mi, r"last_q = 64|last_q = min\(64, q_len\)", "minference/modules/minference_forward.py", rev=frozen)[:3],
        search_candidates=grep(mi, r"vs_list = \[\(30, 800\)", "minference/modules/minference_forward.py", rev=frozen)[:2],
    )
    try:
        rel = json.load(open(os.path.join(os.path.dirname(a.gh.rstrip("/")), "mi_releases.json")))
        res["repos"]["MInference"]["facts"]["release_wheels"] = {
            x["tag_name"]: sorted({re.sub(r".*(torch\d+\.\d+).*", r"\1", n["name"]) for n in x["assets"] if "torch" in n["name"]})
            for x in rel[:2]}
    except Exception as exc:
        res["repos"]["MInference"]["facts"]["release_wheels"] = f"not read: {exc}"
    sk = os.path.join(a.repos, "SnapKV")
    res["repos"]["SnapKV"]["facts"] = dict(
        hijacks=sorted(os.path.basename(p) for p in glob.glob(os.path.join(sk, "snapkv/monkeypatch/*hijack*.py"))),
        cluster_defaults=grep(sk, r"def __init__\(self, window_size", "snapkv/monkeypatch/snapkv_utils.py"),
        dependencies=grep(sk, r"transformers>=", "pyproject.toml"))
    ca = os.path.join(a.repos, "ClusterAttention")
    res["repos"]["ClusterAttention"]["facts"] = dict(
        readme_scope=[l.strip() for l in open(os.path.join(ca, "README.md")) if "bidirectional" in l or "SM90" in l][:3],
        requirements=open(os.path.join(ca, "requirements_part1.txt")).read().split() + open(os.path.join(ca, "requirements_part2.txt")).read().split())
    rc = os.path.join(a.repos, "reskv_candidate")
    res["repos"]["reskv_candidate"]["facts"] = dict(
        author=git(rc, "log", "-1", "--format=%an"), license_holder=open(os.path.join(rc, "LICENSE")).read().splitlines()[2].strip(),
        kmeans_or_cluster_entries=grep(rc, r"(?i)kmeans|k_means|lloyd|log\(c", "reskv_snapkv/**/*.py"),
        verdict="not the ResKV of arXiv 2607.29591 (authors Zhan, Chen, Shang): no k-means residual entries; "
                "SnapKV scoring with layer-importance budgets under the same name")
    for f in sorted(glob.glob(os.path.join(a.gh, "*.json"))):
        d = json.load(open(f))
        res["github_search"][os.path.basename(f)[:-5]] = dict(
            total_count=d.get("total_count"), top=[(x["full_name"], x["pushed_at"][:10]) for x in d.get("items", [])][:5])
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1, sort_keys=True)
        fh.write("\n")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
