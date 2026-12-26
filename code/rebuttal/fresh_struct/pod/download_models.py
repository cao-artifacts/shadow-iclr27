#!/usr/bin/env python3
"""Download (if needed) and verify the three pinned model snapshots on the pod.

    HF_HOME=/workspace/hf python3 download_models.py --repo B --report F/reports/models.json [--models llama,qwen,mistral]
                                                     [--verify-only]

Per model (pipeline.json "models"; the frozen identity is the model_manifest.json of the model's first
wl dir in pipeline.json, e.g. data/wl_fresh/fd_mistral7b_16k_fresh/model_manifest.json):
  * snapshot_download(model, revision) with the allow patterns of the archived pod scripts (config, generation
    config, safetensors index, model-*.safetensors / model.safetensors, tokenizer files) - never consolidated or
    original/*.pth weights.  The HF token, when needed (Mistral is gated), is read by huggingface_hub from
    $HF_HOME/token; it is never printed or logged.
  * every file of model_files_sha256 / tokenizer_files_sha256 in the manifest has the recorded sha256;
  * every shard named in model.safetensors.index.json exists;
  * fulldepth_models.verify_cached_manifest(manifest) passes - exactly the check fulldepth_models.load_model
    runs before the capturer loads the weights (local files only).
Exit 0 only if every requested model passes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

PATTERNS = ["config.json", "generation_config.json", "model.safetensors.index.json", "model-*.safetensors",
            "model.safetensors", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "tokenizer.model",
            "vocab.json", "merges.txt", "added_tokens.json"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--config", default="")
    ap.add_argument("--models", default="")
    ap.add_argument("--report", required=True)
    ap.add_argument("--verify-only", action="store_true")
    a = ap.parse_args()
    repo = Path(a.repo).resolve()
    sys.path.insert(0, str(repo / "code" / "main_campaign" / "code"))
    import fulldepth_models as fm
    from huggingface_hub import snapshot_download
    cfg = json.loads(Path(a.config or repo / "code" / "rebuttal" / "fresh_struct" / "pipeline.json").read_text())
    want = a.models.split(",") if a.models else list(cfg["models"])
    rep, ok_all = dict(hf_home=os.environ.get("HF_HOME"), token_file_present=bool(os.environ.get("HF_HOME")) and
                       (Path(os.environ["HF_HOME"]) / "token").is_file(), models={}), True
    for m in want:
        spec = cfg["models"][m]
        wl = next((c["wl"][m] for c in cfg["collections"].values() if m in c["wl"] and (repo / c["wl"][m]).is_dir()), None)
        if wl is None:
            rep["models"][m] = dict(ok=False, problem="no wl dir with a model_manifest.json for this model in the bundle")
            ok_all = False
            continue
        man = json.loads((repo / wl / "model_manifest.json").read_text())
        r = dict(model=man["model"], revision=man["model_revision"], manifest=str(repo / wl / "model_manifest.json"))
        if man["model"] != spec["hf"] or man["model_revision"] != spec["revision"]:
            r.update(ok=False, problem="pipeline.json and model manifest disagree")
            rep["models"][m] = r
            ok_all = False
            continue
        t0 = time.time()
        try:
            path = snapshot_download(man["model"], revision=man["model_revision"], allow_patterns=PATTERNS,
                                     local_files_only=a.verify_only)
        except Exception as exc:  # noqa: BLE001
            r.update(ok=False, problem=f"snapshot_download failed: {type(exc).__name__}: {str(exc)[:300]}")
            rep["models"][m] = r
            ok_all = False
            continue
        path = Path(path)
        checks, ok = {}, True
        for group in ("model_files_sha256", "tokenizer_files_sha256"):
            for fn, want_sha in man.get(group, {}).items():
                got = sha(path / fn) if (path / fn).exists() else None
                checks[fn] = got == want_sha
                ok &= got == want_sha
        idx = json.loads((path / "model.safetensors.index.json").read_text())
        shards = sorted(set(idx["weight_map"].values()))
        missing = [s for s in shards if not (path / s).exists()]
        ok &= not missing
        try:
            fm.verify_cached_manifest(man)
            vcm = True
        except Exception as exc:  # noqa: BLE001
            vcm = f"{type(exc).__name__}: {str(exc)[:300]}"
            ok = False
        r.update(snapshot=str(path), file_checks=checks, shards=len(shards), missing_shards=missing,
                 shard_bytes=sum((path / s).stat().st_size for s in shards if s not in missing),
                 verify_cached_manifest=vcm, seconds=round(time.time() - t0, 1), ok=bool(ok))
        rep["models"][m] = r
        ok_all &= ok
        print(f"{m}: ok={ok} shards={len(shards)} missing={len(missing)} verify_cached_manifest={vcm} "
              f"{r['shard_bytes'] / 1e9:.1f} GB {r['seconds']}s", flush=True)
    rep["ok"] = bool(ok_all)
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    Path(a.report).write_text(json.dumps(rep, indent=1) + "\n")
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
