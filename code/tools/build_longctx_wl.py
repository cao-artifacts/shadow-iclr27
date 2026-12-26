#!/usr/bin/env python3
"""Build the frozen long-context synthetic inputs (round-1 plan step S16).

The inputs are produced by the *unmodified* builder that produced data/wl/fd_*_16k:
fulldepth.stage_build(--no-lb) -> fulldepth_workloads.build_synthetic (schema
fulldepth-synthetic-v1, seed 20260726, 40 items per task, tasks NIAH/FWE/VT, no LongBench).
fulldepth.py is not edited (its sha256 must stay 2e52f0f1...); the new run names are
registered in fulldepth.FD_RUNS at run time from code/tools/longctx_runs.json, the single
source of the run names.

Subcommands (run from the repository root after `source code/env.sh`, with the pinned
tokenizer stack: transformers 4.57.6, huggingface-hub 0.36.2, tokenizers 0.22.2; see
code/tools/README.md for the venv):

  build    --base DIR [--runs R ...] [--control]
           Build runs under DIR/wl/<run> (DIR must be outside the repository).
           DIR/books is a symlink to data/sources/books, so no book is downloaded; the
           pinned config/tokenizer files are fetched by fulldepth_models.create_manifest
           (network, never weights). --control builds the two 16K control runs instead.
  control  --base DIR --report FILE
           Compare the rebuilt 16K control runs with data/wl/fd_*_16k: the 120 .npy +
           meta.json sha256 must equal the archived workload_manifest.json entries and the
           archived files, and model_manifest.json must be byte-identical. Exit 1 otherwise.
  check    --wl-root DIR --report FILE [--runs R ...]
           Acceptance checks of each run directory: validate_manifest, read_model_manifest,
           every input length == seq_len, seq_len + 32 <= max_position_embeddings, every item
           scored correct by fulldepth.score on its gold answer, filler/source/tokenizer identity
           equal to the 16K inputs, exact file set, directory size.
  publish  --base DIR --control-report FILE [--runs R ...]
           Copy DIR/wl/<run> to data/wl/<run> (refuses to overwrite a different directory;
           an identical existing copy is left alone), only if the control report says PASS
           and the scratch copy passes `check`; then re-verifies every copied file.

Exit status 0 = PASS.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from argparse import Namespace

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
FD_CODE = os.path.join(REPO, "code", "main_campaign", "code")
if FD_CODE not in sys.path:
    sys.path.insert(0, FD_CODE)

import numpy as np  # noqa: E402

import fulldepth  # noqa: E402
import fulldepth_workloads  # noqa: E402

RUNS_JSON = os.path.join(REPO, "code", "tools", "longctx_runs.json")
DATA_WL = os.path.join(REPO, "data", "wl")
BOOKS = os.path.join(REPO, "data", "sources", "books")
SOURCES_JSON = os.path.join(REPO, "data", "sources", "sources.json")
FULLDEPTH_SHA256 = "2e52f0f13ea7a893353c6d15f7f6c9d07edffa31c5a6ced7e5da99d2178a0992"
WORKLOADS_SHA256 = "668644d4ca3f1250d53030874aa9e5c98a6f0121f516ab0c02c87b0e9b5fbd48"
FILLER_TEXT_SHA256 = "00b36877ea8a3f0d813ea737a019a4122a9d5456b6982b02290ff14e0a295aad"
REF_16K = {"unsloth/Llama-3.2-3B": "fd_llama3b_16k", "Qwen/Qwen3-8B-Base": "fd_qwen8b_16k"}
CTX_MARGIN = 32          # acceptance (b): seq_len + 32 <= max_position_embeddings


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def versions():
    out = dict(python=platform.python_version(), numpy=np.__version__)
    for mod in ("transformers", "tokenizers", "huggingface_hub", "sentencepiece"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception as exc:  # noqa: BLE001
            out[mod] = f"unavailable ({type(exc).__name__})"
    try:
        import google.protobuf as pb
        out["protobuf"] = pb.__version__
    except Exception as exc:  # noqa: BLE001
        out["protobuf"] = f"unavailable ({type(exc).__name__})"
    return out


def inside_repo(path):
    real = os.path.realpath(path)
    return real == REPO or real.startswith(REPO + os.sep)


# ----------------------------------------------------------------------------- run table
def load_table():
    table = read_json(RUNS_JSON)
    if table.get("schema") != "iclr-rank-longctx-runs-v1":
        raise SystemExit(f"{RUNS_JSON}: unexpected schema")
    if table["seed"] != fulldepth.SEED:
        raise SystemExit(f"run table seed {table['seed']} != fulldepth.SEED {fulldepth.SEED}")
    if tuple(table["tasks"]) != tuple(fulldepth_workloads.WORKLOADS):
        raise SystemExit("run table tasks differ from fulldepth_workloads.WORKLOADS")
    return table


def register(table):
    """Add the table's runs to fulldepth.FD_RUNS without touching fulldepth.py."""
    actual = sha256_file(fulldepth.__file__)
    if actual != FULLDEPTH_SHA256:
        raise SystemExit(f"fulldepth.py sha256 {actual} != recorded {FULLDEPTH_SHA256}")
    actual = sha256_file(fulldepth_workloads.__file__)
    if actual != WORKLOADS_SHA256:
        raise SystemExit(f"fulldepth_workloads.py sha256 {actual} != recorded {WORKLOADS_SHA256}")
    for name, cfg in {**table["control_runs"], **table["runs"]}.items():
        cfg = dict(model=cfg["model"], seq_len=int(cfg["seq_len"]), n=int(cfg["n"]))
        if name in fulldepth.FD_RUNS:
            if fulldepth.FD_RUNS[name] != cfg:
                raise SystemExit(f"{name}: FD_RUNS has {fulldepth.FD_RUNS[name]}, table has {cfg}")
        else:
            fulldepth.FD_RUNS[name] = cfg


def select_runs(table, names, control=False):
    pool = table["control_runs"] if control else table["runs"]
    names = list(pool) if not names else names
    unknown = [n for n in names if n not in table["runs"] and n not in table["control_runs"]]
    if unknown:
        raise SystemExit(f"unknown run(s) {unknown}; see {RUNS_JSON}")
    return names


def all_runs(table):
    return {**table["control_runs"], **table["runs"]}


# ----------------------------------------------------------------------------- build
def prepare_base(base):
    if inside_repo(base):
        raise SystemExit("--base must be outside the repository")
    os.makedirs(os.path.join(base, "wl"), exist_ok=True)
    books = os.path.join(base, "books")
    if os.path.lexists(books):
        if not (os.path.islink(books) and os.path.realpath(books) == os.path.realpath(BOOKS)):
            raise SystemExit(f"{books} exists and is not a symlink to {BOOKS}")
    else:
        os.symlink(BOOKS, books)
    recorded = read_json(SOURCES_JSON)["files"]
    for rel, digest in recorded.items():
        if rel.startswith("books/") and sha256_file(os.path.join(BOOKS, os.path.basename(rel))) != digest:
            raise SystemExit(f"data/sources/{rel} does not match sources.json")


def cmd_build(args):
    table = load_table()
    register(table)
    base = os.path.abspath(args.base)
    prepare_base(base)
    runs = select_runs(table, args.runs, control=args.control)
    env = versions()
    for run in runs:
        t0 = time.time()
        ns = Namespace(run=run, base=base, no_lb=True, model_revision=None,
                       tokenizer_revision=None, local_files_only=args.local_files_only)
        fulldepth.stage_build(ns)
        wl_dir = os.path.join(base, "wl", run)
        wm = read_json(os.path.join(wl_dir, "workload_manifest.json"))
        if wm["filler"]["text_sha256"] != FILLER_TEXT_SHA256:
            raise SystemExit(f"{run}: filler text sha256 {wm['filler']['text_sha256']} != {FILLER_TEXT_SHA256}")
        rec = dict(run=run, config=fulldepth.FD_RUNS[run], seconds=round(time.time() - t0, 1),
                   versions=env, wl_dir=wl_dir, host=platform.node(),
                   finished=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
        write_json(os.path.join(base, "build_log", run + ".json"), rec)
        print(f"[build_longctx_wl] {run}: built in {rec['seconds']} s -> {wl_dir}", flush=True)
    return 0


# ----------------------------------------------------------------------------- control
def cmd_control(args):
    table = load_table()
    register(table)
    base = os.path.abspath(args.base)
    report = dict(check="16K environment control (S16 acceptance a)", versions=versions(), runs={})
    ok_all = True
    for run, cfg in table["control_runs"].items():
        new_dir, ref_dir = os.path.join(base, "wl", run), os.path.join(DATA_WL, run)
        fulldepth_workloads.validate_manifest(new_dir, model_name=cfg["model"], seq_len=cfg["seq_len"],
                                              seed=table["seed"], n=cfg["n"])
        new_wm = read_json(os.path.join(new_dir, "workload_manifest.json"))
        ref_wm = read_json(os.path.join(ref_dir, "workload_manifest.json"))
        mismatched = []
        for name in sorted(set(new_wm["files"]) | set(ref_wm["files"])):
            a, b = new_wm["files"].get(name), ref_wm["files"].get(name)
            on_disk_new = sha256_file(os.path.join(new_dir, name)) if a else None
            on_disk_ref = sha256_file(os.path.join(ref_dir, name)) if b else None
            if not (a == b == on_disk_new == on_disk_ref):
                mismatched.append(dict(file=name, new_manifest=a, ref_manifest=b,
                                       new_file=on_disk_new, ref_file=on_disk_ref))
        mm_new = sha256_file(os.path.join(new_dir, "model_manifest.json"))
        mm_ref = sha256_file(os.path.join(ref_dir, "model_manifest.json"))
        wm_new = sha256_file(os.path.join(new_dir, "workload_manifest.json"))
        wm_ref = sha256_file(os.path.join(ref_dir, "workload_manifest.json"))
        wm_key_diff = sorted(k for k in set(new_wm) | set(ref_wm) if new_wm.get(k) != ref_wm.get(k))
        n_npy = sum(1 for k in ref_wm["files"] if k.endswith(".npy"))
        ok = not mismatched and mm_new == mm_ref and n_npy == 3 * cfg["n"]
        ok_all &= ok
        report["runs"][run] = dict(
            verdict="PASS" if ok else "FAIL", compared_files=len(ref_wm["files"]), npy_files=n_npy,
            mismatched_files=mismatched,
            model_manifest_sha256=dict(new=mm_new, ref=mm_ref, byte_identical=mm_new == mm_ref),
            workload_manifest_sha256=dict(new=wm_new, ref=wm_ref, byte_identical=wm_new == wm_ref,
                                          differing_keys=wm_key_diff),
            ref_dir=os.path.relpath(ref_dir, REPO))
        print(f"[control] {run}: {report['runs'][run]['verdict']} "
              f"({len(ref_wm['files']) - len(mismatched)}/{len(ref_wm['files'])} files equal, "
              f"model_manifest byte-identical={mm_new == mm_ref}, "
              f"workload_manifest byte-identical={wm_new == wm_ref})", flush=True)
    report["verdict"] = "PASS" if ok_all else "FAIL"
    write_json(args.report, report)
    return 0 if ok_all else 1


# ----------------------------------------------------------------------------- check
def gold_texts(row):
    if row["workload"] in ("niah", "vt"):
        gold = str(row["answer"])
    elif row["workload"] == "fwe":
        gold = " ".join(row["top3"])
    else:
        raise ValueError(row["workload"])
    return [gold, " " + gold + "\n"]


def dir_sizes(path):
    names = sorted(os.listdir(path))
    apparent = sum(os.path.getsize(os.path.join(path, n)) for n in names)
    try:
        du = subprocess.run(["du", "-sk", path], capture_output=True, text=True, check=True)
        disk_kib = int(du.stdout.split()[0])
    except Exception:  # noqa: BLE001
        disk_kib = None
    return names, apparent, disk_kib


def check_run(wl_root, run, cfg, seed, checkbase):
    d = os.path.join(wl_root, run)
    res = dict(run=run, dir=d if not inside_repo(d) else os.path.relpath(d, REPO), config=cfg, checks={})
    c = res["checks"]
    if not os.path.isdir(d):
        c["exists"] = False
        res["verdict"] = "FAIL"
        return res
    meta = fulldepth_workloads.validate_manifest(d, model_name=cfg["model"], seq_len=cfg["seq_len"],
                                                 seed=seed, n=cfg["n"])
    c["validate_manifest"] = True
    # read_model_manifest goes through fulldepth.fd_dirs(base, run), which creates
    # <base>/{wl/<run>,fd/<run>,books}; <checkbase> is a scratch dir whose wl/ links to wl_root.
    mm = fulldepth.read_model_manifest(Namespace(base=checkbase, run=run, model_revision=None,
                                                 tokenizer_revision=None))
    c["read_model_manifest"] = True
    mpe = int(mm["config"]["max_position_embeddings"])
    lengths = sorted({int(np.load(os.path.join(d, r["seq_id"] + ".npy"), allow_pickle=False).shape[0])
                      for r in meta})
    max_new = max(fulldepth.MAX_NEW[w] for w in fulldepth_workloads.WORKLOADS)
    c["lengths"] = lengths
    c["all_lengths_equal_seq_len"] = lengths == [cfg["seq_len"]]
    c["max_position_embeddings"] = mpe
    c["seq_len_plus_32_le_mpe"] = cfg["seq_len"] + CTX_MARGIN <= mpe
    c["seq_len_plus_max_new_le_mpe"] = cfg["seq_len"] + max_new <= mpe
    counts = {}
    for r in meta:
        counts[r["workload"]] = counts.get(r["workload"], 0) + 1
    c["items_per_task"] = counts
    c["items_per_task_ok"] = counts == {w: cfg["n"] for w in fulldepth_workloads.WORKLOADS}
    bad = []
    for r in meta:
        for text in gold_texts(r):
            s = fulldepth.score(r, text)
            if not s["correct"]:
                bad.append(dict(seq_id=r["seq_id"], text=text, score=s))
    c["gold_scored"] = 2 * len(meta)
    c["gold_all_correct"] = not bad
    c["gold_failures"] = bad[:10]
    wm = read_json(os.path.join(d, "workload_manifest.json"))
    ref_dir = os.path.join(DATA_WL, REF_16K[cfg["model"]])
    ref_wm = read_json(os.path.join(ref_dir, "workload_manifest.json"))
    c["filler"] = wm["filler"]
    c["filler_text_sha256_ok"] = wm["filler"]["text_sha256"] == FILLER_TEXT_SHA256
    c["filler_used_token_count_ok"] = wm["filler"]["used_token_count"] == 3 * cfg["seq_len"]
    c["builder_source_sha256_ok"] = wm["source_sha256"] == WORKLOADS_SHA256
    c["tokenizer_class"] = wm["tokenizer_class"]
    c["tokenizer_class_as_16k"] = wm["tokenizer_class"] == ref_wm["tokenizer_class"]
    mm_file = sha256_file(os.path.join(d, "model_manifest.json"))
    c["model_manifest_sha256"] = mm_file
    c["model_manifest_byte_identical_to_16k"] = mm_file == sha256_file(os.path.join(ref_dir, "model_manifest.json"))
    names, apparent, disk_kib = dir_sizes(d)
    expected = sorted({"meta.json", "workload_manifest.json", "model_manifest.json"}
                      | {f"{w}_{i}.npy" for w in fulldepth_workloads.WORKLOADS for i in range(cfg["n"])})
    c["file_set_exact"] = names == expected
    c["extra_files"] = sorted(set(names) - set(expected))
    res["files"] = len(names)
    res["bytes_apparent"] = apparent
    res["disk_kib"] = disk_kib
    q = [r["question_start"] for r in meta]
    res["question_start_range"] = [min(q), max(q)]
    fwe_gap = [r["top3_boundary_gap"] for r in meta if r["workload"] == "fwe"]
    res["fwe_top3_boundary_gap_min"] = min(fwe_gap)
    res["fwe_sampling_attempts_max"] = max(r["sampling_attempt"] for r in meta if r["workload"] == "fwe")
    res["workload_manifest_sha256"] = sha256_file(os.path.join(d, "workload_manifest.json"))
    res["meta_sha256"] = sha256_file(os.path.join(d, "meta.json"))
    must = ["validate_manifest", "read_model_manifest", "all_lengths_equal_seq_len",
            "seq_len_plus_32_le_mpe", "seq_len_plus_max_new_le_mpe", "items_per_task_ok",
            "gold_all_correct", "filler_text_sha256_ok", "filler_used_token_count_ok",
            "builder_source_sha256_ok", "tokenizer_class_as_16k",
            "model_manifest_byte_identical_to_16k", "file_set_exact"]
    res["failed"] = [k for k in must if c.get(k) is not True]
    res["verdict"] = "PASS" if not res["failed"] else "FAIL"
    return res


def run_checks(wl_root, runs, table):
    cfgs = all_runs(table)
    checkbase = tempfile.mkdtemp(prefix="longctx_check_")
    os.symlink(os.path.abspath(wl_root), os.path.join(checkbase, "wl"))
    try:
        out = {}
        for run in runs:
            try:
                out[run] = check_run(wl_root, run, dict(cfgs[run]), table["seed"], checkbase)
            except Exception as exc:  # noqa: BLE001
                out[run] = dict(run=run, verdict="FAIL", error=f"{type(exc).__name__}: {exc}")
            print(f"[check] {run}: {out[run]['verdict']}"
                  + (f" failed={out[run].get('failed') or out[run].get('error')}"
                     if out[run]["verdict"] != "PASS" else
                     f" ({out[run]['bytes_apparent']:,} B, {out[run]['files']} files)"), flush=True)
    finally:
        shutil.rmtree(checkbase, ignore_errors=True)
    return out


def cmd_check(args):
    table = load_table()
    register(table)
    runs = select_runs(table, args.runs)
    out = run_checks(args.wl_root, runs, table)
    ok = all(r["verdict"] == "PASS" for r in out.values())
    wl_root = os.path.abspath(args.wl_root)
    write_json(args.report, dict(check="S16 acceptance b-d", versions=versions(),
                                 wl_root=os.path.relpath(wl_root, REPO) if inside_repo(wl_root) else wl_root,
                                 verdict="PASS" if ok else "FAIL", runs=out))
    return 0 if ok else 1


# ----------------------------------------------------------------------------- publish
def same_tree(a, b):
    na, nb = sorted(os.listdir(a)), sorted(os.listdir(b))
    return na == nb and all(sha256_file(os.path.join(a, n)) == sha256_file(os.path.join(b, n)) for n in na)


def cmd_publish(args):
    table = load_table()
    register(table)
    control = read_json(args.control_report)
    if control.get("verdict") != "PASS":
        raise SystemExit("16K control did not PASS; the new inputs must not be used (S16 acceptance a)")
    base = os.path.abspath(args.base)
    runs = select_runs(table, args.runs)
    pre = run_checks(os.path.join(base, "wl"), runs, table)
    if any(r["verdict"] != "PASS" for r in pre.values()):
        raise SystemExit("scratch copy failed the checks; nothing published")
    for run in runs:
        src, dst = os.path.join(base, "wl", run), os.path.join(DATA_WL, run)
        if os.path.exists(dst):
            if same_tree(src, dst):
                print(f"[publish] {run}: identical copy already in data/wl, left alone")
                continue
            raise SystemExit(f"{dst} exists and differs; refusing to overwrite")
        tmp = os.path.join(DATA_WL, f".{run}.publishing-{os.getpid()}")
        try:
            shutil.copytree(src, tmp)
            if not same_tree(src, tmp):
                raise SystemExit(f"{run}: copy verification failed")
            os.replace(tmp, dst)
        finally:
            if os.path.exists(tmp):
                shutil.rmtree(tmp)
        print(f"[publish] {run}: {src} -> data/wl/{run}", flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--base", required=True)
    b.add_argument("--runs", nargs="*")
    b.add_argument("--control", action="store_true", help="build the 16K control runs")
    b.add_argument("--local-files-only", action="store_true")
    c = sub.add_parser("control")
    c.add_argument("--base", required=True)
    c.add_argument("--report", required=True)
    k = sub.add_parser("check")
    k.add_argument("--wl-root", required=True)
    k.add_argument("--report", required=True)
    k.add_argument("--runs", nargs="*")
    p = sub.add_parser("publish")
    p.add_argument("--base", required=True)
    p.add_argument("--control-report", required=True)
    p.add_argument("--runs", nargs="*")
    args = ap.parse_args()
    return {"build": cmd_build, "control": cmd_control, "check": cmd_check, "publish": cmd_publish}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
