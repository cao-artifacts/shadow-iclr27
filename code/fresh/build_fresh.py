#!/usr/bin/env python3
"""Build the frozen *fresh* end-to-end inputs of the S56 confirmation (round-1 plan step S49).

Fresh = not used for the mechanism discovery or the selector design: new synthetic items (new seed),
LongBench HotpotQA/2WikiMQA records that data/wl never used, and a new task family, tokenized for
every model of the S18 preregistration (docs/research_notes/17a_e2e_preregistration.md, sec. 6).

The archived builders are imported, never edited (their sha256 are checked at start-up):
  * NIAH / FWE / VT: fulldepth_workloads.build_synthetic, unchanged, with seed 20260925 (17a 6.2;
    data/wl used 20260726) and the same filler books (Gutenberg 1399/996/28054, read from
    data/sources/books, never downloaded: the Gutenberg copy of #28054 changed since the archive).
  * HotpotQA / 2WikiMQA: the rule of fulldepth.build_longbench (LB_PROMPT, >= LB_MIN_TOKENS prompt
    tokens, middle truncation to seq_len - LB_HEADROOM - BOS, BOS prepended) re-implemented in
    `lb_tokens` because build_longbench stops at LB_N = 40 and cannot exclude records; `control`
    proves that the re-implementation reproduces data/wl/fd_*_16k byte for byte.  Records whose `_id`
    is in the union of `lb_id` over data/wl/*/meta_lb.json are excluded; all remaining eligible
    records are taken in file order.
  * New task family (17a 6.4, ordered candidates): LongBench trec and passage_retrieval_en, same
    eligibility and truncation rule, LongBench prompt templates (code/fresh/fresh_tasks.py).

Zero overlap with data/wl (every data/wl/*/meta.json and meta_lb.json at build time):
  * NIAH: conflict if any of the 8 needle values occurs among the needle values of data/wl;
  * VT:   conflict if any of the 12 chain values occurs among the VT values of data/wl, or the
          target variable name occurs among the VT variable names of data/wl;
  * FWE:  conflict if the gold top-3 word set equals the top-3 set of a data/wl FWE item (the 40-word
          vocabulary of an item is drawn from a 97-word pool, so word pools always overlap);
  * LongBench: `_id` disjoint by construction, and the question text is checked as well;
  * tokens: no fresh input has the token sha256 of a data/wl input of a model with the same
    tokenizer.json.
  A conflicting synthetic item stays on disk (build_synthetic's manifest covers every index) but is
  left out of the item order; the next index takes its place (17a 6.2).

Roles: Mistral (and its fallback) use the first 20 fresh items of each old task family as exact
pilot (never in their confirmation set); the new family uses one shared set of 20 pilot records, the
first records in file order that are eligible for all three primary models, excluded from every
confirmation set (17a 6.2).  S56 takes the first n items of each `confirm` order; n comes from the
17a 6.3 allocation rule, instantiated in the S56 addendum.

Subcommands (from the repository root, after `source code/env.sh`, with the pinned tokenizer stack
transformers 4.57.6 / tokenizers 0.22.2 / huggingface-hub 0.36.2; HF_HOME may point to scratch):
  control   --base DIR --report FILE     rebuild data/wl/fd_{llama3b,qwen8b}_16k (synthetic with the
                                          dev seed through build_synthetic; LongBench through
                                          lb_tokens without exclusion, cap 40) and compare bytes.
  build     --base DIR [--runs R ...]    build DIR/wl/<run> (DIR outside the repository).
  finalize  --base DIR                   zero-overlap checks, roles, DIR/wl/MANIFEST.json + SHA256SUMS.
  check     --wl-root DIR --report FILE  acceptance checks of a built or published tree.
  publish   --base DIR --report FILE     copy DIR/wl/* to data/wl_fresh/ (only if `check` passes;
                                          refuses to overwrite different files), then re-verify.
  select    --wl-root DIR --run R --task T [--role confirm|pilot] [--n N]   print seq_ids.
  view      --wl-root DIR --run R --alloc JSON --out DIR2 [--role confirm|pilot]
            materialize DIR2/wl/<R>_<role>/ with exactly the selected items (copies + filtered meta),
            readable by fd_anchor_run_r3.load_inputs (plus meta_newtask.json, see fresh_tasks).
Exit status 0 = PASS.
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import hashlib
import json
import os
import platform
import shutil
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
FD_CODE = os.path.join(REPO, "code", "main_campaign", "code")
HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (FD_CODE, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402

import fulldepth  # noqa: E402
import fulldepth_workloads  # noqa: E402
import fresh_tasks  # noqa: E402

RUNS_JSON = os.path.join(HERE, "fresh_runs.json")
DATA_WL = os.path.join(REPO, "data", "wl")
DATA_FRESH = os.path.join(REPO, "data", "wl_fresh")
BOOKS = os.path.join(REPO, "data", "sources", "books")
LB_DIR = os.path.join(REPO, "data", "sources", "longbench")
LB_FRESH_DIR = os.path.join(REPO, "data", "sources", "longbench_fresh")
SOURCES_JSON = os.path.join(REPO, "data", "sources", "sources.json")
SOURCES_FRESH_JSON = os.path.join(REPO, "data", "sources", "sources_fresh.json")
NOTE_17A = os.path.join(REPO, "docs", "research_notes", "17a_e2e_preregistration.md")

# docs/provenance/code_versions.md; the builders must stay byte-identical (S49 acceptance (5))
PINNED_CODE = {
    "fulldepth.py": "2e52f0f13ea7a893353c6d15f7f6c9d07edffa31c5a6ced7e5da99d2178a0992",
    "fulldepth_workloads.py": "668644d4ca3f1250d53030874aa9e5c98a6f0121f516ab0c02c87b0e9b5fbd48",
    "fulldepth_models.py": "dabbc95111c2f3c9c906734d14f5c2517083d2aaf1981dcd8d6b7cdfdbb37be7",
    "fulldepth_stats.py": "2a160b9c2f08ebc8fd838eb733bc388c15788d074c2770842598dd0277d45c37",
    "workloads.py": "27323b5e800cb99a9eaf1f80e90c63534fb2e4e17e20d0d4716c4e4d5489aca2",
}
FILLER_TEXT_SHA256 = "00b36877ea8a3f0d813ea737a019a4122a9d5456b6982b02290ff14e0a295aad"
REG_17A_SHA256 = "d88a35f2625bcd12660ca00458e139fdfcc8355b78773daf2d5da1e609fed180"
OLD_TASKS = ("niah", "fwe", "vt", "lb_hotpotqa", "lb_2wikimqa")
SYN_TASKS = ("niah", "fwe", "vt")
LB_TASKS = {"lb_hotpotqa": "hotpotqa", "lb_2wikimqa": "2wikimqa"}
DEV_16K = {"unsloth/Llama-3.2-3B": "fd_llama3b_16k", "Qwen/Qwen3-8B-Base": "fd_qwen8b_16k"}
MANIFEST = "MANIFEST.json"
SUMS = "SHA256SUMS"


# ----------------------------------------------------------------------------- small helpers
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
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, sort_keys=True, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, path)


def now():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def token_sha(ids):
    return fulldepth_workloads._token_sha(ids)


def runs_config():
    return read_json(RUNS_JSON)


def check_code_versions():
    out = {}
    for name, want in PINNED_CODE.items():
        got = sha256_file(os.path.join(FD_CODE, name))
        out[name] = dict(sha256=got, expected=want, ok=got == want)
    return out


def require_code_versions():
    bad = [k for k, v in check_code_versions().items() if not v["ok"]]
    if bad:
        sys.exit(f"archived builder files changed: {bad}")


def check_sources():
    """Verify every input file against sources.json / sources_fresh.json; return {relpath: sha}."""
    src = read_json(SOURCES_JSON)
    out = {}
    for rel, want in src["files"].items():
        got = sha256_file(os.path.join(REPO, "data", "sources", rel))
        if got != want:
            sys.exit(f"source file changed: {rel}")
        out["data/sources/" + rel] = got
    fresh = read_json(SOURCES_FRESH_JSON)
    for rel, entry in fresh["files"].items():
        got = sha256_file(os.path.join(REPO, "data", "sources", rel))
        if got != entry["sha256"]:
            sys.exit(f"fresh source file changed: {rel}")
        out["data/sources/" + rel] = got
    return out


def environment():
    import tokenizers
    import transformers
    import huggingface_hub
    return dict(python=platform.python_version(), transformers=transformers.__version__,
                tokenizers=tokenizers.__version__, huggingface_hub=huggingface_hub.__version__,
                numpy=np.__version__)


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def model_and_tokenizer(model, revision, local_files_only):
    import fulldepth_models
    manifest = fulldepth_models.create_manifest(model, revision, None, local_files_only=local_files_only)
    tok = fulldepth_models.load_tokenizer(manifest)
    return manifest, tok


def make_books_base(base):
    """base/books -> data/sources/books (checked); build_synthetic never downloads a book then."""
    os.makedirs(base, exist_ok=True)
    link = os.path.join(base, "books")
    if os.path.islink(link):
        if os.path.realpath(link) != os.path.realpath(BOOKS):
            sys.exit(f"{link} points elsewhere")
    elif os.path.exists(link):
        sys.exit(f"{link} exists and is not the books symlink")
    else:
        os.symlink(BOOKS, link)
    return link


# ----------------------------------------------------------------------------- LongBench rule
def lb_tokens(tok, prompt, seq_len, want_offsets=False):
    """The fulldepth.build_longbench rule for one prompt.

    Returns None when the prompt has fewer than LB_MIN_TOKENS tokens (not eligible), else a dict with
    the final ids (BOS + possibly middle-truncated prompt), the untruncated length and the kept
    ranges of the untruncated token sequence."""
    enc = tok(prompt, add_special_tokens=False, return_offsets_mapping=want_offsets)
    ids = list(enc["input_ids"])
    n_raw = len(ids)
    if n_raw < fulldepth.LB_MIN_TOKENS:
        return None
    bos = int(tok.bos_token_id is not None)
    max_len = seq_len - fulldepth.LB_HEADROOM - bos
    if max_len < fulldepth.LB_MIN_TOKENS:
        raise ValueError("seq_len too short for the LongBench rule")
    trunc = n_raw > max_len
    if trunc:
        half = max_len // 2
        keep = [(0, half), (n_raw - (max_len - half), n_raw)]
        ids = ids[:half] + ids[-(max_len - half):]
    else:
        keep = [(0, n_raw)]
    if bos:
        ids = [tok.bos_token_id] + ids
    out = dict(ids=ids, n_raw=n_raw, truncated=bool(trunc), keep=keep)
    if want_offsets:
        out["offsets"] = list(enc["offset_mapping"])
    return out


def span_kept(offsets, keep, a, b):
    """Is the character span [a, b) of the prompt entirely inside the kept token ranges?"""
    toks = [i for i, (s, e) in enumerate(offsets) if e > a and s < b]
    if not toks:
        return False
    return any(lo <= toks[0] and toks[-1] < hi for lo, hi in keep)


def gold_paragraph_span(prompt_template, record):
    """Character span of the gold paragraph ("Paragraph k: ...") inside the formatted prompt."""
    import re
    context = record["context"]
    k = re.findall(r"Paragraph (\d+)", record["answers"][0])[0]
    heads = [(m.start(), m.group(1)) for m in re.finditer(r"Paragraph (\d+):", context)]
    starts = [s for s, num in heads if num == k]
    if len(starts) != 1:
        raise ValueError("gold paragraph header not unique")
    a = starts[0]
    later = [s for s, _ in heads if s > a]
    b = later[0] if later else len(context)
    offset = prompt_template.index("{context}")
    return offset + a, offset + b


def build_lb_family(tok, records, workload, template, seq_len, model_name, source_sha, out_dir,
                    seq_prefix, exclude=frozenset(), cap=None, extras=True):
    """Apply the LongBench rule to `records` in file order; save <seq_prefix>_<j>.npy; return meta rows.

    With extras=False, cap=40, exclude=empty, workload='lb_<ds>' and seq_prefix='lb_<ds>' the rows and
    files are those of fulldepth.build_longbench (checked by `control`)."""
    meta = []
    n = 0
    for file_index, r in enumerate(records):
        if r.get("_id") in exclude:
            continue
        prompt = template.format(context=r["context"], input=r["input"])
        need_offsets = extras and workload == "passage_retrieval_en"
        item = lb_tokens(tok, prompt, seq_len, want_offsets=need_offsets)
        if item is None:
            continue
        sid = f"{seq_prefix}_{n}"
        np.save(os.path.join(out_dir, sid + ".npy"), np.asarray(item["ids"], dtype=np.int64))
        row = dict(seq_id=sid, workload=workload, answers=r["answers"], N=len(item["ids"]),
                   lb_id=r.get("_id"), length_words=r.get("length"),
                   source_dataset_sha256=source_sha, truncated=bool(item["truncated"]),
                   seq_len=seq_len, model=model_name)
        if extras:
            row.update(file_index=file_index, n_prompt_tokens=item["n_raw"],
                       input_sha256=token_sha(item["ids"]))
            if workload in fresh_tasks.NEW_TASKS:
                row["all_classes"] = r.get("all_classes")
            if workload == "passage_retrieval_en":
                a, b = gold_paragraph_span(template, r)
                row["gold_paragraph_intact"] = bool(span_kept(item["offsets"], item["keep"], a, b))
        meta.append(row)
        n += 1
        if cap is not None and n >= cap:
            break
    return meta


def write_lb_manifest(wl_dir, meta_name, manifest_name, meta, model_name, seq_len, model_manifest):
    """Same files as fulldepth.stage_build: meta written with json.dump(indent=1); the source manifest
    through fulldepth._save_json (so fulldepth.validate_longbench accepts meta_lb.json)."""
    meta_path = os.path.join(wl_dir, meta_name)
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=1)
    fulldepth._save_json(os.path.join(wl_dir, manifest_name), dict(
        model=model_name, seq_len=seq_len,
        model_manifest_sha256=fulldepth._object_sha256(model_manifest),
        meta_sha256=fulldepth._file_sha256(meta_path),
        input_sha256={m["seq_id"]: fulldepth._file_sha256(os.path.join(wl_dir, m["seq_id"] + ".npy"))
                      for m in meta}))


def lb_used_ids():
    used = {}
    for path in sorted(glob.glob(os.path.join(DATA_WL, "*", "meta_lb.json"))):
        for row in read_json(path):
            used.setdefault(row["workload"], set()).add(row["lb_id"])
    return used


# ----------------------------------------------------------------------------- control
def cmd_control(a):
    """Rebuild the two archived 16K runs with this environment and compare with data/wl."""
    require_code_versions()
    check_sources()
    base = os.path.abspath(a.base)
    if base.startswith(REPO + os.sep):
        sys.exit("--base must be outside the repository")
    books = make_books_base(base)
    report = dict(step="S49", kind="control", created_utc=now(), environment=environment(), runs={})
    ok_all = True
    for model, run in DEV_16K.items():
        ref = os.path.join(DATA_WL, run)
        ref_model_manifest = read_json(os.path.join(ref, "model_manifest.json"))
        manifest, tok = model_and_tokenizer(model, ref_model_manifest["model_revision"], a.local_files_only)
        entry = dict(model_manifest_equal=manifest == ref_model_manifest)
        # synthetic, unchanged builder, dev seed
        out = os.path.join(base, "control", run)
        if os.path.exists(out):
            shutil.rmtree(out)
        fulldepth_workloads.build_synthetic(model, 16384, out, books, seed=fulldepth.SEED, n=40, tokenizer=tok)
        ref_wm = read_json(os.path.join(ref, "workload_manifest.json"))
        new_wm = read_json(os.path.join(out, "workload_manifest.json"))
        same = [k for k, v in ref_wm["files"].items() if new_wm["files"].get(k) == v
                and sha256_file(os.path.join(ref, k)) == v]
        entry["synthetic_files_equal"] = len(same)
        entry["synthetic_files_total"] = len(ref_wm["files"])
        entry["filler_equal"] = new_wm["filler"] == ref_wm["filler"]
        # LongBench rule, re-implemented, no exclusion, cap 40
        lb_out = os.path.join(base, "control", run + "_lb")
        if os.path.exists(lb_out):
            shutil.rmtree(lb_out)
        os.makedirs(lb_out)
        meta = []
        for wl, ds in LB_TASKS.items():
            src = os.path.join(LB_DIR, ds + ".jsonl")
            meta += build_lb_family(tok, load_jsonl(src), wl, fulldepth.LB_PROMPT, 16384, model,
                                    fulldepth._file_sha256(src), lb_out, wl, cap=fulldepth.LB_N, extras=False)
        with open(os.path.join(lb_out, "meta_lb.json"), "w") as f:
            json.dump(meta, f, indent=1)
        ref_lb = read_json(os.path.join(ref, "longbench_manifest.json"))
        lb_same = sum(1 for sid, digest in ref_lb["input_sha256"].items()
                      if os.path.exists(os.path.join(lb_out, sid + ".npy"))
                      and sha256_file(os.path.join(lb_out, sid + ".npy")) == digest)
        entry["lb_npy_equal"] = lb_same
        entry["lb_npy_total"] = len(ref_lb["input_sha256"])
        entry["lb_meta_bytes_equal"] = (sha256_file(os.path.join(lb_out, "meta_lb.json"))
                                        == sha256_file(os.path.join(ref, "meta_lb.json")))
        entry["pass"] = (entry["model_manifest_equal"] and entry["filler_equal"]
                         and entry["synthetic_files_equal"] == entry["synthetic_files_total"]
                         and entry["lb_npy_equal"] == entry["lb_npy_total"] and entry["lb_meta_bytes_equal"])
        ok_all &= entry["pass"]
        report["runs"][run] = entry
        print(run, json.dumps(entry), flush=True)
    report["pass"] = bool(ok_all)
    write_json(a.report, report)
    return 0 if ok_all else 1


# ----------------------------------------------------------------------------- build
def cmd_build(a):
    require_code_versions()
    sources = check_sources()
    cfg = runs_config()
    base = os.path.abspath(a.base)
    if base.startswith(REPO + os.sep):
        sys.exit("--base must be outside the repository")
    books = make_books_base(base)
    runs = a.runs or list(cfg["runs"])
    used = lb_used_ids()
    fresh_src = read_json(SOURCES_FRESH_JSON)["files"]
    for run in runs:
        rc = cfg["runs"][run]
        wl_dir = os.path.join(base, "wl", run)
        if os.path.exists(wl_dir):
            sys.exit(f"{wl_dir} exists; use a new --base")
        t0 = dt.datetime.now(dt.timezone.utc)
        manifest, tok = model_and_tokenizer(rc["model"], rc["revision"], a.local_files_only)
        # (1) synthetic: the unchanged builder, new seed
        fulldepth_workloads.build_synthetic(rc["model"], cfg["seq_len"], wl_dir, books, seed=cfg["seed"],
                                            n=rc["n_synthetic"], tokenizer=tok)
        fulldepth._save_json(os.path.join(wl_dir, "model_manifest.json"), manifest)
        wm_path = os.path.join(wl_dir, "workload_manifest.json")
        wm = fulldepth._read_json(wm_path)
        if wm["filler"]["text_sha256"] != FILLER_TEXT_SHA256:
            sys.exit("filler text differs from the one of data/wl")
        wm["model_manifest_sha256"] = fulldepth._object_sha256(manifest)      # as fulldepth.stage_build
        fulldepth._save_json(wm_path, wm)
        # (2) LongBench HotpotQA / 2WikiMQA: fresh records, all eligible, file order
        meta_lb = []
        for wl, ds in LB_TASKS.items():
            src = os.path.join(LB_DIR, ds + ".jsonl")
            meta_lb += build_lb_family(tok, load_jsonl(src), wl, fulldepth.LB_PROMPT, cfg["seq_len"],
                                       rc["model"], fulldepth._file_sha256(src), wl_dir, wl,
                                       exclude=frozenset(used.get(wl, set())))
        write_lb_manifest(wl_dir, "meta_lb.json", "longbench_manifest.json", meta_lb, rc["model"],
                          cfg["seq_len"], manifest)
        # (3) new task family candidates
        meta_nt = []
        for task in fresh_tasks.NEW_TASKS:
            rel = f"longbench_fresh/{task}.jsonl"
            src = os.path.join(REPO, "data", "sources", rel)
            if fresh_src[rel]["sha256"] != sha256_file(src):
                sys.exit(f"{rel} changed")
            meta_nt += build_lb_family(tok, load_jsonl(src), task, fresh_tasks.PROMPTS[task], cfg["seq_len"],
                                       rc["model"], fulldepth._file_sha256(src), wl_dir, task)
        write_lb_manifest(wl_dir, fresh_tasks.META_FILE, "newtask_manifest.json", meta_nt, rc["model"],
                          cfg["seq_len"], manifest)
        log = dict(run=run, model=rc["model"], revision=rc["revision"], started_utc=t0.strftime("%Y-%m-%dT%H:%M:%SZ"),
                   finished_utc=now(), seconds=(dt.datetime.now(dt.timezone.utc) - t0).total_seconds(),
                   environment=environment(), sources=sources,
                   builder_sha256=dict(build_fresh=sha256_file(__file__),
                                       fresh_tasks=sha256_file(os.path.join(HERE, "fresh_tasks.py")),
                                       fresh_runs=sha256_file(RUNS_JSON)),
                   counts=dict(synthetic=3 * rc["n_synthetic"], longbench=len(meta_lb), newtask=len(meta_nt)))
        write_json(os.path.join(base, "logs", f"build_{run}.json"), log)
        print(json.dumps(log["counts"]), run, f"{log['seconds']:.0f}s", flush=True)
    return 0


# ----------------------------------------------------------------------------- dev reference
def dev_reference():
    rows = []
    runs = []
    for path in sorted(glob.glob(os.path.join(DATA_WL, "*", "meta.json"))):
        runs.append(os.path.basename(os.path.dirname(path)))
        rows += read_json(path)
    ref = dict(runs=runs, n_rows=len(rows),
               niah_values={int(v) for r in rows if r["workload"] == "niah" for v in r["needles"].values()},
               vt_values={int(v) for r in rows if r["workload"] == "vt"
                          for v in r["definitions"].values() if isinstance(v, int)},
               vt_names={k for r in rows if r["workload"] == "vt" for k in r["definitions"]},
               fwe_top3={frozenset(r["top3"]) for r in rows if r["workload"] == "fwe"},
               fwe_top3_list=[set(r["top3"]) for r in rows if r["workload"] == "fwe"])
    used = lb_used_ids()
    ref["lb_ids"] = set().union(*used.values()) if used else set()
    questions = set()
    for wl, ds in LB_TASKS.items():
        for r in load_jsonl(os.path.join(LB_DIR, ds + ".jsonl")):
            if r["_id"] in used.get(wl, set()):
                questions.add(r["input"])
    ref["lb_questions"] = questions
    return ref


def synthetic_conflict(row, ref):
    wl = row["workload"]
    if wl == "niah":
        hit = sorted({int(v) for v in row["needles"].values()} & ref["niah_values"])
        return f"needle value(s) {hit} occur in data/wl" if hit else None
    if wl == "vt":
        vals = sorted({int(v) for v in row["definitions"].values() if isinstance(v, int)} & ref["vt_values"])
        reasons = []
        if vals:
            reasons.append(f"VT value(s) {vals} occur in data/wl")
        if row["var"] in ref["vt_names"]:
            reasons.append(f"target variable {row['var']} occurs in data/wl")
        return "; ".join(reasons) or None
    if wl == "fwe":
        return "top-3 set equals a data/wl FWE answer" if frozenset(row["top3"]) in ref["fwe_top3"] else None
    raise ValueError(wl)


def dev_token_shas(tokenizer_json_sha):
    """Token sha256 of every data/wl input of a model with the same tokenizer.json."""
    out, runs = set(), []
    for d in sorted(glob.glob(os.path.join(DATA_WL, "*"))):
        mm = os.path.join(d, "model_manifest.json")
        if not os.path.isfile(mm):
            continue
        if read_json(mm)["tokenizer_files_sha256"].get("tokenizer.json") != tokenizer_json_sha:
            continue
        runs.append(os.path.basename(d))
        for p in glob.glob(os.path.join(d, "*.npy")):
            out.add(token_sha(np.load(p, allow_pickle=False)))
    return out, runs


def all_meta(wl_dir):
    return fresh_tasks.load_meta_fresh(wl_dir)


# ----------------------------------------------------------------------------- finalize
def cmd_finalize(a):
    require_code_versions()
    sources = check_sources()
    cfg = runs_config()
    root = os.path.join(os.path.abspath(a.base), "wl")
    ref = dev_reference()
    pilot_n = cfg["pilot_n"]
    runs = {}
    # shared pilot of the new family: first records (file order) eligible for all primary models
    new_pilot = {}
    for task in fresh_tasks.NEW_TASKS:
        elig = []
        for run in cfg["primary_models_for_shared_pilot"]:
            rows = [r for r in all_meta(os.path.join(root, run)) if r["workload"] == task]
            elig.append({r["lb_id"]: r["file_index"] for r in rows})
        common = sorted(set.intersection(*[set(e) for e in elig]), key=lambda i: elig[0][i])
        new_pilot[task] = dict(lb_ids=common[:pilot_n], file_indices=[elig[0][i] for i in common[:pilot_n]],
                               n_eligible_all_primary=len(common))
    for run, rc in cfg["runs"].items():
        wl_dir = os.path.join(root, run)
        meta = all_meta(wl_dir)
        mm = read_json(os.path.join(wl_dir, "model_manifest.json"))
        tok_sha = mm["tokenizer_files_sha256"]["tokenizer.json"]
        dev_shas, dev_runs = dev_token_shas(tok_sha)
        by_task = {}
        for r in meta:
            by_task.setdefault(r["workload"], []).append(r)
        tasks = {}
        for task, rows in by_task.items():
            rows = sorted(rows, key=lambda r: int(r["seq_id"].rsplit("_", 1)[1]))
            conflicts, order = [], []
            for r in rows:
                reasons = []
                if task in SYN_TASKS:
                    c = synthetic_conflict(r, ref)
                    if c:
                        reasons.append(c)
                else:
                    if r["lb_id"] in ref["lb_ids"]:
                        reasons.append("lb_id used by data/wl")
                ids = np.load(os.path.join(wl_dir, r["seq_id"] + ".npy"), allow_pickle=False)
                if token_sha(ids) in dev_shas:
                    reasons.append("token sha256 equals a data/wl input (same tokenizer)")
                if reasons:
                    conflicts.append(dict(seq_id=r["seq_id"], reasons=reasons))
                else:
                    order.append(r["seq_id"])
            if task in fresh_tasks.NEW_TASKS:
                lb2sid = {r["lb_id"]: r["seq_id"] for r in rows}
                missing = [i for i in new_pilot[task]["lb_ids"] if i not in lb2sid]
                if missing:
                    sys.exit(f"{run}: shared pilot records not eligible: {missing}")
                pilot = [lb2sid[i] for i in new_pilot[task]["lb_ids"]]
            elif rc["old_family_pilot"]:
                pilot = order[:pilot_n]
            else:
                pilot = []
            confirm = [s for s in order if s not in set(pilot)]
            tasks[task] = dict(n_built=len(rows), n_conflicts=len(conflicts), conflicts=conflicts,
                               order=order, pilot=pilot, confirm=confirm, n_confirm=len(confirm))
        files = {}
        for name in sorted(os.listdir(wl_dir)):
            files[name] = sha256_file(os.path.join(wl_dir, name))
        runs[run] = dict(model=rc["model"], revision=rc["revision"], role=rc["role"],
                         tokenizer_json_sha256=tok_sha, model_manifest_sha256=files["model_manifest.json"],
                         dev_runs_same_tokenizer=dev_runs, n_synthetic_per_task=rc["n_synthetic"],
                         n_files=len(files), bytes=sum(os.path.getsize(os.path.join(wl_dir, n)) for n in files),
                         files=files, tasks=tasks)
    manifest = dict(
        schema="wl-fresh-v1", step="S49", created_utc=now(),
        authority="S18 preregistration 17a sec. 6.2-6.4 (sha256 %s), confirmed by the author delegation of 2026-09-25"
                  % REG_17A_SHA256,
        params=dict(seq_len=cfg["seq_len"], seed=cfg["seed"], dev_seed=cfg["dev_seed"],
                    filler_book_ids=cfg["filler_book_ids"], filler_text_sha256=FILLER_TEXT_SHA256,
                    lb_rule=dict(prompt="fulldepth.LB_PROMPT (old) / fresh_tasks.PROMPTS (new)",
                                 min_tokens=fulldepth.LB_MIN_TOKENS, headroom=fulldepth.LB_HEADROOM,
                                 truncation="middle, to seq_len - headroom - BOS; BOS prepended"),
                    pilot_n=pilot_n, new_family_candidates=cfg["new_family_candidates"]),
        builder=dict(**{k: v["sha256"] for k, v in check_code_versions().items()},
                     **{"build_fresh.py": sha256_file(__file__),
                        "fresh_tasks.py": sha256_file(os.path.join(HERE, "fresh_tasks.py")),
                        "fresh_runs.json": sha256_file(RUNS_JSON)}),
        environment=environment(), sources=sources,
        dev_reference=dict(runs=ref["runs"], n_synthetic_rows=ref["n_rows"],
                           n_niah_values=len(ref["niah_values"]), n_vt_values=len(ref["vt_values"]),
                           n_vt_names=len(ref["vt_names"]), n_fwe_top3_sets=len(ref["fwe_top3"]),
                           n_lb_ids=len(ref["lb_ids"]), n_lb_questions=len(ref["lb_questions"])),
        zero_overlap_rules=dict(
            niah="conflict if any of the 8 needle values occurs among the needle values of data/wl/*/meta.json",
            vt="conflict if any of the 12 chain values occurs among the VT values of data/wl, or the target "
               "variable name occurs among the VT variable names of data/wl",
            fwe="conflict if the gold top-3 set equals the top-3 set of a data/wl FWE item",
            longbench="records whose _id is in the union of lb_id over data/wl/*/meta_lb.json are not built; "
                      "the question text is checked against those records as well",
            tokens="no used input has the token sha256 of a data/wl input of a model with the same tokenizer.json",
            conflicting_items="stay on disk, excluded from `order`; the next index takes their place (17a 6.2)"),
        roles=dict(order="eligible, non-conflicting items in index (synthetic) or file (LongBench) order",
                   pilot="new-model runs: first %d of `order` per old task; all runs: the shared new-family pilot"
                         % pilot_n,
                   confirm="`order` minus `pilot`; S56 takes the first n (n from the 17a 6.3 rule, S56 addendum)"),
        new_family_pilot=new_pilot, runs=runs)
    # question-text check for LongBench (recorded; a hit would have to be excluded)
    hits = {}
    for run in runs:
        for wl, ds in LB_TASKS.items():
            recs = {r["_id"]: r for r in load_jsonl(os.path.join(LB_DIR, ds + ".jsonl"))}
            meta = [r for r in all_meta(os.path.join(root, run)) if r["workload"] == wl]
            h = [r["seq_id"] for r in meta if recs[r["lb_id"]]["input"] in ref["lb_questions"]]
            if h:
                hits.setdefault(run, {})[wl] = h
    if hits:
        sys.exit(f"fresh LongBench records repeat a data/wl question: {hits}")
    manifest["lb_question_text_overlap"] = 0
    write_json(os.path.join(root, MANIFEST), manifest)
    lines = []
    for run in sorted(runs):
        for name, digest in sorted(runs[run]["files"].items()):
            lines.append(f"{digest}  {run}/{name}")
    with open(os.path.join(root, SUMS), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("manifest", sha256_file(os.path.join(root, MANIFEST)))
    for run, e in runs.items():
        print(run, {t: (v["n_built"], v["n_conflicts"], len(v["pilot"]), v["n_confirm"]) for t, v in e["tasks"].items()})
    return 0


# ----------------------------------------------------------------------------- allocation (17a 6.3)
def allocation(manifest, new_family="trec", mistral_vt_main=False, new_family_in=True):
    """Instantiate the 17a 6.3 allocation rule on the actual confirm counts (informative; the S56 addendum
    fixes the final n after the pilots).  Returns {run: {task: n}} plus feasibility flags."""
    cfg = runs_config()
    out = {}
    for run, rc in cfg["runs"].items():
        avail = {t: v["n_confirm"] for t, v in manifest["runs"][run]["tasks"].items()}
        total = rc["n_total_s56"]
        n = {"vt": 10}
        if rc["role"] == "dev_model":
            n["lb_hotpotqa"] = min(avail["lb_hotpotqa"], 200)
            n["lb_2wikimqa"] = min(avail["lb_2wikimqa"], 200)
            if new_family_in:
                n[new_family] = min(avail[new_family], 180)
            rem = total - sum(n.values())
            n["niah"] = rem // 2
            n["fwe"] = rem - n["niah"]
        else:
            main = ["niah", "fwe", "lb_hotpotqa", "lb_2wikimqa"] + ([new_family] if new_family_in else [])
            if mistral_vt_main:
                main.append("vt")
                n.pop("vt")
            budget = total - sum(n.values())
            share = {t: 0 for t in main}
            left = budget
            open_ = list(main)
            while left > 0 and open_:
                q, r = divmod(left, len(open_))
                for i, t in enumerate(list(open_)):
                    add = min(q + (1 if i < r else 0), avail[t] - share[t])
                    share[t] += add
                left = budget - sum(share.values())
                open_ = [t for t in open_ if share[t] < avail[t]]
                if q == 0 and r == 0:
                    break
            n.update(share)
        feasible = {t: n[t] <= avail[t] for t in n}
        out[run] = dict(n=n, total=sum(n.values()), available=avail, feasible=all(feasible.values()),
                        infeasible=[t for t, ok in feasible.items() if not ok])
    return out


# ----------------------------------------------------------------------------- check
def cmd_check(a):
    import fulldepth_models
    cfg = runs_config()
    root = os.path.abspath(a.wl_root)
    man = read_json(os.path.join(root, MANIFEST))
    rep = dict(step="S49", kind="check", created_utc=now(), wl_root=root,
               manifest_sha256=sha256_file(os.path.join(root, MANIFEST)), items={})
    fails = []

    def item(key, ok, **kw):
        rep["items"][key] = dict(ok=bool(ok), **kw)
        if not ok:
            fails.append(key)

    code = check_code_versions()
    item("code_versions_fulldepth", all(v["ok"] for v in code.values()), files=code)
    ref = dev_reference()
    # file inventory = manifest
    inv_ok = True
    for run, e in man["runs"].items():
        d = os.path.join(root, run)
        names = sorted(os.listdir(d))
        if names != sorted(e["files"]) or any(sha256_file(os.path.join(d, n)) != e["files"][n] for n in names):
            inv_ok = False
    lines = open(os.path.join(root, SUMS)).read().split("\n")
    item("inventory_matches_manifest", inv_ok, sums_lines=len([x for x in lines if x]))
    lengths = {}
    zero = {}
    counts = {}
    gold = {}
    for run, rc in cfg["runs"].items():
        d = os.path.join(root, run)
        e = man["runs"][run]
        mm = read_json(os.path.join(d, "model_manifest.json"))
        fulldepth_models.validate_manifest(mm, rc["model"], rc["revision"], rc["revision"])
        wm = read_json(os.path.join(d, "workload_manifest.json"))
        fulldepth_workloads.validate_manifest(d, model_name=rc["model"], seq_len=cfg["seq_len"],
                                              seed=cfg["seed"], n=rc["n_synthetic"])
        bound = wm.get("model_manifest_sha256") == fulldepth._object_sha256(mm)
        fulldepth.validate_longbench(d, rc["model"], cfg["seq_len"], mm)
        # the new-family manifest has the same format as longbench_manifest.json
        nt = read_json(os.path.join(d, "newtask_manifest.json"))
        nt_ok = (nt["meta_sha256"] == sha256_file(os.path.join(d, fresh_tasks.META_FILE))
                 and all(sha256_file(os.path.join(d, s + ".npy")) == h for s, h in nt["input_sha256"].items())
                 and nt["model_manifest_sha256"] == fulldepth._object_sha256(mm))
        meta = all_meta(d)
        by_id = {r["seq_id"]: r for r in meta}
        # (2) lengths
        L = {}
        for task in sorted({r["workload"] for r in meta}):
            ns = np.array([len(np.load(os.path.join(d, r["seq_id"] + ".npy"), allow_pickle=False))
                           for r in meta if r["workload"] == task])
            used = set(e["tasks"][task]["order"])
            nu = np.array([by_id[s]["N"] for s in used]) if task not in SYN_TASKS else np.array([cfg["seq_len"]] * len(used))
            tr = [by_id[s].get("truncated", False) for s in used]
            L[task] = dict(n=int(len(ns)), min=int(ns.min()), p10=float(np.percentile(ns, 10)),
                           p25=float(np.percentile(ns, 25)), median=float(np.median(ns)),
                           p75=float(np.percentile(ns, 75)), p90=float(np.percentile(ns, 90)), max=int(ns.max()),
                           n_used=len(used), used_min=int(nu.min()) if len(nu) else None,
                           used_median=float(np.median(nu)) if len(nu) else None,
                           truncated_used=int(sum(tr)), truncated_frac_used=float(np.mean(tr)) if tr else None)
            if task in SYN_TASKS:
                L[task]["all_exactly_seq_len"] = bool((ns == cfg["seq_len"]).all())
            if task == "passage_retrieval_en":
                L[task]["gold_paragraph_cut_used"] = int(sum(not by_id[s]["gold_paragraph_intact"] for s in used))
            if task not in SYN_TASKS:
                L[task]["max_le_limit"] = bool(ns.max() <= cfg["seq_len"] - fulldepth.LB_HEADROOM)
        lengths[run] = dict(tasks=L, model_manifest_valid=True, workload_manifest_bound=bound,
                            longbench_manifest_valid=True, newtask_manifest_valid=nt_ok,
                            max_position_embeddings=mm["config"].get("max_position_embeddings"),
                            fits=cfg["seq_len"] + max(fresh_tasks.MAX_NEW.values()) <= mm["config"].get("max_position_embeddings"))
        # (1) zero overlap over the used items (order)
        dev_shas, dev_runs = dev_token_shas(mm["tokenizer_files_sha256"]["tokenizer.json"])
        z = dict(dev_runs_same_tokenizer=dev_runs)
        used_all = [s for t in e["tasks"].values() for s in t["order"]]
        z["lb_id_intersection"] = sorted({by_id[s]["lb_id"] for s in used_all if "lb_id" in by_id[s]} & ref["lb_ids"])
        z["synthetic_conflicts_in_order"] = [s for s in used_all if by_id[s]["workload"] in SYN_TASKS
                                             and synthetic_conflict(by_id[s], ref)]
        shas = [token_sha(np.load(os.path.join(d, s + ".npy"), allow_pickle=False)) for s in used_all]
        z["token_sha_in_dev"] = sum(1 for h in shas if h in dev_shas)
        z["token_sha_duplicates_within_run"] = len(shas) - len(set(shas))
        z["n_used"] = len(used_all)
        z["excluded_conflicts"] = {t: v["n_conflicts"] for t, v in e["tasks"].items()}
        # descriptive: partial overlaps that the rules allow
        fwe_used = [by_id[s] for s in e["tasks"]["fwe"]["order"]]
        z["fwe_max_shared_words_with_dev_top3"] = {
            str(k): sum(1 for r in fwe_used if max(len(set(r["top3"]) & t) for t in ref["fwe_top3_list"]) == k)
            for k in range(4)}
        vt_used = [by_id[s] for s in e["tasks"]["vt"]["order"]]
        z["vt_items_sharing_a_nontarget_variable_name"] = sum(1 for r in vt_used if set(r["definitions"]) & ref["vt_names"])
        z["pass"] = (not z["lb_id_intersection"] and not z["synthetic_conflicts_in_order"]
                     and z["token_sha_in_dev"] == 0 and z["token_sha_duplicates_within_run"] == 0)
        zero[run] = z
        counts[run] = {t: dict(built=v["n_built"], conflicts=v["n_conflicts"], pilot=len(v["pilot"]),
                               confirm=v["n_confirm"]) for t, v in e["tasks"].items()}
        # gold answers are scored correct by score_fresh
        g_bad = []
        for r in meta:
            wl = r["workload"]
            if wl in ("niah", "vt"):
                texts = [str(r["answer"]), f" {r['answer']}\n"]
            elif wl == "fwe":
                texts = [" ".join(r["top3"]), " " + ", ".join(r["top3"]) + "\n"]
            elif wl.startswith("lb_"):
                texts = [r["answers"][0], " " + r["answers"][0] + "\n"]
            else:
                texts = [r["answers"][0], " " + r["answers"][0] + "\n"]
            for t in texts:
                sc = fresh_tasks.score_fresh(r, t)
                if not sc["correct"]:
                    g_bad.append((r["seq_id"], t))
        gold[run] = dict(n_scored=2 * len(meta), n_wrong=len(g_bad), examples=g_bad[:5])
    item("lengths", all(all(v.get("all_exactly_seq_len", True) and v.get("max_le_limit", True)
                            for v in lengths[r]["tasks"].values())
                        and lengths[r]["workload_manifest_bound"] and lengths[r]["newtask_manifest_valid"]
                        and lengths[r]["fits"] for r in lengths), runs=lengths)
    item("zero_overlap", all(z["pass"] for z in zero.values()), runs=zero)
    item("gold_scored_correct", all(g["n_wrong"] == 0 for g in gold.values()), runs=gold)
    # shared pilot of the new family: same lb_ids in every run, excluded from every confirm set
    sp_ok = True
    for task, p in man["new_family_pilot"].items():
        for run, e in man["runs"].items():
            m = {r["seq_id"]: r["lb_id"] for r in all_meta(os.path.join(root, run)) if r["workload"] == task}
            pil = [m[s] for s in e["tasks"][task]["pilot"]]
            if pil != p["lb_ids"] or set(pil) & {m[s] for s in e["tasks"][task]["confirm"]}:
                sp_ok = False
        if len(p["lb_ids"]) != cfg["pilot_n"]:
            sp_ok = False
    item("new_family_shared_pilot", sp_ok, pilot=man["new_family_pilot"])
    # (3) sample sizes: default scenario and the worst cases of the 17a 6.3 rule
    scen = {}
    for name, kw in dict(default_trec=dict(new_family="trec"),
                         passage_retrieval=dict(new_family="passage_retrieval_en"),
                         no_new_family=dict(new_family_in=False),
                         mistral_vt_main=dict(new_family="trec", mistral_vt_main=True),
                         mistral_vt_main_no_new=dict(mistral_vt_main=True, new_family_in=False)).items():
        scen[name] = allocation(man, **kw)
    rep["allocation_scenarios"] = scen
    item("sample_sizes", all(all(v["feasible"] and v["total"] == cfg["runs"][r]["n_total_s56"] for r, v in s.items())
                             for s in scen.values()), counts=counts)
    rep["pass"] = not fails
    rep["fails"] = fails
    write_json(a.report, rep)
    print(json.dumps({k: v["ok"] for k, v in rep["items"].items()}), "PASS" if not fails else "FAIL")
    return 0 if not fails else 1


# ----------------------------------------------------------------------------- publish
def cmd_publish(a):
    src_root = os.path.join(os.path.abspath(a.base), "wl")
    rep = read_json(a.report)
    if not rep.get("pass") or os.path.realpath(rep["wl_root"]) != os.path.realpath(src_root):
        sys.exit("check report does not PASS for this tree")
    if rep["manifest_sha256"] != sha256_file(os.path.join(src_root, MANIFEST)):
        sys.exit("manifest changed after the check")
    man = read_json(os.path.join(src_root, MANIFEST))
    os.makedirs(DATA_FRESH, exist_ok=True)
    copied = kept = 0
    for run, e in man["runs"].items():
        dst = os.path.join(DATA_FRESH, run)
        os.makedirs(dst, exist_ok=True)
        extra = set(os.listdir(dst)) - set(e["files"])
        if extra:
            sys.exit(f"{dst} holds files not in the manifest: {sorted(extra)[:5]}")
        for name, digest in e["files"].items():
            target = os.path.join(dst, name)
            if os.path.exists(target):
                if sha256_file(target) != digest:
                    sys.exit(f"refusing to overwrite a different {target}")
                kept += 1
                continue
            shutil.copy2(os.path.join(src_root, run, name), target)
            copied += 1
    for name in (MANIFEST, SUMS):
        target = os.path.join(DATA_FRESH, name)
        if os.path.exists(target) and sha256_file(target) != sha256_file(os.path.join(src_root, name)):
            sys.exit(f"refusing to overwrite a different {target}")
        shutil.copy2(os.path.join(src_root, name), target)
    bad = [f"{run}/{n}" for run, e in man["runs"].items() for n, h in e["files"].items()
           if sha256_file(os.path.join(DATA_FRESH, run, n)) != h]
    if bad:
        sys.exit(f"verification failed: {bad[:5]}")
    print(f"published {copied} files ({kept} already present) to {DATA_FRESH}")
    return 0


# ----------------------------------------------------------------------------- select / view
def select(man, run, task, role="confirm", n=None):
    ids = man["runs"][run]["tasks"][task][role]
    if n is not None:
        if n > len(ids):
            raise ValueError(f"{run}/{task}: {n} requested, {len(ids)} available ({role})")
        ids = ids[:n]
    return list(ids)


def cmd_select(a):
    man = read_json(os.path.join(a.wl_root, MANIFEST))
    print("\n".join(select(man, a.run, a.task, a.role, a.n)))
    return 0


def cmd_view(a):
    root = os.path.abspath(a.wl_root)
    man = read_json(os.path.join(root, MANIFEST))
    alloc = read_json(a.alloc)
    alloc = alloc.get(a.run, alloc)
    src = os.path.join(root, a.run)
    name = f"{a.run}_{a.role}"
    dst = os.path.join(os.path.abspath(a.out), "wl", name)
    if os.path.exists(dst):
        sys.exit(f"{dst} exists")
    os.makedirs(dst)
    chosen = {}
    for task, n in alloc.items():
        if not isinstance(n, int) or n <= 0:
            continue
        chosen[task] = select(man, a.run, task, a.role, n)
    keep = {s for v in chosen.values() for s in v}
    for s in sorted(keep):
        shutil.copy2(os.path.join(src, s + ".npy"), os.path.join(dst, s + ".npy"))
    for meta_name in ("meta.json", "meta_lb.json", fresh_tasks.META_FILE):
        p = os.path.join(src, meta_name)
        if os.path.exists(p):
            rows = [r for r in read_json(p) if r["seq_id"] in keep]
            with open(os.path.join(dst, meta_name), "w") as f:
                json.dump(rows, f, indent=1)
    shutil.copy2(os.path.join(src, "model_manifest.json"), os.path.join(dst, "model_manifest.json"))
    write_json(os.path.join(dst, "view.json"), dict(
        source_run=a.run, role=a.role, manifest_sha256=sha256_file(os.path.join(root, MANIFEST)),
        alloc=alloc, seq_ids=chosen, npy_sha256={s: sha256_file(os.path.join(dst, s + ".npy")) for s in sorted(keep)}))
    print(f"view {dst}: {len(keep)} items")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("control"); p.add_argument("--base", required=True); p.add_argument("--report", required=True)
    p.add_argument("--local-files-only", action="store_true")
    p = sub.add_parser("build"); p.add_argument("--base", required=True); p.add_argument("--runs", nargs="*")
    p.add_argument("--local-files-only", action="store_true")
    p = sub.add_parser("finalize"); p.add_argument("--base", required=True)
    p = sub.add_parser("check"); p.add_argument("--wl-root", required=True); p.add_argument("--report", required=True)
    p = sub.add_parser("publish"); p.add_argument("--base", required=True); p.add_argument("--report", required=True)
    p = sub.add_parser("select"); p.add_argument("--wl-root", default=DATA_FRESH); p.add_argument("--run", required=True)
    p.add_argument("--task", required=True); p.add_argument("--role", default="confirm", choices=["confirm", "pilot", "order"])
    p.add_argument("--n", type=int)
    p = sub.add_parser("view"); p.add_argument("--wl-root", default=DATA_FRESH); p.add_argument("--run", required=True)
    p.add_argument("--alloc", required=True); p.add_argument("--out", required=True)
    p.add_argument("--role", default="confirm", choices=["confirm", "pilot"])
    a = ap.parse_args(argv)
    return dict(control=cmd_control, build=cmd_build, finalize=cmd_finalize, check=cmd_check,
                publish=cmd_publish, select=cmd_select, view=cmd_view)[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
