#!/usr/bin/env python3
"""Set B (ICLR 2027 author response): frozen synthetic inputs whose filler is independent of every other input.

A reviewer showed that the NIAH/VT inputs of the development set (iclr.rank/data/wl) and of the fresh set
(Set A, data/wl_fresh) share their filler (93-99 % 8-gram overlap): fulldepth_workloads._interleave takes the
filler of every item from offset 0 of one token stream of Gutenberg 1399/996/28054.  Set B differs in two ways:

  * filler books: Gutenberg #1023, #599, #1400 (workloads.FILLER_BOOKS[3:], never used by this project; see
    data/sources_rebuttal/sources_setb.json), stripped with the archived workloads._fetch_book rule and joined
    with " " in that order (text T, sha256 in sources_setb.json);
  * per-item filler: item (task, k), task in {niah, vt}, k = 0..15, gets the character segment
        s = 2*k + (0 for niah, 1 for vt),   filler_text = T[s*C : (s+1)*C],   C = SEGMENT_CHARS = 144,000,
    so segments 0..31 are disjoint and tile T[0 : 4,608,000) (all three books; niah and vt alternate).
    Every segment tokenizes to >= 32,605 tokens (all three tokenizers), more than the ~16.3K filler tokens an
    item consumes, so the filler never wraps (checked per item).

Construction = the archived generator, unchanged: for each item, fulldepth_workloads.build_synthetic(model,
16384, dir, None, seed=20261111, n=g+1, tokenizer=tok, filler_text=<its segment>) is called and only its item
<task>_<g> is kept (g = generator index).  The per-item sub-seed depends only on (seed, seq_len, task, g), so
needles / chain values / variable names / question are those of build_synthetic for (20261111, task, g); the
build checks per item that every meta field except input_sha256 equals the one of a reference build with
another filler, and that the filler tokens of the body are exactly the first tokens of the item's segment.
FWE uses no filler (checked: identical bytes under every segment); FWE items come from one reference build.

Zero-overlap rules of code/fresh/build_fresh.py (NIAH needle values; VT chain values and target variable
name; FWE top-3 set; whole-token sha256 among inputs with the same tokenizer.json), applied against BOTH the
development inputs (iclr.rank/data/wl/*) and Set A (data/wl_fresh/*), all built rows.  Generator indices
g = 0, 1, 2, ... are taken in order, conflicting ones skipped (union over the three models, so item k is the
same underlying item for all models); the run dirs hold <task>_0 .. <task>_15 (k = position, g recorded in
meta.json `setb_provenance` and MANIFEST.json).

Subcommands (repository root, pinned tokenizer stack, HF_HOME with the tokenizer files; see README.md):
  control --base B --report F   rebuild Set A items 0..15 (seed 20260925, old books) byte for byte
  build   --base B --control-report F [--workers 3]   build B/wl/<run>, run checks (i)-(v), MANIFEST.json
  publish --base B              copy B/wl/* to data/wl_rebuttal/setb (never overwrites), re-verify sha256
  verify                        re-hash data/wl_rebuttal/setb against MANIFEST.json, rerun the capture loader,
                                write data/wl_rebuttal/setb/VERIFY.json
  all     --base B              control + build + publish + verify
"""
from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")          # build is offline: tokenizer files must be cached
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import argparse  # noqa: E402
import contextlib  # noqa: E402
import datetime as dt  # noqa: E402
import glob  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import platform  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import types  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
RANK = os.path.join(REPO, "iclr.rank")
FD_CODE = os.path.join(REPO, "code", "main_campaign", "code")
FRESH_CODE = os.path.join(REPO, "code", "fresh")
S28 = os.path.join(REPO, "code", "round1", "S28")
R3M = os.path.join(REPO, "code", "rebuttal", "fresh_struct", "runpod_capture_r3m.py")
for _p in (FD_CODE, FRESH_CODE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402

import build_fresh as bf  # noqa: E402  (imported for its rules and pinned hashes; never edited)
import fulldepth  # noqa: E402
import fulldepth_workloads as fw  # noqa: E402
import workloads  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 20261111
DEV_SEED = 20260726
FRESH_SEED = 20260925
SEQ_LEN = 16384
N_ITEMS = 16
N_CAND0 = 96
SEGMENT_CHARS = 144_000
FILLER_TASKS = ("niah", "vt")
TASKS = fw.WORKLOADS                                  # ("niah", "fwe", "vt"): meta order of build_synthetic
BOOK_IDS = (1023, 599, 1400)
OLD_BOOK_IDS = (1399, 996, 28054)
NGRAM = 8
QSTART = (SEQ_LEN // 4 // 32) * 32                    # quarter window start (h2lab.window_spec)
RUNS = {"fd_llama3b_16k_setb": "fd_llama3b_16k_fresh",
        "fd_qwen8b_16k_setb": "fd_qwen8b_16k_fresh",
        "fd_mistral7b_16k_setb": "fd_mistral7b_16k_fresh"}
DEV_WL = os.path.join(RANK, "data", "wl")
FRESH_WL = os.path.join(REPO, "data", "wl_fresh")
OLD_BOOKS = os.path.join(REPO, "data", "sources", "books")
SRC_DIR = os.path.join(REPO, "data", "sources_rebuttal")
BOOKS_DIR = os.path.join(SRC_DIR, "books")
SOURCES_JSON = os.path.join(SRC_DIR, "sources_setb.json")
OUT_ROOT = os.path.join(REPO, "data", "wl_rebuttal", "setb")
MANIFEST = "MANIFEST.json"
SUMS = "SHA256SUMS"
PINNED_STACK = dict(transformers="4.57.6", tokenizers="0.22.2", huggingface_hub="0.36.2", numpy="2.5.2")


# ----------------------------------------------------------------------------- helpers
def sha256_file(path):
    return bf.sha256_file(path)


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path, obj):
    bf.write_json(path, obj)


def now():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def environment():
    import google.protobuf
    import huggingface_hub
    import locale
    import sentencepiece
    import tokenizers
    import transformers
    return dict(python=platform.python_version(), transformers=transformers.__version__,
                tokenizers=tokenizers.__version__, huggingface_hub=huggingface_hub.__version__,
                numpy=np.__version__, sentencepiece=sentencepiece.__version__,
                protobuf=google.protobuf.__version__, locale_encoding=locale.getpreferredencoding(False),
                hf_hub_offline=os.environ.get("HF_HUB_OFFLINE"))


def require_stack():
    env = environment()
    bad = {k: (env[k], v) for k, v in PINNED_STACK.items() if env[k] != v}
    if bad:
        sys.exit(f"pinned tokenizer stack required: {bad}")
    if env["locale_encoding"].lower().replace("-", "") != "utf8":
        sys.exit("workloads._fetch_book reads with the locale encoding; use a UTF-8 locale")


def require_code():
    bf.require_code_versions()


def builder_hashes():
    out = {k: v["sha256"] for k, v in bf.check_code_versions().items()}
    out.update({"code/rebuttal/setb/build_setb.py": sha256_file(os.path.abspath(__file__)),
                "code/rebuttal/setb/fetch_sources.py": sha256_file(os.path.join(HERE, "fetch_sources.py")),
                "code/fresh/build_fresh.py": sha256_file(bf.__file__)})
    return out


def quiet(fn, *a, **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **kw)


def load_tokenizer(fresh_run):
    """The tokenizer half of fulldepth_models.load_tokenizer: pinned transformers, every tokenizer file of the
    Set A model_manifest.json present at the pinned revision with the same sha256 (and no other tokenizer
    file), then AutoTokenizer.from_pretrained(..., local_files_only=True).  Only tokenizer files were
    downloaded (no config/weights), so the config half of verify_cached_manifest is not run."""
    import fulldepth_models as fm
    import transformers
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    mm = read_json(os.path.join(FRESH_WL, fresh_run, "model_manifest.json"))
    if transformers.__version__ != mm["load"]["transformers"]:
        sys.exit("transformers must be " + mm["load"]["transformers"])
    want = mm["tokenizer_files_sha256"]
    snap = Path(snapshot_download(repo_id=mm["model"], revision=mm["tokenizer_revision"],
                                  allow_patterns=list(want), local_files_only=True))
    if snap.name != mm["tokenizer_revision"] or snap.parent.name != "snapshots":
        sys.exit(f"{fresh_run}: cache path is not the pinned snapshot")
    present = {n for n in fm.TOKENIZER_FILES if (snap / n).is_file()}
    got = {n: sha256_file(snap / n) for n in present}
    if got != want:
        sys.exit(f"{fresh_run}: tokenizer files differ from model_manifest.json: {sorted(present)}")
    tok = AutoTokenizer.from_pretrained(mm["model"], revision=mm["tokenizer_revision"], local_files_only=True,
                                        trust_remote_code=False)
    return mm, tok


def book_text(ids, books_dir):
    for gid in ids:
        if not os.path.isfile(os.path.join(books_dir, f"pg{gid}.txt")):
            sys.exit(f"missing book pg{gid}.txt in {books_dir} (never downloaded by this script)")
    return [workloads._fetch_book(gid, books_dir) for gid in ids]


def setb_text():
    src = read_json(SOURCES_JSON)
    for rel, e in src["files"].items():
        if sha256_file(os.path.join(SRC_DIR, rel)) != e["sha256"]:
            sys.exit(f"{rel} differs from sources_setb.json")
    parts = book_text(BOOK_IDS, BOOKS_DIR)
    text = " ".join(parts)
    if sha256_text(text) != src["filler_text"]["sha256"]:
        sys.exit("Set B filler text differs from sources_setb.json")
    bounds, pos = [], 0
    for gid, p in zip(BOOK_IDS, parts):
        bounds.append((gid, pos, pos + len(p)))
        pos += len(p) + 1
    return text, bounds


def old_text():
    text = " ".join(book_text(OLD_BOOK_IDS, OLD_BOOKS))
    if sha256_text(text) != bf.FILLER_TEXT_SHA256:
        sys.exit("old filler text differs from the one of data/wl")
    return text


def segment_of(task, k):
    return 2 * k + FILLER_TASKS.index(task)


def segment_range(s):
    return s * SEGMENT_CHARS, (s + 1) * SEGMENT_CHARS


def books_of(a, b, bounds):
    return [gid for gid, lo, hi in bounds if a < hi and b > lo]


# ----------------------------------------------------------------------------- 8-gram hashing
_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)
_S = (np.uint64(30), np.uint64(27), np.uint64(31))
HASH_SEEDS = (0x243F6A8885A308D3, 0x13198A2E03707344)


def _mix(z):
    z = z ^ (z >> _S[0])
    z = z * _M1
    z = z ^ (z >> _S[1])
    z = z * _M2
    return z ^ (z >> _S[2])


def ngram_hash(ids, seed):
    """64-bit hash of every token 8-gram (window p = ids[p:p+8]), splitmix64 chained over the 8 tokens."""
    t = np.asarray(ids, dtype=np.int64).astype(np.uint64)
    n = t.shape[0] - NGRAM + 1
    if n <= 0:
        return np.empty(0, dtype=np.uint64)
    with np.errstate(over="ignore"):
        h = np.full(n, np.uint64(seed), dtype=np.uint64)
        for j in range(NGRAM):
            h = _mix(h ^ t[j:j + n])
    return h


def member(h, ref):
    if ref.size == 0:
        return np.zeros(h.shape, dtype=bool)
    idx = np.searchsorted(ref, h)
    idx[idx == ref.size] = ref.size - 1
    return ref[idx] == h


def window_mask(pos_ok):
    """Window p is True iff pos_ok[p:p+8] are all True."""
    bad = np.concatenate([[0], np.cumsum(~pos_ok)])
    n = pos_ok.shape[0] - NGRAM + 1
    return (bad[NGRAM:NGRAM + n] - bad[:n]) == 0


def masks_for(row, n_tokens):
    filler = np.zeros(n_tokens, dtype=bool)
    if row["workload"] in FILLER_TASKS:
        filler[row["body_start"]:row["body_stop"]] = True
        for sp in row["definition_spans"]:
            filler[row["body_start"] + sp["start"]:row["body_start"] + sp["stop"]] = False
    n = n_tokens - NGRAM + 1
    hist = np.arange(n) + NGRAM <= QSTART
    return dict(all=np.ones(n, dtype=bool), filler=window_mask(filler), hist_q=hist)


class RefSet:
    """Union of the 8-gram hashes (two independent hash seeds) of a list of token arrays."""

    def __init__(self, arrays, label):
        self.label = label
        self.n_arrays = len(arrays)
        self.n_tokens = int(sum(len(a) for a in arrays))
        self.h = [np.unique(np.concatenate([ngram_hash(a, s) for a in arrays])) if arrays
                  else np.empty(0, dtype=np.uint64) for s in HASH_SEEDS]

    def hits(self, item_h):
        return [member(item_h[i], self.h[i]) for i in range(len(HASH_SEEDS))]


def frac(hit_pair, mask, disagree):
    """Fraction of masked windows whose 8-gram occurs in the reference; the two hash seeds must agree (a
    disagreement can only be a false positive of one hash, so the smaller count is kept and counted)."""
    if mask.sum() == 0:
        return None
    c = [int(h[mask].sum()) for h in hit_pair]
    if c[0] != c[1]:
        disagree.append(c)
    return min(c) / int(mask.sum())


def summarize(values):
    v = [x for x in values if x is not None]
    if not v:
        return None
    return dict(n=len(v), max=float(max(v)), mean=float(np.mean(v)), min=float(min(v)))


# ----------------------------------------------------------------------------- references
def content_reference(root):
    rows, runs = [], []
    for path in sorted(glob.glob(os.path.join(root, "*", "meta.json"))):
        runs.append(os.path.basename(os.path.dirname(path)))
        rows += read_json(path)
    syn = [r for r in rows if r["workload"] in TASKS]
    return dict(runs=runs, n_rows=len(syn),
                niah_values={int(v) for r in syn if r["workload"] == "niah" for v in r["needles"].values()},
                vt_values={int(v) for r in syn if r["workload"] == "vt"
                           for v in r["definitions"].values() if isinstance(v, int)},
                vt_names={k for r in syn if r["workload"] == "vt" for k in r["definitions"]},
                fwe_top3={frozenset(r["top3"]) for r in syn if r["workload"] == "fwe"})


def conflict_reasons(row, refs):
    """build_fresh.synthetic_conflict, applied to each reference separately (labels say which)."""
    out = []
    for label, ref in refs.items():
        wl = row["workload"]
        if wl == "niah":
            hit = sorted({int(v) for v in row["needles"].values()} & ref["niah_values"])
            if hit:
                out.append(f"{label}: needle value(s) {hit}")
        elif wl == "vt":
            vals = sorted({int(v) for v in row["definitions"].values() if isinstance(v, int)} & ref["vt_values"])
            if vals:
                out.append(f"{label}: VT value(s) {vals}")
            if row["var"] in ref["vt_names"]:
                out.append(f"{label}: target variable {row['var']}")
        elif wl == "fwe":
            if frozenset(row["top3"]) in ref["fwe_top3"]:
                out.append(f"{label}: FWE top-3 set {sorted(row['top3'])}")
    union = {k: (refs["dev"][k] | refs["setA"][k]) for k in ("niah_values", "vt_values", "vt_names", "fwe_top3")}
    if bool(bf.synthetic_conflict(row, union)) != bool(out):           # cross-check with the archived rule
        raise AssertionError(f"conflict rule mismatch for {row['seq_id']}")
    return out


def same_tokenizer_dirs(root, tok_sha):
    out = []
    for d in sorted(glob.glob(os.path.join(root, "*"))):
        mm = os.path.join(d, "model_manifest.json")
        if os.path.isfile(mm) and read_json(mm)["tokenizer_files_sha256"].get("tokenizer.json") == tok_sha:
            out.append(d)
    return out


def load_npys(dirs):
    arrays, shas = [], set()
    for d in dirs:
        for p in sorted(glob.glob(os.path.join(d, "*.npy"))):
            a = np.load(p, allow_pickle=False)
            arrays.append(a)
            shas.add(bf.token_sha(a))
    return arrays, shas


# ----------------------------------------------------------------------------- control
def _control_worker(job):
    setb_run, base = job
    fresh_run = RUNS[setb_run]
    mm, tok = load_tokenizer(fresh_run)
    text = old_text()
    out = os.path.join(base, "control", fresh_run)
    if os.path.exists(out):
        shutil.rmtree(out)
    quiet(fw.build_synthetic, mm["model"], SEQ_LEN, out, None, seed=FRESH_SEED, n=N_ITEMS, tokenizer=tok,
          filler_text=text)
    ref = os.path.join(FRESH_WL, fresh_run)
    ref_wm = read_json(os.path.join(ref, "workload_manifest.json"))
    ref_meta = {r["seq_id"]: r for r in read_json(os.path.join(ref, "meta.json"))}
    new_meta = {r["seq_id"]: r for r in read_json(os.path.join(out, "meta.json"))}
    npy_equal = rows_equal = 0
    bad = []
    for task in TASKS:
        for i in range(N_ITEMS):
            sid = f"{task}_{i}"
            ok_npy = (sha256_file(os.path.join(out, sid + ".npy")) == ref_wm["files"][sid + ".npy"]
                      == sha256_file(os.path.join(ref, sid + ".npy")))
            ok_row = new_meta[sid] == ref_meta[sid]
            npy_equal += ok_npy
            rows_equal += ok_row
            if not (ok_npy and ok_row):
                bad.append(sid)
    new_wm = read_json(os.path.join(out, "workload_manifest.json"))
    filler_ok = (new_wm["filler"]["used_token_sha256"] == ref_wm["filler"]["used_token_sha256"]
                 and new_wm["filler"]["text_sha256"] == ref_wm["filler"]["text_sha256"])
    n = len(TASKS) * N_ITEMS
    return setb_run, dict(fresh_run=fresh_run, items=n, npy_equal=npy_equal, meta_rows_equal=rows_equal,
                          filler_tokens_equal=filler_ok, mismatches=bad, tokenizer_class=type(tok).__name__,
                          passed=npy_equal == n and rows_equal == n and filler_ok)


def cmd_control(a):
    require_stack()
    require_code()
    base = os.path.abspath(a.base)
    if base.startswith(REPO + os.sep):
        sys.exit("--base must be outside the repository")
    with mp.get_context("spawn").Pool(min(a.workers, 4)) as pool:
        res = dict(pool.map(_control_worker, [(r, base) for r in RUNS]))
    rep = dict(kind="setb-control", created_utc=now(), environment=environment(),
               what=f"build_synthetic(seed={FRESH_SEED}, n={N_ITEMS}, filler_text=old books) == data/wl_fresh "
                    "items 0..15 of niah/fwe/vt (npy bytes and meta rows)",
               runs=res, passed=all(v["passed"] for v in res.values()))
    write_json(a.report, rep)
    print(json.dumps({k: (v["npy_equal"], v["meta_rows_equal"], v["passed"]) for k, v in res.items()}),
          "PASS" if rep["passed"] else "FAIL", flush=True)
    return 0 if rep["passed"] else 1


# ----------------------------------------------------------------------------- build: phases
def _cand_worker(job):
    """Reference build: n_cand items per task, filler = segment 0; its rows give the item content."""
    setb_run, base, n_cand = job
    mm, tok = load_tokenizer(RUNS[setb_run])
    text, _ = setb_text()
    a, b = segment_range(0)
    out = os.path.join(base, "cand", f"{setb_run}_n{n_cand}")
    if not os.path.exists(out):
        quiet(fw.build_synthetic, mm["model"], SEQ_LEN, out, None, seed=SEED, n=n_cand, tokenizer=tok,
              filler_text=text[a:b])
    return setb_run, read_json(os.path.join(out, "meta.json"))


def _item_worker(job):
    """Per-item builds with the item's own segment; returns provenance and the check results."""
    setb_run, base, n_cand, order = job
    mm, tok = load_tokenizer(RUNS[setb_run])
    text, bounds = setb_text()
    cand_dir = os.path.join(base, "cand", f"{setb_run}_n{n_cand}")
    cand_rows = {r["seq_id"]: r for r in read_json(os.path.join(cand_dir, "meta.json"))}
    cand_fwe_sha = {i: sha256_file(os.path.join(cand_dir, f"fwe_{i}.npy")) for i in range(n_cand)}
    items_root = os.path.join(base, "items", setb_run)
    if os.path.exists(items_root):
        shutil.rmtree(items_root)
    os.makedirs(items_root)
    out, fwe_cmp, fwe_bad = {}, 0, []
    for task in FILLER_TASKS:
        for k in range(N_ITEMS):
            g, s = order[task][k], segment_of(task, k)
            ca, cb = segment_range(s)
            seg = text[ca:cb]
            d = os.path.join(items_root, f"{task}_{k}")
            quiet(fw.build_synthetic, mm["model"], SEQ_LEN, d, None, seed=SEED, n=g + 1, tokenizer=tok,
                  filler_text=seg)
            gid = f"{task}_{g}"
            row = {r["seq_id"]: r for r in read_json(os.path.join(d, "meta.json"))}[gid]
            ids = np.load(os.path.join(d, gid + ".npy"), allow_pickle=False)
            wm = read_json(os.path.join(d, "workload_manifest.json"))
            diff = sorted(x for x in set(row) | set(cand_rows[gid]) if row.get(x) != cand_rows[gid].get(x))
            if diff != ([] if s == 0 else ["input_sha256"]):        # segment 0 is the reference build's filler
                raise AssertionError(f"{setb_run} {gid}: content differs from the reference build: {diff}")
            enc = tok(seg, add_special_tokens=False, return_offsets_mapping=True)
            seg_ids = list(enc["input_ids"])[:SEQ_LEN * 3]
            if seg_ids != fw._encode(tok, seg)[:SEQ_LEN * 3]:
                raise AssertionError("offset tokenization differs from fulldepth_workloads._encode")
            body = ids[row["body_start"]:row["body_stop"]]
            keep = np.ones(len(body), dtype=bool)
            for sp in row["definition_spans"]:
                keep[sp["start"]:sp["stop"]] = False
            filler = body[keep]
            need = int(filler.shape[0])
            if len(seg_ids) < need:
                raise AssertionError(f"{setb_run} {gid}: segment {s} too short ({len(seg_ids)} < {need}): wraps")
            if filler.tolist() != seg_ids[:need]:
                raise AssertionError(f"{setb_run} {gid}: body filler is not the prefix of segment {s}")
            if (wm["filler"]["used_token_sha256"] != bf.token_sha(seg_ids)
                    or wm["filler"]["used_token_count"] != len(seg_ids)
                    or wm["filler"]["text_sha256"] != sha256_text(seg)):
                raise AssertionError(f"{setb_run} {gid}: build_synthetic filler record mismatch")
            used_chars = int(enc["offset_mapping"][need - 1][1])
            for i in range(g + 1):                                  # FWE does not depend on the filler
                fwe_cmp += 1
                if sha256_file(os.path.join(d, f"fwe_{i}.npy")) != cand_fwe_sha[i]:
                    fwe_bad.append((f"{task}_{k}", i))
            out[f"{task}_{k}"] = dict(
                src=os.path.join(d, gid + ".npy"), row=row,
                prov=dict(generator_index=g, generator_seq_id=gid, filler_segment=s,
                          filler_char_range=[ca, cb], filler_segment_sha256=sha256_text(seg),
                          segment_tokens=len(seg_ids), filler_tokens_used=need,
                          filler_used_char_range=[ca, ca + used_chars],
                          filler_used_books=books_of(ca, ca + used_chars, bounds),
                          filler_used_text_sha256=sha256_text(seg[:used_chars]),
                          build_call=f"build_synthetic(model, {SEQ_LEN}, dir, None, seed={SEED}, n={g + 1}, "
                                     f"tokenizer=tok, filler_text=T[{ca}:{cb}]) -> {gid}"))
    for k in range(N_ITEMS):
        g = order["fwe"][k]
        gid = f"fwe_{g}"
        out[f"fwe_{k}"] = dict(
            src=os.path.join(cand_dir, gid + ".npy"), row=cand_rows[gid],
            prov=dict(generator_index=g, generator_seq_id=gid, filler_segment=None,
                      build_call=f"build_synthetic(model, {SEQ_LEN}, dir, None, seed={SEED}, n={n_cand}, "
                                 f"tokenizer=tok, filler_text=T[0:{SEGMENT_CHARS}]) -> {gid} (FWE uses no filler)"))
    # assemble the run directory
    wl_dir = os.path.join(base, "wl", setb_run)
    if os.path.exists(wl_dir):
        shutil.rmtree(wl_dir)
    os.makedirs(wl_dir)
    meta = []
    for task in TASKS:
        for k in range(N_ITEMS):
            sid = f"{task}_{k}"
            e = out[sid]
            shutil.copyfile(e["src"], os.path.join(wl_dir, sid + ".npy"))
            row = dict(e["row"])
            row["seq_id"] = sid
            row["setb_provenance"] = e["prov"]
            meta.append(row)
    (Path(wl_dir) / "meta.json").write_bytes(fw._json_bytes(meta))
    shutil.copyfile(os.path.join(FRESH_WL, RUNS[setb_run], "model_manifest.json"),
                    os.path.join(wl_dir, "model_manifest.json"))
    files = {p.name: fw._sha(p.read_bytes()) for p in sorted(Path(wl_dir).iterdir())
             if p.name == "meta.json" or p.suffix == ".npy"}
    filler_desc = dict(
        kind="injected_text_per_item", book_ids=list(BOOK_IDS), text_sha256=read_json(SOURCES_JSON)["filler_text"]["sha256"],
        segment_chars=SEGMENT_CHARS,
        rule="item (task, k), task in niah/vt: segment s = 2k + (task == 'vt'); filler_text = T[s*C:(s+1)*C]; "
             "FWE uses no filler",
        per_item={r["seq_id"]: dict(segment=r["setb_provenance"]["filler_segment"],
                                    text_sha256=r["setb_provenance"]["filler_segment_sha256"],
                                    used_token_count=r["setb_provenance"]["filler_tokens_used"])
                  for r in meta if r["workload"] in FILLER_TASKS})
    wm = dict(schema=fw.SCHEMA, config=dict(model=mm["model"], seq_len=SEQ_LEN, seed=SEED, n=N_ITEMS),
              source_sha256=fw._sha(Path(fw.__file__).read_bytes()), tokenizer_class=type(tok).__name__,
              filler=filler_desc, files=files, model_manifest_sha256=fulldepth._object_sha256(mm),
              generator_indices={t: list(order[t][:N_ITEMS]) for t in TASKS})
    fulldepth._save_json(os.path.join(wl_dir, "workload_manifest.json"), wm)
    fw.validate_manifest(wl_dir, model_name=mm["model"], seq_len=SEQ_LEN, seed=SEED, n=N_ITEMS)
    return setb_run, dict(fwe_filler_independence=dict(comparisons=fwe_cmp, mismatches=fwe_bad),
                          items={sid: e["prov"] for sid, e in out.items()})


def _stats_worker(job):
    """Checks (i), (ii), (iii) and the token-sha rule for one run."""
    setb_run, base = job
    fresh_run = RUNS[setb_run]
    mm, tok = load_tokenizer(fresh_run)
    tok_sha = mm["tokenizer_files_sha256"]["tokenizer.json"]
    wl_dir = os.path.join(base, "wl", setb_run)
    meta = read_json(os.path.join(wl_dir, "meta.json"))
    ids = {r["seq_id"]: np.load(os.path.join(wl_dir, r["seq_id"] + ".npy"), allow_pickle=False) for r in meta}
    dev_dirs = same_tokenizer_dirs(DEV_WL, tok_sha)
    fresh_dirs = same_tokenizer_dirs(FRESH_WL, tok_sha)
    dev_arr, dev_shas = load_npys(dev_dirs)
    fresh_arr, fresh_shas = load_npys(fresh_dirs)
    refs = dict(dev=RefSet(dev_arr, "dev"), setA=RefSet(fresh_arr, "setA"),
                old_books=RefSet([np.asarray(fw._encode(tok, old_text()), dtype=np.int64)], "old_books"))
    del dev_arr, fresh_arr
    disagree = []
    # (i) Set B items vs the references
    per_item = {}
    hashes = {}
    for r in meta:
        sid = r["seq_id"]
        hashes[sid] = [ngram_hash(ids[sid], s) for s in HASH_SEEDS]
        m = masks_for(r, len(ids[sid]))
        e = {}
        for name, ref in refs.items():
            if ref.n_arrays == 0:                       # e.g. no development input has the Mistral tokenizer
                e[name] = {mk: None for mk in m}
                continue
            hp = ref.hits(hashes[sid])
            e[name] = {mk: frac(hp, mv, disagree) for mk, mv in m.items()}
        per_item[sid] = e
    overlap = {}
    for name in refs:
        overlap[name] = {}
        for task in TASKS:
            sids = [f"{task}_{k}" for k in range(N_ITEMS)]
            overlap[name][task] = {mk: summarize([per_item[s][name][mk] for s in sids])
                                   for mk in ("all", "filler", "hist_q")}
    # calibration: Set A items <task>_0..15 (same tokenizer) against the same references
    setA_dir = os.path.join(FRESH_WL, fresh_run)
    setA_meta = {r["seq_id"]: r for r in read_json(os.path.join(setA_dir, "meta.json"))}
    calib = {}
    setA_h = {}
    for task in TASKS:
        vals = {n: {mk: [] for mk in ("all", "filler", "hist_q")} for n in ("dev", "old_books")}
        for k in range(N_ITEMS):
            sid = f"{task}_{k}"
            a = np.load(os.path.join(setA_dir, sid + ".npy"), allow_pickle=False)
            hh = [ngram_hash(a, s) for s in HASH_SEEDS]
            setA_h[sid] = (hh, setA_meta[sid], len(a))
            m = masks_for(setA_meta[sid], len(a))
            for n in vals:
                if refs[n].n_arrays == 0:
                    continue
                hp = refs[n].hits(hh)
                for mk in vals[n]:
                    vals[n][mk].append(frac(hp, m[mk], disagree))
        calib[task] = {n: {mk: summarize(v) for mk, v in d.items()} for n, d in vals.items()}
    # (ii) pairwise within Set B (and, as calibration, within Set A items 0..15)
    def pairwise(hdict, rows, lens):
        cls = {}
        vs_others = {}
        sids = list(hdict)
        for x in sids:
            mx = masks_for(rows[x], lens[x])
            others = [[] for _ in HASH_SEEDS]
            for y in sids:
                if x == y:
                    continue
                hp = [member(hdict[x][i], np.unique(hdict[y][i])) for i in range(len(HASH_SEEDS))]
                key = "~".join(sorted((rows[x]["workload"], rows[y]["workload"])))
                c = cls.setdefault(key, dict(all=[], filler=[]))
                c["all"].append(frac(hp, mx["all"], disagree))
                c["filler"].append(frac(hp, mx["filler"], disagree))
                for i in range(len(HASH_SEEDS)):
                    others[i].append(hdict[y][i])
            ou = [np.unique(np.concatenate(o)) for o in others]
            hp = [member(hdict[x][i], ou[i]) for i in range(len(HASH_SEEDS))]
            vs_others[x] = {mk: frac(hp, mx[mk], disagree) for mk in ("all", "filler")}
        out = {k: {mk: summarize(v) for mk, v in d.items()} for k, d in sorted(cls.items())}
        union = {t: {mk: summarize([vs_others[s][mk] for s in sids if rows[s]["workload"] == t])
                     for mk in ("all", "filler")} for t in TASKS}
        return out, union, vs_others
    rows_b = {r["seq_id"]: r for r in meta}
    pw_b, pw_b_union, vs_others_b = pairwise(hashes, rows_b, {s: len(v) for s, v in ids.items()})
    for sid in per_item:
        per_item[sid]["other_setb_items"] = vs_others_b[sid]
    pw_a, pw_a_union, _ = pairwise({s: v[0] for s, v in setA_h.items()}, {s: v[1] for s, v in setA_h.items()},
                                   {s: v[2] for s, v in setA_h.items()})
    # exact self-test of the hashed membership: Python sets of 8-gram tuples, reference = Set A items 0..15 of
    # this run, queries = the 48 Set B items plus Set A niah_0 / vt_0 / fwe_0 (positive controls)
    setA_arr = [np.load(os.path.join(setA_dir, f"{t}_{k}.npy"), allow_pickle=False) for t in TASKS
                for k in range(N_ITEMS)]
    exact_ref = set()
    for a in setA_arr:
        t = a.tolist()
        exact_ref.update(tuple(t[p:p + NGRAM]) for p in range(len(t) - NGRAM + 1))
    small = RefSet(setA_arr, "setA_items_0_15")
    queries = dict(ids)
    queries.update({f"setA:{t}_0": setA_arr[TASKS.index(t) * N_ITEMS] for t in TASKS})
    st = []
    for sid, a in queries.items():
        t = a.tolist()
        exact = sum(tuple(t[p:p + NGRAM]) in exact_ref for p in range(len(t) - NGRAM + 1))
        hashed = [int(h.sum()) for h in small.hits([ngram_hash(a, s) for s in HASH_SEEDS])]
        st.append((sid, exact, hashed))
    exact_selftest = dict(reference="Set A items 0..15 of niah/fwe/vt (same run)", n_queries=len(st),
                          all_equal=all(h == [e, e] for _, e, h in st),
                          setb_hits_exact=sum(e for s, e, _ in st if not s.startswith("setA:")),
                          positive_controls={s: e for s, e, _ in st if s.startswith("setA:")},
                          mismatches=[x for x in st if x[2] != [x[1], x[1]]])
    del exact_ref
    # token sha rule (build_fresh) against dev and Set A, and duplicates within Set B
    shas = {sid: bf.token_sha(a) for sid, a in ids.items()}
    token_conf = {sid: [lab for lab, ref in (("dev", dev_shas), ("setA", fresh_shas)) if h in ref]
                  for sid, h in shas.items()}
    token_conf = {k: v for k, v in token_conf.items() if v}
    dup = len(shas) - len(set(shas.values()))
    # (iii) length and BOS handling, compared with Set A item <task>_0 of the same model
    bos = fw._bos(tok)
    lb = []
    setA_bos = sorted({r["bos_tokens"] for r in setA_meta.values() if r["workload"] in TASKS})
    for r in meta:
        sid = r["seq_id"]
        a = ids[sid]
        ref0 = np.load(os.path.join(setA_dir, f"{r['workload']}_0.npy"), allow_pickle=False)
        ref0_row = setA_meta[f"{r['workload']}_0"]
        ok = dict(
            len_16384=bool(a.ndim == 1 and a.dtype == np.int64 and len(a) == SEQ_LEN == r["N"] == r["seq_len"]),
            bos_tokens_equal_setA=bool(r["bos_tokens"] == len(bos) == ref0_row["bos_tokens"]),
            bos_first=bool(a[:len(bos)].tolist() == bos and (not bos or a[len(bos)] != bos[0])),
            prefix_equal_setA=bool(r["body_start"] == ref0_row["body_start"]
                                   and a[:r["body_start"]].tolist() == ref0[:ref0_row["body_start"]].tolist()),
            question_suffix=bool(r["question_start"] + r["question_token_count"] == len(a)
                                 and fw._decode(tok, a[r["question_start"]:].tolist()) == r["question"]),
            no_bos_inside=bool(not bos or int((a[len(bos):] == bos[0]).sum()) == 0))
        if not all(ok.values()):
            lb.append(dict(seq_id=sid, **ok))
    length_bos = dict(bos_token_ids=bos, setA_bos_tokens=setA_bos, n_items=len(meta), failures=lb,
                      passed=not lb)
    return setb_run, dict(
        tokenizer_json_sha256=tok_sha,
        references={n: dict(n_arrays=r.n_arrays, n_tokens=r.n_tokens, n_unique_8grams=int(r.h[0].size))
                    for n, r in refs.items()},
        dev_runs_same_tokenizer=[os.path.relpath(d, REPO) for d in dev_dirs],
        setA_runs_same_tokenizer=[os.path.relpath(d, REPO) for d in fresh_dirs],
        overlap=overlap, calibration_setA_items_0_15=calib, per_item=per_item,
        within_setb=dict(pairwise=pw_b, vs_union_of_other_items=pw_b_union),
        within_setA_items_0_15=dict(pairwise=pw_a, vs_union_of_other_items=pw_a_union),
        token_sha_conflicts=token_conf, token_sha_duplicates_within_run=dup,
        hash_seed_disagreements=len(disagree), hash_exact_selftest=exact_selftest, length_bos=length_bos)


# ----------------------------------------------------------------------------- loader acceptance (iv)
def _import_path(name, path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def loader_check(root):
    """Import the capture loaders (S28 runpod_capture_r3 and the fresh_struct r3m copy, both read-only) and run
    the --synthetic-only input path on CPU, without a model: load_inputs_synthetic, select_sequences_r3 for
    items 0..15 of niah/vt/fwe, and build_plan (r3 whitelist llama/qwen3; r3m adds mistral)."""
    if S28 not in sys.path:
        sys.path.insert(0, S28)
    import runpod_capture_r3 as r3
    mods = dict(runpod_capture_r3=r3)
    if os.path.isfile(R3M):
        mods["runpod_capture_r3m"] = _import_path("runpod_capture_r3m", R3M)
    out = {}
    for run in RUNS:
        d = os.path.join(root, run)
        e = {}
        for name, mod in mods.items():
            res = dict(module=os.path.relpath(mod.__file__, REPO), module_sha256=sha256_file(mod.__file__))
            try:
                model, rows, inputs = mod.load_inputs_synthetic(d)
                sel = mod.select_sequences_r3(rows, mod.SYNTHETIC_TASKS, list(range(N_ITEMS)), None)
                want = [f"{t}_{i}" for i in range(N_ITEMS) for t in mod.SYNTHETIC_TASKS]
                res.update(load_inputs_synthetic="ok", n_rows=len(rows), n_input_files=len(inputs),
                           selected=len(sel), selection_order_ok=[r["seq_id"] for r in sel] == want)
                sel8 = mod.select_sequences_r3(rows, mod.SYNTHETIC_TASKS, None, None)
                res["default_items_0_7"] = len(sel8)
                args = types.SimpleNamespace(layers=None, heads=None, verify_tile=256, dedup_kv=False,
                                             synthetic_only=True, tasks=None, items=list(range(N_ITEMS)))
                try:
                    plan, layers, _ = mod.build_plan(args, model, sel, inputs, software={}, numerics={})
                    res["build_plan"] = dict(ok=True, model_family=plan["model_family"], n_layers=len(layers),
                                             selected=len(plan["selected_sequences"]),
                                             input_mode=plan["input_mode"])
                except ValueError as exc:
                    res["build_plan"] = dict(ok=False, error=str(exc))
                res["accepted"] = bool(res["selection_order_ok"] and len(sel) == 3 * N_ITEMS)
            except Exception as exc:  # noqa: BLE001
                res.update(accepted=False, error=f"{type(exc).__name__}: {exc}")
            e[name] = res
        try:
            mods["runpod_capture_r3"].rc0.load_inputs(d)
            e["five_task_loader_without_synthetic_only"] = "accepted (unexpected)"
        except Exception as exc:  # noqa: BLE001
            e["five_task_loader_without_synthetic_only"] = f"rejected as expected: {type(exc).__name__}"
        out[run] = e
    import torch
    passed = all(out[r]["runpod_capture_r3"]["accepted"] for r in RUNS) and all(
        out[r].get("runpod_capture_r3m", {"accepted": True})["accepted"] for r in RUNS)
    return dict(torch=torch.__version__, device="cpu (no model loaded)", runs=out, passed=passed)


# ----------------------------------------------------------------------------- cross-model (v)
def cross_model(base):
    metas = {run: {r["seq_id"]: r for r in read_json(os.path.join(base, "wl", run, "meta.json"))} for run in RUNS}
    fields = dict(niah=("needles", "target", "answer", "question", "variant"),
                  vt=("definitions", "var", "answer", "question", "n_chains", "nodes_per_chain", "hop_count"),
                  fwe=("word_pool", "top3"))
    prov = ("generator_index", "filler_segment", "filler_char_range", "filler_segment_sha256")
    res, bad = {}, []
    for task in TASKS:
        same, counts_equal = 0, 0
        for k in range(N_ITEMS):
            sid = f"{task}_{k}"
            rows = [metas[run][sid] for run in RUNS]
            ok = all(all(r[f] == rows[0][f] for f in fields[task]) for r in rows) and all(
                all(r["setb_provenance"].get(p) == rows[0]["setb_provenance"].get(p) for p in prov) for r in rows)
            same += ok
            if task == "fwe":
                counts_equal += all(r["word_counts"] == rows[0]["word_counts"] for r in rows)
            if not ok:
                bad.append(sid)
        res[task] = dict(items=N_ITEMS, same_underlying_item=same, fields=list(fields[task]) + list(prov))
        if task == "fwe":
            res[task]["word_counts_equal_across_models"] = counts_equal
    return dict(tasks=res, mismatches=bad, passed=not bad)


# ----------------------------------------------------------------------------- build
def cmd_build(a):
    require_stack()
    require_code()
    base = os.path.abspath(a.base)
    if base.startswith(REPO + os.sep):
        sys.exit("--base must be outside the repository")
    ctl = read_json(a.control_report)
    if not ctl.get("passed"):
        sys.exit("control report does not PASS")
    t0 = now()
    text, bounds = setb_text()
    if 2 * N_ITEMS * SEGMENT_CHARS > len(text):
        sys.exit("Set B text too short for 32 disjoint segments")
    refs = dict(dev=content_reference(DEV_WL), setA=content_reference(FRESH_WL))
    workers = min(a.workers, 4)
    ctx = mp.get_context("spawn")
    extra = {t: {} for t in TASKS}                 # token-sha conflicts found later: {task: {g: reasons}}
    n_cand = N_CAND0
    for attempt in range(4):
        with ctx.Pool(workers) as pool:
            cand = dict(pool.map(_cand_worker, [(r, base, n_cand) for r in RUNS]))
        conflicts = {t: {} for t in TASKS}
        for run, rows in cand.items():
            for r in rows:
                reasons = conflict_reasons(r, refs)
                if reasons:
                    t, g = r["workload"], int(r["seq_id"].rsplit("_", 1)[1])
                    conflicts[t].setdefault(g, {})[run] = reasons
        for t in TASKS:
            for g, why in extra[t].items():
                conflicts[t].setdefault(g, {}).update(why)
        order = {t: [g for g in range(n_cand) if g not in conflicts[t]] for t in TASKS}
        if any(len(order[t]) < N_ITEMS for t in TASKS):
            n_cand *= 2
            continue
        with ctx.Pool(workers) as pool:
            items = dict(pool.map(_item_worker, [(r, base, n_cand, order) for r in RUNS]))
        with ctx.Pool(workers) as pool:
            stats = dict(pool.map(_stats_worker, [(r, base) for r in RUNS]))
        new = False
        for run, st in stats.items():
            for sid, labs in st["token_sha_conflicts"].items():
                t, k = sid.rsplit("_", 1)
                g = order[t][int(k)]
                extra[t].setdefault(g, {})[run] = [f"{lab}: token sha256 equal" for lab in labs]
                new = True
        if not new:
            break
    else:
        sys.exit("could not resolve conflicts")
    root = os.path.join(base, "wl")
    loader = loader_check(root)
    xmodel = cross_model(base)
    # zero-overlap re-check on the final rows (as build_fresh check)
    final_conf = {}
    for run in RUNS:
        for r in read_json(os.path.join(root, run, "meta.json")):
            c = conflict_reasons(r, refs)
            if c:
                final_conf.setdefault(run, {})[r["seq_id"]] = c
    runs = {}
    for run in RUNS:
        d = os.path.join(root, run)
        files = {n: sha256_file(os.path.join(d, n)) for n in sorted(os.listdir(d))}
        meta = read_json(os.path.join(d, "meta.json"))
        runs[run] = dict(
            model=read_json(os.path.join(d, "model_manifest.json"))["model"],
            revision=read_json(os.path.join(d, "model_manifest.json"))["model_revision"],
            setA_run=RUNS[run], model_manifest_equal_setA=files["model_manifest.json"]
            == sha256_file(os.path.join(FRESH_WL, RUNS[run], "model_manifest.json")),
            tokenizer_json_sha256=stats[run]["tokenizer_json_sha256"],
            n_files=len(files), bytes=sum(os.path.getsize(os.path.join(d, n)) for n in files), files=files,
            items={r["seq_id"]: dict(question_start=r["question_start"], body_start=r["body_start"],
                                     body_stop=r["body_stop"], question_token_count=r["question_token_count"],
                                     input_sha256=r["input_sha256"], answer=r.get("answer", r.get("top3")),
                                     **{k: v for k, v in r["setb_provenance"].items()
                                        if k in ("generator_index", "filler_segment", "filler_char_range",
                                                 "filler_tokens_used", "segment_tokens",
                                                 "filler_used_char_range", "filler_used_books")})
                   for r in meta},
            fwe_filler_independence=items[run]["fwe_filler_independence"])
    checks = dict(
        i_overlap_vs_dev_setA_oldbooks={run: dict(
            references=stats[run]["references"], dev_runs_same_tokenizer=stats[run]["dev_runs_same_tokenizer"],
            setA_runs_same_tokenizer=stats[run]["setA_runs_same_tokenizer"], setb=stats[run]["overlap"],
            calibration_setA_items_0_15=stats[run]["calibration_setA_items_0_15"]) for run in RUNS},
        ii_within_setb={run: dict(setb=stats[run]["within_setb"],
                                  calibration_setA_items_0_15=stats[run]["within_setA_items_0_15"]) for run in RUNS},
        iii_length_bos={run: stats[run]["length_bos"] for run in RUNS},
        iv_capture_loader=loader,
        v_same_item_across_models=xmodel,
        zero_overlap_rules=dict(
            final_rows_conflicts=final_conf,
            token_sha_conflicts={run: stats[run]["token_sha_conflicts"] for run in RUNS},
            token_sha_duplicates_within_run={run: stats[run]["token_sha_duplicates_within_run"] for run in RUNS}),
        filler_provenance="per item (build): every meta field except input_sha256 equals the reference build "
                          "(other filler); body tokens outside the definition spans == first tokens of the "
                          "item's segment; segment tokens >= filler tokens used (no wrap); FWE bytes identical "
                          "under every segment",
        hash_seed_disagreements={run: stats[run]["hash_seed_disagreements"] for run in RUNS},
        hash_exact_selftest={run: stats[run]["hash_exact_selftest"] for run in RUNS},
        control=dict(report_sha256=sha256_file(a.control_report), passed=ctl["passed"],
                     runs={r: {k: v for k, v in e.items() if k != "mismatches"} for r, e in ctl["runs"].items()}))
    passed = (loader["passed"] and xmodel["passed"] and not final_conf
              and all(not stats[r]["token_sha_conflicts"] and stats[r]["token_sha_duplicates_within_run"] == 0
                      and stats[r]["length_bos"]["passed"] and stats[r]["hash_seed_disagreements"] == 0
                      and stats[r]["hash_exact_selftest"]["all_equal"]
                      and not items[r]["fwe_filler_independence"]["mismatches"] for r in RUNS))
    seg_table = {f"{t}_{k}": dict(segment=segment_of(t, k), char_range=list(segment_range(segment_of(t, k))),
                                  books=books_of(*segment_range(segment_of(t, k)), bounds))
                 for t in FILLER_TASKS for k in range(N_ITEMS)}
    manifest = dict(
        schema="wl-setb-v1", purpose="Set B: synthetic NIAH/VT/FWE inputs whose filler comes from books never "
                                     "used in this project, a different segment per item (ICLR 2027 author response)",
        created_utc=now(), build_started_utc=t0, seed=SEED, dev_seed=DEV_SEED, setA_seed=FRESH_SEED,
        seq_len=SEQ_LEN, n_items_per_task=N_ITEMS, tasks=list(TASKS), builder_sha256=builder_hashes(),
        environment=environment(),
        sources=dict(sources_setb_json_sha256=sha256_file(SOURCES_JSON),
                     books={rel: e["sha256"] for rel, e in read_json(SOURCES_JSON)["files"].items()},
                     filler_text_sha256=read_json(SOURCES_JSON)["filler_text"]["sha256"],
                     filler_text_chars=len(text), book_char_ranges=[list(b) for b in bounds]),
        segment_rule=dict(segment_chars=SEGMENT_CHARS,
                          rule="item (task, k), task in {niah, vt}: s = 2k + (0 niah, 1 vt); filler_text = "
                               "T[s*C:(s+1)*C], T = ' '.join(_fetch_book(g) for g in (1023, 599, 1400)); "
                               "segments 0..31 disjoint; FWE: no filler",
                          assignment=seg_table),
        selection=dict(rule="generator indices g = 0, 1, ... in order, skipping every g that conflicts for any "
                            "of the three models (build_fresh rules vs iclr.rank/data/wl and data/wl_fresh); "
                            "seq_id <task>_k = k-th kept g",
                       n_candidates=n_cand, generator_indices={t: order[t][:N_ITEMS] for t in TASKS},
                       conflicts={t: {str(g): why for g, why in sorted(conflicts[t].items())
                                      if g <= order[t][N_ITEMS - 1]} for t in TASKS},
                       n_conflicts_before_last_used={t: sum(1 for g in conflicts[t] if g <= order[t][N_ITEMS - 1])
                                                     for t in TASKS}),
        conflict_references={k: dict(runs=v["runs"], n_rows=v["n_rows"], n_niah_values=len(v["niah_values"]),
                                     n_vt_values=len(v["vt_values"]), n_vt_names=len(v["vt_names"]),
                                     n_fwe_top3_sets=len(v["fwe_top3"])) for k, v in refs.items()},
        overlap_method=dict(ngram=NGRAM, unit="token 8-grams of the run's own tokenizer, positions 0..N-8",
                            fraction="share of an item's 8-gram windows whose 8-gram occurs in the reference",
                            masks=dict(all="every window", filler="windows entirely inside filler tokens "
                                       "(body minus definition spans; niah/vt only)",
                                       hist_q=f"windows ending at or before the quarter window start {QSTART} "
                                              "(the history measured in experiment-recon.md 4.4)"),
                            references=dict(dev="every .npy of iclr.rank/data/wl/* with the same tokenizer.json",
                                            setA="every .npy of data/wl_fresh/* with the same tokenizer.json",
                                            old_books="whole text of Gutenberg 1399/996/28054 (the old filler "
                                                      "books), tokenized"),
                            hashing="two independent 64-bit splitmix64-chained hashes; counts must agree"),
        checks=checks, passed=bool(passed), runs=runs)
    write_json(os.path.join(root, MANIFEST), manifest)
    lines = [f"{h}  {run}/{n}" for run in sorted(runs) for n, h in sorted(runs[run]["files"].items())]
    with open(os.path.join(root, SUMS), "w") as f:
        f.write("\n".join(lines) + "\n")
    print_summary(manifest)
    return 0 if passed else 1


def print_summary(man):
    for run in RUNS:
        o = man["checks"]["i_overlap_vs_dev_setA_oldbooks"][run]
        w = man["checks"]["ii_within_setb"][run]["setb"]
        for task in TASKS:
            line = [run, task]
            for ref in ("dev", "setA", "old_books"):
                s = o["setb"][ref][task]["all"]
                line.append(f"{ref}:max={s['max']:.4f},mean={s['mean']:.4f}" if s else f"{ref}:n/a")
            f = o["setb"]["setA"][task]["filler"]
            line.append(f"setA-filler:max={f['max']:.4f}" if f else "")
            u = w["vs_union_of_other_items"][task]["all"]
            line.append(f"others:max={u['max']:.4f},mean={u['mean']:.4f}")
            print(" ".join(line))
    print("loader", man["checks"]["iv_capture_loader"]["passed"], "cross-model",
          man["checks"]["v_same_item_across_models"]["passed"], "PASS" if man["passed"] else "FAIL", flush=True)


# ----------------------------------------------------------------------------- publish / verify
def cmd_publish(a):
    src = os.path.join(os.path.abspath(a.base), "wl")
    man = read_json(os.path.join(src, MANIFEST))
    if not man["passed"]:
        sys.exit("MANIFEST does not PASS")
    if os.path.exists(OUT_ROOT) and os.listdir(OUT_ROOT):
        sys.exit(f"{OUT_ROOT} exists and is not empty; refusing to overwrite")
    os.makedirs(OUT_ROOT, exist_ok=True)
    for run, e in man["runs"].items():
        os.makedirs(os.path.join(OUT_ROOT, run))
        if sorted(os.listdir(os.path.join(src, run))) != sorted(e["files"]):
            sys.exit(f"{run}: staged files differ from MANIFEST")
        for n in e["files"]:
            shutil.copyfile(os.path.join(src, run, n), os.path.join(OUT_ROOT, run, n))
    for n in (MANIFEST, SUMS):
        shutil.copyfile(os.path.join(src, n), os.path.join(OUT_ROOT, n))
    bad = [f"{run}/{n}" for run, e in man["runs"].items() for n, h in e["files"].items()
           if sha256_file(os.path.join(OUT_ROOT, run, n)) != h]
    if bad:
        sys.exit(f"verification failed: {bad[:5]}")
    print(f"published {sum(len(e['files']) for e in man['runs'].values())} files to {OUT_ROOT}")
    return 0


def cmd_verify(a):
    man_path = os.path.join(OUT_ROOT, MANIFEST)
    man = read_json(man_path)
    inv = {}
    for run, e in man["runs"].items():
        d = os.path.join(OUT_ROOT, run)
        names = sorted(os.listdir(d))
        inv[run] = dict(files_match=names == sorted(e["files"]),
                        sha_match=all(sha256_file(os.path.join(d, n)) == h for n, h in e["files"].items()),
                        n_files=len(names))
    sums = open(os.path.join(OUT_ROOT, SUMS)).read().split("\n")
    sums_ok = all(sha256_file(os.path.join(OUT_ROOT, ln.split("  ", 1)[1])) == ln.split("  ", 1)[0]
                  for ln in sums if ln)
    loader = loader_check(OUT_ROOT)
    passed = all(v["files_match"] and v["sha_match"] for v in inv.values()) and sums_ok and loader["passed"]
    rep = dict(kind="setb-verify", created_utc=now(), root=os.path.relpath(OUT_ROOT, REPO),
               manifest_sha256=sha256_file(man_path), inventory=inv, sha256sums_ok=sums_ok,
               capture_loader=loader, passed=passed)
    write_json(os.path.join(OUT_ROOT, "VERIFY.json"), rep)
    print("verify", json.dumps(inv), "loader", loader["passed"], "PASS" if passed else "FAIL")
    return 0 if passed else 1


def cmd_all(a):
    rep = os.path.join(os.path.abspath(a.base), "control.json")
    for step in (lambda: cmd_control(argparse.Namespace(base=a.base, report=rep, workers=a.workers)),
                 lambda: cmd_build(argparse.Namespace(base=a.base, control_report=rep, workers=a.workers)),
                 lambda: cmd_publish(argparse.Namespace(base=a.base)),
                 lambda: cmd_verify(argparse.Namespace())):
        rc = step()
        if rc:
            return rc
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("control"); p.add_argument("--base", required=True); p.add_argument("--report", required=True)
    p.add_argument("--workers", type=int, default=3)
    p = sub.add_parser("build"); p.add_argument("--base", required=True); p.add_argument("--control-report", required=True)
    p.add_argument("--workers", type=int, default=3)
    p = sub.add_parser("publish"); p.add_argument("--base", required=True)
    sub.add_parser("verify")
    p = sub.add_parser("all"); p.add_argument("--base", required=True); p.add_argument("--workers", type=int, default=3)
    a = ap.parse_args(argv)
    return dict(control=cmd_control, build=cmd_build, publish=cmd_publish, verify=cmd_verify, all=cmd_all)[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
