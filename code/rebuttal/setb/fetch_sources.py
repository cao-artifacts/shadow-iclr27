#!/usr/bin/env python3
"""Set B (ICLR 2027 author response): fetch the external sources of the Set B synthetic inputs.

  books       Download Project Gutenberg #1023 (Bleak House), #599 (Vanity Fair), #1400 (Great Expectations),
              the books of workloads.FILLER_BOOKS[3:] that this project never used, as plain text into
              data/sources_rebuttal/books/pg<id>.txt (raw bytes, sequentially, SLEEP_S seconds apart, generic
              User-Agent).  First checks that the three books are unused (data/sources/sources.json,
              sources_fresh.json, data/sources/books, the same files of iclr.rank, and the `filler` block of
              every workload_manifest.json under iclr.rank/data/wl and data/wl_fresh).  Writes
              data/sources_rebuttal/sources_setb.json: sha256 of every raw file, of the stripped text that the
              archived workloads._fetch_book returns, and of the Set B filler text " ".join(stripped books).
              Refuses to overwrite an existing different file.
  tokenizers  Download ONLY the tokenizer files listed in data/wl_fresh/<run>/model_manifest.json
              (`tokenizer_files_sha256`) at the pinned revision into $HF_HOME and check every sha256.
              Needs HF_TOKEN in the environment for the gated Mistral repository (never printed).

Run with the pinned tokenizer stack (see README.md); PYTHONDONTWRITEBYTECODE=1.
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import hashlib
import json
import os
import sys
import time
import urllib.request

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
RANK = os.path.join(REPO, "iclr.rank")
FD_CODE = os.path.join(REPO, "code", "main_campaign", "code")
if FD_CODE not in sys.path:
    sys.path.insert(0, FD_CODE)

import workloads  # noqa: E402  (archived; imported, never edited)

SRC_DIR = os.path.join(REPO, "data", "sources_rebuttal")
BOOKS_DIR = os.path.join(SRC_DIR, "books")
SOURCES_JSON = os.path.join(SRC_DIR, "sources_setb.json")
BOOK_IDS = (1023, 599, 1400)
URL = "https://www.gutenberg.org/cache/epub/{gid}/pg{gid}.txt"
USER_AGENT = "Mozilla/5.0"
SLEEP_S = 5
FRESH = os.path.join(REPO, "data", "wl_fresh")
RUNS = ("fd_llama3b_16k_fresh", "fd_qwen8b_16k_fresh", "fd_mistral7b_16k_fresh")


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(path):
    with open(path, "rb") as f:
        return sha256_bytes(f.read())


def now():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, sort_keys=True, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, path)


def unused_evidence():
    """The three new books must not occur in any source manifest, books dir or filler block."""
    ev, bad = {}, []
    names = {f"pg{g}.txt" for g in BOOK_IDS}
    for root, label in ((os.path.join(REPO, "data", "sources"), "data/sources"),
                        (os.path.join(RANK, "data", "sources"), "iclr.rank/data/sources")):
        listed = []
        for fn in ("sources.json", "sources_fresh.json"):
            p = os.path.join(root, fn)
            if os.path.isfile(p):
                with open(p, encoding="utf-8") as f:
                    listed += sorted(json.load(f)["files"])
        books = sorted(os.listdir(os.path.join(root, "books")))
        ev[label] = dict(manifest_files=listed, books_dir=books)
        bad += [x for x in listed + books if os.path.basename(x) in names]
    fillers = {}
    for wm in sorted(glob.glob(os.path.join(RANK, "data", "wl", "*", "workload_manifest.json"))
                     + glob.glob(os.path.join(FRESH, "*", "workload_manifest.json"))):
        with open(wm, encoding="utf-8") as f:
            filler = json.load(f).get("filler")
        rel = os.path.relpath(os.path.dirname(wm), REPO)
        fillers[rel] = None if filler is None else filler.get("book_ids")
        if filler is not None and set(filler.get("book_ids") or []) & set(BOOK_IDS):
            bad.append(rel)
    ev["workload_manifest_filler_book_ids"] = fillers
    with open(os.path.join(FRESH, "MANIFEST.json"), encoding="utf-8") as f:
        ev["wl_fresh_MANIFEST_filler_book_ids"] = json.load(f)["params"]["filler_book_ids"]
    if set(ev["wl_fresh_MANIFEST_filler_book_ids"]) & set(BOOK_IDS):
        bad.append("data/wl_fresh/MANIFEST.json")
    ev["archived_FILLER_BOOKS"] = [list(x) for x in workloads.FILLER_BOOKS]
    ev["used_by_archived_builder"] = "FILLER_BOOKS[:3] (fulldepth_workloads.build_synthetic)"
    ev["new_books"] = [list(x) for x in workloads.FILLER_BOOKS[3:]]
    if [g for g, _ in workloads.FILLER_BOOKS[3:]] != list(BOOK_IDS):
        bad.append("FILLER_BOOKS[3:] != (1023, 599, 1400)")
    return ev, bad


def cmd_books(a):
    import locale
    if locale.getpreferredencoding(False).lower().replace("-", "") != "utf8":
        sys.exit("workloads._fetch_book reads with the locale encoding; run under a UTF-8 locale")
    ev, bad = unused_evidence()
    if bad:
        sys.exit(f"new books already used somewhere: {bad}")
    os.makedirs(BOOKS_DIR, exist_ok=True)
    entries = {}
    for k, gid in enumerate(BOOK_IDS):
        path = os.path.join(BOOKS_DIR, f"pg{gid}.txt")
        url = URL.format(gid=gid)
        if os.path.exists(path):
            raw = open(path, "rb").read()
            retrieved = None
        else:
            if k:
                time.sleep(SLEEP_S)
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=120) as r:
                raw = r.read()
            retrieved = now()
            # the archived _fetch_book stores data.decode("utf-8", errors="ignore"); equal bytes iff valid UTF-8
            if raw.decode("utf-8", errors="ignore").encode("utf-8") != raw:
                sys.exit(f"{url}: not valid UTF-8")
            if len(raw.decode("utf-8")) <= 200_000:
                sys.exit(f"{url}: too short")
            tmp = path + ".part"
            with open(tmp, "wb") as f:
                f.write(raw)
            os.replace(tmp, path)
            print(f"downloaded {url} ({len(raw)} B)", flush=True)
        stripped = workloads._fetch_book(gid, BOOKS_DIR)        # archived rule; reads the cached file
        entries[f"books/pg{gid}.txt"] = dict(
            gutenberg_id=gid, name=dict(workloads.FILLER_BOOKS)[gid], url=url, bytes=len(raw),
            sha256=sha256_bytes(raw), retrieved_utc=retrieved,
            stripped_chars=len(stripped), stripped_text_sha256=sha256_bytes(stripped.encode("utf-8")),
            stripped_head=stripped[:120], stripped_tail=stripped[-120:])
    old = None
    if os.path.exists(SOURCES_JSON):
        with open(SOURCES_JSON, encoding="utf-8") as f:
            old = json.load(f)
        for rel, e in entries.items():
            if old["files"][rel]["sha256"] != e["sha256"]:
                sys.exit(f"{rel} differs from sources_setb.json")
            e["retrieved_utc"] = old["files"][rel]["retrieved_utc"]
    filler = " ".join(workloads._fetch_book(gid, BOOKS_DIR) for gid in BOOK_IDS)
    doc = dict(schema="sources-setb-v1", purpose="Set B filler books (ICLR 2027 author response)",
               files=entries, book_order=list(BOOK_IDS),
               strip_rule="workloads._fetch_book (archived): text after '*** START OF ... ***', before "
                          "'*** END OF', whitespace runs collapsed to one space, stripped",
               filler_text=dict(rule='" ".join(_fetch_book(gid) for gid in (1023, 599, 1400))',
                                chars=len(filler), sha256=sha256_bytes(filler.encode("utf-8"))),
               download=dict(client="urllib.request", user_agent=USER_AGENT, sequential=True,
                             sleep_seconds=SLEEP_S),
               unused_check=ev, created_utc=old["created_utc"] if old else now())
    write_json(SOURCES_JSON, doc)
    print(json.dumps({k: (v["bytes"], v["sha256"]) for k, v in entries.items()}, indent=1))
    print("filler", doc["filler_text"])
    return 0


def cmd_tokenizers(a):
    from huggingface_hub import hf_hub_download
    token = os.environ.get("HF_TOKEN") or None
    out = {}
    for run in RUNS:
        with open(os.path.join(FRESH, run, "model_manifest.json"), encoding="utf-8") as f:
            mm = json.load(f)
        got = {}
        for name, want in mm["tokenizer_files_sha256"].items():
            p = hf_hub_download(repo_id=mm["model"], filename=name, revision=mm["tokenizer_revision"],
                                token=token)
            got[name] = sha256_file(p)
            if got[name] != want:
                sys.exit(f"{run}/{name}: sha256 {got[name]} != manifest {want}")
        out[run] = dict(model=mm["model"], revision=mm["tokenizer_revision"], files=got)
        print(run, "tokenizer files OK", sorted(got), flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("books")
    sub.add_parser("tokenizers")
    a = ap.parse_args(argv)
    return dict(books=cmd_books, tokenizers=cmd_tokenizers)[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
