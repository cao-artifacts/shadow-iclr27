"""Build evaluation sequences: PG19-style books, RULER-style NIAH retrieval,
FWE aggregation, variable-tracking multi-hop. Saves token arrays + metadata.

Sequences are exactly cfg.seq_len tokens. Deterministic under seed.
"""
import argparse
import hashlib
import json
import os
import random
import re
import urllib.request

import numpy as np

# (gutenberg_id, short name). First 6 = eval books, last 6 = haystack filler.
EVAL_BOOKS = [(2600, "war_and_peace"), (135, "les_miserables"), (1184, "monte_cristo"),
              (145, "middlemarch"), (2701, "moby_dick"), (766, "david_copperfield")]
FILLER_BOOKS = [(1399, "anna_karenina"), (996, "don_quixote"), (28054, "karamazov"),
                (1023, "bleak_house"), (599, "vanity_fair"), (1400, "great_expectations")]

NOUNS = ("apple bridge candle dragon engine falcon garden hammer island jungle kettle "
         "ladder mirror needle orchid pillow quiver rocket saddle temple umbrella violin "
         "walnut anchor beacon canyon dolphin ember fountain glacier harbor iceberg").split()

WORD_POOL = ("time year people way day man thing woman life child world school state family "
             "student group country problem hand part place case week company system program "
             "question work government number night point home water room mother area money "
             "story fact month lot right study book eye job word business issue side kind head "
             "house service friend father power hour game line end member law car city name "
             "team minute idea body information back parent face others level office door "
             "health person art war history party result change morning reason research girl "
             "guy moment air teacher force education").split()


def _fetch_book(gid: int, cache_dir: str) -> str:
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"pg{gid}.txt")
    if not os.path.exists(path):
        urls = [f"https://www.gutenberg.org/cache/epub/{gid}/pg{gid}.txt",
                f"https://www.gutenberg.org/files/{gid}/{gid}-0.txt",
                f"https://gutenberg.pglaf.org/cache/epub/{gid}/pg{gid}.txt"]
        last = None
        for u in urls:
            try:
                req = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0 research"})
                with urllib.request.urlopen(req, timeout=60) as r:
                    data = r.read().decode("utf-8", errors="ignore")
                if len(data) > 200_000:
                    with open(path, "w") as f:
                        f.write(data)
                    break
            except Exception as e:  # noqa: BLE001
                last = e
        else:
            raise RuntimeError(f"could not fetch gutenberg {gid}: {last}")
    text = open(path).read()
    m = re.search(r"\*\*\* START OF.*?\*\*\*", text, re.S)
    if m:
        text = text[m.end():]
    m = re.search(r"\*\*\* END OF", text)
    if m:
        text = text[:m.start()]
    return re.sub(r"\s+", " ", text).strip()


def _take_tokens(tok, text: str, n: int, offset_tokens: int = 0) -> list:
    ids = tok(text, add_special_tokens=False)["input_ids"]
    if len(ids) < offset_tokens + n:
        raise RuntimeError(f"book too short: {len(ids)} < {offset_tokens + n}")
    return ids[offset_tokens: offset_tokens + n]


def _fill_to_budget(tok, filler_ids: list, pieces: list, budget: int) -> list:
    """Interleave text pieces (already token lists) into filler up to exactly budget tokens.

    pieces: list of (depth_fraction, token_list). Returns token list of length budget.
    """
    pieces = sorted(pieces, key=lambda p: p[0])
    total_piece = sum(len(p[1]) for p in pieces)
    fill_needed = budget - total_piece
    assert fill_needed >= 0, "pieces exceed budget"
    out, prev = [], 0.0
    for frac, ids in pieces:
        seg = int(fill_needed * (frac - prev))
        out.extend(filler_ids[len(out): len(out) + seg][:seg])
        # if filler exhausted, wrap
        while len(out) < seg and filler_ids:
            out.extend(filler_ids[: seg - len(out)])
        out.extend(ids)
        prev = frac
    rest = budget - len(out)
    out.extend((filler_ids * 3)[len(out) % len(filler_ids): len(out) % len(filler_ids) + rest])
    return out[:budget]


def _finalize(ids: list, tok, seq_len: int) -> np.ndarray:
    """Trim to seq_len and prepend BOS if the model uses one (Llama-3.2 does)."""
    ids = list(ids[:seq_len])
    if tok.bos_token_id is not None:
        ids = [tok.bos_token_id] + ids[: seq_len - 1]
    assert len(ids) == seq_len, len(ids)
    return np.asarray(ids, dtype=np.int64)


def build_all(model_name: str, seq_len: int, out_dir: str, cache_dir: str, seed: int = 1234,
              n_pg19: int = 6, n_niah: int = 6, n_fwe: int = 3, n_vt: int = 3):
    from transformers import AutoTokenizer
    rng = random.Random(seed + seq_len)
    tok = AutoTokenizer.from_pretrained(model_name)
    os.makedirs(out_dir, exist_ok=True)
    meta = []

    filler_text = " ".join(_fetch_book(gid, cache_dir) for gid, _ in FILLER_BOOKS[:3])
    filler_ids = tok(filler_text, add_special_tokens=False)["input_ids"][: seq_len * 3]

    # ---- PG19 books
    for i in range(n_pg19):
        gid, name = EVAL_BOOKS[i % len(EVAL_BOOKS)]
        ids = _take_tokens(tok, _fetch_book(gid, cache_dir), seq_len, offset_tokens=1000)
        sid = f"pg19_{i}"
        np.save(os.path.join(out_dir, sid + ".npy"), _finalize(ids, tok, seq_len))
        meta.append({"seq_id": sid, "workload": "pg19", "book": name})

    # ---- NIAH multi-key retrieval
    for i in range(n_niah):
        nouns = rng.sample(NOUNS, 8)
        needles = []
        answers = {}
        for j, noun in enumerate(nouns):
            num = rng.randint(1_000_000, 9_999_999)
            answers[noun] = num
            depth = 0.08 + 0.84 * (j + rng.random() * 0.5) / 8.0
            ntxt = f" One of the special magic numbers for {noun} is: {num}. "
            needles.append((depth, tok(ntxt, add_special_tokens=False)["input_ids"]))
        target = rng.choice(nouns)
        q = (f"\n\nQuestion: What is the special magic number for {target} mentioned in "
             f"the provided text? Answer: The special magic number for {target} is")
        q_ids = tok(q, add_special_tokens=False)["input_ids"]
        body = _fill_to_budget(tok, filler_ids, needles, seq_len - len(q_ids))
        ids = body + q_ids
        sid = f"niah_{i}"
        np.save(os.path.join(out_dir, sid + ".npy"), _finalize(ids, tok, seq_len))
        meta.append({"seq_id": sid, "workload": "niah", "target": target,
                     "answer": answers[target]})

    # ---- FWE frequent-words aggregation (zipf words, ask top-3)
    for i in range(n_fwe):
        words = rng.sample(WORD_POOL, 40)
        weights = np.array([1.0 / (k + 2.0) ** 1.15 for k in range(len(words))])
        # top-3 get boosted so the answer is unambiguous
        weights[:3] *= 3.0
        weights /= weights.sum()
        q = ("\n\nQuestion: Do not provide any explanation. Please ignore the dots '....'. "
             "What are the three most frequently appeared words in the above coded text? "
             "Answer: According to the coded text above, the three most frequently appeared "
             "words are:")
        q_ids = tok(q, add_special_tokens=False)["input_ids"]
        body_ids: list = []
        wrng = np.random.RandomState(seed + 77 * i)
        while len(body_ids) < seq_len - len(q_ids):
            w = words[int(wrng.choice(len(words), p=weights))]
            piece = w + " ...." if wrng.random() < 0.5 else w + " . "
            body_ids.extend(tok(" " + piece, add_special_tokens=False)["input_ids"])
        ids = body_ids[: seq_len - len(q_ids)] + q_ids
        sid = f"fwe_{i}"
        np.save(os.path.join(out_dir, sid + ".npy"), _finalize(ids, tok, seq_len))
        meta.append({"seq_id": sid, "workload": "fwe", "top3": words[:3]})

    # ---- VT variable tracking (chained assignments)
    for i in range(n_vt):
        nchain, hops = 12, 4
        pieces, answer_var, answer_val = [], None, None
        for c in range(nchain):
            val = rng.randint(10000, 99999)
            names = [f"X{rng.randint(100, 999)}{chr(65 + rng.randrange(26))}{c}" for _ in range(hops)]
            txts = [f" VAR {names[0]} = {val} ."]
            for h in range(1, hops):
                txts.append(f" VAR {names[h]} = VAR {names[h - 1]} .")
            if c == 0:
                answer_var, answer_val = names[-1], val
            for h, t in enumerate(txts):
                depth = 0.05 + 0.9 * rng.random()
                pieces.append((depth, tok(t, add_special_tokens=False)["input_ids"]))
        q = (f"\n\nQuestion: Find the value of VAR {answer_var} from the chained "
             f"assignments in the text above. Answer: VAR {answer_var} =")
        q_ids = tok(q, add_special_tokens=False)["input_ids"]
        body = _fill_to_budget(tok, filler_ids, pieces, seq_len - len(q_ids))
        ids = body + q_ids
        sid = f"vt_{i}"
        np.save(os.path.join(out_dir, sid + ".npy"), _finalize(ids, tok, seq_len))
        meta.append({"seq_id": sid, "workload": "vt", "var": answer_var, "answer": answer_val})

    for m in meta:
        m["seq_len"] = seq_len
        m["model"] = model_name
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"[workloads] wrote {len(meta)} seqs of {seq_len} tokens to {out_dir}")
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--seq-len", type=int, required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--cache-dir", default="/runpod-volume/books")
    args = ap.parse_args()
    build_all(args.model, args.seq_len, args.out_dir, args.cache_dir)
