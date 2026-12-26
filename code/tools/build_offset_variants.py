#!/usr/bin/env python3
"""Question-offset input variants for the S71 end-to-end stress test (round-1 plan S71, 17c sec. 2).

Every synthetic end-to-end input (data/wl/fd_*_16k, NIAH and FWE) has N = 16384 tokens and its
question occupies the end of the last gated 32-row block (NIAH from row 18, three inputs from
row 17; FWE from row 5).  A variant moves the question start to row r of a gated block while
keeping N = 16384 (so the last block is still a full gated block):

  * d = (question_start - r) mod 32 tokens are deleted from the end of the body (the d tokens
    immediately before question_start; if they overlap a definition span, the d tokens
    immediately before the earliest overlapped span), and
  * the question grows by exactly d tokens: the first (d - n_split) tokens of a fixed neutral
    sentence (NEUTRAL_TEXT, frozen in 17c) are inserted between the question sentence and the
    final "\\nAnswer:" prompt.  n_split is 1 when the tokenizer merges the sentence's final
    punctuation with the following newline into one token (Llama-3: "?\\n", ".\\n"): inserting
    text between them splits that token into its two canonical tokens, which adds one token.
    The new question segment is encode(Q1) + neutral[:d - n_split] + encode("\\nAnswer:") with
    Q1 = question text before "\\nAnswer:".  (17c sec. 2 assumed "\\nAnswer:" starts with its own
    token; the S71 scope addendum records this correction.)

Assembly is at token level (like fulldepth_workloads._package), never decode-then-encode of the
whole input; the original inputs do not round-trip globally either (needle joints).  Checks
(S71 acceptance (a); 17c sec. 2 and the S71 addendum):
  C1  N = 16384 and new question_start mod 32 == r.
  C2  question segment canonical: encode(decode(q_new)) == q_new and decode(q_new) equals the
      intended text Q1 + neutral_prefix_text + "\\nAnswer:" (the properties the original builder
      asserted for its question suffix).
  C3  every new token joint is stable: the 16-token window around the joint re-encodes to
      itself; if the ORIGINAL input's body/question joint does not re-encode to itself either
      (FWE: a padding "." before "\\n"), the variant passes when each side re-encodes to itself
      and the only difference is a merge across the joint (same kind as in the original).
      If the registered deletion (k = 0) fails, the deletion window is moved k = 1..8 tokens
      earlier (first k that passes; recorded in meta as deletion_shift).
  C4  task semantics: NIAH - all needle statements are present with their values; FWE - the
      rendered CODED TEXT contains only [a-z.\\s], its words are a subset of the original words,
      the recomputed top-3 equals the original top-3 with a strict 3rd/4th gap.
  C5  fulldepth.score(meta_row, gold answer text) is correct.
  C6  deletion does not overlap any definition span; every token outside the deleted window and
      the question segment equals the original token at its shifted position.

Output: <out-root>/<run>_off<r>/ with <seq_id>.npy (int64), meta.json, model_manifest.json
(copied), workload_manifest.json (file sha256 of every .npy) and variant_manifest.json
(construction parameters, tokenizer file sha256, per-input records, check results).

Usage (repo root, `source code/env.sh`):
  python3 code/tools/build_offset_variants.py --run fd_llama3b_16k --targets 0,25 \\
      --tokenizer <snapshot dir of the pinned tokenizer> [--out-root data/wl] [--check-only]
"""
import argparse, datetime as dt, hashlib, json, os, re, shutil, sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "code", "main_campaign", "code"))

# Frozen in docs/research_notes/17c_drift_addendum.md sec. 2 (S18); do not edit.
NEUTRAL_TEXT = (" Please read the question again and answer it using only the information given in "
                "the text above, in the format that the question asks for, and without adding any "
                "explanation, comment or other words.")
ANSWER_SUFFIX = "\nAnswer:"
BLOCK = 32
TASKS = ("niah", "fwe")
JOINT_HALF = 8          # window = 8 tokens on each side of a joint
MAX_SHIFT = 8           # repair: move the deletion window at most this many tokens earlier
SCHEMA = "s71-offset-variant-v1"


def token_sha(ids):
    """Same as fulldepth_workloads._token_sha: little-endian int64 bytes."""
    return hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Tok:
    def __init__(self, path):
        from transformers import AutoTokenizer
        self.path = path
        self.tok = AutoTokenizer.from_pretrained(path)

    def enc(self, text):
        return [int(t) for t in self.tok(text, add_special_tokens=False)["input_ids"]]

    def dec(self, ids):
        return self.tok.decode([int(t) for t in ids], skip_special_tokens=False,
                               clean_up_tokenization_spaces=False)

    def roundtrips(self, ids):
        ids = [int(t) for t in ids]
        return self.enc(self.dec(ids)) == ids


def check_tokenizer_files(tok_dir, manifest):
    want = manifest.get("tokenizer_files_sha256") or {}
    got = {}
    for name, sha in want.items():
        p = os.path.join(tok_dir, name)
        if not os.path.exists(p):
            raise SystemExit(f"tokenizer file {name} missing in {tok_dir}")
        got[name] = file_sha(p)
        if got[name] != sha:
            raise SystemExit(f"tokenizer file {name}: sha256 {got[name]} != manifest {sha}")
    return got


def joint_ok(tk, seq, j, orig_joint_ok):
    """C3 for the joint between seq[j-1] and seq[j]."""
    lo, hi = max(0, j - JOINT_HALF), min(len(seq), j + JOINT_HALF)
    win = list(seq[lo:hi])
    if tk.roundtrips(win):
        return True, "canonical"
    if orig_joint_ok:
        return False, "non-canonical (original joint canonical)"
    left, right = win[:j - lo], win[j - lo:]
    if tk.roundtrips(left) and tk.roundtrips(right):
        return True, "cross-joint merge only (as in the original input)"
    return False, "non-canonical inside one side"


def split_question(tk, question, q_tokens):
    if not question.endswith(ANSWER_SUFFIX):
        raise ValueError(f"question does not end with {ANSWER_SUFFIX!r}")
    q1_text = question[: -len(ANSWER_SUFFIX)]
    q1, q2 = tk.enc(q1_text), tk.enc(ANSWER_SUFFIX)
    if tk.enc(question) != list(q_tokens):
        raise ValueError("stored question tokens are not encode(question)")
    n_split = len(q1) + len(q2) - len(q_tokens)
    if n_split == 0:
        if q1 + q2 != list(q_tokens):
            raise ValueError("question = Q1 + suffix but tokens differ")
    elif n_split == 1:
        # the merged token is q_tokens[len(q1)-1] = decode(q1[-1]) + decode(q2[0])
        k = len(q1) - 1
        if (list(q_tokens[:k]) != q1[:-1] or list(q_tokens[k + 1:]) != q2[1:]
                or tk.dec([q_tokens[k]]) != tk.dec([q1[-1]]) + tk.dec([q2[0]])):
            raise ValueError("unexpected merge pattern at the question/Answer boundary")
    else:
        raise ValueError(f"n_split = {n_split} not in {{0, 1}}")
    return q1_text, q1, q2, n_split


def fwe_counts(tk, body_ids):
    rendered = tk.dec(body_ids)
    if re.search(r"[^a-z.\s]", rendered):
        raise ValueError("FWE body has unexpected characters")
    return Counter(re.findall(r"[a-z]+", rendered))


def strict_top3(counts):
    ranked = sorted(counts.items(), key=lambda p: (-p[1], p[0]))
    if len(ranked) < 4 or ranked[2][1] <= ranked[3][1]:
        raise ValueError("no strict gap between 3rd and 4th word")
    return [w for w, _ in ranked[:3]], ranked[2][1] - ranked[3][1]


def build_one(tk, ids, row, r, neutral_all, orig_joint_ok_cache):
    import fulldepth
    ids = [int(t) for t in ids]
    N, qs = len(ids), int(row["question_start"])
    if N != int(row["N"]) or N % BLOCK:
        raise ValueError("N mismatch or not a multiple of the block")
    d = (qs - r) % BLOCK
    if d == 0:
        raise ValueError("target row equals the current row (identity variant)")
    q_tok = ids[qs:]
    q1_text, q1, q2, n_split = split_question(tk, row["question"], q_tok)
    n_neu = d - n_split
    if n_neu < 0 or n_neu >= len(neutral_all):
        raise ValueError(f"neutral prefix length {n_neu} out of range")
    neu = neutral_all[:n_neu]
    q_new = q1 + neu + q2
    neu_text = tk.dec(neu)
    q_text = q1_text + neu_text + ANSWER_SUFFIX
    checks = {}
    # C2
    checks["C2_question_canonical"] = bool(tk.roundtrips(q_new) and tk.dec(q_new) == q_text)
    spans = sorted(row.get("definition_spans") or [], key=lambda s: s["start"])
    # original joint (body -> question) canonical?
    orig_ok = tk.roundtrips(ids[qs - JOINT_HALF: qs + JOINT_HALF])
    # registered deletion window, moved before the earliest overlapped definition span
    base_stop, rule = qs, "end"
    for sp in spans:
        if sp["start"] < base_stop and sp["stop"] > base_stop - d:
            base_stop, rule = sp["start"], f"before_span:{sp['label']}"
            break
    chosen = None
    for k in range(0, MAX_SHIFT + 1):
        ds, de = base_stop - d - k, base_stop - k
        if ds < int(row["body_start"]):
            break
        if any(sp["start"] < de and sp["stop"] > ds for sp in spans):
            continue
        new = ids[:ds] + ids[de:qs] + q_new
        joints = []
        # joint at the deletion (retained ids[ds-1] | ids[de]); when de == qs it is body|question
        # original analogue of an inner joint: the original region that contained the deleted tokens
        ok1, why1 = joint_ok(tk, new, ds, orig_ok if de == qs else
                             tk.roundtrips(ids[ds - JOINT_HALF: de + JOINT_HALF]))
        joints.append(dict(at=ds, kind="deletion" if de < qs else "body|question", ok=ok1, why=why1))
        if de < qs:   # body|question joint stays the original one, at new index qs - d
            ok2, why2 = joint_ok(tk, new, qs - d, orig_ok)
            joints.append(dict(at=qs - d, kind="body|question", ok=ok2, why=why2))
        if all(j["ok"] for j in joints):
            chosen = (k, ds, de, new, joints)
            break
    if chosen is None:
        raise ValueError("no stable deletion window within the repair range")
    k, ds, de, new, joints = chosen
    checks["C3_joints_stable"] = True
    qs_new = qs - d
    checks["C1_length_and_row"] = bool(len(new) == N and qs_new % BLOCK == r and new[qs_new:] == q_new)
    # C6: untouched tokens equal the originals at their shifted positions
    checks["C6_untouched_tokens"] = bool(new[:ds] == ids[:ds] and new[ds:qs_new] == ids[de:qs]
                                         and not any(sp["start"] < de and sp["stop"] > ds for sp in spans))
    out = {kk: vv for kk, vv in row.items()}
    new_spans = []
    for sp in spans:
        sh = 0 if sp["stop"] <= ds else -d
        new_spans.append(dict(sp, start=sp["start"] + sh, stop=sp["stop"] + sh))
    body_start, body_stop = int(row["body_start"]), int(row["body_stop"])
    if body_stop != qs:
        raise ValueError("body_stop != question_start in the source meta")
    out.update(N=N, seq_len=N, question=q_text, question_start=qs_new,
               question_token_count=len(q_new), question_sha256=token_sha(q_new),
               input_sha256=token_sha(new), body_stop=qs_new, builder_schema=SCHEMA)
    if spans:
        out["definition_spans"] = new_spans
    wl = row["workload"]
    if wl == "niah":
        found = re.findall(r"The special magic number for ([a-z]+) is (\d+)\.",
                           tk.dec(new[body_start:qs_new]))
        checks["C4_semantics"] = bool({kk: int(v) for kk, v in found} == {kk: int(v) for kk, v in
                                                                          row["needles"].items()}
                                      and len(found) == len(row["needles"]))
        gold_text = str(row["answer"])
    elif wl == "fwe":
        counts = fwe_counts(tk, new[body_start:qs_new])
        orig_words = set(row["word_counts"])
        top3, gap = strict_top3(counts)
        checks["C4_semantics"] = bool(set(counts) <= orig_words and set(top3) == set(row["top3"]))
        out.update(word_counts=dict(sorted(counts.items())), complete_word_count=sum(counts.values()),
                   top3=list(row["top3"]), top3_boundary_gap=gap)
        gold_text = " ".join(row["top3"])
    else:
        raise ValueError(f"task {wl} not supported")
    sc = fulldepth.score(out, gold_text)
    checks["C5_gold_scores_correct"] = bool(sc["correct"])
    out["offset_variant"] = dict(
        target_row=r, s=d, n_split=n_split, n_neutral=n_neu, neutral_prefix_text=neu_text,
        deletion=[ds, de], deletion_rule=rule, deletion_shift=k, deleted_text=tk.dec(ids[ds:de]),
        joints=joints, orig_question_start=qs, orig_input_sha256=row["input_sha256"],
        orig_question=row["question"], checks=checks)
    if not all(checks.values()):
        raise ValueError(f"{row['seq_id']} r={r}: failed checks {checks}")
    return np.asarray(new, dtype=np.int64), out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True, help="source run under <src-root>, e.g. fd_llama3b_16k")
    ap.add_argument("--src-root", default=os.path.join(REPO, "data", "wl"))
    ap.add_argument("--out-root", default=os.path.join(REPO, "data", "wl"))
    ap.add_argument("--targets", default="0,25", help="comma-separated target rows")
    ap.add_argument("--tasks", default=",".join(TASKS))
    ap.add_argument("--tokenizer", required=True, help="snapshot dir of the pinned tokenizer")
    ap.add_argument("--check-only", action="store_true",
                    help="rebuild in memory and compare with the files already in <out-root>")
    a = ap.parse_args(argv)
    src = os.path.join(a.src_root, a.run)
    with open(os.path.join(src, "model_manifest.json")) as f:
        manifest = json.load(f)
    tok_sha = check_tokenizer_files(a.tokenizer, manifest)
    tk = Tok(a.tokenizer)
    neutral_all = tk.enc(NEUTRAL_TEXT)
    if len(neutral_all) <= 28:
        raise SystemExit("NEUTRAL_TEXT must have more than 28 tokens (17c sec. 2)")
    with open(os.path.join(src, "meta.json")) as f:
        meta = [m for m in json.load(f) if m["workload"] in set(a.tasks.split(","))]
    import transformers
    summary = {}
    rc = 0
    for r in [int(x) for x in a.targets.split(",")]:
        run_out = f"{a.run}_off{r}"
        odir = os.path.join(a.out_root, run_out)
        rows, arrays = [], {}
        for m in meta:
            ids = np.load(os.path.join(src, m["seq_id"] + ".npy"), allow_pickle=False)
            arr, row = build_one(tk, ids, m, r, neutral_all, {})
            rows.append(row)
            arrays[m["seq_id"]] = arr
        stats = dict(
            n_inputs=len(rows),
            by_task={t: sum(1 for x in rows if x["workload"] == t) for t in TASKS},
            s_values=dict(Counter(f"{x['workload']}:s={x['offset_variant']['s']}" for x in rows)),
            deletion_rules=dict(Counter(x["offset_variant"]["deletion_rule"] for x in rows)),
            deletion_shifts=dict(Counter(str(x["offset_variant"]["deletion_shift"]) for x in rows)),
            joint_kinds=dict(Counter(j["why"] for x in rows for j in x["offset_variant"]["joints"])),
            all_checks_pass=all(all(x["offset_variant"]["checks"].values()) for x in rows))
        if a.check_only:
            mismatch = []
            with open(os.path.join(odir, "meta.json")) as f:
                old = {x["seq_id"]: x for x in json.load(f)}
            for row in rows:
                sid = row["seq_id"]
                old_arr = np.load(os.path.join(odir, sid + ".npy"), allow_pickle=False)
                if not np.array_equal(old_arr, arrays[sid]) or old.get(sid) != json.loads(json.dumps(row)):
                    mismatch.append(sid)
            stats["check_only_mismatch"] = mismatch
            rc |= int(bool(mismatch))
            summary[run_out] = stats
            print(f"[check-only] {run_out}: {len(rows)} inputs, mismatches {len(mismatch)}", flush=True)
            continue
        os.makedirs(odir, exist_ok=True)
        files = {}
        for sid, arr in sorted(arrays.items()):
            p = os.path.join(odir, sid + ".npy")
            np.save(p, arr, allow_pickle=False)
            files[sid + ".npy"] = file_sha(p)
        with open(os.path.join(odir, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=1, sort_keys=True)
            f.write("\n")
        shutil.copyfile(os.path.join(src, "model_manifest.json"), os.path.join(odir, "model_manifest.json"))
        wm = dict(config=dict(model=manifest["model"], source_run=a.run, target_row=r, seq_len=16384,
                              tasks=sorted(set(a.tasks.split(",")))), files=files)
        with open(os.path.join(odir, "workload_manifest.json"), "w") as f:
            json.dump(wm, f, indent=1, sort_keys=True)
            f.write("\n")
        vm = dict(
            schema=SCHEMA, step="S71", created_utc=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            source_run=a.run, source_meta_sha256=file_sha(os.path.join(src, "meta.json")),
            source_workload_manifest_sha256=file_sha(os.path.join(src, "workload_manifest.json")),
            target_row=r, block=BLOCK, neutral_text=NEUTRAL_TEXT, neutral_tokens=len(neutral_all),
            answer_suffix=ANSWER_SUFFIX, joint_half_window=JOINT_HALF, max_shift=MAX_SHIFT,
            tokenizer=dict(path_basename=os.path.basename(os.path.normpath(a.tokenizer)),
                           snapshot=manifest.get("tokenizer_snapshot"), files_sha256=tok_sha,
                           transformers=transformers.__version__),
            builder_sha256=file_sha(os.path.abspath(__file__)),
            meta_sha256=file_sha(os.path.join(odir, "meta.json")),
            workload_manifest_sha256=file_sha(os.path.join(odir, "workload_manifest.json")),
            stats=stats,
            inputs={x["seq_id"]: dict(input_sha256=x["input_sha256"], npy_sha256=files[x["seq_id"] + ".npy"],
                                      question_start=x["question_start"], s=x["offset_variant"]["s"],
                                      deletion=x["offset_variant"]["deletion"],
                                      deletion_shift=x["offset_variant"]["deletion_shift"])
                    for x in rows})
        with open(os.path.join(odir, "variant_manifest.json"), "w") as f:
            json.dump(vm, f, indent=1, sort_keys=True)
            f.write("\n")
        summary[run_out] = stats
        print(f"[build] {run_out}: {len(rows)} inputs -> {odir}; {json.dumps(stats)}", flush=True)
    print(json.dumps(summary, indent=1, sort_keys=True))
    return rc


if __name__ == "__main__":
    sys.exit(main())
