#!/usr/bin/env python3
"""S18 helper: how many *fresh* LongBench items (HotpotQA, 2WikiMQA) the S49/S56 confirmation can use.

Fresh = the LongBench `_id` is not in the union of `lb_id` over data/wl/fd_{llama3b,qwen8b}_16k/meta_lb.json.
Eligible = the fulldepth rule (fulldepth.build_longbench): LB_PROMPT, tokenize without special tokens,
keep if >= LB_MIN_TOKENS (4096) tokens; longer prompts are middle-truncated (not dropped).
This is a planning count for the S18 sample-size table only; S49 builds the real inputs with the
pinned tokenizer revisions and its count is authoritative.

Usage:
  python3 code/round1/S18/lb_fresh_counts.py --out results/round1/S18/lb_fresh_counts.json \
      --tok llama=<dir> --tok qwen=<dir> [--tok mistral=<dir>]
Tokenizer dirs: local copies of the tokenizers of the pinned models (Llama-3.2 and Qwen3 share
their vocabularies with the 1B / 8B-instruct snapshots in the HF cache; see S08 report sec. 2).
"""
import argparse, hashlib, json, os, sys

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "code", "main_campaign", "code"))


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tok", action="append", default=[], help="name=dir")
    a = ap.parse_args()
    import fulldepth as fd  # LB_PROMPT, LB_MIN_TOKENS, LB_HEADROOM, LB_DATASETS
    from transformers import AutoTokenizer
    used = {}
    for run in ("fd_llama3b_16k", "fd_qwen8b_16k"):
        for row in json.load(open(os.path.join(REPO, "data", "wl", run, "meta_lb.json"))):
            used.setdefault(row["workload"], set()).add(row["lb_id"])
    out = dict(generated_by="code/round1/S18/lb_fresh_counts.py",
               rule="fresh = LongBench _id not used by data/wl (both models); eligible = >= %d tokens "
                    "of fulldepth.LB_PROMPT without special tokens (fulldepth.build_longbench)" % fd.LB_MIN_TOKENS,
               used_ids={k: len(v) for k, v in sorted(used.items())}, datasets={})
    for ds in fd.LB_DATASETS:
        path = os.path.join(REPO, "data", "sources", "longbench", ds + ".jsonl")
        rows = [json.loads(l) for l in open(path)]
        fresh = [r for r in rows if r.get("_id") not in used.get("lb_" + ds, set())]
        entry = dict(source=os.path.relpath(path, REPO), source_sha256=sha(path), n_source=len(rows),
                     n_fresh=len(fresh), eligible={}, truncated={})
        for spec in a.tok:
            name, d = spec.split("=", 1)
            tok = AutoTokenizer.from_pretrained(d)
            max_len = 16384 - fd.LB_HEADROOM - int(tok.bos_token_id is not None)
            lens = [len(tok(fd.LB_PROMPT.format(context=r["context"], input=r["input"]),
                            add_special_tokens=False)["input_ids"]) for r in fresh]
            entry["eligible"][name] = sum(1 for x in lens if x >= fd.LB_MIN_TOKENS)
            entry["truncated"][name] = sum(1 for x in lens if x > max_len)
        out["datasets"][ds] = entry
    out["tokenizers"] = {s.split("=", 1)[0]: s.split("=", 1)[1] for s in a.tok}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
        f.write("\n")
    print(json.dumps(out["datasets"], indent=1))


if __name__ == "__main__":
    main()
