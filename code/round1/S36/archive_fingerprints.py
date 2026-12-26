#!/usr/bin/env python3
"""S36: sha256 of the bf16 bytes of Q/K/V (heads 0 and Hq/2) of every archived 16K capture file.

Same fingerprint as code/round1/S37 (b6_long.bf16_sha): sha256 of the raw int16 view of the bf16 tensor
(one head, [N, d], K/V expanded per query head as stored in the archive).  The pod driver
(code/round1/S36/s36_pod_run.py) fingerprints the re-captured tensors of the same heads; equal hashes
mean bit-identical captures (acceptance (1)(a)).  One JSONL row per (model, seq, layer, head).

    python3 code/round1/S36/archive_fingerprints.py --out results/round1/S36/archive_fingerprints.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[3]
LAYERS = {"llama": 28, "qwen": 36}
TASKS = ("niah", "vt", "fwe", "lb_hotpotqa", "lb_2wikimqa")


def bf16_sha(t):
    x = t.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
    return hashlib.sha256(x.view(torch.int16).numpy().tobytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--items", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--models", default="llama,qwen")
    a = ap.parse_args()
    items = [int(x) for x in a.items.split(",")]
    torch.set_num_threads(2)
    n = 0
    with open(a.out + ".tmp", "w") as fh:
        for model in a.models.split(","):
            for i in items:
                for t in TASKS:
                    for li in range(LAYERS[model]):
                        path = REPO / "data" / "captures" / model / f"{t}_{i}.L{li}.pt"
                        obj = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
                        for ti, head in enumerate(int(x) for x in obj["original_head_ids"]):
                            fh.write(json.dumps(dict(model=model, seq=f"{t}_{i}", layer=li, head=head, head_index=ti,
                                                     Q=bf16_sha(obj["Q"][ti]), K=bf16_sha(obj["K"][ti]),
                                                     V=bf16_sha(obj["V"][ti]),
                                                     input_sha256=obj["input_sha256"])) + "\n")
                            n += 1
                        del obj
                print(json.dumps(dict(model=model, item=i, rows=n)), flush=True)
    Path(a.out + ".tmp").rename(a.out)


if __name__ == "__main__":
    main()
