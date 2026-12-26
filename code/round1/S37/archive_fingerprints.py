#!/usr/bin/env python3
"""S37: sha256 of the bf16 bytes of Q/K/V (heads 0 and Hq/2) of the archived 16K control captures.

The pod driver (--fingerprint) writes the same fingerprints for the re-captured tensors; equal hashes mean
bit-identical captures.  Output: one JSONL row per (seq, layer, head) with Q/K/V hashes.
Usage: python3 archive_fingerprints.py --out results/round1/S37/archive_fingerprints.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

import torch

import b6_long as BL

REPO = _HERE.parents[2]
LAYERS = {"llama": 28, "qwen": 36}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--items", default="4,5,6,7")
    a = ap.parse_args()
    items = [int(x) for x in a.items.split(",")]
    torch.set_num_threads(2)
    with open(a.out + ".tmp", "w") as fh:
        for model in ("llama", "qwen"):
            for i in items:
                for t in BL.SYNTH_ORDER:
                    for li in range(LAYERS[model]):
                        path = REPO / "data" / "captures" / model / f"{t}_{i}.L{li}.pt"
                        obj = torch.load(path, map_location="cpu", weights_only=False)
                        for ti, head in enumerate(int(x) for x in obj["original_head_ids"]):
                            fh.write(json.dumps(dict(model=model, seq=f"{t}_{i}", layer=li, head=head, head_index=ti,
                                                     Q=BL.bf16_sha(obj["Q"][ti]), K=BL.bf16_sha(obj["K"][ti]),
                                                     V=BL.bf16_sha(obj["V"][ti]),
                                                     input_sha256=obj["input_sha256"])) + "\n")
                        del obj
    Path(a.out + ".tmp").rename(a.out)


if __name__ == "__main__":
    main()
