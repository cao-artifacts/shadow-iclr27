#!/usr/bin/env python3
"""CPU tests of the Experiment-2 driver (no weights, no GPU, temporary directory only).

  windows     for every run of longctx_config.json and every selected sequence of the REAL frozen inputs
              (iclr.rank/data/wl/fd_llama3b_128k, fd_qwen8b_32k, fd_*_16k): every S37 window is a 32-query sub-block
              of exactly one 128-query block, filler blocks end at or before the question, the question block holds
              every question row; the input loaders (synthetic-only for 128K / 32K, five-task for 16K), the selection
              (24 / 24 / 12 / 12 sequences) and the capture plan (heads 0 and Hq/2) work on the real inputs.
  driver      longctx_pod_run.py end to end on llama_16k_ctrl (first sequence, layers 0-1, --fingerprint) with a tiny random
              LlamaForCausalLM of the real head layout (24 query / 8 KV heads, head_dim 128; hidden 96, vocab 128256), bf16,
              sdpa: row count, fields, and every row equal to longctx_analyzer.analyze run on a capture persisted from the
              same model (|d| <= 1e-12 relative); fingerprints equal the persisted bf16 tensors; restart skips / refuses.

    source code/env.sh; OMP_NUM_THREADS=4 nice -n 10 python3 code/rebuttal/longctx/tests_longctx.py \
        --json results/rebuttal/longctx/dryrun/tests_longctx.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time
import types
import unittest

_HERE = Path(__file__).resolve().parent
REPO = _HERE.parents[2]
for _p in (_HERE, REPO / "code" / "round1" / "S28", REPO / "code" / "rebuttal" / "offline", REPO / "code" / "anchor",
           REPO / "code" / "main_campaign" / "code"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
import torch

import longctx_analyzer as LA
import longctx_pod_run as DRV
import runpod_capture as rc0
import runpod_capture_r3 as r3

RESULTS = {}
EXPECT_SEQS = {"llama_128k": 24, "qwen_32k": 24, "llama_16k_ctrl": 12, "qwen_16k_ctrl": 12}


def load(run):
    wl = REPO / LA.CONFIG["runs"][run]["wl"]
    if (wl / "longbench_manifest.json").exists():
        return wl, rc0.load_inputs(wl)
    return wl, r3.load_inputs_synthetic(wl)


class Windows(unittest.TestCase):
    def test_windows_and_inputs_every_run(self):
        out = {}
        for run, cfg in LA.CONFIG["runs"].items():
            wl, (mm, rows, inputs) = load(run)
            sel = r3.select_sequences_r3(rows, cfg["tasks"], cfg["items"])
            self.assertEqual(len(sel), EXPECT_SEQS[run])
            ns = types.SimpleNamespace(layers=None, heads=None, verify_tile=256, dedup_kv=False,
                                       synthetic_only=not (wl / "longbench_manifest.json").exists(), tasks=cfg["tasks"],
                                       items=cfg["items"])
            plan, layers, head_plan = r3.build_plan(ns, mm, sel, inputs, r3.software_state(None), r3.force_numerics())
            hq = mm["config"]["num_attention_heads"]
            self.assertEqual(head_plan[layers[0]], [0, hq // 2])
            starts = set()
            for r in sel:
                n, qs = int(r["N"]), int(r["question_start"])
                w = LA.windows_for(run, n, qs)
                s37 = sorted(N for _, _, s in w for N in s if N is not None)
                self.assertEqual(s37, sorted(cfg["s37_filler"] + [n - 32]))
                for kind, start, s in w:
                    self.assertGreaterEqual(start, 1)
                    if kind == "filler":
                        self.assertLessEqual(start + 128, qs)
                    else:
                        self.assertEqual(start + 128, n)
                        self.assertTrue(start < qs < n)
                starts.add(tuple((k, s) for k, s, _ in w))
            self.assertEqual(len(starts), 1, "every sequence of a run has the same windows")
            out[run] = dict(sequences=len(sel), n=sorted({int(r["N"]) for r in sel}), layers=len(layers),
                            heads=head_plan[layers[0]], blocks=[list(x) for x in next(iter(starts))])
        RESULTS["windows"] = out


def tiny_llama(seed=20261112):
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(seed)
    cfg = LlamaConfig(hidden_size=96, intermediate_size=192, num_attention_heads=24, num_key_value_heads=8, head_dim=128,
                      num_hidden_layers=2, vocab_size=128256, max_position_embeddings=131072, rope_theta=500000.0,
                      attention_dropout=0.0)
    cfg._attn_implementation = "sdpa"
    model = LlamaForCausalLM(cfg)
    with torch.no_grad():
        for layer in model.model.layers:
            layer.self_attn.q_proj.weight.mul_(6.0)
            layer.self_attn.k_proj.weight.mul_(6.0)
    return model.to(torch.bfloat16).eval()


_M = {}


def loader(manifest):
    if "m" not in _M:
        _M["m"] = tiny_llama()
    return _M["m"], None


class Driver(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="longctx_tests_")
        cls.root = Path(cls.tmp.name)
        cls.args = ["--run", "llama_16k_ctrl", "--repo", str(REPO), "--out", str(cls.root / "out"), "--max-seqs", "1",
                    "--layers", "0", "1", "--fingerprint", "--device", "cpu"]
        t0 = time.time()
        assert DRV.main(cls.args, loader=loader) == 0
        cls.t_driver = time.time() - t0
        # persisted capture of the same sequence with the same tiny model (archived S28 persist path)
        wl, (mm, rows, inputs) = load("llama_16k_ctrl")
        cfg = LA.CONFIG["runs"]["llama_16k_ctrl"]
        sel = r3.select_sequences_r3(rows, cfg["tasks"], cfg["items"], 1)
        ns = types.SimpleNamespace(layers=[0, 1], heads=None, verify_tile=256, dedup_kv=False, synthetic_only=False,
                                   tasks=cfg["tasks"], items=cfg["items"])
        plan, layers, head_plan = r3.build_plan(ns, mm, sel, inputs, r3.software_state(None), r3.force_numerics())
        cls.row = sel[0]
        t0 = time.time()
        r3.capture_sequence(loader(mm)[0], np.load(wl / (sel[0]["seq_id"] + ".npy")), sel[0], layers,
                            cls.root / "caps", plan, verify_tile=256, head_plan=head_plan)
        cls.t_persist = time.time() - t0

    @classmethod
    def tearDownClass(cls):
        RESULTS["timing_s"] = dict(driver=round(cls.t_driver, 1), persist=round(cls.t_persist, 1))
        cls.tmp.cleanup()

    def test_rows_equal_analyzer_on_persisted_capture(self):
        import capsweep
        import h2lab
        sid = self.row["seq_id"]
        rows = [json.loads(x) for x in (self.root / "out" / "rows" / f"{sid}.jsonl").read_text().splitlines()]
        n, qs = int(self.row["N"]), int(self.row["question_start"])
        w = LA.windows_for("llama_16k_ctrl", n, qs)
        self.assertEqual(len(rows), 2 * 2 * len(w))
        import os
        os.environ["QROW_META"] = f"llama={REPO / LA.CONFIG['runs']['llama_16k_ctrl']['wl']}/meta.json"
        worst, nval = 0.0, 0
        for r in rows:
            q, k, v, scale, meta = h2lab.load_capture(self.root / "caps" / f"{sid}.L{r['layer']}.pt", r["head_index"], "cpu",
                                                     torch.float64)
            self.assertEqual(meta["original_head_id"], r["head"])
            info = dict(model="llama", task=r["task"], seq_index=r["seq"], layer=r["layer"], head_index=r["head_index"],
                        head=r["head"], window=r["window"], unit="u", meta={}, n=n)
            ref = LA.analyze(capsweep.Ctx(q, k, v, scale, r["q_start"], 128, None, "x", info))["scalars"]
            self.assertEqual(sorted(ref), sorted(r["scalars"]))
            for key, val in ref.items():
                if isinstance(val, list) and val and isinstance(val[0], float):
                    a, b = np.asarray(r["scalars"][key], float), np.asarray(val, float)
                    d = float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300)))
                    worst = max(worst, d)
                    nval += a.size
        RESULTS["driver_vs_persisted"] = dict(rows=len(rows), values=nval, max_rel_diff=worst)
        self.assertLessEqual(worst, 1e-12)

    def test_fingerprints(self):
        sid = self.row["seq_id"]
        fps = [json.loads(x) for x in (self.root / "out" / "rows" / f"{sid}.fingerprint.jsonl").read_text().splitlines()]
        self.assertEqual(len(fps), 4)
        for f in fps:
            obj = torch.load(self.root / "caps" / f"{sid}.L{f['layer']}.pt", map_location="cpu", weights_only=False)
            for name in ("Q", "K", "V"):
                sha = hashlib.sha256(obj[name][f["head_index"]].contiguous().view(torch.int16).numpy().tobytes()).hexdigest()
                self.assertEqual(sha, f[name])
        RESULTS["fingerprints"] = dict(compared=3 * len(fps), equal=3 * len(fps))

    def test_restart(self):
        self.assertEqual(DRV.main(self.args, loader=loader), 0)
        with self.assertRaises(SystemExit):
            DRV.main([a for a in self.args if a != "--fingerprint"], loader=loader)
        RESULTS["restart"] = "resume skips finished sequences; a changed plan is refused"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    torch.set_num_threads(4)
    t0 = time.time()
    suite = unittest.TestSuite()
    ld = unittest.defaultTestLoader
    suite.addTests(ld.loadTestsFromTestCase(Windows))
    suite.addTests(ld.loadTestsFromTestCase(Driver))
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    out = dict(tests=res.testsRun, failures=len(res.failures), errors=len(res.errors), ok=res.wasSuccessful(),
               elapsed_s=round(time.time() - t0, 1), torch=torch.__version__,
               transformers=__import__("transformers").__version__, analyser_sha256=LA.source_digests(),
               details=RESULTS, failure_text=[str(t[1])[-2000:] for t in res.failures + res.errors])
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k not in ("failure_text",)}, indent=1)[:4000])
    return 0 if res.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
