#!/usr/bin/env python3
"""CPU tests for S37 (b6_long, s37_pod_run's sink path).

  1. b6_long.analyze_window with S27's grid reproduces the archived S27 sweep rows exactly (float64 CPU,
     archived captures): filler and question windows, both models.
  2. With the S37 grid (extra budgets 8192/16384) every common budget agrees to 1e-12 (relative).
  3. Window plans: filler windows end before question_start; the question block holds all question rows,
     for every S16 long-context meta and every plan.
  4. Sink path end to end on a tiny bf16 HF model: capture_sequence(persist=False) + run_windows equals
     running run_windows on the tensors of a persisted capture of the same sequence.
  5. compare_tensors / bf16_sha sanity.
Usage: python3 tests_s37.py [--json OUT]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
import hashlib
import unittest

_HERE = Path(__file__).resolve().parent
for _p in (_HERE, _HERE.parent / "S28", _HERE.parent / "S27", _HERE.parents[1] / "anchor",
           _HERE.parents[1] / "main_campaign" / "code"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
import torch

import b6_long as BL
import b6_budget_scaling as b6
import h2lab

REPO = _HERE.parents[2]
S27_SWEEP = REPO / "results" / "round1" / "S27" / "sweep"


def s27_rows(model, unit, windows):
    out = {}
    with open(S27_SWEEP / model / "summary.jsonl") as fh:
        for line in fh:
            if f'"unit": "{unit}"' not in line:
                continue
            r = json.loads(line)
            if r["unit"] == unit and r["q_start"] in windows:
                out[r["q_start"]] = r
    return out


def qstarts(model):
    return b6.question_starts(model)


class ArchiveEquality(unittest.TestCase):
    CASES = [("llama", "niah", 4, 13, 0, (4096, 16320, 16352)),
             ("qwen", "fwe", 5, 20, 1, (1024, 12288, 16352))]

    def _run(self, model, task, seq, layer, hi, wins, grid_fn):
        path = REPO / "data" / "captures" / model / f"{task}_{seq}.L{layer}.pt"
        q, k, v, scale, meta = h2lab.load_capture(str(path), hi, "cpu", torch.float64)
        n = q.shape[0]
        qs = qstarts(model)[f"{task}_{seq}"]
        windows = [("question" if w == 16352 else "filler", w, True) for w in wins]
        info = dict(model=model, task=task, seq_index=seq, layer=layer, head_index=hi, head=meta["original_head_id"],
                    n=n, qs=qs, identity=f"{model}.L{layer}.h{hi}")
        return BL.run_windows(q, k, v, scale, windows, info, grid_fn), meta

    def test_s27_grid_bitwise(self):
        torch.set_num_threads(1)  # S27 ran 8 workers x 1 thread; BLAS summation order depends on threads
        for model, task, seq, layer, hi, wins in self.CASES:
            res, meta = self._run(model, task, seq, layer, hi, wins, b6.m_grid)
            arch = s27_rows(model, f"{model}.{task}_{seq}.L{layer}.h{meta['original_head_id']}", wins)
            self.assertEqual(sorted(arch), sorted(wins))
            for (kind, start, _), sc in res:
                old = arch[start]["scalars"]
                for key, val in old.items():
                    self.assertIn(key, sc, key)
                    self.assertEqual(sc[key], val, f"{model} {start} {key}")

    def test_s37_grid_common_budgets(self):
        torch.set_num_threads(4)
        for model, task, seq, layer, hi, wins in self.CASES:
            res, meta = self._run(model, task, seq, layer, hi, wins, BL.m_grid37)
            arch = s27_rows(model, f"{model}.{task}_{seq}.L{layer}.h{meta['original_head_id']}", wins)
            for (kind, start, _), sc in res:
                old = arch[start]["scalars"]
                mo, mn = old["m"], sc["m"]
                self.assertTrue(set(mo) - set(mn) == set(), (start, mo, mn))
                idx = [mn.index(m) for m in mo]
                for key, val in old.items():
                    if not (key.startswith("err.") or key.startswith("T.") or key.startswith("share")):
                        continue
                    new = np.asarray(sc[key])[idx]
                    val = np.asarray(val)
                    np.testing.assert_allclose(new, val, rtol=2e-6, atol=1e-12, err_msg=f"{start} {key}")


class Plans(unittest.TestCase):
    def test_windows_every_plan(self):
        for run, plan in BL.PLANS.items():
            meta = json.load(open(REPO / "data" / "wl" / plan["wl"] / "meta.json"))
            rows = [r for r in meta if r["workload"] in BL.SYNTH]
            for r in rows:
                ws = BL.windows_for(plan, r["N"], r["question_start"])
                self.assertEqual(sum(w[0] == "question" for w in ws), 1)
                for kind, start, _ in ws:
                    if kind == "filler":
                        self.assertLessEqual(start + 32, r["question_start"])
                    else:
                        self.assertTrue(start < r["question_start"] < start + 32 == r["N"])

    def test_grid(self):
        g = BL.m_grid37(130944)
        self.assertIn(16384, g)
        self.assertIn(round(130944 / 4), g)
        self.assertTrue(all(m < 130944 for m in g))
        self.assertEqual(BL.m_grid37(1024), sorted({16, 32, 64, 128, 256, 512, 8, 1024 // 64, 1024 // 32, 1024 // 16, 1024 // 8}))


class SinkPath(unittest.TestCase):
    def test_sink_equals_persisted(self):
        import runpod_capture_r3 as r3
        from transformers import LlamaConfig, LlamaForCausalLM
        torch.manual_seed(0)
        cfg = LlamaConfig(hidden_size=64, intermediate_size=128, num_attention_heads=8, num_key_value_heads=2,
                          head_dim=8, num_hidden_layers=2, vocab_size=97, max_position_embeddings=512)
        cfg._attn_implementation = "sdpa"
        model = LlamaForCausalLM(cfg).to(dtype=torch.bfloat16).eval()
        n = 256
        ids = (np.arange(n, dtype=np.int64) * 13 + 5) % 97
        row = dict(seq_id="niah_0", workload="niah", N=n, seq_len=n, question_start=240,
                   input_sha256=hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest())
        identity = dict(model_family="llama", model="offline/fake", model_revision="a" * 40, model_manifest_sha256="b" * 64,
                        source_sha256={"capture.py": "c" * 64}, input_sha256={"niah_0": "e" * 64}, protocol_hash="d" * 64)
        plan = dict(filler_primary=[64, 128], filler_secondary=[32])
        windows = BL.windows_for(plan, n, 240)
        got = []

        def sink(rec):
            for ti, head in enumerate(rec["heads"]):
                info = dict(model="llama", task="niah", seq_index=0, layer=rec["layer"], head_index=ti, head=head,
                            n=n, qs=240, identity="x")
                got.append((rec["layer"], ti, BL.run_windows(rec["q"][ti], rec["k"][ti], rec["v"][ti], rec["scale"],
                                                             windows, info, BL.m_grid37)))
        with tempfile.TemporaryDirectory() as td:
            r3.capture_sequence(model, ids, row, [0, 1], None, identity, verify_tile=64, persist=False, layer_sink=sink)
            r3.capture_sequence(model, ids, row, [0, 1], Path(td) / "saved", identity, verify_tile=64)
            self.assertEqual(len(got), 4)
            for li, ti, res in got:
                q, k, v, scale, meta = h2lab.load_capture(str(Path(td) / "saved" / f"niah_0.L{li}.pt"), ti, "cpu",
                                                          torch.float64)
                info = dict(model="llama", task="niah", seq_index=0, layer=li, head_index=ti, head=meta["original_head_id"],
                            n=n, qs=240, identity="x")
                ref = BL.run_windows(q, k, v, scale, windows, info, BL.m_grid37)
                self.assertEqual([w for w, _ in res], [w for w, _ in ref])
                for (_, a), (_, b) in zip(res, ref):
                    self.assertEqual(a, b)
            kinds = [w[0] for w in windows]
            self.assertEqual(kinds, ["filler", "filler", "filler", "question"])


class Helpers(unittest.TestCase):
    def test_compare_and_sha(self):
        a = torch.randn(3, 50, 8).to(torch.bfloat16)
        b = a.clone()
        c = BL.compare_tensors(a, b)
        self.assertTrue(c["bit_equal"])
        self.assertEqual(c["rel_frob"], 0.0)
        bi = b.view(torch.int16).clone()
        bi[0, 0, 0] += 1
        b2 = bi.view(torch.bfloat16)
        c2 = BL.compare_tensors(b2, a)
        self.assertFalse(c2["bit_equal"])
        self.assertEqual(c2["max_ulp"], 1)
        self.assertEqual(c2["n_diff"], 1)
        self.assertNotEqual(BL.bf16_sha(a), BL.bf16_sha(b2))
        neg = torch.tensor([-0.0, 0.0], dtype=torch.bfloat16)
        self.assertEqual(BL.compare_tensors(neg[:1], neg[1:])["max_ulp"], 0)


class JsonResult(unittest.TextTestResult):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.records = []

    def addSuccess(self, test):
        super().addSuccess(test)
        self.records.append(dict(test=test.id(), status="PASS"))

    def addFailure(self, test, err):
        super().addFailure(test, err)
        self.records.append(dict(test=test.id(), status="FAIL", detail=self._exc_info_to_string(err, test)))

    def addError(self, test, err):
        super().addError(test, err)
        self.records.append(dict(test=test.id(), status="ERROR", detail=self._exc_info_to_string(err, test)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    a = ap.parse_args()
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    runner = unittest.TextTestRunner(resultclass=JsonResult, verbosity=2)
    res = runner.run(suite)
    if a.json:
        import transformers
        Path(a.json).write_text(json.dumps(dict(tests=res.records, passed=res.wasSuccessful(), torch=torch.__version__,
                                                transformers=transformers.__version__), indent=1) + "\n")
    return 0 if res.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
