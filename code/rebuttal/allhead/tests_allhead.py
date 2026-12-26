#!/usr/bin/env python3
"""CPU tests (b) of the Experiment-1 driver: the Mistral path of allhead_pod_run.py with a tiny random model.

No weights are downloaded, no GPU is used; everything is written to a temporary directory.  The REAL frozen inputs
data/wl_fresh/fd_mistral7b_16k_fresh are used (manifests, byte checks, item selection, capture plan with
model_type "mistral"); only the weights are a tiny random MistralForCausalLM with the real head layout
(32 query heads, 8 KV heads, head_dim 128; hidden 64, 2 layers, vocab 32768), bf16, sdpa.

  inputs        Set A items 1,2,4,5 select 20 sequences for each of the three models, and the training items
                (Llama/Qwen 0,1 of iclr.rank/data/wl; Mistral 28,31) select 10; model configs match allhead_config.json.
  plan          the archived S28 capturer refuses model_type mistral, runpod_capture_r3m accepts it (family mistral).
  geom          the driver's streamed geometry (GeometryAccumulator in the layer sink, every head) equals the file-based
                capture_io.fit_geometry (= structure_h2.fit_geometry) on captures persisted from the same tiny model
                (root/invroot rel. diff <= 1e-9, top-8 principal angles <= 1e-5 deg; the arccos floor is ~2e-6 deg); keys mistral.L<l>.oh<h>.
  analyze       the driver's rows (every head, both windows) against the archived per-head analysers run on the
                persisted capture of the same sequence: t6a_projected.analyze (float64) for the six t6a arms and
                t6b_basis.analyze for the capture ratios (|d| <= 1e-9 max(1,|ref|)); b4_confirm.analyze for the S36 keys
                (rel 1e-4 / abs 1e-5, the tests_s36 tolerance); GQA kv = h // 4; predictors = their S36 scalars;
                fingerprints of heads 0 / 16 = sha256 of the persisted bf16 tensors; row count; restart refuses a
                changed plan and skips finished sequences.

    source code/env.sh; OMP_NUM_THREADS=4 nice -n 10 python3 code/rebuttal/allhead/tests_allhead.py \
        --json results/rebuttal/allhead/dryrun/tests_allhead.json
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
for _p in (_HERE, REPO / "code" / "rebuttal" / "fresh_struct", REPO / "code" / "round1" / "S28",
           REPO / "code" / "round1" / "S36", REPO / "code" / "round2" / "T6", REPO / "code" / "anchor",
           REPO / "code" / "main_campaign" / "code"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
import torch

import allhead_pod_run as DRV
import capture_io as cio
import h2lab
import runpod_capture as rc0
import runpod_capture_r3 as r3
import runpod_capture_r3m as r3m

WL = REPO / "data" / "wl_fresh" / "fd_mistral7b_16k_fresh"
GEOM_ITEMS, GEOM_TASKS = "2,31", "lb_2wikimqa"            # 6352 and 7510 tokens
AN_ITEMS, AN_TASKS = "1", "lb_2wikimqa"                    # 7051 tokens
LAYERS = ["0", "1"]
CHECK_HEADS_SAMPLE = (0, 5, 16, 31)
RESULTS = {}


def tiny_mistral(seed=20261112):
    from transformers import MistralConfig, MistralForCausalLM
    torch.manual_seed(seed)
    cfg = MistralConfig(hidden_size=64, intermediate_size=128, num_attention_heads=32, num_key_value_heads=8,
                        head_dim=128, num_hidden_layers=2, vocab_size=32768, max_position_embeddings=32768,
                        sliding_window=None, attention_dropout=0.0, rope_theta=1_000_000.0)
    cfg._attn_implementation = "sdpa"
    model = MistralForCausalLM(cfg)
    with torch.no_grad():      # peaked attention so that anchor sets and bases are not degenerate
        for layer in model.model.layers:
            layer.self_attn.q_proj.weight.mul_(6.0)
            layer.self_attn.k_proj.weight.mul_(6.0)
    model = model.to(torch.bfloat16).eval()
    model.config._commit_hash = None
    return model


_MODEL = {}


def loader(manifest):
    if "m" not in _MODEL:
        _MODEL["m"] = tiny_mistral()
    return _MODEL["m"], None


def persist_captures(out_dir, items, tasks):
    """Persist all-head captures of the same sequences with the same tiny model (archived S28 persist path)."""
    mm, rows, inputs = rc0.load_inputs(WL)
    sel = r3m.select_sequences_r3(rows, tasks, items)
    ns = types.SimpleNamespace(layers=[0, 1], heads="all", verify_tile=256, dedup_kv=False, synthetic_only=False,
                               tasks=tasks, items=items)
    plan, layers, head_plan = r3m.build_plan(ns, mm, sel, inputs, r3m.software_state(None), r3m.force_numerics())
    model, _ = loader(mm)
    for row in sel:
        ids = np.load(WL / (row["seq_id"] + ".npy"))
        r3m.capture_sequence(model, ids, row, layers, out_dir, plan, verify_tile=256, head_plan=head_plan)
    return sel


def rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.abs(a - b)) / max(float(np.max(np.abs(b))), 1e-300))


class InputsAndPlan(unittest.TestCase):
    def test_setA_and_training_selection(self):
        cfg = DRV.CONFIG
        got = {}
        for m in ("llama", "qwen", "mistral"):
            mm, rows, inputs = rc0.load_inputs(REPO / cfg["collections"]["setA"]["wl"][m])
            c = mm["config"]
            self.assertEqual((c["num_hidden_layers"], c["num_attention_heads"], c["num_key_value_heads"]),
                             (cfg["models"][m]["layers"], cfg["models"][m]["hq"], cfg["models"][m]["hkv"]))
            self.assertEqual(mm["model"], cfg["models"][m]["hf"])
            sel = r3m.select_sequences_r3(rows, list(DRV.TASKS), cfg["collections"]["setA"]["items"])
            self.assertEqual(len(sel), 20)
            ext = r3m.select_sequences_r3(rows, list(DRV.TASKS), cfg["collections"]["setA8"]["items"])
            self.assertEqual(len(ext), 20)
            self.assertFalse({r["seq_id"] for r in sel} & {r["seq_id"] for r in ext})
            mm2, rows2, _ = rc0.load_inputs(REPO / cfg["geometry"][m]["train_wl"])
            tr = r3m.select_sequences_r3(rows2, list(DRV.TASKS), cfg["geometry"][m]["train_items"])
            self.assertEqual(len(tr), 10)
            got[m] = dict(setA=len(sel), setA8=len(ext), train=len(tr), train_wl=cfg["geometry"][m]["train_wl"])
        RESULTS["inputs"] = got

    def test_family_mapping(self):
        mm, rows, inputs = rc0.load_inputs(WL)
        sel = r3m.select_sequences_r3(rows, ["lb_2wikimqa"], [1])
        ns = types.SimpleNamespace(layers=[0], heads="all", verify_tile=256, dedup_kv=False, synthetic_only=False,
                                   tasks=["lb_2wikimqa"], items=[1])
        plan, layers, head_plan = r3m.build_plan(ns, mm, sel, inputs, r3m.software_state(None), r3m.force_numerics())
        self.assertEqual(plan["model_family"], "mistral")
        self.assertEqual(head_plan[0], list(range(32)))
        with self.assertRaises(ValueError):
            r3.build_plan(ns, mm, sel, inputs, r3.software_state(None), r3.force_numerics())
        RESULTS["family_mapping"] = dict(r3m="mistral", archived_r3="refused")


class MistralDriver(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="allhead_tests_")
        cls.root = Path(cls.tmp.name)
        cls.t = {}
        t0 = time.time()
        rc = DRV.main(["geom", "--model", "mistral", "--repo", str(REPO), "--out", str(cls.root / "out"),
                       "--tasks", GEOM_TASKS, "--items", GEOM_ITEMS, "--layers", *LAYERS, "--device", "cpu"],
                      loader=loader)
        cls.t["geom_driver_s"] = time.time() - t0
        assert rc == 0, rc
        t0 = time.time()
        rc = DRV.main(["analyze", "--model", "mistral", "--repo", str(REPO), "--out", str(cls.root / "out"),
                       "--collection", "test", "--wl", str(WL), "--tasks", AN_TASKS, "--items", AN_ITEMS,
                       "--layers", *LAYERS, "--device", "cpu"], loader=loader)
        cls.t["analyze_driver_s"] = time.time() - t0
        assert rc == 0, rc
        t0 = time.time()
        cls.sel_geom = persist_captures(cls.root / "caps_geom", [int(x) for x in GEOM_ITEMS.split(",")], [GEOM_TASKS])
        cls.sel_an = persist_captures(cls.root / "caps_an", [int(x) for x in AN_ITEMS.split(",")], [AN_TASKS])
        cls.t["persist_s"] = time.time() - t0

    @classmethod
    def tearDownClass(cls):
        RESULTS["timing_s"] = {k: round(v, 1) for k, v in cls.t.items()}
        cls.tmp.cleanup()

    def test_geometry_stream_equals_file_fit(self):
        from b0_sweep import load_geometry
        streamed = load_geometry(str(self.root / "out" / "mistral" / "geometry" / "geometry_allhead.npz"))
        man = cio.build_h2_manifest(self.root / "caps_geom", "mistral", items=[int(x) for x in GEOM_ITEMS.split(",")])
        ref = cio.fit_geometry(man, self.root / "caps_geom")
        self.assertEqual(sorted(streamed), sorted(ref))
        self.assertEqual(len(ref), 2 * 32)
        worst = dict(root=0.0, invroot=0.0, angle=0.0)
        for key in ref:
            worst["root"] = max(worst["root"], rel(streamed[key]["root"], ref[key]["root"]))
            worst["invroot"] = max(worst["invroot"], rel(streamed[key]["invroot"], ref[key]["invroot"]))
            worst["angle"] = max(worst["angle"], float(cio.principal_angles_deg(streamed[key]["global_basis"],
                                                                                 ref[key]["global_basis"], 8).max()))
        check = json.loads((self.root / "out" / "mistral" / "geometry" / "check_geom.json").read_text())
        meta = json.loads((self.root / "out" / "mistral" / "geometry" / "geometry_allhead_meta.json").read_text())
        RESULTS["geometry"] = dict(keys=len(ref), worst=worst, check_geom_pass=check["pass_"],
                                   windows_per_head=check["training_windows_per_head"],
                                   training_windows=sorted({u["training_windows"] for u in meta["units"].values()}))
        self.assertLessEqual(worst["root"], 1e-9)
        self.assertLessEqual(worst["invroot"], 1e-9)
        self.assertLessEqual(worst["angle"], 1e-5)        # arccos floor of principal_angles_deg is ~2e-6 deg
        self.assertTrue(check["pass_"])
        self.assertEqual(check["training_windows_per_head"], [4])

    def _rows(self):
        p = self.root / "out" / "mistral" / "test" / "rows" / f"{self.sel_an[0]['seq_id']}.jsonl"
        return [json.loads(x) for x in p.read_text().splitlines()]

    def test_rows_against_archived_analysers(self):
        import b4_confirm
        import capsweep
        import t6a_projected
        import t6b_basis
        from b0_sweep import load_geometry
        rows = self._rows()
        sid = self.sel_an[0]["seq_id"]
        n = int(self.sel_an[0]["N"])
        self.assertEqual(len(rows), 2 * 32 * 2)
        geoms = load_geometry(str(self.root / "out" / "mistral" / "geometry" / "geometry_allhead.npz"))
        idx = {(r["layer"], r["head"], r["window"]): r for r in rows}
        worst = dict(t6a=0.0, t6b=0.0, s36_rel=0.0)
        n_cmp = 0
        for li in (0, 1):
            path = self.root / "caps_an" / f"{sid}.L{li}.pt"
            for h in CHECK_HEADS_SAMPLE:
                geom = geoms[f"mistral.L{li}.oh{h}"]
                for wname, start, length in h2lab.window_spec(n):
                    r = idx[(li, h, wname)]
                    self.assertEqual(r["kv"], h // 4)
                    info = dict(model="mistral", task="lb_2wikimqa", seq_index=1, layer=li, head_index=h, head=h,
                                window=wname, unit=f"mistral.{sid}.L{li}.h{h}", meta={}, n=n)
                    q, k, v, scale, _ = h2lab.load_capture(path, h, "cpu", torch.float64)
                    ra = t6a_projected.analyze(capsweep.Ctx(q, k, v, scale, start, length, geom, f"mistral.L{li}.oh{h}", info))
                    for arm in ("p2", "diag", "gate128_zero", "gate128_p2", "gate128_exactexp", "gate128_p2_projexact"):
                        ref = float(np.mean(ra["errors"][arm]))
                        d = abs(r["err_mean"][f"t6a.{arm}"] - ref) / max(1.0, abs(ref))
                        worst["t6a"] = max(worst["t6a"], d)
                    q, k, v, scale, _ = h2lab.load_capture(path, h, "cpu", torch.float32)
                    rb = t6b_basis.analyze(capsweep.Ctx(q, k, v, scale, start, length, geom, f"mistral.L{li}.oh{h}", info))
                    for tag in ("f0.007812", "f0.015625"):
                        for key in ("r8.cap", "r8.E", "M"):
                            ref = float(rb["scalars"][f"{tag}.{key}"])
                            d = abs(r["scalars"][f"t6b.{tag}.{key}"] - ref) / max(1.0, abs(ref))
                            worst["t6b"] = max(worst["t6b"], d)
                    r4 = b4_confirm.analyze(q, k, v, scale, start, length, geom, f"mistral.L{li}.oh{h}")
                    for key in ("anchor_only.r0", "local.r8.exactexp", "local.r8.p2", "global.r8.exactexp",
                                "local.r8.exactexp.restricted_f128", "gate.anchor_mass.f0.015625.anchor_only"):
                        ref = float(np.mean(r4["errors"][key]))
                        d = abs(r["err_mean"][key] - ref)
                        self.assertTrue(d <= 1e-5 or d <= 1e-4 * abs(ref), (key, r["err_mean"][key], ref))
                        worst["s36_rel"] = max(worst["s36_rel"], d / max(abs(ref), 1e-12))
                    self.assertAlmostEqual(r["pred"]["pred.ess"], r["scalars"]["ess"], places=6)
                    self.assertAlmostEqual(r["pred"]["pred.mass128"], r["scalars"]["f0.007812.mass"], places=6)
                    self.assertAlmostEqual(r["pred"]["pred.sink4"], r["scalars"]["sink.wa"], places=6)
                    n_cmp += 1
        RESULTS["analyze_vs_archived_analysers"] = dict(windows_compared=n_cmp, worst=worst)
        self.assertLessEqual(worst["t6a"], 1e-9)
        self.assertLessEqual(worst["t6b"], 1e-9)

    def test_fingerprints_equal_persisted_tensors(self):
        sid = self.sel_an[0]["seq_id"]
        fps = [json.loads(x) for x in (self.root / "out" / "mistral" / "test" / "rows" / f"{sid}.fingerprint.jsonl").read_text().splitlines()]
        self.assertEqual(sorted({f["head"] for f in fps}), [0, 16])
        eq = 0
        for f in fps:
            obj = torch.load(self.root / "caps_an" / f"{sid}.L{f['layer']}.pt", map_location="cpu", weights_only=False)
            j = list(obj["original_head_ids"]).index(f["head"])
            for name in ("Q", "K", "V"):
                sha = hashlib.sha256(obj[name][j].contiguous().view(torch.int16).numpy().tobytes()).hexdigest()
                self.assertEqual(sha, f[name])
                eq += 1
        RESULTS["fingerprints"] = dict(compared=eq, equal=eq)

    def test_restart_refuses_changed_plan_and_skips_done(self):
        args = ["analyze", "--model", "mistral", "--repo", str(REPO), "--out", str(self.root / "out"),
                "--collection", "test", "--wl", str(WL), "--tasks", AN_TASKS, "--items", AN_ITEMS,
                "--layers", *LAYERS, "--device", "cpu"]
        self.assertEqual(DRV.main(args, loader=loader), 0)          # everything done: nothing re-run
        with self.assertRaises(SystemExit):
            DRV.main(args[:-2] + ["--parts", "s36", "--device", "cpu"], loader=loader)
        RESULTS["restart"] = "resume skips finished sequences; a changed plan is refused"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    torch.set_num_threads(4)
    t0 = time.time()
    suite = unittest.TestSuite()
    loader_ = unittest.defaultTestLoader
    suite.addTests(loader_.loadTestsFromTestCase(InputsAndPlan))
    suite.addTests(loader_.loadTestsFromTestCase(MistralDriver))
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    out = dict(tests=res.testsRun, failures=len(res.failures), errors=len(res.errors), ok=res.wasSuccessful(),
               elapsed_s=round(time.time() - t0, 1), torch=torch.__version__,
               transformers=__import__("transformers").__version__,
               r3m_sha256=hashlib.sha256((REPO / "code/rebuttal/fresh_struct/runpod_capture_r3m.py").read_bytes()).hexdigest(),
               details=RESULTS, failure_text=[str(t[1])[-2000:] for t in res.failures + res.errors])
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "failure_text"}, indent=1))
    return 0 if res.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
