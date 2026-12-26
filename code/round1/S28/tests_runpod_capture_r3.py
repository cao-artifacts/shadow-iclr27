#!/usr/bin/env python3
"""CPU tests for runpod_capture_r3.py, capture_io.py and s28_pod_check.py (round-1 S28).

No weights are downloaded and no GPU is used.  Groups:
  archived : the unmodified archived suite tests_runpod_capture.py run against runpod_capture_r3
             (module global `rc` swapped), i.e. the default behaviour and every safety check.
  new      : head plans, relaxed head check, --dedup-kv layout, byte identity of default outputs with the
             archived tool, persist=False sinks, synthetic-only inputs, task/item selection, plan hashing,
             numerics, the load_capture wrapper, geometry (manifest + fit_geometry == streaming accumulator,
             expanded == dedup), pod-check comparisons.
Usage: python3 tests_runpod_capture_r3.py [--json OUT.json] [--quick]
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest

_HERE = Path(__file__).resolve().parent
for _p in (_HERE, _HERE.parents[1] / "main_campaign" / "code", _HERE.parents[1] / "anchor"):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
import torch

import capture_io as cio
import runpod_capture as rc0
import runpod_capture_r3 as r3
import s28_pod_check as pc
import tests_runpod_capture as T0

T0.rc = r3  # the archived suite now exercises the extended module

FakeModel = T0.FakeModel


def _tiny_hf(family):
    from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM
    config_type, model_type = {"llama": (LlamaConfig, LlamaForCausalLM), "qwen": (Qwen3Config, Qwen3ForCausalLM)}[family]
    config = config_type(hidden_size=32, intermediate_size=64, num_attention_heads=8, num_key_value_heads=2,
                         head_dim=4, num_hidden_layers=2, vocab_size=64, max_position_embeddings=128,
                         attention_dropout=0.0)
    config._attn_implementation = "sdpa"
    return model_type(config).to(dtype=torch.bfloat16).eval()


def _windows_small(n):
    return [{"position": "quarter", "q_start": 8, "q_length": 4}, {"position": "late", "q_start": n - 4, "q_length": 4}]


class Base(T0.CpuTestCase):
    def setUp(self):
        super().setUp()
        self.ids = (np.arange(40, dtype=np.int64) * 7) % 64
        self.row = dict(seq_id="niah_0", workload="niah", N=len(self.ids), seq_len=len(self.ids),
                        input_sha256=hashlib.sha256(self.ids.astype("<i8").tobytes()).hexdigest())
        self.identity = dict(model_family="llama", model="offline/fake-llama", model_revision="a" * 40,
                             model_manifest_sha256="b" * 64, source_sha256={"capture.py": "c" * 64},
                             input_sha256={"niah_0": "e" * 64}, protocol_hash="d" * 64)

    def cap(self, model, out, row=None, ids=None, **kw):
        return r3.capture_sequence(model, self.ids if ids is None else ids, row or self.row, [0, 1],
                                   self.root / out, self.identity, verify_tile=5, **kw)


class HeadPlanTests(Base):
    def test_default_all_explicit(self):
        plan, desc = r3.parse_heads(None, 24, 3)
        self.assertEqual(plan, {0: [0, 12], 1: [0, 12], 2: [0, 12]})
        self.assertEqual(desc["kind"], "default")
        self.assertEqual(r3.parse_heads("0,Hq/2", 32, 1)[0], {0: [0, 16]})
        self.assertEqual(r3.parse_heads("all", 4, 2)[0], {0: [0, 1, 2, 3], 1: [0, 1, 2, 3]})
        self.assertEqual(r3.parse_heads("7,2", 8, 1)[0], {0: [7, 2]})
        self.assertEqual(r3.parse_heads("5", 8, 1)[1]["kind"], "explicit")
        for bad in ("0,0", "0,8", "-1", "x", "", "0,,1"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                r3.parse_heads(bad, 8, 1)

    def test_random_plan(self):
        plan, desc = r3.parse_heads("random:8:20260924", 24, 28)
        again, _ = r3.parse_heads("random:8:20260924", 24, 28)
        self.assertEqual(plan, again)
        self.assertEqual(desc["check_heads"], [0, 12])
        for li, heads in plan.items():
            self.assertEqual(len(heads), 10)
            self.assertTrue({0, 12} <= set(heads))
            self.assertEqual(heads, sorted(heads))
            self.assertTrue(all(0 <= h < 24 for h in heads))
        self.assertGreater(len({tuple(h) for h in plan.values()}), 1, "每层抽样应不同")
        other, _ = r3.parse_heads("random:8:1", 24, 28)
        self.assertNotEqual(plan, other)
        with self.assertRaises(ValueError):
            r3.parse_heads("random:23:1", 24, 2)

    def test_select_heads_relaxed_and_dedup(self):
        q = torch.arange(8 * 5 * 4).reshape(8, 5, 4).float()
        k = 1000 + torch.arange(2 * 5 * 4).reshape(2, 5, 4).float()
        v = -k
        for heads in ([3], [0, 4, 7], list(range(8))):
            qs, ks, vs, hs, kv = r3.selected_qkv(q, k, v, heads)
            self.assertEqual(hs, heads)
            self.assertEqual(kv, [h // 4 for h in heads])
            torch.testing.assert_close(ks, k[kv])
        s = r3.select_heads(q, k, v, [7, 1, 2], dedup_kv=True)
        self.assertEqual(s["stored_kv_ids"], [0, 1])
        self.assertEqual(s["kv_tensor_index"], [1, 0, 0])
        for i in range(3):
            torch.testing.assert_close(s["k_kv"][s["kv_tensor_index"][i]], s["k"][i], rtol=0, atol=0)
            torch.testing.assert_close(s["v_kv"][s["kv_tensor_index"][i]], s["v"][i], rtol=0, atol=0)
        with self.assertRaises(ValueError):
            r3.select_heads(q, k, v, [])


class DefaultIdentityTests(Base):
    def _compare_dirs(self, a, b):
        names = sorted(p.name for p in a.iterdir())
        self.assertEqual(names, sorted(p.name for p in b.iterdir()))
        for name in names:
            if name.endswith(".done.json"):
                da, db = (json.loads((d / name).read_text()) for d in (a, b))
                da.pop("elapsed_s"), db.pop("elapsed_s")
                self.assertEqual(da, db)
            else:
                self.assertEqual((a / name).read_bytes(), (b / name).read_bytes(), name)

    def test_default_outputs_byte_identical_to_archived_tool(self):
        models = [("fake", FakeModel())] + [(f, _tiny_hf(f)) for f in ("llama", "qwen")]
        for name, model in models:
            with self.subTest(model=name):
                old = self.root / f"old-{name}"
                rc0.capture_sequence(model, self.ids, self.row, [0, 1], old, self.identity, verify_tile=5)
                self.cap(model, f"new-{name}")
                self._compare_dirs(old, self.root / f"new-{name}")
                # explicit '0,Hq/2' plan == default
                hq = 4 if name == "fake" else 8
                self.cap(model, f"explicit-{name}", head_plan=[0, hq // 2])
                self._compare_dirs(old, self.root / f"explicit-{name}")


class AllHeadTests(Base):
    def test_all_heads_expanded_match_native(self):
        model = FakeModel()
        self.cap(model, "all", head_plan=[0, 1, 2, 3])
        for li in (0, 1):
            blob = torch.load(self.root / "all" / f"niah_0.L{li}.pt", weights_only=True)
            q, k, v = model.model.layers[li].self_attn.native_qkv
            self.assertEqual(blob["original_head_ids"], [0, 1, 2, 3])
            self.assertEqual(blob["original_kv_ids"], [0, 0, 1, 1])
            self.assertTrue(blob["gqa_expanded"])
            self.assertLess(blob["verify_rel_err"], 1e-5)
            torch.testing.assert_close(blob["Q"].float(), q, rtol=0.005, atol=0.01)
            torch.testing.assert_close(blob["K"].float(), k[[0, 0, 1, 1]], rtol=0.005, atol=0.01)
            for hi in range(4):  # archived reader works on expanded all-head files
                a = cio.load_capture(self.root / "all" / f"niah_0.L{li}.pt", hi, "cpu")
                self.assertEqual(a[4]["original_head_id"], hi)

    def test_dedup_layout_reader_and_equivalence(self):
        for name, model in (("fake", FakeModel()), ("llama", _tiny_hf("llama")), ("qwen", _tiny_hf("qwen"))):
            with self.subTest(model=name):
                hq = 4 if name == "fake" else 8
                heads = list(range(hq))
                self.cap(model, f"exp-{name}", head_plan=heads)
                self.cap(model, f"dd-{name}", head_plan=heads, dedup_kv=True)
                self.cap(model, f"def-{name}")
                for li in (0, 1):
                    pe = self.root / f"exp-{name}" / f"niah_0.L{li}.pt"
                    pd = self.root / f"dd-{name}" / f"niah_0.L{li}.pt"
                    bd = torch.load(pd, weights_only=True)
                    be = torch.load(pe, weights_only=True)
                    self.assertNotIn("K", bd)
                    self.assertEqual(bd["capture_layout"], "dedup_kv")
                    self.assertFalse(bd["gqa_expanded"])
                    self.assertEqual(bd["K_kv"].shape[0], 2)
                    self.assertEqual(bd["verify_rel_err"], be["verify_rel_err"])
                    for hi in range(hq):
                        e = cio.load_capture(pe, hi, "cpu")
                        d = cio.load_capture(pd, hi, "cpu")
                        for x, y in zip(e[:3], d[:3]):
                            self.assertTrue(torch.equal(x, y))
                        self.assertEqual(e[3:], d[3:])
                    with self.assertRaises(KeyError):  # archived reader fails loudly on dedup files
                        import h2lab
                        h2lab.load_capture(pd, 0, "cpu")
                    # head selection does not change values: default heads == same heads of all-head file
                    bdef = torch.load(self.root / f"def-{name}" / f"niah_0.L{li}.pt", weights_only=True)
                    for t, orig in enumerate(bdef["original_head_ids"]):
                        for key in ("Q", "K", "V"):
                            self.assertTrue(torch.equal(bdef[key][t], be[key][orig]))

    def test_resume_orphan_and_changed_plan(self):
        model = FakeModel()
        self.cap(model, "dd", head_plan=[0, 1, 3], dedup_kv=True)
        calls = model.model.forward_calls
        self.cap(model, "dd", head_plan=[0, 1, 3], dedup_kv=True)
        self.assertEqual(model.model.forward_calls, calls)
        receipt = self.root / "dd" / "niah_0.L0.ok.json"
        receipt.unlink()
        self.cap(model, "dd", head_plan=[0, 1, 3], dedup_kv=True)  # rebuilt from verified orphan
        self.assertTrue(receipt.is_file())
        receipt.unlink()
        with self.assertRaises(ValueError):  # orphan of another layout is not accepted
            self.cap(model, "dd", head_plan=[0, 1, 3], dedup_kv=False)
        self.cap(model, "dd", head_plan=[0, 1, 3], dedup_kv=True)
        with self.assertRaises(ValueError):  # a different head set cannot reuse the directory
            self.cap(model, "dd", head_plan=[0, 1], dedup_kv=True)
        self.assertEqual(model.model.forward_calls, calls)

    def test_per_layer_plan(self):
        model = FakeModel()
        self.cap(model, "pl", head_plan={0: [0, 2], 1: [1, 2, 3]})
        self.assertEqual(torch.load(self.root / "pl" / "niah_0.L1.pt", weights_only=True)["original_head_ids"], [1, 2, 3])
        entry = json.loads((self.root / "pl" / "niah_0.L1.ok.json").read_text())["entry"]
        self.assertEqual(entry["heads"], [0, 1, 2])
        with self.assertRaises(ValueError):
            self.cap(model, "pl2", head_plan={0: [0, 2]})


class SinkTests(Base):
    def test_persist_false_sink_matches_saved(self):
        model = _tiny_hf("qwen")
        self.cap(model, "saved", head_plan=list(range(8)), dedup_kv=True)
        got = []
        out = self.root / "nothing"
        res = r3.capture_sequence(model, self.ids, self.row, [0, 1], out, self.identity, verify_tile=5,
                                  head_plan=list(range(8)), dedup_kv=True, persist=False,
                                  layer_sink=lambda rec: got.append({k: (v.clone() if torch.is_tensor(v) else v)
                                                                     for k, v in rec.items()}))
        self.assertFalse(out.exists())
        self.assertEqual([r["layer"] for r in res], [0, 1])
        self.assertEqual([g["layer"] for g in got], [0, 1])
        for g in got:
            blob = torch.load(self.root / "saved" / f"niah_0.L{g['layer']}.pt", weights_only=True)
            self.assertTrue(torch.equal(g["q"].cpu(), blob["Q"]))
            self.assertTrue(torch.equal(g["k_kv"].cpu(), blob["K_kv"]))
            self.assertTrue(torch.equal(g["v_kv"].cpu(), blob["V_kv"]))
            self.assertTrue(torch.equal(g["k"][3].cpu(), blob["K_kv"][blob["kv_tensor_index"][3]]))
            self.assertEqual(g["verify_rel_err"], blob["verify_rel_err"])
        for module in model.modules():
            self.assertFalse(module._forward_pre_hooks)
        with self.assertRaises(ValueError):
            r3.capture_sequence(model, self.ids, self.row, [0, 1], out, self.identity, persist=False)


class InputsAndPlanTests(T0.FrozenInputsTests):
    """Reuses the archived frozen-input fixture (five tasks, LongBench) and a synthetic-only variant."""

    def test_default_selection_equals_archived(self):
        rows = [dict(seq_id=f"{task}_{i}", workload=task, N=11) for task in r3.TASKS for i in range(10)]
        self.assertEqual(r3.select_sequences_r3(rows), rc0.select_sequences(rows))
        self.assertEqual(r3.select_sequences_r3(rows, max_seqs=7), rc0.select_sequences(rows, 7))
        sel = r3.select_sequences_r3(rows, tasks=["niah", "vt", "fwe"], items=[0, 1, 4])
        self.assertEqual([r["seq_id"] for r in sel], ["niah_0", "vt_0", "fwe_0", "niah_1", "vt_1", "fwe_1",
                                                      "niah_4", "vt_4", "fwe_4"])
        sel = r3.select_sequences_r3(rows, items=[4, 5, 6, 7])
        self.assertEqual(len(sel), 20)
        bad = copy.deepcopy(rows)
        bad[0], bad[1] = bad[1], bad[0]
        with self.assertRaises(ValueError):
            r3.select_sequences_r3(bad, tasks=["niah"], items=[0])
        for kwargs in (dict(tasks=["xx"]), dict(items=[0, 0]), dict(items=[99])):
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                r3.select_sequences_r3(rows, **kwargs)

    def _synthetic_only(self):
        for name in ("longbench_manifest.json", "meta_lb.json"):
            (self.root / name).unlink()
        for row in self.longbench:
            (self.root / (row["seq_id"] + ".npy")).unlink()

    def test_synthetic_only_loader(self):
        with self.assertRaisesRegex(ValueError, "LongBench"):
            r3.load_inputs_synthetic(self.root)
        self._synthetic_only()
        with self.assertRaises((ValueError, RuntimeError, FileNotFoundError)):
            rc0.load_inputs(self.root)
        model, rows, files = r3.load_inputs_synthetic(self.root)
        self.assertEqual(rows, self.synthetic)
        self.assertEqual(set(files), {"model_manifest.json", "workload_manifest.json", "meta.json",
                                      "niah_0.npy", "vt_0.npy", "fwe_0.npy"})
        np.save(self.root / "vt_0.npy", np.arange(11, dtype=np.int64) + 1)
        with self.assertRaises((ValueError, RuntimeError)):
            r3.load_inputs_synthetic(self.root)

    def test_plan_fields_and_protocol_hash(self):
        model, rows, files = rc0.load_inputs(self.root)
        sel = rows[:3]
        base = dict(layers=None, heads=None, dedup_kv=False, synthetic_only=False, tasks=None, items=None,
                    verify_tile=256)
        software, numerics = dict(torch="x"), r3.numerics_state()
        mm = dict(self.model_manifest)
        mm["config"] = dict(mm.get("config", {}), num_hidden_layers=2, num_attention_heads=4, model_type="llama")
        p0, layers, hp = r3.build_plan(types.SimpleNamespace(**base), mm, sel, files, software, numerics)
        p0b, _, _ = r3.build_plan(types.SimpleNamespace(**base), mm, sel, files, software, numerics)
        self.assertEqual(p0, p0b)
        self.assertEqual(p0["original_head_ids"], [0, 2])
        self.assertEqual(p0["head_plan"], {"0": [0, 2], "1": [0, 2]})
        self.assertEqual(p0["kv_layout"], "expanded")
        for key in ("schema", "model", "model_family", "model_revision", "model_manifest_sha256", "source_sha256",
                    "frozen_input_files_sha256", "input_sha256", "selected_sequences", "layers",
                    "verify_tile", "verify_fail_tolerance", "protocol_hash"):
            self.assertIn(key, p0)
        self.assertEqual(set(p0["source_sha256"]), {"runpod_capture_r3.py", "runpod_capture.py", "capture.py",
                                                    "fulldepth_models.py", "fulldepth_workloads.py"})
        hashes = {p0["protocol_hash"]}
        for change in (dict(heads="all"), dict(heads="random:1:5"), dict(dedup_kv=True), dict(layers=[1])):
            p, _, _ = r3.build_plan(types.SimpleNamespace(**dict(base, **change)), mm, sel, files, software, numerics)
            hashes.add(p["protocol_hash"])
        self.assertEqual(len(hashes), 5)
        p, _, _ = r3.build_plan(types.SimpleNamespace(**dict(base, heads="random:1:5")), mm, sel, files, software, numerics)
        self.assertEqual(set(p["head_plan"]), {"0", "1"})
        pd, _, _ = r3.build_plan(types.SimpleNamespace(**base), mm, sel, files, dict(torch="y"), numerics)
        self.assertNotEqual(pd["protocol_hash"], p0["protocol_hash"], "环境变化须改变 protocol_hash")

    def test_numerics_forced(self):
        state = r3.force_numerics()
        self.assertFalse(state["cuda_matmul_allow_tf32"])
        self.assertFalse(state["cudnn_allow_tf32"])
        self.assertEqual(state["float32_matmul_precision"], "highest")

    def test_cli_parser(self):
        a = r3.build_parser().parse_args(["--wl-dir", "x", "--out-dir", "y"])
        self.assertIsNone(a.heads)
        self.assertFalse(a.dedup_kv)
        self.assertIsNone(a.tasks)
        a = r3.build_parser().parse_args(["--wl-dir", "x", "--out-dir", "y", "--heads", "all", "--dedup-kv",
                                          "--items", "0,1,4,5,6,7", "--tasks", "niah,vt,fwe", "--synthetic-only"])
        self.assertEqual(a.items, [0, 1, 4, 5, 6, 7])
        self.assertEqual(a.tasks, ["niah", "vt", "fwe"])


class GeometryTests(Base):
    def _captures(self, model, heads, dedup, tag):
        rows = []
        for i, task in enumerate(("niah", "vt")):
            for item in (0, 1):
                ids = (np.arange(40, dtype=np.int64) * (3 + i + 2 * item)) % 64
                row = dict(seq_id=f"{task}_{item}", workload=task, N=40, seq_len=40)
                rows.append((row, ids))
        acc = cio.GeometryAccumulator(windows_fn=_windows_small)
        for row, ids in rows:
            ident = dict(self.identity, input_sha256={row["seq_id"]: "e" * 64})
            def sink(rec, row=row):
                acc.add("fake", rec["layer"], rec["heads"], rec["q"], rec["k"], rec["scale"], sources=row["seq_id"])
            r3.capture_sequence(model, ids, row, [0, 1], self.root / tag, ident, verify_tile=5,
                                head_plan=heads, dedup_kv=dedup, layer_sink=sink)
        return acc

    def test_fit_geometry_equals_accumulator_and_layouts(self):
        model = _tiny_hf("llama")
        heads = [1, 3, 4, 6]
        acc_e = self._captures(model, heads, False, "exp")
        acc_d = self._captures(model, heads, True, "dd")
        ge = cio.fit_geometry(cio.build_h2_manifest(self.root / "exp", "fake", windows_fn=_windows_small))
        gd = cio.fit_geometry(cio.build_h2_manifest(self.root / "dd", "fake", windows_fn=_windows_small))
        ga = acc_e.finalize()
        self.assertEqual(sorted(ge), sorted(f"fake.L{l}.oh{h}" for l in (0, 1) for h in heads))
        self.assertEqual(sorted(ge), sorted(ga))
        self.assertEqual(sorted(gd), sorted(acc_d.finalize()))
        for key in ge:
            for field in cio.FIELDS:
                a, b = np.asarray(ge[key][field]), np.asarray(gd[key][field])
                np.testing.assert_array_equal(a, b)  # dedup layout: identical inputs, identical fit
                np.testing.assert_allclose(np.asarray(ga[key][field]), a, rtol=1e-8, atol=1e-10)
            self.assertEqual(ge[key]["training_windows"], ga[key]["training_windows"])
            self.assertLess(cio.principal_angles_deg(ge[key]["global_basis"], ga[key]["global_basis"], 2).max(), 1e-3)
        legacy = cio.fit_geometry(cio.build_h2_manifest(self.root / "exp", "fake", windows_fn=_windows_small),
                                  legacy_keys=True)
        self.assertIn("fake.L0.h0", legacy)
        np.testing.assert_array_equal(np.asarray(legacy["fake.L1.h2"]["root"]), np.asarray(ge["fake.L1.oh4"]["root"]))
        path = self.root / "g.npz"
        self.assertEqual(cio.write_geometry_npz(ge, path), 4 * len(ge))
        from b0_sweep import load_geometry
        loaded = load_geometry(path)
        np.testing.assert_array_equal(loaded["fake.L0.oh1"]["invroot"], np.asarray(ge["fake.L0.oh1"]["invroot"]))

    def test_principal_angles(self):
        rng = np.random.default_rng(0)
        a, _ = np.linalg.qr(rng.standard_normal((16, 16)))
        self.assertLess(cio.principal_angles_deg(a, a, 8).max(), 1e-5)
        b = a.copy()
        th = np.radians(10)
        b[:, 0] = np.cos(th) * a[:, 0] + np.sin(th) * a[:, 12]
        self.assertAlmostEqual(cio.principal_angles_deg(a, b, 8).max(), 10.0, places=6)


class PodCheckTests(Base):
    def test_ulp_distance(self):
        x = torch.tensor([1.0, -1.0, 0.0, 3.5, -2.0], dtype=torch.bfloat16)
        nxt = torch.nextafter(x.float(), torch.full_like(x.float(), 100.0))
        y = x.clone()
        y[0] = torch.tensor(1.0078125, dtype=torch.bfloat16)  # next bf16 after 1.0
        d = cio.bf16_ulp_distance(x, y)
        self.assertEqual(d.tolist(), [1, 0, 0, 0, 0])
        z = torch.tensor([0.0], dtype=torch.bfloat16)
        self.assertEqual(int(cio.bf16_ulp_distance(z, -z)[0]), 0)
        self.assertIsNotNone(nxt)

    def test_compare_end_to_end(self):
        model = _tiny_hf("llama")
        arch, new = self.root / "arch", self.root / "new"
        self.cap(model, "arch")
        self.cap(model, "new", head_plan=list(range(8)), dedup_kv=True)
        for d in (arch, new):
            (d / "capture_plan.json").write_text(json.dumps(dict(input_sha256={"niah_0": "e" * 64}, protocol_hash="p")))
        out = self.root / "cmp.json"
        rc = pc.main(["compare", "--new", str(new), "--archive", str(arch), "--seq", "niah_0", "--out", str(out)])
        rep = json.loads(out.read_text())
        self.assertEqual(rc, 0)
        self.assertTrue(rep["a"]["layer0"]["bit_equal"])
        self.assertTrue(rep["a"]["deeper_all_bit_equal"])
        self.assertTrue(rep["c"]["pass_"])
        # perturb layer-0 Q by 1 and by 2 ulps in the new capture: 1 ulp passes (a), 2 ulps fails
        for steps, expect in ((1, 0), (2, 1)):
            blob = torch.load(new / "niah_0.L0.pt", weights_only=True)
            q = blob["Q"].view(torch.int16).clone()
            q[4, 3, 1] = q[4, 3, 1].item() + steps  # +steps on the int16 view = +steps ulps of magnitude
            blob["Q"] = q.view(torch.bfloat16)
            pert = self.root / f"pert{steps}"
            pert.mkdir()
            for p in new.iterdir():
                if p.name != "niah_0.L0.pt":
                    (pert / p.name).write_bytes(p.read_bytes())
            torch.save(blob, pert / "niah_0.L0.pt")
            rc = pc.main(["compare", "--new", str(pert), "--archive", str(arch), "--seq", "niah_0", "--out", str(out)])
            rep = json.loads(out.read_text())
            with self.subTest(steps=steps):
                self.assertEqual(rc, expect)
                self.assertEqual(rep["a"]["layer0"]["max_ulp"], steps)
                self.assertEqual(rep["a"]["layer0"]["n_diff"], 1)
        (new / "capture_plan.json").write_text(json.dumps(dict(input_sha256={"niah_0": "f" * 64})))
        self.assertEqual(pc.main(["compare", "--new", str(new), "--archive", str(arch), "--seq", "niah_0"]), 1)

    def test_err_mean_rule(self):
        cmp = pc.compare_err_means({"a": 0.101, "b": 0.0104, "c": 0.5, "d": 0.0}, {"a": 0.1, "b": 0.01, "c": 0.4, "d": 0.0, "e": 1.0})
        ok = {c["candidate"]: c["ok"] for c in cmp}
        self.assertEqual(ok, {"a": True, "b": True, "c": False, "d": True, "e": False})


class RunTests(T0.FrozenInputsTests):
    """run() end to end on CPU: CUDA probes and the frozen-model loader are patched to a FakeModel."""

    def setUp(self):
        super().setUp()
        self.model_manifest["config"] = dict(model_type="llama", num_hidden_layers=2, num_attention_heads=4,
                                             num_key_value_heads=2)
        self.model_sha = rc0.object_digest(self.model_manifest)
        self.write("model_manifest.json", self.model_manifest)
        self.workloads["model_manifest_sha256"] = self.model_sha
        self.lb_manifest["model_manifest_sha256"] = self.model_sha
        self.write("workload_manifest.json", self.workloads)
        self.write("longbench_manifest.json", self.lb_manifest)
        self.models = []
        tmp_out = tempfile.TemporaryDirectory(prefix="capture-r3-run-")
        self.addCleanup(tmp_out.cleanup)
        self.out = Path(tmp_out.name)

    def _fake_loader(self, manifest):
        torch.manual_seed(1234)  # every "load" gives the same frozen weights
        model = FakeModel()
        model.config._attn_implementation = "sdpa"
        self.models.append(model)
        return model, None

    def run_r3(self, out, **kw):
        from unittest import mock
        args = r3.build_parser().parse_args(["--wl-dir", str(self.root), "--out-dir", str(out), "--verify-tile", "5"])
        for key, value in kw.items():
            setattr(args, key, value)
        with mock.patch.object(torch.cuda, "is_available", return_value=True), \
                mock.patch.object(torch.cuda, "get_device_name", return_value="cpu-test"), \
                mock.patch.object(torch.cuda, "get_device_capability", return_value=(0, 0)), \
                mock.patch.object(torch.cuda, "empty_cache", return_value=None), \
                mock.patch.object(r3.fm, "load_model", side_effect=self._fake_loader):
            return r3.run(args)

    def test_run_default_all_dedup_resume_and_guard(self):
        out = self.out
        self.assertEqual(self.run_r3(out / "default", max_seqs=5), 0)
        plan = json.loads((out / "default" / "capture_plan.json").read_text())
        self.assertEqual(plan["original_head_ids"], [0, 2])
        self.assertEqual(plan["numerics"]["cuda_matmul_allow_tf32"], False)
        self.assertEqual(plan["software"]["gpu_name"], "cpu-test")
        state = json.loads((out / "default" / "capture_state.json").read_text())
        self.assertEqual((state["status"], state["completed_layer_files"]), ("complete", 10))
        blob = torch.load(out / "default" / "niah_0.L1.pt", weights_only=True)
        self.assertEqual(blob["original_head_ids"], [0, 2])
        self.assertEqual(self.run_r3(out / "default", max_seqs=5), 0)  # complete: no model load
        self.assertEqual(len(self.models), 1)
        with self.assertRaisesRegex(ValueError, "禁止覆盖"):
            self.run_r3(out / "default", max_seqs=5, heads="all")
        self.assertEqual(self.run_r3(out / "all", heads="all", dedup_kv=True, items=[0]), 0)
        plan = json.loads((out / "all" / "capture_plan.json").read_text())
        self.assertEqual((plan["kv_layout"], plan["head_plan"]["0"], plan["items"]), ("dedup_kv", [0, 1, 2, 3], [0]))
        b_all = torch.load(out / "all" / "niah_0.L1.pt", weights_only=True)
        self.assertEqual(b_all["K_kv"].shape[0], 2)
        self.assertTrue(torch.equal(b_all["Q"][[0, 2]], blob["Q"]))
        manifest = json.loads((out / "all" / "manifest.json").read_text())
        self.assertEqual(len(manifest), 10)
        self.assertEqual(manifest[0]["heads"], [0, 1, 2, 3])

    def test_run_synthetic_only(self):
        for name in ("longbench_manifest.json", "meta_lb.json"):
            (self.root / name).unlink()
        for row in self.longbench:
            (self.root / (row["seq_id"] + ".npy")).unlink()
        out = self.out / "syn"
        self.assertEqual(self.run_r3(out, synthetic_only=True, items=[0]), 0)
        plan = json.loads((out / "capture_plan.json").read_text())
        self.assertEqual(plan["selected_sequences"], ["niah_0", "vt_0", "fwe_0"])
        self.assertEqual(plan["input_mode"], "synthetic_only")
        with self.assertRaises((ValueError, RuntimeError)):
            self.run_r3(self.out / "syn2")  # default loader needs LongBench


class JsonResult(unittest.TextTestResult):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.records = []

    def addSuccess(self, test):
        super().addSuccess(test)
        self.records.append(dict(test=test.id(), status="pass"))

    def addFailure(self, test, err):
        super().addFailure(test, err)
        self.records.append(dict(test=test.id(), status="fail", detail=self._exc_info_to_string(err, test)[-2000:]))

    def addError(self, test, err):
        super().addError(test, err)
        self.records.append(dict(test=test.id(), status="error", detail=self._exc_info_to_string(err, test)[-2000:]))

    def addSubTest(self, test, subtest, err):
        super().addSubTest(test, subtest, err)
        if err is not None:
            self.records.append(dict(test=subtest.id(), status="fail", detail=self._exc_info_to_string(err, test)[-2000:]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    args, rest = ap.parse_known_args()
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    archived = loader.loadTestsFromModule(T0)
    suite.addTests(archived)
    for case in (HeadPlanTests, DefaultIdentityTests, AllHeadTests, SinkTests, InputsAndPlanTests, RunTests,
                 GeometryTests, PodCheckTests):
        suite.addTests(loader.loadTestsFromTestCase(case))
    runner = unittest.TextTestRunner(verbosity=2, resultclass=JsonResult)
    result = runner.run(suite)
    import transformers
    n_arch = archived.countTestCases()
    fails = [r for r in result.records if r["status"] != "pass"]
    summary = dict(torch=torch.__version__, transformers=transformers.__version__, numpy=np.__version__,
                   total=result.testsRun, archived_suite_tests=n_arch,
                   archived_suite_note="InputsAndPlanTests and RunTests subclass the archived FrozenInputsTests, so its 5 archived tests also run with those fixtures",
                   failures=len(result.failures), errors=len(result.errors), ok=result.wasSuccessful(),
                   failed=fails, sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                         for p in sorted(_HERE.glob("*.py"))})
    if args.json:
        Path(args.json).write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({k: summary[k] for k in ("torch", "transformers", "total", "failures", "errors", "ok")}))
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
