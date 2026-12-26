"""H2 正二阶核的合成单元测试；不读取任何真实捕获。"""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import structure_h2 as h2


class QuadraticKernelTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(17)
        self.n, self.d, self.dv, self.start, self.length = 71, 8, 5, 48, 12
        self.q = self.rng.normal(size=(self.n, self.d)) * .4
        self.k = self.rng.normal(size=(self.n, self.d)) * .5
        self.v = self.rng.normal(size=(self.n, self.dv))
        self.scale = 1 / np.sqrt(self.d)
        self.root, self.invroot, _ = h2.whitening(np.eye(self.d))
        self.basis = h2.random_basis(self.d, "合成单位")

    def candidate(self, rank=4, q=None, k=None, v=None, start=None, length=None):
        q = self.q if q is None else q
        k = self.k if k is None else k
        v = self.v if v is None else v
        start = self.start if start is None else start
        length = self.length if length is None else length
        anchor = q[start]
        state = h2.build_summary(k[:start], v[:start], anchor, self.scale,
                                 self.root, self.invroot, self.basis, rank)
        app = h2.apply_summary(state, q[start:start + length], k, v, anchor, start)
        audit = h2.audit_candidate(state, app, q[start:start + length], k, v, anchor, start)
        return state, app, audit

    def test_state_counts(self):
        self.assertEqual([h2.feature_count(r) for r in (1, 2, 4, 8)], [3, 6, 15, 45])

    def test_separable_polynomial_identity(self):
        for r in (1, 2, 4, 8):
            x, y = self.rng.normal(size=(13, r)), self.rng.normal(size=(23, r))
            t = x @ y.T
            np.testing.assert_allclose(h2.quadratic_features(x) @ h2.quadratic_features(y).T,
                                       1 + t + t*t/2, atol=2e-12, rtol=2e-12)

    def test_global_positivity(self):
        t = np.r_[-1., np.linspace(-1e4, 1e4, 100001)]
        self.assertGreaterEqual(float((1 + t + t*t/2).min()), .5)

    def test_log_defect_monotone(self):
        values = h2.quadratic_log_defect(np.linspace(-40, 40, 10001))
        self.assertTrue(np.all(np.diff(values) >= -1e-14))

    def test_summary_reconstruction(self):
        for rank in (1, 2, 4, 8):
            state, app, audit = self.candidate(rank)
            self.assertLess(audit["reconstruction_delta"].max(), 1e-12)
            self.assertTrue(np.all(app["denominator"] > 0))

    def test_cached_and_standalone_summary_equal(self):
        anchor = self.q[self.start]
        cache = h2.prepare_prefix(self.k[:self.start], self.v[:self.start], anchor, self.scale, self.root)
        standalone, _, _ = self.candidate()
        cached = h2.build_summary(self.k[:self.start], self.v[:self.start], anchor, self.scale,
                                 self.root, self.invroot, self.basis, 4, cache)
        np.testing.assert_array_equal(standalone["state"], cached["state"])

    def test_anchor_query_is_exact(self):
        _, _, audit = self.candidate()
        self.assertLess(audit["output_error"][0], 1e-12)

    def test_full_dimension_keeps_polynomial_error(self):
        _, _, audit = self.candidate(self.d)
        self.assertLess(audit["projection_abs_max"].max(), 1e-12)
        self.assertGreater(audit["truncation_abs_max"].max(), 1e-5)
        self.assertGreater(audit["output_error"].max(), 1e-6)

    def test_complete_logratio_mgf_kl(self):
        _, _, audit = self.candidate()
        np.testing.assert_allclose(audit["centered_log_mgf"], audit["explicit_kl"], atol=1e-12)
        self.assertTrue(np.all(audit["tv"] <= np.sqrt(audit["explicit_kl"]/2) + 1e-10))

    def test_correct_segment_row_gauge(self):
        q, k = np.full((8, self.d), 2.), np.full((8, self.d), 2.)
        q[4] = 1.
        v = np.zeros((8, self.dv)); v[:4, 0] = 1.
        _, app, audit = self.candidate(4, q, k, v, start=4, length=2)
        self.assertAlmostEqual(app["output"][1, 0], 4/6, places=12)
        self.assertLess(audit["output_error"].max(), 1e-12)

    def test_future_needle_does_not_change_past(self):
        _, before, _ = self.candidate()
        k, v = self.k.copy(), self.v.copy()
        k[self.start + 7] = 1e3; v[self.start + 7] = 1e3
        _, after, _ = self.candidate(k=k, v=v)
        np.testing.assert_allclose(before["output"][:7], after["output"][:7], atol=1e-12)

    def test_capture_tail_is_unused(self):
        _, before, _ = self.candidate()
        q, k, v = self.q.copy(), self.k.copy(), self.v.copy()
        end = self.start + self.length
        q[end:] = 1e6; k[end:] = -1e6; v[end:] = 1e6
        _, after, _ = self.candidate(q=q, k=k, v=v)
        np.testing.assert_array_equal(before["output"], after["output"])

    def test_constant_values(self):
        v = np.tile(np.arange(self.dv), (self.n, 1)).astype(float)
        _, _, audit = self.candidate(v=v)
        self.assertLess(audit["output_error"].max(), 1e-12)

    def test_zero_values(self):
        _, _, audit = self.candidate(v=np.zeros_like(self.v))
        np.testing.assert_array_equal(audit["normalized_error"], np.zeros(self.length))
        self.assertTrue(np.isfinite(audit["relative_error"]).all())

    def test_whitening_identity(self):
        a = self.rng.normal(size=(self.d, self.d))
        root, invroot, _ = h2.whitening(a @ a.T)
        np.testing.assert_allclose(root @ invroot, np.eye(self.d), atol=1e-12)
        u, v = self.q @ invroot, self.k @ root
        np.testing.assert_allclose(u @ v.T, self.q @ self.k.T, atol=1e-12)

    def test_coordinate_change_with_transported_geometry(self):
        _, app, _ = self.candidate()
        rotation, _ = np.linalg.qr(self.rng.normal(size=(self.d, self.d)))
        q, k = self.q @ rotation, self.k @ rotation
        basis = rotation.T @ self.basis
        state = h2.build_summary(k[:self.start], self.v[:self.start], q[self.start], self.scale,
                                 self.root, self.invroot, basis, 4)
        changed = h2.apply_summary(state, q[self.start:self.start+self.length], k, self.v, q[self.start], self.start)
        np.testing.assert_allclose(app["output"], changed["output"], atol=1e-12)

    def test_large_anchor_gauge_stable(self):
        q = self.q + 30; k = self.k + 30
        _, app, audit = self.candidate(q=q, k=k)
        self.assertTrue(np.isfinite(app["output"]).all())
        self.assertLess(audit["reconstruction_delta"].max(), 1e-9)

    def test_rare_tail_defeats_variance_only(self):
        ph = np.array([1-np.exp(-30), np.exp(-30)])
        x = np.array([0., 60.])
        mu = ph @ x
        var = ph @ (x-mu)**2
        logmgf = h2.logsumexp(np.log(ph) + x-mu)
        self.assertLess(var, 1e-8)
        self.assertGreater(logmgf, 29.)

    def test_bad_denominator_hard_fails(self):
        state, _, _ = self.candidate()
        state["state"] *= -1
        with self.assertRaises(FloatingPointError):
            h2.apply_summary(state, self.q[self.start:self.start+self.length], self.k, self.v, self.q[self.start], self.start)

    def test_cost_is_not_rank_or_speed(self):
        cost = h2.cost_ledger(4096, 32, 128, 128, 8, "local_tilted")
        self.assertEqual(cost["feature_count"], 45)
        self.assertEqual(cost["state_scalars"], 45*129)
        self.assertGreater(cost["algorithm_accounted_mac"], cost["components"]["summary_apply_mac"])

    def test_one_prefix_key_and_one_query(self):
        _, _, audit = self.candidate(start=1, length=1)
        self.assertLess(audit["output_error"].max(), 1e-12)

    def test_probe_modes_equal_state(self):
        geometry = dict(root=self.root, invroot=self.invroot, global_basis=self.basis)
        report, arrays = h2.probe_window(self.q, self.k, self.v, self.scale, self.start, self.length,
                                         geometry, "合成单位", ranks=(1, 2))
        self.assertEqual(len(report["candidates"]), 6)
        for rank in (1, 2):
            counts = [c["cost"]["feature_count"] for c in report["candidates"] if c["rank"] == rank]
            self.assertEqual(len(set(counts)), 1)
        self.assertEqual(arrays["reference_output"].shape, (self.length, self.dv))

    def test_gate_cannot_be_bypassed_by_missing_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"gate.json"
            with self.assertRaises(RuntimeError):
                h2.require_h1_gate(path)
            path.write_text(json.dumps({"status": "尚未通过"}))
            with self.assertRaises(RuntimeError):
                h2.require_h1_gate(path)
            path.write_text(json.dumps({"status": "complete_verified"}))
            self.assertEqual(h2.require_h1_gate(path)["sha256"], h2.sha256(path))

    def test_synthetic_pipeline_training_freeze_and_validation(self):
        """仅临时合成QKV验证全管线，不读取真实archive、不伪造真实H1门。"""
        import torch
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest_path = root/"manifest.json"
            units = []
            for i, split in enumerate(("train", "calibration", "test")):
                path = root/f"synthetic_{i}.pt"
                torch.save(dict(Q=torch.tensor(self.q[None, ...]), K=torch.tensor(self.k[None, ...]),
                    V=torch.tensor(self.v[None, ...]), scale=self.scale, original_head_ids=[0],
                    original_kv_ids=[0], layer=0, seq_id=f"synthetic_{i}"), path)
                units.append(dict(unit_id=f"synthetic_{i}.h0", model="synthetic", layer=0, head_index=0,
                    seq_id=f"synthetic_{i}", split=split, capture_path=str(path),
                    capture_sha256=h2.sha256(path), original_head_id=0, original_kv_id=0,
                    input_tokens=self.n, head_dim=self.d, windows=[{"q_start":24,"q_length":4},
                                                                  {"q_start":48,"q_length":4}]))
            manifest = {"units": units}
            h2.atomic_json(manifest_path, manifest)
            geometries = h2.fit_geometry(manifest, manifest_path)
            h2.atomic_json(root/"geometry.json", dict(geometries=geometries,
                expected_units_by_split={s:[u["unit_id"] for u in units if u["split"]==s]
                                         for s in ("train","calibration","test")}))
            digest = h2.sha256(root/"geometry.json")
            with self.assertRaises(RuntimeError):
                h2.require_complete(root,("train",))
            for split in ("train", "calibration"):
                h2.run_units(manifest,manifest_path,root,geometries,digest,split)
            h2.require_complete(root,("train","calibration"))
            predictor = h2.fit_predictor(root)
            h2.frozen_json(root/"predictor.json", predictor)
            h2.run_units(manifest,manifest_path,root,geometries,digest,"test")
            result = h2.evaluate_predictions(root,predictor)
            result["predictor_sha256"] = h2.sha256(root/"predictor.json")
            h2.atomic_json(root/"predictions.json",result)
            validation = h2.validate_outputs(root)
            self.assertEqual(validation["head_units"],3)
            self.assertEqual(validation["windows"],6)
            self.assertEqual(validation["status"],"mechanical_checks_passed")
            self.assertFalse(validation["independent_verification"])


if __name__ == "__main__":
    unittest.main()
