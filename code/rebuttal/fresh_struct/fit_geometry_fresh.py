#!/usr/bin/env python3
"""Frozen per-head geometry (R = symmetric root of the eigenvalue-floored query-displacement second moment, R^-1,
frozen global basis) for new models, computed exactly as the main campaign's structure_h2.fit_geometry.

    fit      --captures ROOT --models mistral --items 28,31 [--tasks ...] --out GEO.npz [--meta META.json]
    compare  A.npz B.npz [--models llama,qwen] [--tol 1e-12] [--angle-tol-deg 1e-6] --out REPORT.json
    merge    --base data/geometry_compact.npz --add GEO.npz --out MERGED.npz

fit: for every capture file ROOT/<model>/<task>_<item>.L<layer>.pt (the S28/r3m capture layout, two tensor heads
per file) and both tensor heads h in {0, 1}, the head identity is "<model>.L<layer>.h<h>" (the key that
b0_sweep.load_geometry / capsweep use).  Per identity, in the order of the sorted seq ids (= the order of the
structure-campaign manifest, so sums are accumulated in the archived order) and for the two windows of
structure_campaign_common.positions(N) (quarter, late; 32 queries):
    qcov += (q_i - q_0)^T (q_i - q_0) summed over the 32 rows (row 0 included, as fit_geometry)
    kcov += anchor-tilted covariance of the history keys k[:start] (structure_h2.weighted_key_stats)
then qcov /= #queries, kcov /= #windows, (root, invroot, floor) = structure_h2.whitening(qcov)  [floor =
max(tr/d * 1e-6, 1e-12)], (basis, spectrum) = structure_h2.eigenbasis(scale^2 root kcov root).  Q/K are the bf16
captures cast with .double().numpy(), as structure_h2.load_capture.  Every function used is the archived one.
Output: npz with keys "<unit>.<field>", field in (root, invroot, global_basis, global_spectrum), units sorted
(the code/tools/make_geometry_compact.py layout), plus a JSON meta (training units, windows, queries, ridge,
scale, capture sha256 from the .ok.json receipts).

compare: per unit common to both files, max |diff| of root, invroot, global_spectrum and of the sign-aligned
global_basis columns, and the principal angles (degrees) between the leading-8 global-basis subspaces and the
angle of each of the first 8 columns.  Exit 1 if any value exceeds the tolerances.

merge: base keys first (unchanged, verified bitwise after writing), then the added units; the two key sets must
be disjoint.  Read-only on its inputs; writes only --out / --meta.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):   # before numpy loads its BLAS
    os.environ.setdefault(_v, "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import argparse
import concurrent.futures as cf
import hashlib
import json
from pathlib import Path
import re
import sys
import time

_HERE = Path(__file__).resolve().parent
_MC = _HERE.parents[1] / "main_campaign" / "code"
if str(_MC) not in sys.path:
    sys.path.insert(0, str(_MC))

import numpy as np

FIELDS = ("root", "invroot", "global_basis", "global_spectrum")
TASKS = ("niah", "vt", "fwe", "lb_hotpotqa", "lb_2wikimqa")
CAPTURE_RE = re.compile(r"(.+)_(\d+)\.L(\d+)\.pt")


def _layer_job(payload):
    """All training files of one (model, layer): accumulate both tensor heads; returns {identity: geometry}."""
    model, layer, files = payload
    import torch
    torch.set_num_threads(1)
    import structure_campaign_common as common
    import structure_h2 as h2
    acc = {}
    for seq_id, path in files:                      # sorted seq ids (manifest order)
        obj = torch.load(path, map_location="cpu", weights_only=True)
        if int(obj["layer"]) != layer or obj["seq_id"] != seq_id:
            raise ValueError(f"capture identity mismatch: {path}")
        n_heads = obj["Q"].shape[0]
        if n_heads != 2:
            raise ValueError(f"expected 2 tensor heads, got {n_heads}: {path}")
        scale = float(obj["scale"])
        for hi in range(2):
            q = obj["Q"][hi].double().numpy()
            k = obj["K"][hi].double().numpy()
            n = q.shape[0]
            _, _, windows = common.positions(n)
            key = f"{model}.L{layer}.h{hi}"
            a = acc.setdefault(key, dict(qcov=np.zeros((q.shape[1], q.shape[1])), kcov=np.zeros((q.shape[1], q.shape[1])),
                                         windows=0, queries=0, sources=[], scale=scale,
                                         original_head_id=int(obj["original_head_ids"][hi])))
            if a["scale"] != scale:
                raise ValueError(f"scale differs within one head: {key}")
            a["sources"].append(f"{model}.{seq_id}.L{layer}.h{int(obj['original_head_ids'][hi])}")
            for w in windows:
                start, length = int(w["q_start"]), int(w["q_length"])
                qwin = q[start:start + length]
                residual = qwin - qwin[0]
                _, cov, _, _, _ = h2.weighted_key_stats(k[:start], qwin[0], scale)
                a["qcov"] += residual.T @ residual
                a["kcov"] += cov
                a["queries"] += length
                a["windows"] += 1
        del obj
    out = {}
    for key, a in acc.items():
        qcov, kcov = a["qcov"] / a["queries"], a["kcov"] / a["windows"]
        root, invroot, ridge = h2.whitening(qcov)
        basis, spectrum = h2.eigenbasis(a["scale"] ** 2 * root @ kcov @ root)
        out[key] = dict(root=root, invroot=invroot, global_basis=basis, global_spectrum=spectrum,
                        meta=dict(training_units=a["sources"], training_windows=a["windows"], training_queries=a["queries"],
                                  ridge_absolute=float(ridge), ridge_relative=1e-6, scale=a["scale"],
                                  original_head_id=a["original_head_id"]))
    return out


def list_training_files(root, model, items, tasks):
    files = {}
    for path in sorted(Path(root, model).glob("*.pt")):
        m = CAPTURE_RE.fullmatch(path.name)
        if not m:
            continue
        task, item, layer = m.group(1), int(m.group(2)), int(m.group(3))
        if task in tasks and item in items:
            files.setdefault(layer, []).append((f"{task}_{item}", str(path)))
    return {li: sorted(v) for li, v in sorted(files.items())}


def receipt_sha(path):
    p = Path(path).with_suffix(".ok.json")
    if p.exists():
        return json.loads(p.read_text()).get("artifact_sha256")
    return None


def cmd_fit(a):
    t0 = time.time()
    items = [int(x) for x in a.items.split(",")]
    tasks = tuple(a.tasks.split(",")) if a.tasks else TASKS
    geoms, meta = {}, dict(tool="fit_geometry_fresh.py fit", captures=str(Path(a.captures).resolve()), items=items,
                           tasks=list(tasks), models={}, code_sha256={})
    for name in ("structure_h2.py", "structure_campaign_common.py"):
        meta["code_sha256"][name] = hashlib.sha256((_MC / name).read_bytes()).hexdigest()
    meta["code_sha256"]["fit_geometry_fresh.py"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    jobs = []
    for model in a.models.split(","):
        per_layer = list_training_files(a.captures, model, items, tasks)
        if not per_layer:
            raise SystemExit(f"no training captures for {model} under {a.captures}/{model} (items {items})")
        n_expected = len(items) * len(tasks)
        bad = {li: len(v) for li, v in per_layer.items() if len(v) != n_expected}
        if bad:
            raise SystemExit(f"{model}: layers with != {n_expected} training files: {bad}")
        layers = sorted(per_layer)
        if layers != list(range(len(layers))):
            raise SystemExit(f"{model}: layer set is not 0..L-1: {layers}")
        meta["models"][model] = dict(layers=len(layers), files_per_layer=n_expected,
                                     capture_sha256={sid: receipt_sha(p) for sid, p in per_layer[0]})
        jobs += [(model, li, per_layer[li]) for li in layers]
    with cf.ProcessPoolExecutor(max_workers=a.workers) as ex:
        for res in ex.map(_layer_job, jobs):
            geoms.update(res)
    arrays, unit_meta = {}, {}
    for unit in sorted(geoms):
        for field in FIELDS:
            arrays[f"{unit}.{field}"] = np.asarray(geoms[unit][field], dtype=np.float64)
        unit_meta[unit] = geoms[unit]["meta"]
        exp_w = 2 * len(items) * len(tasks)
        if unit_meta[unit]["training_windows"] != exp_w or unit_meta[unit]["training_queries"] != 32 * exp_w:
            raise SystemExit(f"{unit}: {unit_meta[unit]['training_windows']} windows, expected {exp_w}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **arrays)
    meta.update(units=len(unit_meta), unit_meta=unit_meta, out=str(a.out),
                out_sha256=hashlib.sha256(Path(a.out).read_bytes()).hexdigest(), seconds=round(time.time() - t0, 1))
    meta_path = a.meta or str(Path(a.out).with_suffix(".meta.json"))
    Path(meta_path).write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps(dict(units=len(unit_meta), out=a.out, out_sha256=meta["out_sha256"], seconds=meta["seconds"])))
    return 0


def _load(path):
    z = np.load(path)
    g = {}
    for name in z.files:
        unit, field = name.rsplit(".", 1)
        g.setdefault(unit, {})[field] = z[name]
    return g, list(z.files)


def principal_angles_deg(a, b):
    """Principal angles between span(a) and span(b) (orthonormal columns) from the sines: the singular values of
    (I - a a^T) b.  Accurate for small angles (arccos of the cosines has a floor of ~1e-6 degrees in float64)."""
    s = np.linalg.svd(b - a @ (a.T @ b), compute_uv=False)
    return np.degrees(np.arcsin(np.clip(s, 0.0, 1.0)))


def column_angles_deg(a, b):
    an = a / np.linalg.norm(a, axis=0)
    bn = b / np.linalg.norm(b, axis=0)
    c = np.sum(an * bn, axis=0)
    resid = np.linalg.norm(bn - an * c, axis=0)          # sine of the angle between the column lines
    return np.degrees(np.arcsin(np.clip(resid, 0.0, 1.0)))


def cmd_compare(a):
    ga, _ = _load(a.a)
    gb, _ = _load(a.b)
    if a.rename:
        old, new = a.rename.split("=")
        ga = {(new + u[len(old):] if u.split(".")[0] == old else u): v for u, v in ga.items() if u.split(".")[0] == old}
    models = set(a.models.split(",")) if a.models else None
    units = sorted(u for u in set(ga) & set(gb) if models is None or u.split(".")[0] in models)
    only_a = sorted(u for u in set(ga) - set(gb) if models is None or u.split(".")[0] in models)
    only_b = sorted(u for u in set(gb) - set(ga) if models is None or u.split(".")[0] in models)
    rows, worst = [], dict(root=0.0, invroot=0.0, global_spectrum=0.0, global_basis_aligned=0.0, angle8_deg=0.0,
                           col_angle8_deg=0.0)
    bitwise = 0
    for u in units:
        A, B = ga[u], gb[u]
        r = dict(unit=u)
        for f in ("root", "invroot", "global_spectrum"):
            r[f] = float(np.max(np.abs(A[f] - B[f])))
        ba, bb = A["global_basis"], B["global_basis"]
        signs = np.sign(np.sum(ba * bb, axis=0))
        signs[signs == 0] = 1
        r["global_basis_aligned"] = float(np.max(np.abs(ba - bb * signs)))
        r["angle8_deg"] = float(np.max(principal_angles_deg(ba[:, :8], bb[:, :8])))
        r["col_angle8_deg"] = float(np.max(column_angles_deg(ba[:, :8], bb[:, :8])))
        r["bitwise_equal"] = all(np.array_equal(A[f], B[f]) for f in FIELDS)
        bitwise += r["bitwise_equal"]
        for k in worst:
            worst[k] = max(worst[k], r[k])
        rows.append(r)
    if a.require_bitwise:
        passed = bool(units) and not only_a and not only_b and bitwise == len(units)
    else:
        passed = (bool(units) and not only_a and not only_b and worst["root"] <= a.tol and worst["invroot"] <= a.tol
              and worst["global_spectrum"] <= a.tol * max(1.0, max(float(np.max(np.abs(ga[u]["global_spectrum"]))) for u in units))
              and worst["angle8_deg"] <= a.angle_tol_deg and worst["col_angle8_deg"] <= a.angle_tol_deg)
    rep = dict(a=str(a.a), b=str(a.b), units_compared=len(units), only_in_a=only_a, only_in_b=only_b,
               bitwise_equal_units=bitwise, worst=worst, tol=a.tol, angle_tol_deg=a.angle_tol_deg,
               require_bitwise=bool(a.require_bitwise),
               spectrum_tol_note="global_spectrum tolerance is tol x max(1, max |spectrum|) (relative for large eigenvalues)",
               passed=bool(passed), rows=rows)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps({k: rep[k] for k in ("units_compared", "bitwise_equal_units", "worst", "passed")}))
    return 0 if passed else 1


def cmd_merge(a):
    zb = np.load(a.base)
    za = np.load(a.add)
    base_units = {n.rsplit(".", 1)[0] for n in zb.files}
    add_units = {n.rsplit(".", 1)[0] for n in za.files}
    if base_units & add_units:
        raise SystemExit(f"merge: overlapping units {sorted(base_units & add_units)[:5]}")
    arrays = {n: zb[n] for n in zb.files}
    for n in za.files:
        arrays[n] = za[n]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **arrays)
    zo = np.load(a.out)
    for n in zb.files:
        if not np.array_equal(zo[n], zb[n]) or zo[n].dtype != zb[n].dtype:
            raise SystemExit(f"merge: base array changed: {n}")
    for n in za.files:
        if not np.array_equal(zo[n], za[n]):
            raise SystemExit(f"merge: added array changed: {n}")
    rep = dict(base=str(a.base), base_sha256=hashlib.sha256(Path(a.base).read_bytes()).hexdigest(),
               add=str(a.add), add_sha256=hashlib.sha256(Path(a.add).read_bytes()).hexdigest(),
               out=str(a.out), out_sha256=hashlib.sha256(Path(a.out).read_bytes()).hexdigest(),
               base_units=len(base_units), added_units=len(add_units), base_arrays_bitwise_unchanged=True)
    if a.meta:
        Path(a.meta).write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("fit")
    p.add_argument("--captures", required=True)
    p.add_argument("--models", required=True)
    p.add_argument("--items", required=True)
    p.add_argument("--tasks", default="")
    p.add_argument("--out", required=True)
    p.add_argument("--meta", default="")
    p.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
    p = sub.add_parser("compare")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--models", default="")
    p.add_argument("--tol", type=float, default=1e-12)
    p.add_argument("--angle-tol-deg", type=float, default=1e-6)
    p.add_argument("--require-bitwise", action="store_true", help="pass only if every common unit is bitwise equal")
    p.add_argument("--rename", default="", help="OLD=NEW: compare units of model OLD in A with model NEW in B")
    p.add_argument("--out", default="")
    p = sub.add_parser("merge")
    p.add_argument("--base", required=True)
    p.add_argument("--add", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--meta", default="")
    a = ap.parse_args(argv)
    return dict(fit=cmd_fit, compare=cmd_compare, merge=cmd_merge)[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
