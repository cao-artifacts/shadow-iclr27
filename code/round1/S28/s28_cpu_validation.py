#!/usr/bin/env python3
"""Round-1 S28: CPU validation of the extended capture pipeline on the archived data (no GPU, no model).

  geometry : build_h2_manifest + structure_h2.fit_geometry on the archived captures (train items 0-1)
             vs data/geometry_compact.npz (bitwise flags, max relative differences, principal angles of the
             first 8 global basis vectors); the same fit through GeometryAccumulator (the on-pod path).
  inputs   : the frozen inputs S36/S37 will read load and select as planned (16K five-task loader with
             --items 0,1,4,5,6,7; synthetic-only loader for fd_llama3b_128k / fd_qwen8b_32k; S37's 16K
             consistency set niah/vt/fwe items 4-7), and the capture plans build (software stubbed).
  storage  : bytes per layer file and per capture set (default / all heads expanded / all heads dedup).
Writes one JSON.  Usage: python3 s28_cpu_validation.py --out results/round1/S28/cpu_validation.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
import types

_HERE = Path(__file__).resolve().parent
REPO = _HERE.parents[2]
for _p in (_HERE, REPO / "code/main_campaign/code", REPO / "code/anchor"):
    if str(_p) not in sys.path:
        sys.path.append(str(_p))

import numpy as np
import torch

import capture_io as cio
import runpod_capture_r3 as r3

MODELS = {"llama": dict(wl16="fd_llama3b_16k", long="fd_llama3b_128k", hq=24, hkv=8, layers=28, d=128),
          "qwen": dict(wl16="fd_qwen8b_16k", long="fd_qwen8b_32k", hq=32, hkv=8, layers=36, d=128)}


def geometry_check(model, layers=None):
    t0 = time.time()
    compact = np.load(REPO / "data/geometry_compact.npz")
    manifest = cio.build_h2_manifest(REPO / "data/captures" / model, model, items=(0, 1))
    if layers is not None:
        manifest["units"] = [u for u in manifest["units"] if u["layer"] in set(layers)]
    n_units = len(manifest["units"])
    fit = cio.fit_geometry(manifest, legacy_keys=True)
    t_fit = time.time() - t0
    acc = cio.GeometryAccumulator()
    for path in sorted({u["capture_path"] for u in manifest["units"]}):
        obj = cio.open_capture(path)
        q = obj["Q"]
        k = torch.stack([cio.head_tensors(obj, i)[1] for i in range(q.shape[0])])
        acc.add(model, int(obj["layer"]), [int(h) for h in obj["original_head_ids"]], q, k, float(obj["scale"]),
                sources=obj["seq_id"])
        del obj, q, k
    stream = acc.finalize()
    hq2 = MODELS[model]["hq"] // 2
    rows = []
    for key in sorted(fit):
        _, lpart, hpart = key.split(".")
        orig = 0 if hpart == "h0" else hq2
        skey = f"{model}.{lpart}.oh{orig}"
        row = dict(key=key, training_windows=fit[key]["training_windows"])
        for src, g in (("fit", fit[key]), ("stream", stream[skey])):
            for field in cio.FIELDS:
                a = np.asarray(g[field], dtype=np.float64)
                b = compact[f"{key}.{field}"]
                row[f"{src}.{field}.bitwise"] = bool(np.array_equal(a, b))
                row[f"{src}.{field}.max_rel"] = float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-300))
            row[f"{src}.angle8_max_deg"] = float(cio.principal_angles_deg(g["global_basis"], compact[f"{key}.global_basis"], 8).max())
        rows.append(row)

    def agg(prefix):
        return dict(**{f"{f}_all_bitwise": all(r[f"{prefix}.{f}.bitwise"] for r in rows) for f in cio.FIELDS},
                    **{f"{f}_max_rel": max(r[f"{prefix}.{f}.max_rel"] for r in rows) for f in cio.FIELDS},
                    angle8_max_deg=max(r[f"{prefix}.angle8_max_deg"] for r in rows))
    return dict(model=model, units=n_units, geometry_keys=len(rows), seconds=time.time() - t0, seconds_fit=t_fit,
                fit_geometry_vs_compact=agg("fit"), accumulator_vs_compact=agg("stream"), per_key=rows)


def inputs_check(model):
    cfg = MODELS[model]
    out = {}
    m16, rows16, files16 = r3.load_inputs(REPO / "data/wl" / cfg["wl16"])
    s36 = r3.select_sequences_r3(rows16, items=[0, 1, 4, 5, 6, 7])
    s37c = r3.select_sequences_r3(rows16, tasks=list(r3.SYNTHETIC_TASKS), items=[4, 5, 6, 7])
    arch_plan = json.loads((REPO / "data/captures" / model / "capture_plan.json").read_text())
    same_sha = all(files16[r["seq_id"] + ".npy"] == arch_plan["input_sha256"][r["seq_id"]] for r in s36)
    ml, rowsl, filesl = r3.load_inputs_synthetic(REPO / "data/wl" / cfg["long"])
    s37 = r3.select_sequences_r3(rowsl, tasks=list(r3.SYNTHETIC_TASKS), items=list(range(8)))
    stub_sw = dict(torch="stub", transformers="stub", gpu_name="stub")
    base = dict(layers=None, dedup_kv=False, synthetic_only=False, tasks=None, items=[0, 1, 4, 5, 6, 7], verify_tile=256)
    plans = {}
    for name, change, mm, sel, files in (
            ("s36_all_dedup", dict(heads="all", dedup_kv=True), m16, s36, files16),
            ("s36_all_expanded", dict(heads="all"), m16, s36, files16),
            ("s36_random8_fallback", dict(heads="random:8:20260924", dedup_kv=True), m16, s36, files16),
            ("check_default_items4", dict(heads=None, items=[4]), m16, r3.select_sequences_r3(rows16, items=[4]), files16),
            ("s37_long_default", dict(heads=None, synthetic_only=True, tasks=list(r3.SYNTHETIC_TASKS), items=list(range(8))), ml, s37, filesl),
            ("s37_16k_consistency", dict(heads=None, tasks=list(r3.SYNTHETIC_TASKS), items=[4, 5, 6, 7]), m16, s37c, files16)):
        args = types.SimpleNamespace(**dict(base, **change))
        plan, layers, hp = r3.build_plan(args, mm, sel, files, stub_sw, r3.numerics_state())
        heads_per_layer = [len(hp[li]) for li in layers]
        plans[name] = dict(protocol_hash=plan["protocol_hash"], sequences=len(sel), layers=len(layers),
                           heads_per_layer=sorted(set(heads_per_layer)), kv_layout=plan["kv_layout"],
                           input_mode=plan["input_mode"], first_sequences=plan["selected_sequences"][:6],
                           n_tokens=sorted({r["N"] for r in sel}),
                           random_plan_layer0=hp[0] if name == "s36_random8_fallback" else None)
    out.update(wl16=cfg["wl16"], long=cfg["long"], s36_sequences=len(s36), s37_long_sequences=len(s37),
               s37_16k_consistency_sequences=len(s37c), s36_input_sha_equal_archive_capture_plan=same_sha,
               long_n_tokens=sorted({r["N"] for r in rowsl}), plans=plans)
    return out


def storage():
    rows = []
    for model, cfg in MODELS.items():
        hq, hkv, L, d = cfg["hq"], cfg["hkv"], cfg["layers"], cfg["d"]
        for label, heads, dedup in (("default_2heads", [0, hq // 2], False), ("all_expanded", list(range(hq)), False),
                                    ("all_dedup", list(range(hq)), True)):
            per_file = cio.capture_file_bytes(16384, d, len(heads), cio.kv_stored(heads, hq, hkv, dedup))
            for items, n_seq in (("items0-7", 40), ("items0-1,4-7", 30)):
                rows.append(dict(model=model, layout=label, n_tokens=16384, items=items, per_layer_file_bytes=per_file,
                                 total_bytes=per_file * L * n_seq, ratio_vs_default=per_file / cio.capture_file_bytes(16384, d, 2, 2)))
        n_long = 131008 if model == "llama" else 32704
        per_file = cio.capture_file_bytes(n_long, d, 2, 2)
        rows.append(dict(model=model, layout="default_2heads", n_tokens=n_long, items="niah/vt/fwe items0-7 (24 seqs)",
                         per_layer_file_bytes=per_file, total_bytes=per_file * L * 24,
                         ratio_vs_default=per_file / cio.capture_file_bytes(16384, d, 2, 2)))
    arch = {m: sum(p.stat().st_size for p in (REPO / "data/captures" / m).glob("*.pt")) for m in MODELS}
    return dict(rows=rows, archived_capture_bytes=arch,
                note="16K rows use N=16384 for every sequence (LongBench items are shorter, so real totals are slightly smaller)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--geometry-layers", default="", help="comma list; default all layers")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    layers = [int(x) for x in args.geometry_layers.split(",") if x] or None
    report = dict(step="S28", torch=torch.__version__, numpy=np.__version__,
                  storage=storage(), inputs={m: inputs_check(m) for m in MODELS})
    report["geometry"] = {m: geometry_check(m, layers) for m in MODELS}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1) + "\n")
    for m in MODELS:
        g = report["geometry"][m]
        print(m, json.dumps(dict(units=g["units"], keys=g["geometry_keys"], fit=g["fit_geometry_vs_compact"],
                                 stream=g["accumulator_vs_compact"], seconds=round(g["seconds"], 1))))
    print(json.dumps({m: {k: v for k, v in report["inputs"][m].items() if k != "plans"} for m in MODELS}))


if __name__ == "__main__":
    main()
