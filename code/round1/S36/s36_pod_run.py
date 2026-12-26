#!/usr/bin/env python3
"""S36 pod driver: all-head native prefill with the S28 capture hooks (persist=False) and the S36 analyser in
the layer sink.  Nothing but window-level scalars (and check rows / fingerprints) leaves the GPU.

    # Pass 1: geometry of every head-layer pair from items 0-1 (structure_h2.fit_geometry, streamed)
    python3 code/round1/S36/s36_pod_run.py geom --model llama --repo REPO --out OUT/llama
    # Pass 2: analysis of every head-layer pair on items 4-7 (test) and 0-3 (dev)
    python3 code/round1/S36/s36_pod_run.py analyze --model llama --items 4,5,6,7 --repo REPO --out OUT/llama

Pass 1 streams every verified layer (all Hq query heads, K expanded per query head) into
capture_io.GeometryAccumulator (float64, the windows of structure_campaign_common.positions) and writes
OUT/geometry_allhead.npz (keys '<model>.L<l>.oh<h>.<field>', the b0_sweep.load_geometry format) plus
OUT/check_c.json: principal angles (top-8) between the refitted global basis of heads 0 / Hq/2 and the
archived data/geometry_compact.npz (acceptance (1)(c)).

Pass 2 (per sequence, per layer, per window quarter/late of h2lab.window_spec):
  rows      allhead_analyzer.analyze_batch over all Hq heads with the Pass-1 geometry -> OUT/rows/<seq>.jsonl
  check     heads 0 and Hq/2 with the ARCHIVED geometry: (i) analyze_batch (the new analyser) and (ii) the archived
            analyser (b4_confirm.analyze on test items 4-7, b2_mechanism.analyze on dev items 0-3), window err_mean
            and scalars -> OUT/rows/<seq>.check.jsonl, compared with results/b4_test and results/b2 locally
            (acceptance (1)(b))
  fingerprint  sha256 of the bf16 bytes of Q/K/V of heads 0 and Hq/2 -> OUT/rows/<seq>.fingerprint.jsonl, compared
            locally with code/round1/S36/archive_fingerprints.py (acceptance (1)(a))
A sequence's files are written only after the whole sequence finished (<seq>.done.json), so a restart resumes at
sequence granularity.  OUT/plan_<pass>_<items>.json holds the S28 capture plan (heads 'all') plus the analyser
sources; a restart under a different plan is refused.  TF32 is forced off (runpod_capture_r3.force_numerics).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "8")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import types

# The pod image may carry a system-wide `kernels` package (installed by another step, needs huggingface-hub>=1.10);
# importing it under the pinned hub 0.36.2 raises a non-ImportError inside transformers' optional hub-kernels import.
# Blocking the import restores the S19 state (no hub kernels; transformers falls back as when the package is absent).
KERNELS_BLOCKED = os.environ.get("S36_BLOCK_KERNELS", "1") == "1"
if KERNELS_BLOCKED:
    sys.modules["kernels"] = None

_HERE = Path(__file__).resolve().parent
for _p in (_HERE, _HERE.parent / "S28", _HERE.parents[1] / "anchor", _HERE.parents[1] / "main_campaign" / "code"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
import torch

import allhead_analyzer as AA

RUNS = {"llama": "fd_llama3b_16k", "qwen": "fd_qwen8b_16k"}
TASKS = ("niah", "vt", "fwe", "lb_hotpotqa", "lb_2wikimqa")
TEST_ITEMS = (4, 5, 6, 7)


def atomic_json(path, obj):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, path)


def dump_jsonl(rows, path):
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, separators=(",", ":")) + "\n")
    os.replace(tmp, path)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def bf16_sha(t):
    x = t.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
    return hashlib.sha256(x.view(torch.int16).numpy().tobytes()).hexdigest()


def rnd(x, nd=9):
    if isinstance(x, list):
        return [rnd(y, nd) for y in x]
    return float(f"{x:.{nd}g}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("geom", "analyze"))
    ap.add_argument("--model", required=True, choices=sorted(RUNS))
    ap.add_argument("--repo", required=True, help="repo copy holding code/ and data/wl, data/geometry_compact.npz")
    ap.add_argument("--out", required=True, help="per-model output dir (geometry_allhead.npz lives here)")
    ap.add_argument("--items", default=None, help="analyze: comma list (default 4,5,6,7); geom: fixed 0,1")
    ap.add_argument("--max-seqs", type=int, default=None, help="smoke: first K sequences only")
    ap.add_argument("--layers", type=int, nargs="+", default=None, help="smoke: layer subset")
    ap.add_argument("--budget-hours", type=float, default=4.0)
    ap.add_argument("--stop-file", default=None)
    args = ap.parse_args()

    import runpod_capture_r3 as r3
    import runpod_capture as rc0
    import fulldepth_models as fm
    import capture_io as cio
    import h2lab
    from b0_sweep import load_geometry

    repo = Path(args.repo)
    wl = repo / "data" / "wl" / RUNS[args.model]
    out = Path(args.out)
    (out / "rows").mkdir(parents=True, exist_ok=True)
    items = [0, 1] if args.mode == "geom" else [int(x) for x in (args.items or "4,5,6,7").split(",")]
    device = torch.device("cuda")
    numerics = r3.force_numerics()
    software = r3.software_state(device)
    model_manifest, rows, inputs = rc0.load_inputs(wl)
    selected = r3.select_sequences_r3(rows, list(TASKS), items, args.max_seqs)
    ns = types.SimpleNamespace(layers=args.layers, heads="all", verify_tile=256, dedup_kv=False,
                               synthetic_only=False, tasks=list(TASKS), items=items)
    cap_plan, layers, head_plan = r3.build_plan(ns, model_manifest, selected, inputs, software, numerics)
    hq = model_manifest["config"]["num_attention_heads"]
    check_heads = [0, hq // 2]
    geo_path = out / "geometry_allhead.npz"
    arch_geo_path = repo / "data" / "geometry_compact.npz"
    tag = f"{args.mode}_items{''.join(str(i) for i in items)}" + ("" if args.max_seqs is None else f"_max{args.max_seqs}")
    full_plan = dict(step="S36", mode=args.mode, model=args.model, items=items, capture_plan=cap_plan,
                     check_heads=check_heads, windows="h2lab.window_spec (quarter, late; 32 queries)",
                     analyser_sha256={p.name: r3.digest(p) for p in (_HERE / "allhead_analyzer.py", Path(__file__).resolve(),
                                                                    _HERE.parent / "S28" / "capture_io.py")},
                     archived_geometry_sha256=sha256_file(arch_geo_path),
                     geometry_allhead_sha256=None if args.mode == "geom" else sha256_file(geo_path),
                     max_seqs=args.max_seqs, kernels_import_blocked=KERNELS_BLOCKED)
    plan_path = out / f"plan_{tag}.json"
    if plan_path.exists():
        old = json.loads(plan_path.read_text())
        if old != json.loads(json.dumps(full_plan, sort_keys=True)):
            raise SystemExit(f"{plan_path} differs from the current plan; use a new --out")
    else:
        atomic_json(plan_path, full_plan)
    if args.mode == "geom" and geo_path.exists():
        print(json.dumps(dict(skip="geometry_allhead.npz exists")), flush=True)
        return 0

    arch_geo = load_geometry(str(arch_geo_path))
    if args.mode == "analyze":
        import b4_confirm
        import b2_mechanism
        new_geo = load_geometry(str(geo_path))

        def stack(li, heads, src, fmt):
            g = [src[fmt(li, h)] for h in heads]
            return (torch.stack([torch.as_tensor(x["root"], dtype=torch.float32) for x in g]).to(device),
                    torch.stack([torch.as_tensor(x["invroot"], dtype=torch.float32) for x in g]).to(device),
                    torch.stack([torch.as_tensor(x["global_basis"], dtype=torch.float32)[:, :8] for x in g]).to(device))
        geo_new = {li: stack(li, head_plan[li], new_geo, lambda l, h: f"{args.model}.L{l}.oh{h}") for li in layers}
        geo_chk = {li: stack(li, [0, 1], arch_geo, lambda l, h: f"{args.model}.L{l}.h{h}") for li in layers}
    else:
        acc = cio.GeometryAccumulator()

    todo = [r for r in selected if not (out / "rows" / f"{r['seq_id']}.{args.mode}.done.json").exists()]
    print(json.dumps(dict(mode=args.mode, model=args.model, selected=len(selected), todo=len(todo), layers=len(layers),
                          heads=len(head_plan[layers[0]]), gpu=software.get("gpu_name"))), flush=True)
    if args.mode == "geom" and len(todo) != len(selected):
        raise SystemExit("geom pass must run all items 0-1 in one process (accumulator is not persisted)")
    if not todo:
        return 0
    t_start = time.time()
    model, _ = fm.load_model(model_manifest)
    if getattr(model.config, "_attn_implementation", None) != "sdpa":
        raise RuntimeError("model is not the frozen native sdpa")
    if r3.numerics_state() != numerics:
        raise RuntimeError("numerics changed after model load")
    print(json.dumps(dict(model_loaded_s=round(time.time() - t_start, 1))), flush=True)
    stopped = False
    for row in todo:
        if args.stop_file and Path(args.stop_file).exists():
            print("stop file present; stopping", flush=True)
            stopped = True
            break
        if time.time() - t_start > args.budget_hours * 3600:
            print("budget exhausted; stopping", flush=True)
            stopped = True
            break
        sid = row["seq_id"]
        task, item = sid.rsplit("_", 1)
        item = int(item)
        split = "test" if item in TEST_ITEMS else "dev"
        path = wl / (sid + ".npy")
        if r3.digest(path) != cap_plan["input_sha256"][sid]:
            raise ValueError("input sha drift")
        ids = np.load(path, allow_pickle=False)
        n = len(ids)
        wins = h2lab.window_spec(n)
        out_rows, chk_rows, fps, verr = [], [], [], {}
        stats = dict(analysis_s=0.0, check_s=0.0)
        t0 = time.time()

        def sink(rec):
            li = rec["layer"]
            heads = list(rec["heads"])
            verr[li] = rec["verify_rel_err"]
            ci = [heads.index(h) for h in check_heads]
            for j, h in zip(ci, check_heads):
                fps.append(dict(model=args.model, seq=sid, layer=li, head=h, Q=bf16_sha(rec["q"][j]),
                                K=bf16_sha(rec["k"][j]), V=bf16_sha(rec["v"][j])))
            if args.mode == "geom":
                ta = time.time()
                acc.add(args.model, li, heads, rec["q"], rec["k"], rec["scale"], sources=sid)
                stats["analysis_s"] += time.time() - ta
                return
            ta = time.time()
            q, k, v = (rec[x].float() for x in ("q", "k", "v"))
            scale = rec["scale"]
            root, inv, gb = geo_new[li]
            if heads != head_plan[li]:
                raise RuntimeError("head order differs from the plan")
            for wname, start, length in wins:
                res = AA.analyze_batch(q, k, v, scale, start, length, root, inv, gb, kv_ids=rec["kv_ids"])
                for j, h in enumerate(heads):
                    u = AA.unpack(res, j)
                    out_rows.append(dict(model=args.model, task=task, seq_index=item, cluster=f"{task}:{item}", split=split,
                                         layer=li, head=h, kv=int(rec["kv_ids"][j]), window=wname, q_start=start,
                                         err_mean={a: rnd(b) for a, b in u["err_mean"].items()},
                                         scalars={a: rnd(b) for a, b in u["scalars"].items()}))
            torch.cuda.synchronize()
            stats["analysis_s"] += time.time() - ta
            tb = time.time()
            rootc, invc, gbc = geo_chk[li]
            qc, kc, vc = q[ci], k[ci], v[ci]
            for wname, start, length in wins:
                res = AA.analyze_batch(qc, kc, vc, scale, start, length, rootc, invc, gbc, extras=False)
                for jj, h in enumerate(check_heads):
                    u = AA.unpack(res, jj)
                    ident = f"{args.model}.L{li}.h{jj}"
                    if split == "test":
                        ref = b4_confirm.analyze(qc[jj], kc[jj], vc[jj], scale, start, length, arch_geo[ident], ident)
                        arch_s = {a: b for a, b in ref["scalars"].items()}
                    else:
                        ref = b2_mechanism.analyze(qc[jj], kc[jj], vc[jj], scale, start, length, arch_geo[ident])
                        arch_s = {a: b for a, b in ref["scalars"].items()}
                    chk_rows.append(dict(model=args.model, task=task, seq_index=item, split=split, layer=li, head=h,
                                         window=wname, q_start=start,
                                         new_err_mean=u["err_mean"], new_scalars=u["scalars"],
                                         archived_code=("b4_confirm" if split == "test" else "b2_mechanism"),
                                         arch_err_mean={a: float(np.mean(b)) for a, b in ref["errors"].items()},
                                         arch_scalars=arch_s))
            torch.cuda.synchronize()
            stats["check_s"] += time.time() - tb
            del q, k, v, qc, kc, vc

        summ = r3.capture_sequence(model, ids, row, layers, None, cap_plan, verify_tile=256, head_plan=head_plan,
                                   persist=False, layer_sink=sink)
        torch.cuda.synchronize()
        if len(summ) != len(layers) or len(verr) != len(layers):
            raise RuntimeError("incomplete layer pass")
        if args.mode == "analyze":
            dump_jsonl(out_rows, out / "rows" / f"{sid}.jsonl")
            dump_jsonl(chk_rows, out / "rows" / f"{sid}.check.jsonl")
        dump_jsonl(fps, out / "rows" / f"{sid}.{args.mode}.fingerprint.jsonl")
        el = time.time() - t0
        done = dict(seq_id=sid, mode=args.mode, n=n, windows=[list(w) for w in wins], rows=len(out_rows),
                    check_rows=len(chk_rows), layers=len(layers), elapsed_s=round(el, 2),
                    analysis_s=round(stats["analysis_s"], 2), check_s=round(stats["check_s"], 2),
                    verify_rel_err={str(k): v for k, v in sorted(verr.items())}, max_verify_rel_err=max(verr.values()),
                    input_sha256=cap_plan["input_sha256"][sid],
                    peak_mem_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                    utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        atomic_json(out / "rows" / f"{sid}.{args.mode}.done.json", done)
        print(json.dumps({k: v for k, v in done.items() if k != "verify_rel_err"}), flush=True)
        torch.cuda.reset_peak_memory_stats()
    if args.mode == "geom" and not stopped:
        geoms = acc.finalize()
        cio.write_geometry_npz(geoms, str(geo_path) + ".tmp.npz")
        os.replace(str(geo_path) + ".tmp.npz", geo_path)
        meta = {k: dict(training_windows=v["training_windows"], training_queries=v["training_queries"],
                        ridge_absolute=float(v["ridge_absolute"]), scale=v["scale"], n_sources=len(v["training_units"]))
                for k, v in geoms.items()}
        atomic_json(out / "geometry_allhead_meta.json", dict(sha256=sha256_file(geo_path), units=meta))
        chk = []
        for li in layers:
            for jj, h in enumerate(check_heads):
                ang = cio.principal_angles_deg(geoms[f"{args.model}.L{li}.oh{h}"]["global_basis"],
                                               arch_geo[f"{args.model}.L{li}.h{jj}"]["global_basis"], 8)
                rootd = float(np.max(np.abs(geoms[f"{args.model}.L{li}.oh{h}"]["root"] - arch_geo[f"{args.model}.L{li}.h{jj}"]["root"])))
                chk.append(dict(layer=li, head=h, max_angle_deg=float(ang.max()), angles_deg=[float(x) for x in ang],
                                root_max_abs_diff=rootd))
        mx = max(c["max_angle_deg"] for c in chk)
        atomic_json(out / "check_c.json", dict(rule="max principal angle (top-8 global basis, refit vs archived) <= 5 deg",
                                               max_angle_deg=mx, pass_=bool(mx <= 5.0), pairs=chk))
        print(json.dumps(dict(geometry=str(geo_path), keys=len(geoms), check_c_max_angle=mx)), flush=True)
    ndone = sum(1 for r in selected if (out / "rows" / f"{r['seq_id']}.{args.mode}.done.json").exists())
    status = dict(mode=args.mode, model=args.model, items=items, done=ndone, selected=len(selected),
                  wall_s=round(time.time() - t_start, 1), utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    atomic_json(out / f"status_{tag}.json", status)
    print(json.dumps(status), flush=True)
    return 0 if ndone == len(selected) else 2


if __name__ == "__main__":
    raise SystemExit(main())
