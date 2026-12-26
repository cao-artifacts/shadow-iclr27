#!/usr/bin/env python3
"""Experiment 2 pod driver (rebuttal, YQb5 W3): streamed long-context capture with 128-query blocks; adapted from
code/round1/S37/s37_pod_run.py (archived file unchanged).

    python3 longctx_pod_run.py --run llama_128k --repo B --out OUT/llama_128k [--fingerprint] [--max-seqs K] [--layers ...]

For every selected sequence (longctx_config.json runs[run]: wl dir, tasks, items) one native bf16/sdpa prefill runs
with the S28 capturer (code/round1/S28/runpod_capture_r3.capture_sequence, persist=False, layer_sink=sink) on heads
0 and Hq/2 of every layer; each layer is verified by the archived fp32 tiled check (FAIL_TOL 5e-2) before the sink
sees it.  The sink casts the two heads to float64 on the device and runs longctx_analyzer.analyze (= offline
fastcfg.analyze with the registered budget grid) on every 128-query block of longctx_analyzer.windows_for; fastcfg
also gates the same rows as four 32-query blocks, so both block lengths are paired on identical rows, and every S37
32-query window is one of those sub-blocks (validation against the S37 rows).

What changed against S37: the analyser (128-query blocks + paired 32-query blocks, the registered m grid, means and
medians), the window plan (S37's windows embedded as sub-blocks), the run table (longctx_config.json), --device for CPU
smoke tests and a loader hook.  Question rows come from the run's meta.json through QROW_META (fastcfg/common).
Rows of a sequence are written only after the whole sequence finished (<seq>.done.json); a restart resumes at sequence
granularity and is refused under a different plan.  TF32 forced off.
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

KERNELS_BLOCKED = os.environ.get("LC_BLOCK_KERNELS", "1") == "1"
if KERNELS_BLOCKED:
    sys.modules["kernels"] = None

_HERE = Path(__file__).resolve().parent
_CODE = _HERE.parents[1]
for _p in (_HERE, _CODE / "round1" / "S28", _CODE / "rebuttal" / "offline", _CODE / "anchor",
           _CODE / "main_campaign" / "code"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
import torch

import longctx_analyzer as LA

CONFIG = LA.CONFIG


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


def bf16_sha(t):
    x = t.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
    return hashlib.sha256(x.view(torch.int16).numpy().tobytes()).hexdigest()


def resolve(repo, p):
    p = Path(p)
    return p if p.is_absolute() else Path(repo) / p


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, choices=sorted(CONFIG["runs"]))
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--wl", default=None, help="override the run dir (tests)")
    ap.add_argument("--items", default=None, help="override the items (tests)")
    ap.add_argument("--fingerprint", action="store_true", help="sha256 of the bf16 Q/K/V of each head and layer")
    ap.add_argument("--max-seqs", type=int, default=None)
    ap.add_argument("--layers", type=int, nargs="+", default=None)
    ap.add_argument("--budget-hours", type=float, default=3.0)
    ap.add_argument("--stop-file", default=None)
    ap.add_argument("--device", default="cuda")
    return ap


def main(argv=None, loader=None):
    args = build_parser().parse_args(argv)
    import runpod_capture_r3 as r3
    import runpod_capture as rc0
    import fulldepth_models as fm
    import capsweep

    run = CONFIG["runs"][args.run]
    wl = resolve(args.repo, args.wl or run["wl"])
    items = [int(x) for x in args.items.split(",")] if args.items else list(run["items"])
    out = Path(args.out)
    (out / "rows").mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    numerics = r3.force_numerics()
    software = r3.software_state(device if device.type == "cuda" else None)
    synthetic_only = not (wl / "longbench_manifest.json").exists()
    if synthetic_only:
        model_manifest, rows, inputs = r3.load_inputs_synthetic(wl)
    else:
        model_manifest, rows, inputs = rc0.load_inputs(wl)
    selected = r3.select_sequences_r3(rows, list(run["tasks"]), items, args.max_seqs)
    ns = types.SimpleNamespace(layers=args.layers, heads=None, verify_tile=256, dedup_kv=False,
                               synthetic_only=synthetic_only, tasks=list(run["tasks"]), items=items)
    cap_plan, layers, head_plan = r3.build_plan(ns, model_manifest, selected, inputs, software, numerics)
    os.environ["QROW_META"] = f"{run['model']}={wl / 'meta.json'}"     # question rows for fastcfg (common.question_rows)
    L = int(CONFIG["block_length"])
    plan_windows = {r["seq_id"]: LA.windows_for(args.run, int(r["N"]), int(r["question_start"]), L) for r in selected}
    full_plan = dict(step="rebuttal-longctx", run=args.run, run_config=run, wl=str(args.wl or run["wl"]), items=items,
                     block_length=L, budgets=CONFIG["budgets"], labels=list(LA.LABELS), windows=plan_windows,
                     capture_plan=cap_plan, analyser_sha256=LA.source_digests(),
                     driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                     fingerprint=args.fingerprint, max_seqs=args.max_seqs, device=str(device),
                     kernels_import_blocked=KERNELS_BLOCKED)
    plan_path = out / "plan.json"
    if plan_path.exists():
        old = json.loads(plan_path.read_text())
        if old != json.loads(json.dumps(full_plan, sort_keys=True)):
            raise SystemExit("plan.json differs from the current plan; use a new --out")
    else:
        atomic_json(plan_path, full_plan)
    model_tag = run["model"]
    todo = [r for r in selected if not (out / "rows" / f"{r['seq_id']}.done.json").exists()]
    print(json.dumps(dict(run=args.run, selected=len(selected), todo=len(todo), layers=len(layers),
                          heads=head_plan[layers[0]], gpu=software.get("gpu_name"))), flush=True)
    if not todo:
        return 0
    t_start = time.time()
    model, _ = (loader or fm.load_model)(model_manifest)
    if getattr(model.config, "_attn_implementation", None) != "sdpa":
        raise RuntimeError("model is not the frozen native sdpa")
    if r3.numerics_state() != numerics:
        raise RuntimeError("numerics changed after model load")
    print(json.dumps(dict(model_loaded_s=round(time.time() - t_start, 1))), flush=True)
    for row in todo:
        if args.stop_file and Path(args.stop_file).exists():
            print("stop file present; stopping", flush=True)
            break
        if time.time() - t_start > args.budget_hours * 3600:
            print("budget exhausted; stopping", flush=True)
            break
        sid = row["seq_id"]
        task, item = sid.rsplit("_", 1)
        item = int(item)
        path = wl / (sid + ".npy")
        if r3.digest(path) != cap_plan["input_sha256"][sid]:
            raise ValueError("input sha drift")
        ids = np.load(path, allow_pickle=False)
        n, qs = len(ids), int(row["question_start"])
        windows = plan_windows[sid]
        out_rows, fps, verr = [], [], {}
        stats = dict(analysis_s=0.0)
        t0 = time.time()

        def sink(rec):
            li = rec["layer"]
            verr[li] = rec["verify_rel_err"]
            ta = time.time()
            for ti, head in enumerate(rec["heads"]):
                q64, k64, v64 = (rec[x][ti].to(dtype=torch.float64) for x in ("q", "k", "v"))
                for kind, start, s37 in windows:
                    info = dict(model=model_tag, task=task, seq_index=item, layer=li, head_index=ti, head=head,
                                window=f"s{start}.L{L}", unit=f"{model_tag}.{sid}.L{li}.h{head}", meta={}, n=n)
                    ctx = capsweep.Ctx(q64, k64, v64, rec["scale"], start, L, None, f"{model_tag}.L{li}.oh{head}", info)
                    sc = LA.analyze(ctx)["scalars"]
                    out_rows.append(dict(run=args.run, model=model_tag, task=task, seq=item, cluster=f"{task}:{item}",
                                         layer=int(li), head=int(head), head_index=int(ti), kind=kind,
                                         window=f"s{start}.L{L}", q_start=int(start), L=L, s37_starts=s37, n_seq=int(n),
                                         question_start=qs, verify_rel_err=float(rec["verify_rel_err"]), scalars=sc))
                    del ctx
                if args.fingerprint:
                    fps.append(dict(seq=sid, layer=li, head=head, head_index=ti, Q=bf16_sha(rec["q"][ti]),
                                    K=bf16_sha(rec["k"][ti]), V=bf16_sha(rec["v"][ti])))
                del q64, k64, v64
            if device.type == "cuda":
                torch.cuda.synchronize()
            stats["analysis_s"] += time.time() - ta

        summ = r3.capture_sequence(model, ids, row, layers, None, cap_plan, verify_tile=256, head_plan=head_plan,
                                   persist=False, layer_sink=sink)
        if device.type == "cuda":
            torch.cuda.synchronize()
        if len(summ) != len(layers):
            raise RuntimeError("incomplete layer pass")
        expect = len(layers) * len(head_plan[layers[0]]) * len(windows)
        if len(out_rows) != expect:
            raise RuntimeError(f"{sid}: {len(out_rows)} rows, expected {expect}")
        dump_jsonl(out_rows, out / "rows" / f"{sid}.jsonl")
        if fps:
            dump_jsonl(fps, out / "rows" / f"{sid}.fingerprint.jsonl")
        el = time.time() - t0
        done = dict(seq_id=sid, n=n, question_start=qs, windows=[[k, s] for k, s, _ in windows], rows=len(out_rows),
                    layers=len(layers), elapsed_s=round(el, 2), analysis_s=round(stats["analysis_s"], 2),
                    max_verify_rel_err=max(verr.values()), input_sha256=cap_plan["input_sha256"][sid],
                    peak_mem_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2) if device.type == "cuda" else None,
                    utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        atomic_json(out / "rows" / f"{sid}.done.json", done)
        print(json.dumps(done), flush=True)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
    ndone = sum(1 for r in selected if (out / "rows" / f"{r['seq_id']}.done.json").exists())
    status = dict(run=args.run, done=ndone, selected=len(selected), wall_s=round(time.time() - t_start, 1),
                  utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    atomic_json(out / "status.json", status)
    print(json.dumps(status), flush=True)
    return 0 if ndone == len(selected) else 2


if __name__ == "__main__":
    raise SystemExit(main())
