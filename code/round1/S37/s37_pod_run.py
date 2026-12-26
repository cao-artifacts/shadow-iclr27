#!/usr/bin/env python3
"""S37 pod driver: native prefill with the S28 capture hooks (persist=False) and the S27 analyser in the sink.

    python3 code/round1/S37/s37_pod_run.py --run llama_128k --repo /runpod-volume/s37/repo \
        --out /runpod-volume/s37/out/llama_128k [--archive-dir DIR] [--fingerprint]

For every selected sequence (b6_long.PLANS[run]: wl dir, items, filler windows) one native bf16/sdpa
prefill runs with runpod_capture_r3.capture_sequence(persist=False, layer_sink=sink).  Each layer is
verified by the archived fp32 tiled check (FAIL_TOL 5e-2) before the sink sees it; the sink casts heads
0 and Hq/2 to float64 on the GPU and runs b6_long.analyze_window on every window of the plan.  Rows of
a sequence are written to <out>/rows/<seq>.jsonl only after the whole sequence has finished
(<seq>.done.json marker), so a restart resumes at sequence granularity.

Optional per layer (control runs): --fingerprint records the sha256 of the bf16 bytes of Q/K/V of each
head; --archive-dir compares Q/K/V with <archive-dir>/<seq>.L<layer>.pt when that file exists
(relative Frobenius error, bit equality, ulp).

<out>/plan.json holds the S28 capture plan (inputs, sources, heads, numerics, software, GPU) plus the S37
window plan; a restart under a different plan is refused.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "8")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import argparse
import json
from pathlib import Path
import sys
import time
import types

_HERE = Path(__file__).resolve().parent
for _p in (_HERE, _HERE.parent / "S28", _HERE.parent / "S27", _HERE.parents[1] / "anchor",
           _HERE.parents[1] / "main_campaign" / "code"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
import torch

import b6_long as BL
import b6_budget_scaling as b6


def atomic_json(path, obj):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, choices=sorted(BL.PLANS))
    ap.add_argument("--repo", required=True, help="repo copy holding data/wl/<run>")
    ap.add_argument("--out", required=True)
    ap.add_argument("--archive-dir", default=None)
    ap.add_argument("--fingerprint", action="store_true")
    ap.add_argument("--max-seqs", type=int, default=None, help="smoke: first K sequences only")
    ap.add_argument("--layers", type=int, nargs="+", default=None, help="smoke: layer subset")
    ap.add_argument("--budget-hours", type=float, default=3.0)
    ap.add_argument("--stop-file", default=None)
    args = ap.parse_args()

    import runpod_capture_r3 as r3
    import runpod_capture as rc0
    import fulldepth_models as fm

    plan_s37 = dict(BL.PLANS[args.run])
    wl = Path(args.repo) / "data" / "wl" / plan_s37["wl"]
    out = Path(args.out)
    (out / "rows").mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    numerics = r3.force_numerics()
    software = r3.software_state(device)
    synthetic_only = not (wl / "longbench_manifest.json").exists()
    if synthetic_only:
        model_manifest, rows, inputs = r3.load_inputs_synthetic(wl)
    else:
        model_manifest, rows, inputs = rc0.load_inputs(wl)
    selected = r3.select_sequences_r3(rows, list(BL.SYNTH_ORDER), plan_s37["items"], args.max_seqs)
    ns = types.SimpleNamespace(layers=args.layers, heads=None, verify_tile=256, dedup_kv=False,
                               synthetic_only=synthetic_only, tasks=list(BL.SYNTH_ORDER), items=plan_s37["items"])
    cap_plan, layers, head_plan = r3.build_plan(ns, model_manifest, selected, inputs, software, numerics)
    s27_grid = bool(plan_s37.get("s27_grid"))
    grid_fn = b6.m_grid if s27_grid else BL.m_grid37
    full_plan = dict(step="S37", run=args.run, s37_plan=plan_s37, capture_plan=cap_plan,
                     grid="S27 b6.m_grid" if s27_grid else "S37 m_grid37",
                     analyser_sha256={p.name: r3.digest(p) for p in (_HERE / "b6_long.py", _HERE / "s37_pod_run.py",
                                                                    Path(b6.__file__).resolve())},
                     archive_dir=args.archive_dir, fingerprint=args.fingerprint, max_seqs=args.max_seqs)
    plan_path = out / "plan.json"
    if plan_path.exists():
        old = json.loads(plan_path.read_text())
        if old != json.loads(json.dumps(full_plan, sort_keys=True)):
            raise SystemExit("plan.json differs from the current plan; use a new --out")
    else:
        atomic_json(plan_path, full_plan)
    model_tag = plan_s37["model"]
    hq = model_manifest["config"]["num_attention_heads"]
    todo = [r for r in selected if not (out / "rows" / f"{r['seq_id']}.done.json").exists()]
    print(json.dumps(dict(run=args.run, selected=len(selected), todo=len(todo), layers=len(layers),
                          heads=head_plan[layers[0]], gpu=software.get("gpu_name"))), flush=True)
    if not todo:
        return 0
    t_start = time.time()
    model, _ = fm.load_model(model_manifest)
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
        path = wl / (sid + ".npy")
        if r3.digest(path) != cap_plan["input_sha256"][sid]:
            raise ValueError("input sha drift")
        ids = np.load(path, allow_pickle=False)
        n = len(ids)
        qs = int(row["question_start"])
        windows = BL.windows_for(plan_s37, n, qs)
        out_rows, fps, cmps, verr = [], [], [], {}
        t0 = time.time()
        stats = dict(analysis_s=0.0, archive_s=0.0)

        def sink(rec):
            li = rec["layer"]
            verr[li] = rec["verify_rel_err"]
            ta = time.time()
            for ti, head in enumerate(rec["heads"]):
                info = dict(model=model_tag, task=sid.rsplit("_", 1)[0], seq_index=int(sid.rsplit("_", 1)[1]),
                            layer=li, head_index=ti, head=head, n=n, qs=qs,
                            identity=f"{model_tag}.L{li}.oh{head}")
                res = BL.run_windows(rec["q"][ti], rec["k"][ti], rec["v"][ti], rec["scale"], windows, info, grid_fn)
                for w, sc in res:
                    out_rows.append(BL.row_record(args.run, model_tag, row, li, ti, head, qs, n, w, sc,
                                                  rec["verify_rel_err"]))
                if args.fingerprint:
                    fps.append(dict(seq=sid, layer=li, head=head, head_index=ti,
                                    Q=BL.bf16_sha(rec["q"][ti]), K=BL.bf16_sha(rec["k"][ti]),
                                    V=BL.bf16_sha(rec["v"][ti])))
            stats["analysis_s"] += time.time() - ta
            if args.archive_dir:
                apath = Path(args.archive_dir) / f"{sid}.L{li}.pt"
                if apath.exists():
                    tb = time.time()
                    old = torch.load(apath, map_location="cpu", weights_only=False)
                    rec_cmp = dict(seq=sid, layer=li, input_sha256_archive=old.get("input_sha256"),
                                   input_sha256_new=cap_plan["input_sha256"][sid], heads={})
                    for ti_old, orig in enumerate(int(x) for x in old["original_head_ids"]):
                        ti_new = rec["heads"].index(orig)
                        rec_cmp["heads"][f"h{orig}"] = {
                            name: BL.compare_tensors(rec[key][ti_new], old[name][ti_old])
                            for name, key in (("Q", "q"), ("K", "k"), ("V", "v"))}
                    rec_cmp["verify_rel_err_new"] = rec["verify_rel_err"]
                    rec_cmp["verify_rel_err_archive"] = float(old["verify_rel_err"])
                    cmps.append(rec_cmp)
                    del old
                    stats["archive_s"] += time.time() - tb

        summ = r3.capture_sequence(model, ids, row, layers, None, cap_plan, verify_tile=256, head_plan=head_plan,
                                   persist=False, layer_sink=sink)
        torch.cuda.synchronize()
        if len(summ) != len(layers):
            raise RuntimeError("incomplete layer pass")
        BL.dump_jsonl(out_rows, out / "rows" / f"{sid}.jsonl.tmp")
        os.replace(out / "rows" / f"{sid}.jsonl.tmp", out / "rows" / f"{sid}.jsonl")
        if fps:
            BL.dump_jsonl(fps, out / "rows" / f"{sid}.fingerprint.jsonl")
        if cmps:
            atomic_json(out / "rows" / f"{sid}.archive_compare.json", cmps)
        el = time.time() - t0
        done = dict(seq_id=sid, n=n, question_start=qs, windows=[list(w) for w in windows], rows=len(out_rows),
                    layers=len(layers), elapsed_s=round(el, 2), analysis_s=round(stats["analysis_s"], 2),
                    archive_s=round(stats["archive_s"], 2), max_verify_rel_err=max(verr.values()),
                    input_sha256=cap_plan["input_sha256"][sid],
                    peak_mem_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2), utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        atomic_json(out / "rows" / f"{sid}.done.json", done)
        print(json.dumps(done), flush=True)
        torch.cuda.reset_peak_memory_stats()
    ndone = sum(1 for r in selected if (out / "rows" / f"{r['seq_id']}.done.json").exists())
    status = dict(run=args.run, done=ndone, selected=len(selected), wall_s=round(time.time() - t_start, 1),
                  utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    atomic_json(out / "status.json", status)
    print(json.dumps(status), flush=True)
    return 0 if ndone == len(selected) else 2


if __name__ == "__main__":
    raise SystemExit(main())
