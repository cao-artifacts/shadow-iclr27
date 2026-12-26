#!/usr/bin/env python3
"""Experiment 1 pod driver (rebuttal): every query head of every layer, streamed; adapted from
code/round1/S36/s36_pod_run.py (archived file unchanged).

What changed against S36 (everything else is S36's logic):
  * the model is llama, qwen or mistral; the capturer is code/rebuttal/fresh_struct/runpod_capture_r3m.py (= S28 r3
    plus the Mistral family mapping);
  * the run dir, the item list and the training item list are arguments (defaults from allhead_config.json)
    instead of the hard-coded RUNS / TEST_ITEMS / items 0-1;
  * the analyser in the layer sink is allhead_ext.analyze_batch_ext = the archived S36 analyser (unchanged) + the
    T6b variance capture + the T6a exact-set arms + pre-approximation predictors;
  * the geometry pass can be compared with the geometry S36 saved (all heads) and with geometry_compact (heads
    0 / Hq/2); the analysis takes the geometry file explicitly;
  * no per-head archived-analyser check rows (they need archived rows; the archived-capture checks are done by
    validate_archived.py, on CPU here and on CUDA on the pod), --device for CPU tests, a loader hook for tests.

    # geometry (training items; Llama/Qwen: items 0-1 of iclr.rank/data/wl/fd_*_16k, Mistral: fresh items 28, 31)
    python3 allhead_pod_run.py geom --model llama --repo B --out OUT
    # analysis of Set A (items 1,2,4,5) with that geometry
    python3 allhead_pod_run.py analyze --model llama --repo B --out OUT --collection setA

Layout: OUT/<model>/geometry/{geometry_allhead.npz, geometry_allhead_meta.json, check_geom.json, plan_geom.json, rows/}
        OUT/<model>/<collection>/{plan_analyze.json, status.json, rows/<seq>.{jsonl,fingerprint.jsonl,done.json}}
A sequence's files are written only after the whole sequence finished (<seq>.done.json), so a restart resumes at
sequence granularity; a restart under a different plan is refused.  TF32 is forced off (force_numerics).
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

# S36/S56 workaround: a system-wide `kernels` package breaks transformers' optional hub-kernels import.
KERNELS_BLOCKED = os.environ.get("AH_BLOCK_KERNELS", "1") == "1"
if KERNELS_BLOCKED:
    sys.modules["kernels"] = None

_HERE = Path(__file__).resolve().parent
_CODE = _HERE.parents[1]
for _p in (_HERE, _CODE / "rebuttal" / "fresh_struct", _CODE / "round1" / "S36", _CODE / "round1" / "S28",
           _CODE / "anchor", _CODE / "main_campaign" / "code"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
import torch

import allhead_ext as AX

CONFIG = json.loads((_HERE / "allhead_config.json").read_text())
TASKS = tuple(CONFIG["tasks"])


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


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def peak_gb(device):
    return round(torch.cuda.max_memory_allocated() / 2**30, 2) if device.type == "cuda" else None


def code_digests():
    import runpod_capture_r3m as r3
    import allhead_analyzer as AA
    import capture_io as cio
    paths = [Path(__file__).resolve(), _HERE / "allhead_ext.py", _HERE / "allhead_config.json", Path(AA.__file__).resolve(),
             Path(cio.__file__).resolve(), Path(r3.__file__).resolve()]
    return {p.name: sha256_file(p) for p in paths}


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("geom", "analyze"))
    ap.add_argument("--model", required=True, choices=sorted(CONFIG["models"]))
    ap.add_argument("--repo", required=True, help="repo copy (bundle root) holding code/, data/wl_fresh, iclr.rank/data/wl")
    ap.add_argument("--out", required=True, help="output root; the driver writes OUT/<model>/...")
    ap.add_argument("--collection", default=None, help="analyze: setA | setA8 | archived_test (allhead_config.json)")
    ap.add_argument("--wl", default=None, help="override: run dir relative to --repo (or absolute)")
    ap.add_argument("--items", default=None, help="override: comma list of item indices")
    ap.add_argument("--geometry", default=None,
                    help="analyze: npz with <model>.L<l>.oh<h> keys (default OUT/<model>/geometry/geometry_allhead.npz)")
    ap.add_argument("--compare-geometry", default=None,
                    help="geom: npz with oh keys to compare every head with (default: the S36 saved npz for llama/qwen)")
    ap.add_argument("--compare-compact", default=None,
                    help="geom: npz with <model>.L<l>.h0/h1 keys (heads 0 / Hq/2; default geometry_compact for llama/qwen)")
    ap.add_argument("--tasks", default=None, help="smoke/tests: task subset (default the five tasks)")
    ap.add_argument("--max-seqs", type=int, default=None, help="smoke: first K sequences only")
    ap.add_argument("--layers", type=int, nargs="+", default=None, help="smoke: layer subset")
    ap.add_argument("--budget-hours", type=float, default=4.0)
    ap.add_argument("--stop-file", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--parts", default="s36,t6b,t6a", help="analyser parts (tests only; the registered run uses all)")
    return ap


def resolve(repo, p):
    p = Path(p)
    return p if p.is_absolute() else Path(repo) / p


def main(argv=None, loader=None):
    """loader: optional callable(model_manifest) -> (model, tokenizer) used instead of fulldepth_models.load_model
    (CPU tests with a tiny random model)."""
    args = build_parser().parse_args(argv)
    import runpod_capture_r3m as r3
    import runpod_capture as rc0
    import fulldepth_models as fm
    import capture_io as cio
    import h2lab
    from b0_sweep import load_geometry

    repo = Path(args.repo)
    mcfg = CONFIG["models"][args.model]
    gcfg = CONFIG["geometry"][args.model]
    if args.mode == "geom":
        wl_rel = args.wl or gcfg["train_wl"]
        items = [int(x) for x in args.items.split(",")] if args.items else list(gcfg["train_items"])
        collection = "geometry"
    else:
        if args.collection is None:
            raise SystemExit("analyze needs --collection (setA, setA8, archived_test)")
        ccfg = CONFIG["collections"].get(args.collection)
        if ccfg is None and (args.wl is None or args.items is None):
            raise SystemExit(f"unknown collection {args.collection!r} without --wl/--items")
        wl_rel = args.wl or ccfg["wl"][args.model]
        items = [int(x) for x in args.items.split(",")] if args.items else list(ccfg["items"])
        collection = args.collection
    wl = resolve(repo, wl_rel)
    out = Path(args.out) / args.model / collection
    (out / "rows").mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    parts = tuple(p for p in args.parts.split(",") if p)
    numerics = r3.force_numerics()
    software = r3.software_state(device if device.type == "cuda" else None)
    model_manifest, rows, inputs = rc0.load_inputs(wl)
    cfg = model_manifest["config"]
    if (cfg["num_hidden_layers"], cfg["num_attention_heads"], cfg["num_key_value_heads"]) != (
            mcfg["layers"], mcfg["hq"], mcfg["hkv"]) and loader is None:
        raise SystemExit(f"model config of {wl} does not match allhead_config.json for {args.model}")
    if model_manifest["model"] != mcfg["hf"] and loader is None:
        raise SystemExit(f"{wl} belongs to {model_manifest['model']}, not {mcfg['hf']}")
    tasks = list(TASKS) if args.tasks is None else args.tasks.split(",")
    selected = r3.select_sequences_r3(rows, tasks, items, args.max_seqs)
    ns = types.SimpleNamespace(layers=args.layers, heads="all", verify_tile=256, dedup_kv=False,
                               synthetic_only=False, tasks=tasks, items=items)
    cap_plan, layers, head_plan = r3.build_plan(ns, model_manifest, selected, inputs, software, numerics)
    hq = cfg["num_attention_heads"]
    check_heads = [0, hq // 2]
    geo_dir = Path(args.out) / args.model / "geometry"
    geo_path = Path(args.geometry) if args.geometry else geo_dir / "geometry_allhead.npz"
    registered = (args.tasks is None and args.layers is None and args.max_seqs is None and parts == ("s36", "t6b", "t6a"))
    full_plan = dict(step="rebuttal-allhead", mode=args.mode, model=args.model, collection=collection,
                     wl=str(wl_rel), items=items, tasks=tasks, registered_run=registered, capture_plan=cap_plan, check_heads=check_heads,
                     windows=CONFIG["windows"], parts=list(parts), code_sha256=code_digests(),
                     geometry_sha256=None if args.mode == "geom" else sha256_file(geo_path),
                     geometry_path=None if args.mode == "geom" else str(geo_path),
                     max_seqs=args.max_seqs, kernels_import_blocked=KERNELS_BLOCKED, device=str(device))
    plan_path = out / f"plan_{args.mode}.json"
    if plan_path.exists():
        old = json.loads(plan_path.read_text())
        if old != json.loads(json.dumps(full_plan, sort_keys=True)):
            raise SystemExit(f"{plan_path} differs from the current plan; use a new --out")
    else:
        atomic_json(plan_path, full_plan)
    if args.mode == "geom" and (out / "geometry_allhead.npz").exists():
        print(json.dumps(dict(skip="geometry_allhead.npz exists")), flush=True)
        return 0

    if args.mode == "analyze":
        geoms = load_geometry(str(geo_path))
        missing = [f"{args.model}.L{li}.oh{h}" for li in layers for h in head_plan[li]
                   if f"{args.model}.L{li}.oh{h}" not in geoms]
        if missing:
            raise SystemExit(f"geometry {geo_path} lacks {len(missing)} keys, e.g. {missing[:3]}")
        geo_t = {li: AX.geometry_tensors(geoms, [f"{args.model}.L{li}.oh{h}" for h in head_plan[li]], device)
                 for li in layers}
    else:
        acc = cio.GeometryAccumulator()

    todo = [r for r in selected if not (out / "rows" / f"{r['seq_id']}.done.json").exists()]
    print(json.dumps(dict(mode=args.mode, model=args.model, collection=collection, selected=len(selected), todo=len(todo),
                          layers=len(layers), heads=len(head_plan[layers[0]]), gpu=software.get("gpu_name"))), flush=True)
    if args.mode == "geom" and len(todo) != len(selected):
        raise SystemExit("geom pass must run all training items in one process (accumulator is not persisted)")
    if not todo:
        return 0
    t_start = time.time()
    model, _ = (loader or fm.load_model)(model_manifest)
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
        path = wl / (sid + ".npy")
        if r3.digest(path) != cap_plan["input_sha256"][sid]:
            raise ValueError("input sha drift")
        ids = np.load(path, allow_pickle=False)
        n = len(ids)
        wins = h2lab.window_spec(n)
        out_rows, fps, verr = [], [], {}
        stats = dict(analysis_s=0.0, unpack_s=0.0)
        t0 = time.time()

        def sink(rec):
            li = rec["layer"]
            heads = list(rec["heads"])
            if heads != head_plan[li]:
                raise RuntimeError("head order differs from the plan")
            verr[li] = rec["verify_rel_err"]
            for h in check_heads:
                j = heads.index(h)
                fps.append(dict(model=args.model, seq=sid, layer=li, head=h, Q=bf16_sha(rec["q"][j]),
                                K=bf16_sha(rec["k"][j]), V=bf16_sha(rec["v"][j])))
            ta = time.time()
            if args.mode == "geom":
                acc.add(args.model, li, heads, rec["q"], rec["k"], rec["scale"], sources=sid)
                stats["analysis_s"] += time.time() - ta
                return
            for wname, start, length in wins:
                res = AX.analyze_batch_ext(rec["q"], rec["k"], rec["v"], rec["scale"], start, length, geo_t[li],
                                           kv_ids=rec["kv_ids"], parts=parts)
                sync(device)
                tb = time.time()
                stats["analysis_s"] += tb - ta
                for j, h in enumerate(heads):
                    u = AX.unpack(res, j)
                    out_rows.append(dict(model=args.model, collection=collection, task=task, seq_index=item,
                                         cluster=f"{task}:{item}", layer=li, head=h, kv=int(rec["kv_ids"][j]),
                                         window=wname, q_start=start, n=n,
                                         err_mean={a: rnd(b) for a, b in u["err_mean"].items()},
                                         scalars={a: rnd(b) for a, b in u["scalars"].items()},
                                         pred={a: rnd(b) for a, b in u["pred"].items()}))
                ta = time.time()
                stats["unpack_s"] += ta - tb

        summ = r3.capture_sequence(model, ids, row, layers, None, cap_plan, verify_tile=256, head_plan=head_plan,
                                   persist=False, layer_sink=sink)
        sync(device)
        if len(summ) != len(layers) or len(verr) != len(layers):
            raise RuntimeError("incomplete layer pass")
        expect = len(layers) * len(head_plan[layers[0]]) * len(wins)
        if args.mode == "analyze":
            if len(out_rows) != expect:
                raise RuntimeError(f"{sid}: {len(out_rows)} rows, expected {expect}")
            dump_jsonl(out_rows, out / "rows" / f"{sid}.jsonl")
        dump_jsonl(fps, out / "rows" / f"{sid}.fingerprint.jsonl")
        el = time.time() - t0
        done = dict(seq_id=sid, mode=args.mode, collection=collection, n=n, windows=[list(w) for w in wins],
                    rows=len(out_rows), layers=len(layers), elapsed_s=round(el, 2),
                    analysis_s=round(stats["analysis_s"], 2), unpack_s=round(stats["unpack_s"], 2),
                    verify_rel_err={str(k): v for k, v in sorted(verr.items())}, max_verify_rel_err=max(verr.values()),
                    input_sha256=cap_plan["input_sha256"][sid], peak_mem_gb=peak_gb(device),
                    utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        atomic_json(out / "rows" / f"{sid}.done.json", done)
        print(json.dumps({k: v for k, v in done.items() if k != "verify_rel_err"}), flush=True)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
    if args.mode == "geom" and not stopped:
        finish_geometry(acc, args, out, layers, head_plan, check_heads, repo, cio, load_geometry,
                        expected_windows=2 * len(selected), registered=registered)
    ndone = sum(1 for r in selected if (out / "rows" / f"{r['seq_id']}.done.json").exists())
    status = dict(mode=args.mode, model=args.model, collection=collection, items=items, done=ndone,
                  selected=len(selected), wall_s=round(time.time() - t_start, 1),
                  utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    atomic_json(out / f"status_{args.mode}.json", status)
    print(json.dumps(status), flush=True)
    return 0 if ndone == len(selected) else 2


def finish_geometry(acc, args, out, layers, head_plan, check_heads, repo, cio, load_geometry, expected_windows,
                    registered):
    """Write the refit geometry and compare it with the S36-saved npz (every head) and geometry_compact (heads
    0 / Hq/2).  check_geom.json records the acceptance of allhead_config.json["geometry"]["acceptance"]."""
    gcfg = CONFIG["geometry"][args.model]
    acc_rule = CONFIG["geometry"]["acceptance"]
    geoms = acc.finalize()
    geo_path = out / "geometry_allhead.npz"
    cio.write_geometry_npz(geoms, str(geo_path) + ".tmp.npz")
    os.replace(str(geo_path) + ".tmp.npz", geo_path)
    meta = {k: dict(training_windows=v["training_windows"], training_queries=v["training_queries"],
                    ridge_absolute=float(v["ridge_absolute"]), scale=v["scale"], n_sources=len(v["training_units"]))
            for k, v in geoms.items()}
    atomic_json(out / "geometry_allhead_meta.json", dict(sha256=sha256_file(geo_path), units=meta))
    windows = sorted({v["training_windows"] for v in meta.values()})
    check = dict(units=len(geoms), expected_units=sum(len(head_plan[li]) for li in layers),
                 training_windows_per_head=windows, registered_run=registered,
                 windows_ok=windows == [expected_windows] and (
                     not registered or windows == [acc_rule["training_windows_per_head"]]))

    def compare(ref, keymap, label, thr):
        rows, mx = [], 0.0
        for li in layers:
            for h_new, k_ref in keymap(li):
                a = geoms[f"{args.model}.L{li}.oh{h_new}"]
                if k_ref not in ref:
                    raise SystemExit(f"{label}: missing key {k_ref}")
                b = ref[k_ref]
                ang = cio.principal_angles_deg(a["global_basis"], b["global_basis"], 8)
                rows.append(dict(layer=li, head=h_new, max_angle_deg=float(ang.max()),
                                 root_max_abs_diff=float(np.max(np.abs(a["root"] - b["root"]))),
                                 invroot_max_rel_diff=float(np.max(np.abs(a["invroot"] - b["invroot"]))
                                                            / max(np.max(np.abs(b["invroot"])), 1e-300))))
                mx = max(mx, float(ang.max()))
        return dict(reference=label, pairs=len(rows), max_angle_deg=mx,
                    max_root_abs_diff=max(r["root_max_abs_diff"] for r in rows),
                    max_invroot_rel_diff=max(r["invroot_max_rel_diff"] for r in rows),
                    rule=f"max principal angle (top-8 global basis) <= {thr} deg", pass_=bool(mx <= thr),
                    worst=sorted(rows, key=lambda r: -r["max_angle_deg"])[:10])

    cmp_path = args.compare_geometry or (str(resolve(repo, gcfg["s36_saved"])) if gcfg.get("s36_saved") else None)
    if cmp_path and Path(cmp_path).exists():
        ref = load_geometry(cmp_path)
        check["vs_saved"] = compare(ref, lambda li: [(h, f"{args.model}.L{li}.oh{h}") for h in head_plan[li]],
                                    str(cmp_path), acc_rule["refit_vs_s36_saved_max_angle_deg"])
        check["vs_saved"]["sha256"] = sha256_file(cmp_path)
    compact = args.compare_compact or (str(resolve(repo, CONFIG["geometry"]["compact"]))
                                       if args.model in ("llama", "qwen") else None)
    if compact and Path(compact).exists():
        ref = load_geometry(compact)
        if any(f"{args.model}.L{layers[0]}.h0" == k for k in ref):
            check["vs_compact"] = compare(ref, lambda li: [(h, f"{args.model}.L{li}.h{j}") for j, h in enumerate(check_heads)],
                                          str(compact), acc_rule["refit_vs_compact_max_angle_deg"])
    check["pass_"] = bool(check["windows_ok"] and check["units"] == check["expected_units"]
                          and all(check[k]["pass_"] for k in ("vs_saved", "vs_compact") if k in check))
    atomic_json(out / "check_geom.json", check)
    print(json.dumps(dict(geometry=str(geo_path), keys=len(geoms), check_pass=check["pass_"],
                          vs_saved=check.get("vs_saved", {}).get("max_angle_deg"),
                          vs_compact=check.get("vs_compact", {}).get("max_angle_deg"))), flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
