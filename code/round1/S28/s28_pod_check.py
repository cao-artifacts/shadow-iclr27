#!/usr/bin/env python3
"""Round-1 step S28: the pod-side acceptance checks (a)-(c), run at the first boot of S36/S37.

  (a) compare  : re-captured head 0 and Hq/2 of one test sequence vs data/captures/<model>: per layer and
                 tensor (Q, K, V) bit-equality, max bf16 ulp distance, count of differing elements and the
                 relative Frobenius error.  PASS(a) = layer 0 bit-equal or max ulp <= 1; deeper layers are
                 recorded (plus the S36/S37 criterion rel Frobenius <= 1e-3 as information).
  (c) compare  : input_sha256 of the sequence equal in the new capture_plan.json, in every new blob, in the
                 archived capture_plan.json and for the frozen token file.
  (b) b4       : b4_confirm.analyze on the re-captured layers (archived geometry, both windows, heads 0 and
                 Hq/2); window-level mean L2/Vmax error of every candidate vs results/b4_test/<model>/
                 summary.jsonl.  A pair passes if rel diff <= 2 % or abs diff <= 5e-4; PASS(b) = all pairs.
                 TF32 is forced off first (numerics recorded).

Both subcommands read either layout (expanded or --dedup-kv) and any head set that contains 0 and Hq/2.
Usage (pod, after `source code/env.sh`; PYTHONPATH also needs code/round1/S28):
  python3 code/round1/S28/s28_pod_check.py compare --new CAPDIR --archive data/captures/llama \
      --seq niah_4 --wl data/wl/fd_llama3b_16k --out check_a_c.json
  python3 code/round1/S28/s28_pod_check.py b4 --new CAPDIR --model llama --seq niah_4 \
      --b4-summary results/b4_test/llama/summary.jsonl --geometry data/geometry_compact.npz \
      --device cuda --out check_b.json
Exit status 0 = PASS, 1 = FAIL.  If (b) fails: check software versions and TF32 before S36/S37 run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import time

_HERE = Path(__file__).resolve().parent
for _p in (_HERE, _HERE.parents[1] / "main_campaign" / "code", _HERE.parents[1] / "anchor"):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.append(str(_p))

import numpy as np
import torch

import capture_io as cio

REL_TOL_B, ABS_TOL_B = 0.02, 5e-4
FROB_TOL = 1e-3


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compare_tensors(new, old):
    """Metrics for two bf16 tensors of equal shape."""
    ulp = cio.bf16_ulp_distance(new, old)
    diff = new.double() - old.double()
    ref = float(torch.linalg.norm(old.double()))
    return dict(bit_equal=bool(torch.equal(new.view(torch.int16), old.view(torch.int16))),
                max_ulp=int(ulp.max()), n_diff=int((ulp > 0).sum()), n=int(ulp.numel()),
                rel_frob=float(torch.linalg.norm(diff)) / max(ref, 1e-300),
                max_abs=float(diff.abs().max()))


def compare_layer(new_obj, old_obj):
    """Per original head of the archive (0, Hq/2): Q/K/V metrics of the new capture."""
    out = {}
    for ti_old, orig in enumerate(int(x) for x in old_obj["original_head_ids"]):
        ti_new = cio.tensor_index_of(new_obj, orig)
        qn, kn, vn = cio.head_tensors(new_obj, ti_new)
        qo, ko, vo = cio.head_tensors(old_obj, ti_old)
        if int(new_obj["original_kv_ids"][ti_new]) != int(old_obj["original_kv_ids"][ti_old]):
            raise ValueError("新旧捕获的 KV head 映射不同")
        out[f"h{orig}"] = {name: compare_tensors(a, b) for name, a, b in (("Q", qn, qo), ("K", kn, ko), ("V", vn, vo))}
    return out


def layer_verdict(metrics):
    flat = [t for h in metrics.values() for t in h.values()]
    return dict(bit_equal=all(t["bit_equal"] for t in flat), max_ulp=max(t["max_ulp"] for t in flat),
                n_diff=sum(t["n_diff"] for t in flat), max_rel_frob=max(t["rel_frob"] for t in flat))


def cmd_compare(args):
    new_dir, old_dir = Path(args.new), Path(args.archive)
    sid = args.seq
    new_plan = json.loads((new_dir / "capture_plan.json").read_text())
    old_plan = json.loads((old_dir / "capture_plan.json").read_text())
    layers = sorted(int(FILE.group(1)) for p in new_dir.glob(f"{sid}.L*.pt")
                    if (FILE := re.fullmatch(re.escape(sid) + r"\.L(\d+)\.pt", p.name)))
    if args.layers:
        layers = [li for li in layers if li in set(args.layers)]
    if not layers:
        raise SystemExit(f"{new_dir} 中没有 {sid} 的层文件")
    per_layer, blob_input_sha = {}, set()
    for li in layers:
        new_obj = cio.open_capture(new_dir / f"{sid}.L{li}.pt")
        old_obj = cio.open_capture(old_dir / f"{sid}.L{li}.pt")
        blob_input_sha.add(new_obj["input_sha256"])
        metrics = compare_layer(new_obj, old_obj)
        per_layer[str(li)] = dict(verdict=layer_verdict(metrics), heads=metrics,
                                  verify_rel_err_new=float(new_obj["verify_rel_err"]),
                                  verify_rel_err_archive=float(old_obj["verify_rel_err"]))
        del new_obj, old_obj
    first = per_layer[str(min(layers))]["verdict"]
    a_pass = min(layers) == 0 and (first["bit_equal"] or first["max_ulp"] <= 1)
    token_sha = sha256(Path(args.wl) / f"{sid}.npy") if args.wl else None
    shas = dict(new_plan=new_plan["input_sha256"].get(sid), archive_plan=old_plan["input_sha256"].get(sid),
                new_blobs=sorted(blob_input_sha), frozen_token_file=token_sha)
    c_pass = (shas["new_plan"] is not None and shas["new_plan"] == shas["archive_plan"]
              and shas["new_blobs"] == [shas["new_plan"]] and (token_sha is None or token_sha == shas["new_plan"]))
    deeper = {li: per_layer[li]["verdict"] for li in per_layer if li != "0"}
    report = dict(check="S28 pod check (a)+(c)", seq_id=sid, new_dir=str(new_dir), archive_dir=str(old_dir),
                  new_protocol_hash=new_plan.get("protocol_hash"), new_software=new_plan.get("software"),
                  new_numerics=new_plan.get("numerics"), layers=layers,
                  a=dict(pass_=a_pass, rule="layer 0: bit-equal or max bf16 ulp <= 1 (Q, K, V of heads 0 and Hq/2)",
                         layer0=first,
                         deeper_all_bit_equal=all(v["bit_equal"] for v in deeper.values()),
                         deeper_max_ulp=max((v["max_ulp"] for v in deeper.values()), default=None),
                         deeper_max_rel_frob=max((v["max_rel_frob"] for v in deeper.values()), default=None),
                         layers_rel_frob_le_1e3=sum(per_layer[li]["verdict"]["max_rel_frob"] <= FROB_TOL for li in per_layer),
                         n_layers=len(per_layer)),
                  c=dict(pass_=c_pass, input_sha256=shas), per_layer=per_layer)
    report["pass"] = bool(a_pass and c_pass)
    _write(args.out, report)
    print(json.dumps(dict(a=a_pass, c=c_pass, layer0=first, deeper_max_ulp=report["a"]["deeper_max_ulp"],
                          deeper_max_rel_frob=report["a"]["deeper_max_rel_frob"])))
    return 0 if report["pass"] else 1


def b4_rows(summary_path, model, sid):
    rows = {}
    with open(summary_path) as fh:
        for line in fh:
            if f'"{model}.{sid}.' not in line:
                continue
            r = json.loads(line)
            if r["model"] == model and f"{r['task']}_{r['seq_index']}" == sid:
                rows[(r["layer"], r["head"], r["window"])] = r
    return rows


def compare_err_means(new, old):
    out = []
    for name, ov in old.items():
        if name not in new:
            out.append(dict(candidate=name, missing=True, ok=False))
            continue
        nv = new[name]
        ad = abs(nv - ov)
        rd = ad / abs(ov) if ov != 0 else (0.0 if ad == 0 else math.inf)
        out.append(dict(candidate=name, new=nv, archive=ov, abs=ad, rel=rd,
                        ok=bool(rd <= REL_TOL_B or ad <= ABS_TOL_B)))
    return out


def cmd_b4(args):
    import b4_confirm
    import h2lab
    from b0_sweep import load_geometry
    if args.device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    numerics = dict(cuda_matmul_allow_tf32=bool(torch.backends.cuda.matmul.allow_tf32),
                    cudnn_allow_tf32=bool(torch.backends.cudnn.allow_tf32),
                    float32_matmul_precision=torch.get_float32_matmul_precision())
    if args.threads:
        torch.set_num_threads(args.threads)
    geoms = load_geometry(args.geometry)
    archive = b4_rows(args.b4_summary, args.model, args.seq)
    if not archive:
        raise SystemExit("存档 summary 中没有该序列")
    new_dir = Path(args.new)
    layers = sorted({k[0] for k in archive})
    if args.layers:
        layers = [li for li in layers if li in set(args.layers)]
    results, t0 = [], time.time()
    for li in layers:
        path = new_dir / f"{args.seq}.L{li}.pt"
        obj = cio.open_capture(path)
        legacy = [int(h) for h in sorted({k[1] for k in archive if k[0] == li})]  # [0, Hq/2]
        for legacy_index, orig in enumerate(legacy):
            ti = cio.tensor_index_of(obj, orig)
            q, k, v = (t.to(device=args.device, dtype=torch.float32) for t in cio.head_tensors(obj, ti))
            scale = float(obj["scale"])
            identity = f"{args.model}.L{li}.h{legacy_index}"
            for wname, start, length in h2lab.window_spec(q.shape[0]):
                old = archive.get((li, orig, wname))
                if old is None:
                    continue
                res = b4_confirm.analyze(q, k, v, scale, start, length, geoms[identity], identity)
                new_means = {n: float(np.mean(a)) for n, a in res["errors"].items()}
                cmp = compare_err_means(new_means, old["err_mean"])
                results.append(dict(layer=li, head=orig, window=wname, q_start=start,
                                    n_candidates=len(cmp), n_ok=sum(c["ok"] for c in cmp),
                                    worst=max(cmp, key=lambda c: (not c["ok"], c.get("rel", 0))), comparisons=cmp))
            del q, k, v
        del obj
    pairs = sum(r["n_candidates"] for r in results)
    ok = sum(r["n_ok"] for r in results)
    allc = [c for r in results for c in r["comparisons"] if not c.get("missing")]
    report = dict(check="S28 pod check (b)", model=args.model, seq_id=args.seq, new_dir=str(new_dir),
                  device=args.device, numerics=numerics, torch=torch.__version__,
                  rule=f"per window x candidate: rel <= {REL_TOL_B} or abs <= {ABS_TOL_B} (window mean L2/Vmax)",
                  windows=len(results), pairs=pairs, pairs_ok=ok,
                  max_rel=max((c["rel"] for c in allc), default=None),
                  max_abs=max((c["abs"] for c in allc), default=None),
                  median_abs=float(np.median([c["abs"] for c in allc])) if allc else None,
                  elapsed_s=time.time() - t0, windows_detail=results)
    report["pass"] = bool(results) and ok == pairs
    _write(args.out, report)
    print(json.dumps({k: report[k] for k in ("pass", "windows", "pairs", "pairs_ok", "max_rel", "max_abs", "median_abs")}))
    return 0 if report["pass"] else 1


def _write(path, report):
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(report, indent=1, sort_keys=True, allow_nan=True) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compare")
    c.add_argument("--new", required=True)
    c.add_argument("--archive", required=True)
    c.add_argument("--seq", required=True)
    c.add_argument("--wl")
    c.add_argument("--layers", type=int, nargs="*")
    c.add_argument("--out")
    b = sub.add_parser("b4")
    b.add_argument("--new", required=True)
    b.add_argument("--model", required=True)
    b.add_argument("--seq", required=True)
    b.add_argument("--b4-summary", required=True)
    b.add_argument("--geometry", required=True)
    b.add_argument("--device", default="cuda")
    b.add_argument("--layers", type=int, nargs="*")
    b.add_argument("--threads", type=int, default=0)
    b.add_argument("--out")
    args = ap.parse_args(argv)
    return cmd_compare(args) if args.cmd == "compare" else cmd_b4(args)


if __name__ == "__main__":
    raise SystemExit(main())
