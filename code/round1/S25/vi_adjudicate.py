"""S25: adjudicate the windows whose (vi) consistency check exceeds 1e-5 (D = 224 / row 0 / prev on the fixed
rows vs the main first / prev arrays of the same rows).

The two paths select their sets independently: main takes the anchor top-m from exp(s_a - logsumexp s_a) and
the rows' own top-m by thresholding the full-block logits; (vi) takes them from torch.softmax(s_a) and from
h2lab.topk_mask on sub-batch logits. For every exceeding window this script
  1. compares the anchor sets and the per-row own sets of the two paths (keys that differ, and the score gap
     between the m-th and (m+1)-th key: relative weight gap for the anchor, logit gap for own sets);
  2. re-runs the explicit (vi) computation with the main path's sets and reports max |diff| against the main
     arrays (expected <= 1e-5 when the only difference is the tie / near-tie at the top-m boundary).
Usage: source code/env.sh; python code/round1/S25/vi_adjudicate.py --split test --out results/round1/S25/b7_shared/vi_adjudication_test.json
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

import capsweep
import h2lab
import b7_shared_set as b7

torch.set_num_threads(1)


def ctx_for(model, unit, window):
    _, rest = unit.split(".", 1)
    task_seq, layer, head = rest.rsplit(".", 2)
    task, seq = task_seq.rsplit("_", 1)
    layer, head = int(layer[1:]), int(head[1:])
    path = b7.REPO / "data" / "captures" / model / f"{task}_{seq}.L{layer}.pt"
    obj = torch.load(path, map_location="cpu", weights_only=False)
    hidx = [int(x) for x in obj["original_head_ids"]].index(head)
    q, k, v, scale, meta = h2lab.load_capture(str(path), hidx, "cpu", torch.float32)
    if window.startswith("s"):
        s, lt = window[1:].split(".L")
        spec = f"start={s}:{lt}"
    else:
        pos, _, lt = window.partition(".L")
        spec = f"{pos}:{lt or 32}"
    name, start, L = capsweep.parse_windows(spec)[0].resolve(q.shape[0])
    info = dict(model=model, task=task, seq_index=int(seq), layer=layer, head_index=hidx, head=head, window=name,
                unit=unit, meta=meta, n=q.shape[0])
    return capsweep.Ctx(q, k, v, scale, start, L, None, "x", info)


def adjudicate(ctx):
    res = b7.analyze(ctx)
    d = ctx.dense()
    q, scale, start = ctx.q, ctx.scale, ctx.start
    qw, kh, vh, kc, vc, lh, ref_all, denom = (d[x] for x in ("qw", "kh", "vh", "kc", "vc", "lh", "ref", "denom"))
    L, nh = qw.shape[0], kh.shape[0]
    legal = torch.tril(torch.ones(L, L, dtype=torch.bool))
    out = dict(unit=ctx.unit, window=ctx.window, checks={k: v for k, v in res["scalars"].items() if k.startswith("vi_check")},
               cases=[])
    for rs_name, (r0, r1), anchors, main_map in (
            ("R", b7.VI_R, (("D224", 0, "first"), ("prev", None, "prev")), None),
            ("R2", b7.VI_R2, (("row0", 0, "first"), ("prev", None, "prev")), None)):
        rows = torch.arange(r0, r1)
        qr = qw[rows]
        lhr = scale * qr @ kh.T
        lcr = torch.where(legal[rows], scale * qr @ kc.T, torch.tensor(float("-inf")))
        for aname, arow, main_an in anchors:
            a = q[start - 1] if arow is None else qw[arow]
            sa = scale * (kh @ a)
            wa_vi = torch.softmax(sa, dim=0)
            wa_main = torch.exp(sa - torch.logsumexp(sa, dim=0))
            kbar = wa_vi @ kh
            base = sa[None, :] + scale * ((qr - a) @ kbar)[:, None]
            for frac in b7.VI_FRACS:
                m = b7.mcount(frac, nh)
                H_vi = h2lab.topk_mask(wa_vi, m)
                H_main = torch.zeros(nh, dtype=torch.bool)
                H_main[torch.topk(wa_main, k=m).indices] = True
                own_vi = h2lab.topk_mask(lhr, m)
                thr = torch.topk(lh, k=m, dim=1).values[:, m - 1]
                own_main = (lh >= thr[:, None])[rows]
                sw = torch.sort(wa_main.double(), descending=True).values
                sl = torch.sort(lh[rows].double(), dim=1, descending=True).values
                case = dict(rowset=rs_name, anchor=aname, m=m,
                            anchor_set_keys_differ=int((H_vi ^ H_main).sum()),
                            anchor_rel_gap_at_m=float((sw[m - 1] - sw[m]) / sw[m - 1]),
                            own_rows_differ=int(((own_vi ^ own_main).sum(dim=1) > 0).sum()),
                            own_min_logit_gap_at_m=float((sl[:, m - 1] - sl[:, m]).min()),
                            lh_vs_subbatch_logit_maxabs=float((lh[rows] - lhr).abs().max()))
                # explicit path with the main sets
                vals = []
                for alt in (base, torch.full_like(lhr, float("-inf"))):
                    mixed = torch.where(H_main[None, :], lhr, alt)
                    full, _ = h2lab.softmax_output(mixed, lcr, vh, vc)
                    vals.append((torch.linalg.norm(full - ref_all[rows], dim=1) / denom[rows]).double().numpy())
                vals.append((((own_main & H_main[None, :]).sum(dim=1)).double() / m).numpy())
                t = b7.tag(frac)
                mm = res["errors"]
                ov = res["vectors"][f"rows.{main_an}.{t}"][b7.ANCHOR_FIELDS.index("overlap")][r0:r1]
                case["max_diff_with_main_sets"] = float(max(np.abs(vals[0] - mm[f"{main_an}.{t}.zo"][r0:r1]).max(),
                                                            np.abs(vals[1] - mm[f"{main_an}.{t}.drop"][r0:r1]).max(),
                                                            np.abs(vals[2] - ov).max()))
                out["cases"].append(case)
    out["resolved"] = bool(all(c["max_diff_with_main_sets"] <= 1e-5 for c in out["cases"]))
    out["explained_by_set_difference"] = bool(all(c["anchor_set_keys_differ"] or c["own_rows_differ"] or c["max_diff_with_main_sets"] <= 1e-5
                                                  for c in out["cases"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    root = b7.REPO / "results" / "round1" / "S25" / "b7_shared" / args.split
    report = dict(split=args.split, tolerance=1e-5, windows=[])
    for model in ("llama", "qwen"):
        with open(root / model / "summary.jsonl") as fh:
            rows = [json.loads(line) for line in fh]
        vi = [r for r in rows if "vi_check_D224_vs_first_maxabs" in r["scalars"]]
        bad = [r for r in vi if max(v for k, v in r["scalars"].items() if k.startswith("vi_check")) > 1e-5]
        report[f"{model}_vi_windows"] = len(vi)
        report[f"{model}_exceeding"] = len(bad)
        for r in bad:
            rec = adjudicate(ctx_for(model, r["unit"], r["window"]))
            report["windows"].append(rec)
            print(rec["unit"], rec["window"], "resolved" if rec["resolved"] else "NOT resolved", flush=True)
    report["all_resolved"] = bool(all(w["resolved"] for w in report["windows"]))
    with open(args.out, "w") as fh:
        json.dump(report, fh, indent=1)
    print(json.dumps({k: v for k, v in report.items() if k != "windows"}))


if __name__ == "__main__":
    main()
