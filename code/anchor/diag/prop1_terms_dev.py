"""The two terms of Proposition 1 on the development split (round-1 step S10, review2 D.2.c).

Proposition 1 (App. A):  o_hat_i - o_i = a_i + b_i,
    a_i = pi_i (mu_hat - mu_i),            b_i = (pi_hat_i - pi_i)(mu_hat - nu_i),
with pi_i / pi_hat_i the true / represented remainder mass under the full causal softmax,
mu_i / mu_hat the true / anchor (zero-order) remainder mean, nu_i the mean on the exactly
evaluated keys.  The B2 scan (code/anchor/b2_mechanism.py) stored per row, all divided by V_max:
    e  = err.<tag>.gate_anchor_only          = ||a + b||
    ea = err.<tag>.cf_true_mass_anchor_mean  = ||a||           (oracle-mass counterfactual)
    eb = err.<tag>.cf_anchor_mass_true_mean  = ||b'||,  b' = (pi_hat - pi)(mu_i - nu_i)
                                                               (oracle-mean counterfactual)
and vec.<tag>.p_out_true = pi, vec.<tag>.p_out_hat = pi_hat.  With s = pi_hat/pi, kappa = s - 1,
e_vec = s a + b' and b = kappa a + b', hence
    <a,b'> = (e^2 - s^2 ea^2 - eb^2) / (2 s)
    ||b||^2 = kappa^2 ea^2 + eb^2 + 2 kappa <a,b'>,   <a,b> = kappa ea^2 + <a,b'>.
The recovery divides by s and is numerically unreliable when the representation gives the
remainder almost no mass (s < 1e-3); those rows are counted separately.

Sub-commands
  direct  Recompute a_i, b_i directly from the Q/K/V captures on CPU (float32 exactly as
          b2_mechanism.analyze, and again in float64 with the float32 selection mask), for the
          development windows of results/pod_results/b2.  Writes one npz per model.
          Optional --check-analyze N: for the first N listed windows also run
          b2_mechanism.analyze itself (float32 CPU, data/geometry_compact.npz) and record the
          largest difference to this module's float32 recomputation.
  report  Recover the terms from the stored B2 vectors, aggregate them, reproduce the review-2
          prototypes (ab_angle.py, oracle_rows.py) and, if the direct npz files are given,
          compare recovered and direct values.  Writes <out>.json and <out>.md.

Usage (repository root, after `source code/env.sh`; CPU only):
  python3 code/anchor/diag/prop1_terms_dev.py direct --captures data/captures \
      --b2-root results/pod_results/b2 --out-dir results/round1/S10/direct --workers 8
  python3 code/anchor/diag/prop1_terms_dev.py report --b2-root results/pod_results/b2 \
      --direct-dir results/round1/S10/direct --prototypes results/round1/S10/prototype \
      --out results/round1/S10/prop1_terms_dev.json
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import sys
import time

import numpy as np

FRACS = (1 / 128, 1 / 64, 1 / 16)
TAGS = tuple(f"f{f:.6f}" for f in FRACS)
LABELS = tuple(f"1/{int(round(1 / f))}" for f in FRACS)
MODELS = ("llama", "qwen")
TINY_S = 1e-3          # rows with pi_hat/pi below this are not recovered
TOL_COS = 1e-3         # acceptance (iv)
TOL_NB_REL = 1e-3      # acceptance (iv)
S_BINS = ((1e-3, 1e-2), (1e-2, 1e-1), (1e-1, 1.0), (1.0, np.inf))   # diagnostic bins of s = pi_hat/pi
# tab:app_counterfactuals (tex/appendix.tex, 2026-09-25): zero-order, oracle mass, oracle mean
TABLE = {
    "llama": {"f0.007812": (.0288, .0256, .0252), "f0.015625": (.0258, .0226, .0231), "f0.062500": (.0188, .0161, .0176)},
    "qwen": {"f0.007812": (.0352, .0298, .0316), "f0.015625": (.0300, .0255, .0275), "f0.062500": (.0196, .0168, .0185)},
}
DIRECT_FIELDS32 = ("e", "ea", "eb", "na", "nb", "ab", "nbp", "resid", "pi", "ph")
DIRECT_FIELDS64 = ("e", "ea", "eb", "na", "nb", "ab", "nbp", "resid", "pi", "ph")


# ----------------------------------------------------------------------------- recovery
def recover(e, ea, eb, pi, ph):
    """Prototype formulas (ab_angle.py), elementwise; returns dict of arrays."""
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        s = ph / pi
        kap = (ph - pi) / pi
        abp = (e**2 - (s * ea)**2 - eb**2) / (2 * s)    # <a, b'>
        nb2 = kap**2 * ea**2 + eb**2 + 2 * kap * abp
        ab = kap * ea**2 + abp
        nb = np.sqrt(np.clip(nb2, 0, None))
        cos = ab / np.clip(ea * nb, 1e-30, None)
    return dict(s=s, kap=kap, abp=abp, nb2=nb2, ab=ab, nb=nb, cos=cos)


def load_stored(root, model):
    """Stored B2 per-row arrays for one model, windows in sorted-file order: dict tag -> field -> (W, 32)."""
    fs = sorted(glob.glob(f"{root}/{model}/*.npz"))
    ids = [os.path.basename(f)[:-4] for f in fs]
    out = {t: {k: [] for k in ("e", "ea", "eb", "pi", "ph", "gap")} for t in TAGS}
    for f in fs:
        z = np.load(f)
        for t in TAGS:
            d = out[t]
            d["e"].append(z[f"err.{t}.gate_anchor_only"].astype(float))
            d["ea"].append(z[f"err.{t}.cf_true_mass_anchor_mean"].astype(float))
            d["eb"].append(z[f"err.{t}.cf_anchor_mass_true_mean"].astype(float))
            d["pi"].append(z[f"vec.{t}.p_out_true"].astype(float))
            d["ph"].append(z[f"vec.{t}.p_out_hat"].astype(float))
            d["gap"].append(z[f"vec.{t}.mean_gap_norm"].astype(float))
    for t in TAGS:
        for k in out[t]:
            out[t][k] = np.stack(out[t][k])
    return ids, out


# ----------------------------------------------------------------------------- prototypes
def proto_ab_angle(d):
    """ab_angle.py statistics from the (W, 32) arrays; same arithmetic, same row order."""
    r = recover(d["e"][:, 1:], d["ea"][:, 1:], d["eb"][:, 1:], d["pi"][:, 1:], d["ph"][:, 1:])
    A = d["ea"][:, 1:].reshape(-1)
    B = r["nb"].reshape(-1)
    C = r["cos"].reshape(-1)
    E = d["e"][:, 1:].reshape(-1)
    ok = (A > 1e-6) & (B > 1e-6)
    return dict(mean_a=A.mean(), mean_b=B.mean(), mean_e=E.mean(), median_cos=float(np.median(C[ok])),
                q10_cos=float(np.quantile(C[ok], .1)), q90_cos=float(np.quantile(C[ok], .9)),
                frac_cos_neg=float(np.mean(C[ok] < 0)),
                frac_cancel_gt_half=float(np.mean(E[ok] < 0.5 * np.maximum(A[ok], B[ok]))),
                check_triangle=float(np.mean(E <= A + B + 1e-6)))


def proto_oracle_rows(d):
    """oracle_rows.py statistics; per-window means taken window by window as in the prototype."""
    n = 0
    maxdiff = 0.0
    mass_worse = mean_worse = 0
    e0m, eam, ebm = [], [], []
    for w in range(d["e"].shape[0]):
        e0, ea, eb = d["e"][w], d["ea"][w], d["eb"][w]
        a = d["pi"][w] * d["gap"][w]
        maxdiff = max(maxdiff, float(np.max(np.abs(a - ea))))
        n += e0[1:].size
        mass_worse += int(np.sum(ea[1:] > e0[1:] * (1 + 1e-6) + 1e-9))
        mean_worse += int(np.sum(eb[1:] > e0[1:] * (1 + 1e-6) + 1e-9))
        e0m.append(e0.mean()); eam.append(ea.mean()); ebm.append(eb.mean())
    return dict(rows=n, max_abs_diff_a_vs_oracle_mass=maxdiff, frac_rows_oracle_mass_worse=mass_worse / n,
                frac_rows_oracle_mean_worse=mean_worse / n, mean_e0=float(np.mean(e0m)),
                mean_ea=float(np.mean(eam)), mean_eb=float(np.mean(ebm)))


def compare_proto(mine, ref):
    """max |mine - ref| over the keys of ref, and whether every value is bitwise equal."""
    diffs = {k: abs(float(mine[k]) - float(v)) for k, v in ref.items()}
    return dict(max_abs_diff=max(diffs.values()), bitwise_equal=all(float(mine[k]) == float(v) for k, v in ref.items()),
                per_key=diffs)


# ----------------------------------------------------------------------------- direct computation
def direct_terms(q, k, v, scale, start, length, dtype, masks=None):
    """a_i, b_i and the B2 errors for one window, following b2_mechanism.analyze line by line.

    Returns (per-tag dict of numpy arrays of length `length`, list of float32-style masks).
    If `masks` is given (one bool tensor per budget), it replaces the top-m selection.
    """
    import torch
    import h2lab
    q, k, v = q.to(dtype), k.to(dtype), v.to(dtype)
    stop = start + length
    qw, kh, vh, kc, vc = q[start:stop], k[:start], v[:start], k[start:stop], v[start:stop]
    nh, _ = kh.shape
    lh = scale * qw @ kh.T
    lc = scale * qw @ kc.T
    legal = torch.tril(torch.ones(length, length, dtype=torch.bool, device=q.device))
    lc = torch.where(legal, lc, torch.full_like(lc, float("-inf")))
    ref, p_ref = h2lab.softmax_output(lh, lc, vh, vc)
    denom = torch.clamp(torch.cummax(torch.linalg.norm(v[:stop], dim=1), dim=0).values[start:stop], min=1e-30)
    a = qw[0]
    sa = scale * (kh @ a)
    wa = torch.softmax(sa, dim=0)
    kbar = wa @ kh
    base = sa[None, :] + scale * ((qw - a) @ kbar)[:, None]
    p_hist = p_ref[:, :nh]
    out, used = {}, []
    for i, frac in enumerate(FRACS):
        m = max(1, int(round(frac * nh)))
        mask = h2lab.topk_mask(wa, m) if masks is None else masks[i]
        used.append(mask)
        mixed = torch.where(mask[None, :], lh, base)
        out_mix, p_mix = h2lab.softmax_output(mixed, lc, vh, vc)
        outside = (~mask)[None, :]
        p_out_true = (p_hist * outside).sum(dim=1, keepdim=True)
        p_out_hat = (p_mix[:, :nh] * outside).sum(dim=1, keepdim=True)
        mu_true = (p_hist * outside) @ vh / torch.clamp(p_out_true, min=1e-30)
        mu_hat = (p_mix[:, :nh] * outside) @ vh / torch.clamp(p_out_hat, min=1e-30)
        inside_true = (p_hist * (~outside)) @ vh + p_ref[:, nh:] @ vc
        inside_hat_unnorm = (p_mix[:, :nh] * (~outside)) @ vh + p_mix[:, nh:] @ vc
        out_a = inside_true + p_out_true * mu_hat
        out_b = inside_hat_unnorm + p_out_hat * mu_true
        # Proposition 1 terms by their definitions
        nu = inside_true / torch.clamp(1 - p_out_true, min=1e-30)
        a_vec = p_out_true * (mu_hat - mu_true)
        b_vec = (p_out_hat - p_out_true) * (mu_hat - nu)
        bp_vec = (p_out_hat - p_out_true) * (mu_true - nu)
        e_vec = out_mix - ref
        d = denom[:, None]
        nrm = lambda x: (torch.linalg.norm(x, dim=1) / denom).double().cpu().numpy()  # noqa: E731
        out[TAGS[i]] = dict(
            e=nrm(e_vec), ea=nrm(out_a - ref), eb=nrm(out_b - ref),
            na=nrm(a_vec), nb=nrm(b_vec), nbp=nrm(bp_vec),
            ab=((a_vec / d) * (b_vec / d)).sum(dim=1).double().cpu().numpy(),
            resid=nrm(e_vec - a_vec - b_vec),
            pi=p_out_true[:, 0].double().cpu().numpy(), ph=p_out_hat[:, 0].double().cpu().numpy())
    return out, used


def _capture_files(captures, model, seqs):
    files = []
    for path in sorted(glob.glob(os.path.join(captures, model, "*.pt"))):
        m = re.fullmatch(r"(.+)_(\d+)\.L(\d+)\.pt", os.path.basename(path))
        if m and int(m.group(2)) in seqs:
            files.append((model, path, m.group(1), int(m.group(2)), int(m.group(3))))
    return files


def _work(job):
    """One capture file: both heads, both windows, float32 and float64."""
    import torch
    import h2lab
    torch.set_num_threads(1)
    model, path, task, seq, layer, wanted, check_ids, geometry = job
    obj = torch.load(path, map_location="cpu", weights_only=False)
    res = {}
    for head_index in (0, 1):
        hid = int(obj["original_head_ids"][head_index])
        unit = f"{model}.{task}_{seq}.L{layer}.h{hid}"
        q = obj["Q"][head_index].to(torch.float32)
        k = obj["K"][head_index].to(torch.float32)
        v = obj["V"][head_index].to(torch.float32)
        scale = float(obj["scale"])
        for wname, start, length in h2lab.window_spec(q.shape[0]):
            wid = f"{unit}.{wname}"
            if wid not in wanted:
                continue
            r32, masks = direct_terms(q, k, v, scale, start, length, torch.float32)
            r64, _ = direct_terms(q, k, v, scale, start, length, torch.float64, masks=masks)
            # does float64's own top-m selection differ from the float32 one?
            kh64 = k[:start].to(torch.float64)
            wa64 = torch.softmax(scale * (kh64 @ q[start].to(torch.float64)), dim=0)
            differs = [bool((h2lab.topk_mask(wa64, int(msk.sum())) != msk).any()) for msk in masks]
            item = dict(r32=r32, r64=r64, mask_f64_differs=differs)
            if wid in check_ids:
                import b2_mechanism
                from b0_sweep import load_geometry
                geom = load_geometry(geometry)[f"{model}.L{layer}.h{head_index}"]
                an = b2_mechanism.analyze(q, k, v, scale, start, length, geom)
                diff = 0.0
                for t in TAGS:
                    for mine, theirs in (("e", "gate_anchor_only"), ("ea", "cf_true_mass_anchor_mean"),
                                         ("eb", "cf_anchor_mass_true_mean")):
                        diff = max(diff, float(np.max(np.abs(r32[t][mine] - an["errors"][f"{t}.{theirs}"]))))
                    for mine, theirs in (("pi", "p_out_true"), ("ph", "p_out_hat")):
                        diff = max(diff, float(np.max(np.abs(r32[t][mine] - an["vectors"][f"{t}.{theirs}"]))))
                item["analyze_max_abs_diff"] = diff
            res[wid] = item
    return res


def cmd_direct(args):
    seqs = {int(s) for s in args.seqs.split(",")}
    os.makedirs(args.out_dir, exist_ok=True)
    check = set(args.check_ids.split(",")) if args.check_ids else set()
    if args.check_highlights:
        picks = pick_highlights(args.b2_root)
        check |= {p[2] for m in picks for p in picks[m]}
        print(json.dumps(dict(analyze_check_windows=sorted(check))), flush=True)
    for model in args.models.split(","):
        ids = [os.path.basename(f)[:-4] for f in sorted(glob.glob(f"{args.b2_root}/{model}/*.npz"))]
        wanted = set(ids)
        files = _capture_files(args.captures, model, seqs)
        if args.limit:
            files = files[: args.limit]
        jobs = [(model, p, t, s, l, wanted, check, args.geometry) for model, p, t, s, l in files]
        t0 = time.time()
        results = {}
        if args.workers > 1:
            import multiprocessing as mp
            with mp.get_context("fork").Pool(args.workers) as pool:
                for i, r in enumerate(pool.imap_unordered(_work, jobs, chunksize=1)):
                    results.update(r)
                    if (i + 1) % 40 == 0 or i + 1 == len(jobs):
                        print(json.dumps(dict(model=model, files_done=i + 1, files=len(jobs), windows=len(results),
                                              elapsed=round(time.time() - t0, 1))), flush=True)
        else:
            for i, job in enumerate(jobs):
                results.update(_work(job))
        order = [w for w in ids if w in results]
        missing = [w for w in ids if w not in results]
        arrays = {"window_ids": np.asarray(order)}
        for prec, fields in (("r32", DIRECT_FIELDS32), ("r64", DIRECT_FIELDS64)):
            for f in fields:
                arrays[f"{prec}.{f}"] = np.stack([np.stack([results[w][prec][t][f] for t in TAGS]) for w in order])
        arrays["mask_f64_differs"] = np.asarray([results[w]["mask_f64_differs"] for w in order])
        chk = [(w, results[w]["analyze_max_abs_diff"]) for w in order if "analyze_max_abs_diff" in results[w]]
        arrays["analyze_check_ids"] = np.asarray([c[0] for c in chk], dtype=str)
        arrays["analyze_check_max_abs_diff"] = np.asarray([c[1] for c in chk], dtype=float)
        path = os.path.join(args.out_dir, f"direct_{model}.npz")
        np.savez_compressed(path + ".tmp.npz", **arrays)
        os.replace(path + ".tmp.npz", path)
        print(json.dumps(dict(model=model, windows=len(order), missing=len(missing), analyze_checks=len(chk),
                              elapsed=round(time.time() - t0, 1), out=path)), flush=True)


# ----------------------------------------------------------------------------- highlighted windows
def pick_highlights(root, n_random=1, seed=20260925):
    """Windows for the detailed direct-vs-recovered table (stored data only, deterministic).

    Per model and window position: the window with most s<1e-3 rows at m=N/128 and `n_random`
    random windows; plus the two windows with most such rows over both models.
    Returns {model: [(why, window_index, window_id), ...]}.
    """
    rng = np.random.default_rng(seed)
    t = TAGS[0]
    per = {}
    allc = []
    for model in MODELS:
        fs = sorted(glob.glob(f"{root}/{model}/*.npz"))
        ids = [os.path.basename(f)[:-4] for f in fs]
        cnt = []
        for f in fs:
            z = np.load(f)
            with np.errstate(divide="ignore", invalid="ignore"):
                s = z[f"vec.{t}.p_out_hat"][1:] / z[f"vec.{t}.p_out_true"][1:]
            cnt.append(int(np.sum(s < TINY_S)))
        cnt = np.asarray(cnt)
        pos = np.asarray([w.rsplit(".", 1)[1] for w in ids])
        picks = []
        for p in ("quarter", "late"):
            idx = np.where(pos == p)[0]
            j = int(idx[np.argmax(cnt[idx])])
            picks.append((f"most tiny-s rows (1/128) among {p} windows", j, ids[j]))
            for j in rng.choice(idx, size=n_random, replace=False):
                picks.append((f"random {p} window", int(j), ids[int(j)]))
        per[model] = picks
        allc += [(int(c), model, j, ids[j]) for j, c in enumerate(cnt)]
    for c, model, j, wid in sorted(allc, key=lambda x: -x[0])[:2]:
        if wid not in [p[2] for p in per[model]]:
            per[model].append(("top-2 tiny-s window over both models", j, wid))
        else:
            per[model] = [(p[0] + "; top-2 over both models", p[1], p[2]) if p[2] == wid else p for p in per[model]]
    return per


# ----------------------------------------------------------------------------- report
def wmean(x, keep=None):
    """Table convention: mean over the rows of each window (optionally only `keep` rows), then over windows."""
    if keep is None:
        return float(np.mean(x.mean(axis=1)))
    num = np.where(keep, x, 0.0).sum(axis=1)
    cnt = keep.sum(axis=1)
    ok = cnt > 0
    return float(np.mean(num[ok] / cnt[ok]))


def rowstats(cos):
    cos = np.asarray(cos, float)
    return dict(rows=int(cos.size), median_cos=float(np.median(cos)), q10_cos=float(np.quantile(cos, .1)),
                q90_cos=float(np.quantile(cos, .9)), frac_cos_neg=float(np.mean(cos < 0)),
                frac_abs_cos_gt1=float(np.mean(np.abs(cos) > 1)))


def cos_direct(na, nb, ab):
    with np.errstate(divide="ignore", invalid="ignore"):
        return ab / (na * nb)


def build_report(root, direct_dir, protodir, n_highlight_random=1, seed=20260925):
    rep = dict(source=dict(b2_root=os.path.relpath(root), direct_dir=os.path.relpath(direct_dir) if direct_dir else None,
                           prototypes=os.path.relpath(protodir) if protodir else None),
               conventions=dict(
                   table_mean="mean over the 32 rows of a window (row 0 = anchor query, where a = b = 0), then mean over "
                              "windows; this is how tab:app_counterfactuals averages, so mean ||a|| is its Oracle Mass column",
                   rows="row-pooled statistics use rows 1..31 of every window (the anchor row 0 is excluded)",
                   tiny_s=f"rows with s = pi_hat/pi < {TINY_S:g} are not recovered (recovery divides by s)",
                   oracle_raises_error="row fraction with err(oracle) > err(zero-order)*(1+1e-6)+1e-9 (rows 1..31), as oracle_rows.py",
                   triangle="row fraction with e <= ||a|| + ||b|| + 1e-6 (rows 1..31)",
                   direct="a_i = pi(mu_hat - mu), b_i = (pi_hat - pi)(mu_hat - nu) recomputed from data/captures on CPU: "
                          "float32 exactly as b2_mechanism.analyze, and float64 with the float32 selection mask"),
               results={}, prototype_check={}, direct_check={}, highlight=[])
    ref_ab = json.load(open(os.path.join(protodir, "ab_angle.json"))) if protodir else {}
    ref_or = json.load(open(os.path.join(protodir, "oracle_rows.json"))) if protodir else {}
    picks_all = pick_highlights(root, n_highlight_random, seed)
    for model in MODELS:
        ids, st = load_stored(root, model)
        pos = np.asarray([w.rsplit(".", 1)[1] for w in ids])
        dz = None
        if direct_dir and os.path.exists(os.path.join(direct_dir, f"direct_{model}.npz")):
            dz = np.load(os.path.join(direct_dir, f"direct_{model}.npz"))
            assert list(dz["window_ids"]) == ids, "direct windows must match the stored B2 windows"
        tiny_count_128 = None
        for ti, t in enumerate(TAGS):
            d = st[t]
            key = f"{model}.{t}"
            # prototypes
            pa, po = proto_ab_angle(d), proto_oracle_rows(d)
            rep["prototype_check"][key] = dict(
                ab_angle=compare_proto(pa, ref_ab[key]) if key in ref_ab else None,
                oracle_rows=compare_proto(po, ref_or[key]) if key in ref_or else None,
                ab_angle_values=pa, oracle_rows_values=po)
            # recovery on all 32 rows
            r = recover(d["e"], d["ea"], d["eb"], d["pi"], d["ph"])
            W = d["e"].shape[0]
            rows = np.zeros_like(d["e"], dtype=bool); rows[:, 1:] = True
            finite = np.isfinite(r["s"]) & np.isfinite(r["cos"])
            tiny = rows & (r["s"] < TINY_S)
            good = rows & (r["s"] >= TINY_S) & finite
            if ti == 0:
                tiny_count_128 = tiny.sum(axis=1)
            abs_gt1 = rows & finite & (np.abs(r["cos"]) > 1)
            res = dict(model=model, budget=LABELS[ti], windows=W, rows=int(rows.sum()),
                       rows_nonfinite=int((rows & ~finite).sum()),
                       tiny_rows=int(tiny.sum()), tiny_frac=float(tiny.sum() / rows.sum()),
                       recovered_abs_cos_gt1=dict(all=int(abs_gt1.sum()), tiny=int((abs_gt1 & tiny).sum()),
                                                  s_ge_1e3=int((abs_gt1 & good).sum())),
                       recovered_nb2_negative=int((rows & (r["nb2"] < 0)).sum()))
            # table-convention means (32 rows incl. row 0)
            keep_good = (r["s"] >= TINY_S) & np.isfinite(r["nb"])
            keep_good[:, 0] = True
            tm = dict(e=wmean(d["e"]), a=wmean(d["ea"]), bprime=wmean(d["eb"]), b_recovered_all=wmean(r["nb"]),
                      b_recovered_excl_tiny=wmean(r["nb"], keep_good))
            tab = TABLE[model][t]
            tm["table_zero_order"], tm["table_oracle_mass"], tm["table_oracle_mean"] = tab
            tm["a_matches_table_4dp"] = bool(round(tm["a"], 4) == tab[1])
            tm["e_matches_table_4dp"] = bool(round(tm["e"], 4) == tab[0])
            tm["bprime_matches_table_4dp"] = bool(round(tm["bprime"], 4) == tab[2])
            # row-pooled (rows 1..31)
            pooled = dict(a_rows=float(d["ea"][:, 1:].mean()), b_rows_recovered_all=float(r["nb"][:, 1:].mean()),
                          b_rows_recovered_excl_tiny=float(r["nb"][good].mean()))
            cos_good = rowstats(r["cos"][good])
            worse_mass = rows & (d["ea"] > d["e"] * (1 + 1e-6) + 1e-9)
            worse_mean = rows & (d["eb"] > d["e"] * (1 + 1e-6) + 1e-9)
            tri = rows & (d["e"] <= d["ea"] + r["nb"] + 1e-6)
            res.update(table_means=tm, row_pooled_means=pooled, cos_recovered_s_ge_1e3=cos_good,
                       oracle_mass_raises_error=float(worse_mass.sum() / rows.sum()),
                       oracle_mean_raises_error=float(worse_mean.sum() / rows.sum()),
                       oracle_mass_raises_error_s_ge_1e3=float((worse_mass & good).sum() / good.sum()),
                       triangle_recovered=float(tri.sum() / rows.sum()),
                       triangle_recovered_s_ge_1e3=float((tri & good).sum() / good.sum()),
                       cancel_gt_half_s_ge_1e3=float(np.mean(d["e"][good] < 0.5 * np.maximum(d["ea"][good], r["nb"][good]))))
            if dz is not None:
                g = {f: dz[f"r64.{f}"][:, ti, :] for f in DIRECT_FIELDS64}
                h = {f: dz[f"r32.{f}"][:, ti, :] for f in DIRECT_FIELDS32}
                cd64, cd32 = cos_direct(g["na"], g["nb"], g["ab"]), cos_direct(h["na"], h["nb"], h["ab"])
                dfin = rows & np.isfinite(cd64) & (g["na"] > 0) & (g["nb"] > 0)
                # stored (GPU float32) vs direct CPU float32 / float64
                rel = lambda x, y: np.abs(x - y) / np.maximum(np.abs(y), 1e-12)  # noqa: E731
                st_vs32 = np.maximum.reduce([rel(d["e"], h["e"]), rel(d["ea"], h["ea"]), rel(d["eb"], h["eb"])])
                win_bad = np.max(st_vs32[:, 1:], axis=1) > 1e-3
                # recovered vs direct on s >= 1e-3 rows
                chk = {}
                for name, dd, cdir in (("f32", h, cd32), ("f64", g, cd64)):
                    dcos = np.abs(r["cos"] - cdir)
                    dnb = np.abs(r["nb"] - dd["nb"]) / np.maximum(dd["nb"], 1e-30)
                    both = (dcos <= TOL_COS) & (dnb <= TOL_NB_REL)
                    chk[name] = dict(rows=int(good.sum()),
                                     frac_cos_within=float(np.mean(dcos[good] <= TOL_COS)),
                                     frac_nb_within=float(np.mean(dnb[good] <= TOL_NB_REL)),
                                     frac_both_within=float(np.mean(both[good])),
                                     max_abs_dcos=float(np.nanmax(dcos[good])), max_rel_dnb=float(np.nanmax(dnb[good])),
                                     q999_abs_dcos=float(np.nanquantile(dcos[good], .999)),
                                     tiny_frac_both_within=float(np.mean(both[tiny])) if tiny.any() else None,
                                     tiny_max_abs_dcos=float(np.nanmax(dcos[tiny])) if tiny.any() else None)
                d3264c = np.abs(cd32 - cd64)
                d3264b = np.abs(h["nb"] - g["nb"]) / np.maximum(g["nb"], 1e-30)
                a_def_vs_stored = float(np.max(np.abs(g["na"] - d["ea"])[rows]))
                tiny_dir = dict(rows=int(tiny.sum()))
                if tiny.any():
                    tiny_dir.update(rowstats(cd64[tiny & dfin]))
                    tiny_dir.update(mean_nb_direct=float(g["nb"][tiny].mean()), mean_nb_recovered=float(r["nb"][tiny].mean()),
                                    mean_na=float(g["na"][tiny].mean()), median_s=float(np.median(r["s"][tiny])),
                                    triangle_direct=float(np.mean(g["e"][tiny] <= g["na"][tiny] + g["nb"][tiny] + 1e-6)))
                # direct aggregates (all rows) and hybrid (recovered where s >= 1e-3, direct where tiny)
                nb_h = np.where(tiny, g["nb"], r["nb"])
                cos_h = np.where(tiny, cd64, r["cos"])
                hyb_rows = rows & np.isfinite(cos_h)
                tm.update(b_direct64_all=wmean(g["nb"]), a_direct64_all=wmean(g["na"]), bprime_direct64_all=wmean(g["nbp"]),
                          b_hybrid_all=wmean(nb_h))
                tm["b_excl_vs_direct_all_rel"] = abs(tm["b_recovered_excl_tiny"] - tm["b_direct64_all"]) / tm["b_direct64_all"]
                res["cos_direct64_all_rows"] = rowstats(cd64[dfin])
                res["cos_hybrid_all_rows"] = rowstats(cos_h[hyb_rows])
                res["direct_rows_excluded_zero_norm"] = int((rows & ~dfin).sum())
                res["triangle_direct64"] = float(np.mean((g["e"] <= g["na"] + g["nb"] + 1e-6)[rows]))
                res["tiny_rows_direct64"] = tiny_dir
                rep["direct_check"][key] = dict(
                    windows=W, stored_vs_direct32_windows_maxrel_gt_1e3=int(win_bad.sum()),
                    stored_vs_direct32_median_maxrel=float(np.median(np.max(st_vs32[:, 1:], axis=1))),
                    mask_f64_differs_windows=int(dz["mask_f64_differs"][:, ti].sum()),
                    identity_resid_max_f32=float(np.max(h["resid"][rows])), identity_resid_max_f64=float(np.max(g["resid"][rows])),
                    a_def64_vs_stored_ea_max_abs=a_def_vs_stored,
                    recovered_vs_direct=chk,
                    f32_vs_f64_all_rows=dict(frac_cos_within=float(np.mean((d3264c <= TOL_COS)[dfin])),
                                             frac_nb_within=float(np.mean((d3264b <= TOL_NB_REL)[rows])),
                                             max_abs_dcos=float(np.nanmax(d3264c[dfin])), max_rel_dnb=float(np.nanmax(d3264b[rows]))))
                # where the recovery fails: by s bin, for the stored (GPU float32) inputs and for the
                # CPU float32 inputs of the direct run (separates the 1/s conditioning from GPU/CPU rounding)
                rc32 = recover(h["e"], h["ea"], h["eb"], h["pi"], h["ph"])
                ok_st = (np.abs(r["cos"] - cd64) <= TOL_COS) & (np.abs(r["nb"] - g["nb"]) / np.maximum(g["nb"], 1e-30) <= TOL_NB_REL)
                ok_c32 = (np.abs(rc32["cos"] - cd64) <= TOL_COS) & (np.abs(rc32["nb"] - g["nb"]) / np.maximum(g["nb"], 1e-30) <= TOL_NB_REL)
                sb = []
                for lo, hi in S_BINS:
                    sel = rows & (r["s"] >= lo) & (r["s"] < hi)
                    sel32 = rows & (rc32["s"] >= lo) & (rc32["s"] < hi)
                    sb.append(dict(s_lo=lo, s_hi=None if not np.isfinite(hi) else hi, rows=int(sel.sum()),
                                   share_of_rows=float(sel.sum() / rows.sum()),
                                   stored_both_within=float(np.mean(ok_st[sel])) if sel.any() else None,
                                   cpu32_both_within=float(np.mean(ok_c32[sel32])) if sel32.any() else None))
                good32 = rows & (rc32["s"] >= TINY_S)
                s_ge_1e2 = rows & (r["s"] >= 1e-2)
                rep["direct_check"][key]["recovery_by_s"] = dict(
                    bins=sb, stored_s_ge_1e2_both_within=float(np.mean(ok_st[s_ge_1e2])),
                    cpu32_inputs_s_ge_1e3_both_within=float(np.mean(ok_c32[good32])))
                # stored (GPU) vs CPU float32 errors in absolute terms (units of V_max)
                absd = np.maximum.reduce([np.abs(d["e"] - h["e"]), np.abs(d["ea"] - h["ea"]), np.abs(d["eb"] - h["eb"])])
                rep["direct_check"][key]["stored_vs_direct32_max_abs"] = float(np.max(absd[rows]))
                rep["direct_check"][key]["stored_vs_direct32_rows_maxrel_gt_1e3"] = int((rows & (st_vs32 > 1e-3)).sum())
                # oracle corrections that raise the error, from the direct float64 values
                res["oracle_mass_raises_error_direct64"] = float((rows & (g["ea"] > g["e"] * (1 + 1e-6) + 1e-9)).sum() / rows.sum())
                res["oracle_mean_raises_error_direct64"] = float((rows & (g["eb"] > g["e"] * (1 + 1e-6) + 1e-9)).sum() / rows.sum())
                res["row_pooled_direct64"] = dict(a=float(g["na"][:, 1:].mean()), b=float(g["nb"][:, 1:].mean()),
                                                  bprime=float(g["nbp"][:, 1:].mean()), e=float(g["e"][:, 1:].mean()))
                if ti == 0 and "analyze_check_ids" in dz.files:
                    rep["direct_check"][key]["analyze_equivalence"] = dict(
                        windows=[str(x) for x in dz["analyze_check_ids"]],
                        max_abs_diff=[float(x) for x in dz["analyze_check_max_abs_diff"]])
            rep["results"][key] = res
        # highlighted windows
        if dz is not None:
            for why, w, wid in picks_all[model]:
                assert ids[w] == wid
                row = dict(model=model, window=ids[w], why=why, tiny_rows_1_128=int(tiny_count_128[w]), budgets={})
                for ti, t in enumerate(TAGS):
                    d = st[t]
                    r = recover(d["e"][w], d["ea"][w], d["eb"][w], d["pi"][w], d["ph"][w])
                    g = {f: dz[f"r64.{f}"][w, ti, :] for f in DIRECT_FIELDS64}
                    hh = {f: dz[f"r32.{f}"][w, ti, :] for f in DIRECT_FIELDS32}
                    cd = cos_direct(g["na"], g["nb"], g["ab"])
                    cd32 = cos_direct(hh["na"], hh["nb"], hh["ab"])
                    sel = np.arange(32) >= 1
                    good = sel & (r["s"] >= TINY_S)
                    tiny = sel & (r["s"] < TINY_S)
                    dcos = np.abs(r["cos"] - cd32)
                    dnb = np.abs(r["nb"] - hh["nb"]) / np.maximum(hh["nb"], 1e-30)
                    row["budgets"][LABELS[ti]] = dict(
                        tiny_rows=int(tiny.sum()), good_rows=int(good.sum()),
                        max_abs_dcos_rec_vs_f32=float(np.max(dcos[good])) if good.any() else None,
                        max_rel_dnb_rec_vs_f32=float(np.max(dnb[good])) if good.any() else None,
                        frac_both_within=float(np.mean(((dcos <= TOL_COS) & (dnb <= TOL_NB_REL))[good])) if good.any() else None,
                        max_abs_dcos_f32_vs_f64=float(np.max(np.abs(cd32 - cd)[sel])),
                        stored_vs_f32_max_rel_e=float(np.max((np.abs(d["e"][w] - hh["e"]) / np.maximum(hh["e"], 1e-12))[sel])),
                        tiny_direct_cos=[round(float(x), 4) for x in cd[tiny]],
                        tiny_direct_nb=[round(float(x), 5) for x in g["nb"][tiny]],
                        tiny_recovered_cos=[round(float(x), 4) for x in r["cos"][tiny]],
                        tiny_recovered_nb=[round(float(x), 5) for x in r["nb"][tiny]])
                rep["highlight"].append(row)
    # acceptance summary
    acc = {}
    acc["ii_prototypes_reproduced"] = all(
        (v["ab_angle"] is None or v["ab_angle"]["max_abs_diff"] <= 1e-12) and
        (v["oracle_rows"] is None or v["oracle_rows"]["max_abs_diff"] <= 1e-12) for v in rep["prototype_check"].values())
    acc["iii_mean_a_equals_oracle_mass_4dp"] = all(v["table_means"]["a_matches_table_4dp"] for v in rep["results"].values())
    if rep["direct_check"]:
        acc["iv_direct_recovered_ge_99pct"] = all(v["recovered_vs_direct"]["f32"]["frac_both_within"] >= .99 and
                                                  v["recovered_vs_direct"]["f64"]["frac_both_within"] >= .99
                                                  for v in rep["direct_check"].values())
    acc["v_triangle_ge_99p5pct"] = all(v["triangle_recovered"] >= .995 for v in rep["results"].values())
    acc["vi_tiny_counts_reported"] = True
    rep["acceptance"] = acc
    if rep["direct_check"]:
        rep["verdict"] = dict(
            recovered_values_usable=bool(acc["iv_direct_recovered_ge_99pct"]),
            min_frac_both_within=min(min(v["recovered_vs_direct"]["f32"]["frac_both_within"],
                                         v["recovered_vs_direct"]["f64"]["frac_both_within"]) for v in rep["direct_check"].values()),
            numbers_for_s59="recovered (s>=1e-3)" if acc["iv_direct_recovered_ge_99pct"] else
                            "direct float64 values over all rows (recovery failed acceptance (iv))")
    return rep


def fmt(x, n=4):
    return "-" if x is None else f"{x:.{n}f}"


def markdown(rep):
    R = rep["results"]
    L = ["# S10: the two terms of Proposition 1 on the development split", "",
         "Conventions: " + "; ".join(f"**{k}**: {v}" for k, v in rep["conventions"].items()), ""]
    if rep.get("verdict"):
        vd = rep["verdict"]
        L += ["## Headline (direct float64 values, all rows 1..31; table-convention means)", "",
              f"Recovered values usable (acceptance iv): **{vd['recovered_values_usable']}** "
              f"(lowest share of s>=1e-3 rows within tolerance: {100 * vd['min_frac_both_within']:.2f}%, bar 99%). "
              f"Numbers for S59: {vd['numbers_for_s59']}.", "",
              "| model | m/N | mean a (= oracle mass) | mean b | mean b' (= oracle mean) | median cos | q10 | q90 | cos<0 | "
              "oracle mass raises error | oracle mean raises error | rows s<1e-3 |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for v in R.values():
            t, c = v["table_means"], v["cos_direct64_all_rows"]
            L.append(f"| {v['model']} | {v['budget']} | {t['a_direct64_all']:.4f} | {t['b_direct64_all']:.4f} | "
                     f"{t['bprime_direct64_all']:.4f} | {c['median_cos']:.3f} | {c['q10_cos']:.3f} | {c['q90_cos']:.3f} | "
                     f"{100 * c['frac_cos_neg']:.1f}% | {100 * v['oracle_mass_raises_error_direct64']:.1f}% | "
                     f"{100 * v['oracle_mean_raises_error_direct64']:.1f}% | {100 * v['tiny_frac']:.1f}% |")
        L += ["", "### Where the recovery fails: share of rows within tolerance by s = pi_hat/pi (rows 1..31)", "",
              "Stored = B2 values (GPU float32); CPU f32 = the same formulas applied to the float32 CPU recomputation. "
              "Both compared with the direct float64 terms.", "",
              "| model | m/N | " + " | ".join(f"s in [{b[0]:g},{b[1]:g}): rows (share) stored / CPU f32" for b in S_BINS) +
              " | stored, s>=1e-2 | CPU f32, s>=1e-3 | stored-vs-CPU max abs diff (V_max units) |",
              "|---|---|" + "---|" * (len(S_BINS) + 3)]
        for k, c in rep["direct_check"].items():
            v, rb = R[k], c["recovery_by_s"]
            cells = [f"{b['rows']} ({100 * b['share_of_rows']:.1f}%) {fmt(b['stored_both_within'] and 100 * b['stored_both_within'], 1)}% / "
                     f"{fmt(b['cpu32_both_within'] and 100 * b['cpu32_both_within'], 1)}%" for b in rb["bins"]]
            L.append(f"| {v['model']} | {v['budget']} | " + " | ".join(cells) +
                     f" | {100 * rb['stored_s_ge_1e2_both_within']:.2f}% | {100 * rb['cpu32_inputs_s_ge_1e3_both_within']:.2f}% | "
                     f"{c['stored_vs_direct32_max_abs']:.1e} |")
        L += [""]
    L += ["## Tiny-s rows and recovery failures (rows 1..31)", "",
         "| model | m/N | rows | s<1e-3 rows | share | recovered abs(cos)>1: all / tiny / s>=1e-3 | nb2<0 | non-finite |",
         "|---|---|---|---|---|---|---|---|"]
    for v in R.values():
        c = v["recovered_abs_cos_gt1"]
        L.append(f"| {v['model']} | {v['budget']} | {v['rows']} | {v['tiny_rows']} | {100 * v['tiny_frac']:.1f}% | "
                 f"{c['all']} / {c['tiny']} / {c['s_ge_1e3']} | {v['recovered_nb2_negative']} | {v['rows_nonfinite']} |")
    L += ["", "## Term sizes (table convention: window row means incl. row 0, then window mean)", "",
          "| model | m/N | zero-order e (tab) | mean a = oracle mass (tab) | mean b' = oracle mean (tab) | mean b, recovered all rows | "
          "mean b, s>=1e-3 rows | mean b, direct f64 all rows | mean b, hybrid | rel. diff excl. vs direct |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for v in R.values():
        t = v["table_means"]
        L.append(f"| {v['model']} | {v['budget']} | {t['e']:.4f} ({t['table_zero_order']:.4f}) | {t['a']:.4f} ({t['table_oracle_mass']:.4f}) | "
                 f"{t['bprime']:.4f} ({t['table_oracle_mean']:.4f}) | {t['b_recovered_all']:.4f} | {t['b_recovered_excl_tiny']:.4f} | "
                 f"{fmt(t.get('b_direct64_all'))} | {fmt(t.get('b_hybrid_all'))} | {fmt(t.get('b_excl_vs_direct_all_rel'), 3)} |")
    L += ["", "## Angle between a_i and b_i (row-pooled, rows 1..31)", "",
          "| model | m/N | set | rows | median cos | q10 | q90 | cos<0 | oracle mass raises error | oracle mean raises error | triangle |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for v in R.values():
        c = v["cos_recovered_s_ge_1e3"]
        L.append(f"| {v['model']} | {v['budget']} | recovered, s>=1e-3 | {c['rows']} | {c['median_cos']:.3f} | {c['q10_cos']:.3f} | "
                 f"{c['q90_cos']:.3f} | {100 * c['frac_cos_neg']:.1f}% | {100 * v['oracle_mass_raises_error']:.1f}% | "
                 f"{100 * v['oracle_mean_raises_error']:.1f}% | {100 * v['triangle_recovered']:.2f}% |")
        if "cos_direct64_all_rows" in v:
            c = v["cos_direct64_all_rows"]
            L.append(f"| | | direct f64, all rows | {c['rows']} | {c['median_cos']:.3f} | {c['q10_cos']:.3f} | {c['q90_cos']:.3f} | "
                     f"{100 * c['frac_cos_neg']:.1f}% | | | {100 * v['triangle_direct64']:.2f}% |")
            c = v["cos_hybrid_all_rows"]
            L.append(f"| | | hybrid (direct on tiny-s) | {c['rows']} | {c['median_cos']:.3f} | {c['q10_cos']:.3f} | {c['q90_cos']:.3f} | "
                     f"{100 * c['frac_cos_neg']:.1f}% | | | |")
    if rep["direct_check"]:
        L += ["", "## Direct verification (all development windows recomputed from data/captures)", "",
              "| model | m/N | windows stored-vs-f32 maxrel>1e-3 | f64 mask differs | identity resid max f32/f64 | "
              "rec vs f32: both within | rec vs f64: both within | max abs dcos (f32) | f32 vs f64 cos within | tiny rows: rec vs f64 both within |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for k, c in rep["direct_check"].items():
            v = R[k]
            L.append(f"| {v['model']} | {v['budget']} | {c['stored_vs_direct32_windows_maxrel_gt_1e3']} | {c['mask_f64_differs_windows']} | "
                     f"{c['identity_resid_max_f32']:.1e}/{c['identity_resid_max_f64']:.1e} | "
                     f"{100 * c['recovered_vs_direct']['f32']['frac_both_within']:.2f}% | {100 * c['recovered_vs_direct']['f64']['frac_both_within']:.2f}% | "
                     f"{c['recovered_vs_direct']['f32']['max_abs_dcos']:.2e} | {100 * c['f32_vs_f64_all_rows']['frac_cos_within']:.3f}% | "
                     f"{fmt(c['recovered_vs_direct']['f64']['tiny_frac_both_within'] and 100 * c['recovered_vs_direct']['f64']['tiny_frac_both_within'], 1)}% |")
        L += ["", "### Tiny-s rows computed directly (float64)", "",
              "| model | m/N | rows | median s | median cos | q10 | q90 | cos<0 | mean b direct | mean b recovered | mean a | triangle |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for v in R.values():
            t = v.get("tiny_rows_direct64")
            if t and t["rows"]:
                L.append(f"| {v['model']} | {v['budget']} | {t['rows']} | {t['median_s']:.1e} | {t['median_cos']:.3f} | {t['q10_cos']:.3f} | "
                         f"{t['q90_cos']:.3f} | {100 * t['frac_cos_neg']:.1f}% | {t['mean_nb_direct']:.4f} | {t['mean_nb_recovered']:.4f} | "
                         f"{t['mean_na']:.4f} | {100 * t['triangle_direct']:.2f}% |")
        L += ["", "### Highlighted windows (recovered vs direct float32 on s>=1e-3 rows; tiny-s rows listed)", "",
              "| model | window | why | m/N | tiny rows | max abs dcos | max rel d||b|| | both within | f32 vs f64 max dcos | "
              "tiny: direct cos | tiny: recovered cos | tiny: direct b | tiny: recovered b |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for h in rep["highlight"]:
            for lab, b in h["budgets"].items():
                short = lambda xs: ", ".join(str(x) for x in xs[:6]) + (" ..." if len(xs) > 6 else "")  # noqa: E731
                L.append(f"| {h['model']} | {h['window']} | {h['why']} | {lab} | {b['tiny_rows']} | {fmt(b['max_abs_dcos_rec_vs_f32'], 6)} | "
                         f"{fmt(b['max_rel_dnb_rec_vs_f32'], 6)} | {fmt(b['frac_both_within'], 3)} | {b['max_abs_dcos_f32_vs_f64']:.1e} | "
                         f"{short(b['tiny_direct_cos'])} | {short(b['tiny_recovered_cos'])} | {short(b['tiny_direct_nb'])} | {short(b['tiny_recovered_nb'])} |")
    L += ["", "## Prototype reproduction (review-2 ab_angle.json / oracle_rows.json)", "",
          "| key | ab_angle max abs diff (bitwise) | oracle_rows max abs diff (bitwise) |", "|---|---|---|"]
    def cell(c):
        return "-" if c is None else "%.1e (%s)" % (c["max_abs_diff"], c["bitwise_equal"])
    for k, v in rep["prototype_check"].items():
        L.append(f"| {k} | {cell(v['ab_angle'])} | {cell(v['oracle_rows'])} |")
    L += ["", "## Acceptance", ""] + [f"- {k}: {v}" for k, v in rep["acceptance"].items()]
    return "\n".join(L) + "\n"


def cmd_report(args):
    rep = build_report(args.b2_root, args.direct_dir, args.prototypes)
    with open(args.out, "w") as f:
        json.dump(rep, f, indent=1, default=float)
    md = markdown(rep)
    with open(os.path.splitext(args.out)[0] + ".md", "w") as f:
        f.write(md)
    print(md)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("direct")
    d.add_argument("--captures", required=True)
    d.add_argument("--b2-root", required=True)
    d.add_argument("--geometry", default="data/geometry_compact.npz")
    d.add_argument("--out-dir", required=True)
    d.add_argument("--models", default="llama,qwen")
    d.add_argument("--seqs", default="0,1,2,3")
    d.add_argument("--workers", type=int, default=8)
    d.add_argument("--limit", type=int)
    d.add_argument("--check-ids", default="", help="comma-separated window ids to also run b2_mechanism.analyze on")
    d.add_argument("--check-highlights", action="store_true",
                   help="also run b2_mechanism.analyze on the highlighted windows of the report")
    r = sub.add_parser("report")
    r.add_argument("--b2-root", required=True)
    r.add_argument("--direct-dir")
    r.add_argument("--prototypes", help="directory with ab_angle.json and oracle_rows.json")
    r.add_argument("--out", required=True)
    args = ap.parse_args()
    {"direct": cmd_direct, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
