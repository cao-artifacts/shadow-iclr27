"""set_overlap (round-1 plan step S26): overlap of the anchor exact sets of adjacent 32-query blocks and the
byte count of gathering their union once per group of G blocks.

Question. The fused kernel of Prop E gathers each block's exact set H_b (m keys of its history) from HBM.
Per query that is 2 B (d + d_v) m / 32 bytes (B = 2 bytes, bf16), i.e. 4N bytes at m = N/4 -- exactly the
nominal traffic of dense FlashAttention with 128-row query tiles, 2 B (d + d_v) N / 128. A kernel that
processes G adjacent blocks together could gather the union of their sets once. This module measures how
large that union is.

Selectors (the e2e gate of code/anchor/anchor_gate.py, block = 32, selection only):
  first  score = p_a, the softmax of the block's first query over the block history [0, s_b)
  max4   score = elementwise max of the softmaxes of block rows 0, 10, 21, 31 (0, floor(L/3), floor(2L/3), L-1)
  H_b = the m_b keys with the largest score (torch.sort, descending); the first row's p is exp(A - lse) and
  the other rows use torch.softmax, as in anchor_gate.gate_layer.
Budgets: fractional m_b = min(max(1, round(frac * s_b)), s_b) with frac in {1/16, 1/8, 1/4} (the gate's
  _m_for_frac, round half to even; N in "m = N/4" is the block's history length s_b); absolute
  m_b = min(M, s_b) with M in {256, 1024}.
Groups (G in {2, 4, 8, 16, 32} consecutive blocks b = 1..G with starts s_b = s_1 + 32 (b - 1)):
  quarter  s_1 = floor(N/4/32)*32 (the b0/b4 quarter window start); nested groups, same s_1 for every G
  half     s_1 = floor(N/2/32)*32
  preq     synthetic tasks (niah, vt, fwe): the last complete group before the question, i.e. the group ends
           at floor(question_start/32)*32 and s_1 = that end - 32G (question_start from data/wl/*/meta.json);
           LongBench: s_1 = N_item - 32(G + 1), i.e. the group ends 32 tokens before the end of the input.
Causal scope. The union counts only keys before the group start s_1: U_G = union_b (H_b n [0, s_1)). Keys that a
  later block of the group selects inside the group, [s_1, s_b), are part of the group's own K/V tile, which the
  kernel loads anyway for the in-group causal part; their share of the selections is reported as `ingroup`.

Statistics per (unit, position, selector, budget, G) -- a unit is one captured (model, task, seq, layer, head):
  rho       |U_G| / sum_b m_b                       (rho_G of the plan; = |U_G| / (G m) for an absolute m)
  rho_ns    |U_G minus S| / sum_b |H_b minus S|      S = sink positions 0-3
  union     |U_G|;  sum_m = sum_b m_b;  mean_m, mean_s (mean m_b and s_b over the group)
  ingroup   sum_b |H_b n [s_1, s_b)| / sum_b m_b
  jac       mean over adjacent pairs (b, b+1) of Jaccard(H_b n [0,s_1), H_b+1 n [0,s_1)); jac_ns without S;
            jac_full the same on the unrestricted sets H_b, H_b+1
  out_union mean over the 32G group rows i of the history mass outside U_G, with the history [0, s_1) and the
            row's own softmax normalised over it: sum_{j < s_1, j not in U_G} p_i(j)
  out_own   the same for the row's own block set: sum_{j < s_1, j not in H_b(i)} p_i(j)
  *_ns      the same with S removed and the softmax renormalised over [4, s_1)
  sink_mass mean over the group rows of sum_{j < 4} p_i(j) (history [0, s_1))
  tie_frac  share of the G blocks whose top-m boundary is an exact tie (score[m-1] == score[m])
  s1        the group start
Derived in the aggregation: per-query bytes of the union gather 2 B (d+d_v) |U| / (32 G), per-block gather
  2 B (d+d_v) mean_m / 32, dense (Br = 128) 2 B (d+d_v) mean_s / 128, with B = 2 and d = d_v = 128; MAC per
  query 256 |U| if the union were used as every row's exact set (256 mean_m for the per-block set).

Usage (source code/env.sh first):
  python3 code/round1/S26/set_overlap.py sweep --split dev --workers 2 --threads 8 --out <dir>
  python3 code/round1/S26/set_overlap.py aggregate --run <dir> --split dev --out <json>
  capsweep analyzer: --analyzer set_overlap=code/round1/S26/set_overlap.py:analyze --windows quarter
    (one row per unit; the scalars hold rho for every position/selector/budget/G; other windows are skipped)
Captures are read-only; everything is written under --out.
"""
from __future__ import annotations

import os

if __name__ == "__main__":  # thread caps before numpy/torch load their BLAS
    for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(_var, "8")
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import argparse
import hashlib
import json
import platform
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
if str(REPO / "code" / "anchor") not in sys.path:
    sys.path.insert(0, str(REPO / "code" / "anchor"))

import h2lab  # noqa: E402
import capsweep  # noqa: E402

BLOCK = 32
GS = (2, 4, 8, 16, 32)
MLEVELS = (("N/16", "frac", 1 / 16), ("N/8", "frac", 1 / 8), ("N/4", "frac", 1 / 4),
           ("256", "abs", 256), ("1024", "abs", 1024))
MODES = ("first", "max4")
MAX4_ROWS = (0, 10, 21, 31)
SINK = 4
POSITIONS = ("quarter", "half", "preq")
SYNTH_TASKS = ("niah", "vt", "fwe")
STATS = ("rho", "rho_ns", "union", "sum_m", "ingroup", "jac", "jac_ns", "jac_full",
         "out_union", "out_union_ns", "out_own", "out_own_ns", "mean_s", "mean_m", "tie_frac", "sink_mass", "s1")
SI = {s: i for i, s in enumerate(STATS)}
KEY_BYTES = 2 * (128 + 128)        # bf16 key + value of one history key (2 B (d + d_v))
PAIR_MAC = 2 * 128                  # QK + AV of one query-key pair
RUNS = {"llama": "fd_llama3b_16k", "qwen": "fd_qwen8b_16k"}


# ------------------------------------------------------------------ budgets and group layouts
def m_of(level, s):
    """Exact-set size of a block with history s (anchor_gate._m_for_frac for fractions)."""
    _, kind, val = level
    if kind == "frac":
        m = max(1, int(np.round(float(s) * float(val))))
    else:
        m = int(val)
    return min(m, int(s))


def question_starts(repo=REPO):
    out = {}
    for model, run in RUNS.items():
        for rec in json.load(open(os.path.join(str(repo), "data", "wl", run, "meta.json"))):
            out[(model, rec["seq_id"])] = int(rec["question_start"])
    return out


def layouts(n, task, qs, gs=GS, block=BLOCK):
    """{position: (kind, anchor)}; kind 'fixed' = s_1 fixed, blocks s_1 + 32 b; 'end' = groups end at anchor."""
    out = {"quarter": ("fixed", (n // 4 // block) * block), "half": ("fixed", (n // 2 // block) * block)}
    if task in SYNTH_TASKS:
        if qs is None:
            raise ValueError(f"question_start missing for synthetic task {task}")
        out["preq"] = ("end", (qs // block) * block)
    else:
        out["preq"] = ("end", n - block)          # s_1 = N - 32 (G + 1)
    return out


def block_starts(kind, anchor, gmax, block=BLOCK):
    if kind == "fixed":
        return [anchor + block * b for b in range(gmax)]
    return [anchor - block * (gmax - b) for b in range(gmax)]


def group_blocks(kind, anchor, G, gmax, block=BLOCK):
    """(block indices into block_starts, s_1) of the group of size G."""
    if kind == "fixed":
        return list(range(G)), anchor
    return list(range(gmax - G, gmax)), anchor - block * G


# ------------------------------------------------------------------ selectors
def selector_scores(q, k, scale, starts, rows=MAX4_ROWS):
    """Scores of `first` and `max4` for blocks starting at `starts` (history [0, s_b)), as in anchor_gate:
    the first row's p = exp(A - logsumexp(A)); the other rows torch.softmax; max4 = elementwise max.
    Returns (scores {mode: [nb, s_end]} with -1 on j >= s_b, valid [nb, s_end])."""
    dev = q.device
    st = torch.as_tensor(starts, dtype=torch.long, device=dev)
    nb, s_end = len(starts), int(st.max())
    valid = torch.arange(s_end, device=dev)[None, :] < st[:, None]
    ninf = float("-inf")
    kh = k[:s_end]
    p_all = []
    for a in rows:
        A = (q[st + a] @ kh.T) * scale                                         # [nb, s_end]
        A = A.masked_fill(~valid, ninf)
        if a == 0:
            p = (A - torch.logsumexp(A, dim=-1, keepdim=True)).exp()
        else:
            p = torch.softmax(A, dim=-1)
        p_all.append(p)
    first = p_all[0]
    max4 = first.clone()
    for a, p in zip(rows, p_all):
        if a == 0:
            continue
        max4 = torch.maximum(max4, p)
    neg = torch.full_like(first, -1.0)
    return {"first": torch.where(valid, first, neg), "max4": torch.where(valid, max4, neg)}, valid


def ranks_from_scores(score):
    """rank[b, j] = position of key j in block b's descending order (invalid keys, score -1, rank last)."""
    sorted_sc, order = torch.sort(score, dim=-1, descending=True)
    rank = torch.empty_like(order)
    rank.scatter_(-1, order, torch.arange(score.shape[-1], device=score.device).expand_as(order))
    return rank, sorted_sc


# ------------------------------------------------------------------ one unit
def unit_stats(q, k, scale, n, task, qs, gs=GS, mlevels=MLEVELS, block=BLOCK, sink=SINK):
    """All statistics of one captured head. Returns float64 array [pos, mode, mlevel, G, stat] (NaN where a
    group does not fit) and a dict of group starts. Set algebra in numpy bool arrays; masses in torch."""
    gmax = max(gs)
    nm, nl = len(MODES), len(mlevels)
    res = np.full((len(POSITIONS), nm, nl, len(gs), len(STATS)), np.nan)
    lay = layouts(n, task, qs, gs, block)
    s1_info = {}
    for pi, pos in enumerate(POSITIONS):
        kind, anchor = lay[pos]
        starts = block_starts(kind, anchor, gmax, block)
        fits = {G: _group_fits(kind, anchor, G, gmax, n, block) for G in gs}
        s1_info[pos] = {G: (group_blocks(kind, anchor, G, gmax, block)[1] if fits[G] else None) for G in gs}
        if not any(fits.values()):
            continue
        # blocks that exist (all 32 in practice): inside the sequence and with a non-empty history
        use = [i for i, s in enumerate(starts) if s >= block and s + block <= n]
        sub_starts = [starts[i] for i in use]
        scores, _ = selector_scores(q, k, scale, sub_starts)
        s_end = max(sub_starts)
        st_np = np.asarray(sub_starts, dtype=np.int64)
        m_tab = np.array([[m_of(lv, s) for s in sub_starts] for lv in mlevels], dtype=np.int64)   # [L, nb]
        member, ties = {}, {}
        for mi, mode in enumerate(MODES):
            r, ssc = ranks_from_scores(scores[mode])
            r = r.cpu().numpy()
            ssc = ssc.cpu().numpy()
            rows = np.arange(len(sub_starts))
            for li in range(nl):
                mt = m_tab[li]
                member[(mi, li)] = r < mt[:, None]                                  # [nb, s_end] bool
                a = ssc[rows, np.maximum(mt - 1, 0)]
                bnext = ssc[rows, np.minimum(mt, s_end - 1)]
                ties[(mi, li)] = (mt < st_np) & (a == bnext)
        combos = [(mi, li) for mi in range(nm) for li in range(nl)]
        C = len(combos)
        p_cache = None
        for gi, G in enumerate(gs):
            if not fits[G]:
                continue
            bidx, s1 = group_blocks(kind, anchor, G, gmax, block)
            loc = [use.index(b) for b in bidx]
            lo, hi = loc[0], loc[-1] + 1
            assert loc == list(range(lo, hi))
            rows_lo = starts[bidx[0]]                    # = s_1: the group rows are [s_1, s_1 + 32 G)
            if kind == "fixed":                          # same s_1 for every G: one softmax, sliced by rows
                if p_cache is None:
                    g_hi = max(g for g in gs if fits[g])
                    p_cache = _row_softmax(q[rows_lo: rows_lo + g_hi * block], k[:s1], scale)
                P = p_cache[: G * block]
            else:
                P = _row_softmax(q[rows_lo: rows_lo + G * block], k[:s1], scale)
            P_ns_den = P[:, sink:].sum(dim=1)                                   # non-sink history mass per row
            sink_mass = float(P[:, :sink].sum(dim=1).double().mean())
            X_u = np.zeros((s1, 2 * C), dtype=np.float32)                       # outside-union indicators
            X_o = np.zeros((G, s1, 2 * C), dtype=np.float32)                    # outside-own indicators
            gstarts = st_np[lo:hi].astype(np.float64)
            for c, (mi, li) in enumerate(combos):
                M = member[(mi, li)][lo:hi]                                      # [G, s_end]
                mg = m_tab[li][lo:hi]
                pre = M[:, :s1]
                U = np.logical_or.reduce(pre, axis=0)
                union = int(np.count_nonzero(U))
                union_ns = int(np.count_nonzero(U[sink:]))
                sum_m = int(mg.sum())
                in_grp = int(np.count_nonzero(M[:, s1:]))
                ns_den = int(np.count_nonzero(M[:, sink:]))
                size_pre = np.count_nonzero(pre, axis=1)
                size_pre_s = np.count_nonzero(pre[:, :sink], axis=1)
                inter = np.count_nonzero(pre[:-1] & pre[1:], axis=1)
                inter_s = np.count_nonzero(pre[:-1, :sink] & pre[1:, :sink], axis=1)
                inter_f = np.count_nonzero(M[:-1] & M[1:], axis=1)
                size_f = np.count_nonzero(M, axis=1)
                jac = _jac(inter, size_pre[:-1] + size_pre[1:] - inter)
                jac_ns = _jac(inter - inter_s, (size_pre - size_pre_s)[:-1] + (size_pre - size_pre_s)[1:]
                              - (inter - inter_s))
                jac_full = _jac(inter_f, size_f[:-1] + size_f[1:] - inter_f)
                X_u[:, c] = ~U
                X_u[sink:, C + c] = ~U[sink:]
                X_o[:, :, c] = ~pre
                X_o[:, sink:, C + c] = ~pre[:, sink:]
                v = res[pi, mi, li, gi]
                v[SI["rho"]] = union / sum_m
                v[SI["rho_ns"]] = union_ns / ns_den if ns_den > 0 else np.nan
                v[SI["union"]] = union
                v[SI["sum_m"]] = sum_m
                v[SI["ingroup"]] = in_grp / sum_m
                v[SI["jac"]], v[SI["jac_ns"]], v[SI["jac_full"]] = jac, jac_ns, jac_full
                v[SI["mean_s"]] = float(gstarts.mean())
                v[SI["mean_m"]] = float(mg.mean())
                v[SI["tie_frac"]] = float(ties[(mi, li)][lo:hi].mean())
                v[SI["sink_mass"]] = sink_mass
                v[SI["s1"]] = s1
            Xu = torch.from_numpy(X_u).to(P.dtype)
            Xo = torch.from_numpy(X_o).to(P.dtype)
            out_u = P @ Xu                                                       # [32G, 2C]
            out_o = torch.bmm(P.view(G, block, s1), Xo).reshape(G * block, 2 * C)
            out_u[:, C:] /= P_ns_den[:, None]
            out_o[:, C:] /= P_ns_den[:, None]
            mu = out_u.double().mean(dim=0).numpy()
            mo = out_o.double().mean(dim=0).numpy()
            for c, (mi, li) in enumerate(combos):
                v = res[pi, mi, li, gi]
                v[SI["out_union"]], v[SI["out_union_ns"]] = mu[c], mu[C + c]
                v[SI["out_own"]], v[SI["out_own_ns"]] = mo[c], mo[C + c]
        del p_cache
    return res, s1_info


def _jac(inter, uni):
    """Mean Jaccard over pairs with a non-empty union."""
    inter, uni = np.asarray(inter, dtype=np.float64), np.asarray(uni, dtype=np.float64)
    ok = uni > 0
    if inter.size == 0 or not ok.any():
        return float("nan")
    return float((inter[ok] / uni[ok]).mean())


def _group_fits(kind, anchor, G, gmax, n, block):
    bidx_starts = block_starts(kind, anchor, gmax, block)
    bidx, s1 = group_blocks(kind, anchor, G, gmax, block)
    starts = [bidx_starts[b] for b in bidx]
    return s1 >= block and all(s + block <= n for s in starts)


def _row_softmax(qr, kh, scale):
    return torch.softmax((qr @ kh.T) * scale, dim=-1)


# ------------------------------------------------------------------ capsweep analyzer
_QS = None


def analyze(ctx):
    """capsweep analyzer: one row per unit (triggered by the `quarter` window), scalars = rho per cell."""
    global _QS
    if ctx.window != "quarter":
        raise capsweep.SkipWindow("set_overlap runs once per unit, on the quarter window")
    if _QS is None:
        _QS = question_starts()
    n = int(ctx.q.shape[0])
    qs = _QS.get((ctx.model, f"{ctx.task}_{ctx.seq_index}"))
    res, s1 = unit_stats(ctx.q, ctx.k, ctx.scale, n, ctx.task, qs)
    scalars = {}
    for pi, pos in enumerate(POSITIONS):
        for mi, mode in enumerate(MODES):
            for li, lv in enumerate(MLEVELS):
                for gi, G in enumerate(GS):
                    val = res[pi, mi, li, gi, SI["rho"]]
                    if np.isfinite(val):
                        scalars[f"{pos}.{mode}.m{lv[0]}.G{G}.rho"] = float(val)
    return {"errors": {}, "scalars": scalars, "vectors": {}}


# ------------------------------------------------------------------ sweep driver
def _file_job(payload):
    f, threads, out_dir = payload
    torch.set_num_threads(threads)
    qs_all = _file_job.qs
    stem = os.path.basename(f["path"])[:-3]
    target = os.path.join(out_dir, f["model"], stem + ".npz")
    if os.path.exists(target):
        return target, 0.0, True
    t0 = time.time()
    arrs, metas = [], []
    for head_index in (0, 1):
        q, k, v, scale, meta = h2lab.load_capture(f["path"], head_index, "cpu", torch.float32)
        n = int(q.shape[0])
        qs = qs_all.get((f["model"], f"{f['task']}_{f['seq_index']}"))
        res, s1 = unit_stats(q, k, scale, n, f["task"], qs)
        arrs.append(res)
        metas.append(dict(head_index=head_index, head=meta["original_head_id"], n=n, question_start=qs,
                          unit=f"{f['model']}.{f['task']}_{f['seq_index']}.L{f['layer']}.h{meta['original_head_id']}",
                          s1={p: {str(G): v for G, v in d.items()} for p, d in s1.items()}))
        del q, k, v
    tmp = target + ".tmp.npz"
    np.savez_compressed(tmp, stats=np.stack(arrs).astype(np.float64),
                        meta=np.frombuffer(json.dumps(dict(file=f, heads=metas)).encode(), dtype=np.uint8))
    os.replace(tmp, target)
    return target, time.time() - t0, False


def _init_worker(qs, threads):
    torch.set_num_threads(threads)
    _file_job.qs = qs


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_sweep(args):
    t0 = time.time()
    seqs = set(capsweep.SPLITS[args.split])
    models = [m for m in args.models.split(",") if m]
    files = capsweep.list_capture_files(args.captures, models, seqs,
                                        set(args.tasks.split(",")) if args.tasks else None,
                                        set(int(x) for x in args.layers.split(",")) if args.layers else None)
    if args.limit_files:
        files = files[: args.limit_files]
    for m in models:
        os.makedirs(os.path.join(args.out, "shards", m), exist_ok=True)
    qs = question_starts()
    threads = max(1, args.threads // max(1, args.workers))
    payloads = [(f, threads, os.path.join(args.out, "shards")) for f in files]
    done, skipped, walls = 0, 0, []
    log = open(os.path.join(args.out, "progress.log"), "a")

    def note(res):
        nonlocal done, skipped
        target, wall, was_skipped = res
        done += 1
        skipped += int(was_skipped)
        if not was_skipped:
            walls.append(wall)
        if done % args.progress == 0 or done == len(payloads):
            log.write(json.dumps(dict(files_done=done, files_total=len(payloads), skipped=skipped,
                                      elapsed=round(time.time() - t0, 1))) + "\n")
            log.flush()

    if args.workers <= 1:
        _init_worker(qs, threads)
        for p in payloads:
            note(_file_job(p))
    else:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn"),
                                 initializer=_init_worker, initargs=(qs, threads)) as ex:
            for res in ex.map(_file_job, payloads, chunksize=1):
                note(res)
    log.close()
    code = {p.name: sha256_file(p) for p in (Path(__file__).resolve(), REPO / "code/anchor/h2lab.py",
                                                REPO / "code/anchor/capsweep.py")}
    info = dict(args=vars(args), files=len(files), skipped_existing=skipped, elapsed_s=round(time.time() - t0, 1),
                mean_file_wall_s=float(np.mean(walls)) if walls else None, threads=args.threads,
                workers=args.workers, torch=torch.__version__, numpy=np.__version__,
                python=platform.python_version(), code_sha256=code, gs=GS, mlevels=[lv[0] for lv in MLEVELS],
                modes=MODES, positions=POSITIONS, stats=STATS, max4_rows=MAX4_ROWS, sink=SINK)
    with open(os.path.join(args.out, f"run_info_{args.split}.json"), "w") as fh:
        json.dump(info, fh, indent=1, default=str)
    with open(os.path.join(args.out, f"DONE_{args.split}"), "w") as fh:
        fh.write(time.strftime("%Y-%m-%dT%H:%M:%S") + "\n")


# ------------------------------------------------------------------ aggregation
def save_units(path, stats, metas):
    """Consolidated per-unit array of one split (what the aggregation reads; shards stay in scratch)."""
    tmp = str(path) + ".tmp.npz"
    np.savez_compressed(tmp, stats=stats, meta=np.frombuffer(json.dumps(dict(
        units=metas, positions=POSITIONS, modes=MODES, mlevels=[lv[0] for lv in MLEVELS], gs=GS,
        stats=STATS)).encode(), dtype=np.uint8))
    os.replace(tmp, str(path))


def load_units(path):
    z = np.load(str(path))
    meta = json.loads(bytes(z["meta"]).decode())
    assert tuple(meta["stats"]) == STATS and tuple(meta["gs"]) == GS
    return z["stats"], meta["units"]


def load_run(run_dir, split):
    """Stack all unit arrays of a split: (stats [U, pos, mode, lvl, G, stat], unit metadata list)."""
    seqs = set(capsweep.SPLITS[split])
    arrs, metas = [], []
    for model in ("llama", "qwen"):
        d = os.path.join(run_dir, "shards", model)
        if not os.path.isdir(d):
            continue
        for name in sorted(os.listdir(d)):
            if not name.endswith(".npz") or name.endswith(".tmp.npz"):
                continue
            z = np.load(os.path.join(d, name))
            meta = json.loads(bytes(z["meta"]).decode())
            f = meta["file"]
            if f["seq_index"] not in seqs:
                continue
            for h, hm in enumerate(meta["heads"]):
                arrs.append(z["stats"][h])
                metas.append(dict(model=model, task=f["task"], seq_index=f["seq_index"], layer=f["layer"],
                                  head=hm["head"], unit=hm["unit"], n=hm["n"],
                                  cluster=f"{f['task']}:{f['seq_index']}"))
    return np.stack(arrs), metas


def _q(x, qs):
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return [None] * len(qs)
    return [float(v) for v in np.quantile(x, qs)]


def summarize(x):
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return dict(n=0)
    q25, q50, q75 = np.quantile(x, [.25, .5, .75])
    return dict(n=int(x.size), median=float(q50), q25=float(q25), q75=float(q75), iqr=float(q75 - q25),
                mean=float(x.mean()), p10=float(np.quantile(x, .1)), p90=float(np.quantile(x, .9)),
                min=float(x.min()), max=float(x.max()))


def derived(stats):
    """Per-window byte and MAC quantities from the stats array (last axis = STATS); returns dict of arrays."""
    G = np.array(GS, dtype=np.float64)
    shape = [1] * (stats.ndim - 1)
    shape[-1] = len(GS)
    Gb = G.reshape(shape)
    union, mean_m, mean_s = stats[..., SI["union"]], stats[..., SI["mean_m"]], stats[..., SI["mean_s"]]
    b_union = KEY_BYTES * union / (BLOCK * Gb)
    b_block = KEY_BYTES * mean_m / BLOCK
    b_dense = KEY_BYTES * mean_s / 128.0
    return dict(bytes_union_pq=b_union, bytes_block_pq=b_block, bytes_dense_pq=b_dense,
                union_over_dense_bytes=b_union / b_dense, block_over_dense_bytes=b_block / b_dense,
                union_over_block_bytes=b_union / b_block,
                mac_union_pq=PAIR_MAC * union, mac_block_pq=PAIR_MAC * mean_m,
                union_exact_mac_factor=union / mean_m, union_exact_mac_over_dense=union / mean_s)


def summarize_short(x):
    d = summarize(x)
    return {k: d[k] for k in ("n", "median", "q25", "q75", "iqr", "mean") if k in d}


def aggregate(args):
    import capagg
    if args.units:
        stats, metas = load_units(args.units)
    else:
        stats, metas = load_run(args.run, args.split)
        if args.units_out:
            save_units(args.units_out, stats, metas)
    der = derived(stats)
    models = sorted({m["model"] for m in metas})
    out = dict(step="S26", split=args.split, source=str(args.units or args.run), units={}, definitions=dict(
        positions=POSITIONS, modes=MODES, mlevels=[lv[0] for lv in MLEVELS], gs=GS, sink_positions=list(range(SINK)),
        max4_rows=MAX4_ROWS, key_bytes=KEY_BYTES, pair_mac=PAIR_MAC, block=BLOCK,
        rho="|U_G| / sum_b m_b, U_G = union_b (H_b n [0, s_1))",
        bytes_union_pq="2 B (d+d_v) |U_G| / (32 G), B = 2, d = d_v = 128",
        bytes_dense_pq="2 B (d+d_v) mean_b(s_b) / 128", bytes_block_pq="2 B (d+d_v) mean_b(m_b) / 32"),
        cells={}, pooled={}, headline={}, per_task={})
    keys = list(STATS) + list(der)

    for model in models:
        sel_m = np.array([m["model"] == model for m in metas])
        out["units"][model] = int(sel_m.sum())
        per_model = {name: (stats[sel_m][..., SI[name]] if name in SI else der[name][sel_m]) for name in keys}
        for pi, pos in enumerate(POSITIONS + ("pooled",)):
            for mi, mode in enumerate(MODES):
                for li, lv in enumerate(MLEVELS):
                    for gi, G in enumerate(GS):
                        cell = {}
                        for name in keys:
                            arr = per_model[name]                   # [U, pos, mode, lvl, G]
                            if pos == "pooled":
                                x = arr[:, :, mi, li, gi].reshape(-1)
                            else:
                                x = arr[:, pi, mi, li, gi]
                            cell[name] = summarize_short(x)
                        out["cells"][f"{model}|{pos}|{mode}|m{lv[0]}|G{G}"] = cell
    # cluster-bootstrap means (b4 convention) of rho for every pooled cell, and headline cells by position
    rho_all = stats[..., SI["rho"]]                                      # [U, pos, mode, lvl, G]
    for model in models:
        idx = [i for i, m in enumerate(metas) if m["model"] == model]
        clusters = sorted({metas[i]["cluster"] for i in idx})
        members = {c: [i for i in idx if metas[i]["cluster"] == c] for c in clusters}
        for mi, mode in enumerate(MODES):
            for li, lv in enumerate(MLEVELS):
                for gi, G in enumerate(GS):
                    for pi, pos in enumerate(POSITIONS + ("pooled",)):
                        per = {}
                        for c, rows in members.items():
                            x = rho_all[rows, :, mi, li, gi] if pos == "pooled" else rho_all[rows, pi, mi, li, gi]
                            x = x[np.isfinite(x)]
                            if x.size:
                                per[c] = float(np.mean(x))
                        cb = capagg.cluster_bootstrap(per)
                        out["pooled"][f"{model}|{pos}|{mode}|m{lv[0]}|G{G}|rho_cluster_mean"] = cb
    # per task medians of rho at m = N/4 (heterogeneity)
    li4 = [lv[0] for lv in MLEVELS].index("N/4")
    for model in models:
        for task in sorted({m["task"] for m in metas}):
            sel = np.array([m["model"] == model and m["task"] == task for m in metas])
            for mi, mode in enumerate(MODES):
                for gi, G in enumerate(GS):
                    x = stats[sel][:, :, mi, li4, gi, SI["rho"]].reshape(-1)
                    out["per_task"][f"{model}|{task}|{mode}|mN/4|G{G}"] = summarize(x)
    # decision (pre-registered in protocol_frozen.json): m = N/4, max4, pooled positions, per model medians
    dec = {}
    for model in models:
        c = {G: out["cells"][f"{model}|pooled|max4|mN/4|G{G}"]["rho"]["median"] for G in GS}
        by_pos = {pos: {G: out["cells"][f"{model}|{pos}|max4|mN/4|G{G}"]["rho"]["median"] for G in GS}
                  for pos in POSITIONS}
        dec[model] = dict(rho_median_by_G=c, rho_median_by_position=by_pos)
    rho4 = [dec[m]["rho_median_by_G"][4] for m in models]
    low = {m: [G for G in GS if G <= 8 and dec[m]["rho_median_by_G"][G] <= .5] for m in models}
    if all(r >= .9 for r in rho4):
        branch = "rho4_ge_.9"
    elif all(low[m] for m in models):
        branch = "some_G_le_8_with_rho_le_.5"
    else:
        branch = "in_between"
    out["decision"] = dict(rule="m = N/4, selector max4, positions pooled; per-model median over windows; "
                                "rho_4 >= .9 in both models -> union gather cannot lower traffic; "
                                "otherwise some G <= 8 with median rho_G <= .5 in both models -> multi-block row; "
                                "else report only (per-block gather default)",
                           per_model=dec, rho4=dict(zip(models, rho4)), G_le_8_with_rho_le_half=low, branch=branch)
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=1, sort_keys=False)
    md = os.path.splitext(args.out)[0] + ".md"
    write_md(out, md)
    print(json.dumps(dict(written=[args.out, md], units=out["units"], branch=branch, rho4=out["decision"]["rho4"])))


def _f(x, nd=3):
    return "-" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def _miqr(cell, nd=3):
    if not cell or cell.get("n", 0) == 0:
        return "-"
    return f"{_f(cell['median'], nd)} [{_f(cell['q25'], nd)}, {_f(cell['q75'], nd)}]"


def write_md(out, path):
    models = sorted(out["units"])
    L = [f"# S26 set_overlap: adjacent-block exact-set overlap and union-gather bytes ({out['split']} split)", "",
         f"Units (captured model x task x seq x layer x head): " + ", ".join(f"{m} {out['units'][m]}" for m in models)
         + f". Windows per cell = units x positions (pooled) or units (one position). Source: `{out['source']}`.",
         "", "Entries are median [q25, q75] over windows. rho = |U_G| / sum_b m_b with U_G = union of the G blocks' "
         "exact sets restricted to the history before the group start s_1; ingroup = share of the selections that "
         "fall inside the group, [s_1, s_b); bytes are per query with bf16 K+V (512 B per key); dense = FlashAttention "
         "with 128-row tiles; MAC factor = |U_G| / mean m_b (cost of using the union as every row's exact set, "
         "relative to the per-block set); out_union / out_own = history mass (softmax over [0, s_1)) outside the "
         "union / outside the row's own block set; _ns = sink positions 0-3 removed.", ""]
    for model in models:
        for mode in MODES:
            L += [f"## {model}, {mode}, m = N/4, positions pooled", "",
                  "| G | rho | rho_ns | jac (adjacent) | jac_ns | ingroup | union bytes / dense | MAC factor | out_union | out_own | out_union_ns | out_own_ns |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
            for G in GS:
                c = out["cells"][f"{model}|pooled|{mode}|mN/4|G{G}"]
                L.append(f"| {G} | {_miqr(c['rho'])} | {_miqr(c['rho_ns'])} | {_miqr(c['jac'])} | {_miqr(c['jac_ns'])} | "
                         f"{_miqr(c['ingroup'])} | {_miqr(c['union_over_dense_bytes'])} | {_miqr(c['union_exact_mac_factor'], 2)} | "
                         f"{_miqr(c['out_union'], 4)} | {_miqr(c['out_own'], 4)} | {_miqr(c['out_union_ns'], 4)} | {_miqr(c['out_own_ns'], 4)} |")
            L.append("")
    for mode in MODES:
        L += [f"## rho by budget ({mode}, positions pooled)", "",
              "| model | m | " + " | ".join(f"G={G}" for G in GS) + " | union bytes / dense, G=4 | per-block bytes / dense |",
              "|---|---|" + "---|" * len(GS) + "---|---|"]
        for model in models:
            for lv in MLEVELS:
                cells = [out["cells"][f"{model}|pooled|{mode}|m{lv[0]}|G{G}"] for G in GS]
                c4 = out["cells"][f"{model}|pooled|{mode}|m{lv[0]}|G4"]
                L.append(f"| {model} | {lv[0]} | " + " | ".join(_miqr(c["rho"]) for c in cells)
                         + f" | {_miqr(c4['union_over_dense_bytes'])} | {_miqr(c4['block_over_dense_bytes'])} |")
        L.append("")
    L += ["## rho by position (max4, m = N/4)", "",
          "| model | position | " + " | ".join(f"G={G}" for G in GS) + " |", "|---|---|" + "---|" * len(GS)]
    for model in models:
        for pos in POSITIONS:
            L.append(f"| {model} | {pos} | " + " | ".join(
                _miqr(out["cells"][f"{model}|{pos}|max4|mN/4|G{G}"]["rho"]) for G in GS) + " |")
    L.append("")
    L += ["## Cluster-bootstrap means of rho (max4, m = N/4, positions pooled; b4 convention)", "",
          "| model | " + " | ".join(f"G={G}" for G in GS) + " |", "|---|" + "---|" * len(GS)]
    for model in models:
        row = []
        for G in GS:
            cb = out["pooled"][f"{model}|pooled|max4|mN/4|G{G}|rho_cluster_mean"]
            ci = cb.get("ci95")
            row.append(f"{_f(cb['estimate'])} [{_f(ci[0])}, {_f(ci[1])}]" if ci else _f(cb["estimate"]))
        L.append(f"| {model} | " + " | ".join(row) + " |")
    L.append("")
    d = out["decision"]
    L += ["## Decision (pre-registered rule, see protocol_frozen.json)", "", f"Rule: {d['rule']}.", "",
          "| model | " + " | ".join(f"median rho_{G}" for G in GS) + " |", "|---|" + "---|" * len(GS)]
    for model in models:
        L.append(f"| {model} | " + " | ".join(_f(d["per_model"][model]["rho_median_by_G"][G]) for G in GS) + " |")
    L += ["", f"Branch: **{d['branch']}**; G <= 8 with median rho <= .5: {d['G_le_8_with_rho_le_half']}.", ""]
    with open(path, "w") as fh:
        fh.write("\n".join(L))


def recheck(args):
    """Recompute a random sample of units from the captures and compare with a consolidated units npz."""
    torch.set_num_threads(args.threads)
    stats, metas = load_units(args.units)
    rng = np.random.default_rng(args.seed)
    pick = sorted(rng.choice(len(metas), size=min(args.sample, len(metas)), replace=False).tolist())
    qs_all = question_starts()
    set_keys = [SI[k] for k in ("rho", "rho_ns", "union", "sum_m", "ingroup", "jac", "jac_ns", "jac_full",
                                "mean_s", "mean_m", "tie_frac", "s1")]
    mass_keys = [SI[k] for k in ("out_union", "out_union_ns", "out_own", "out_own_ns", "sink_mass")]
    worst_set, worst_mass, rows = 0.0, 0.0, []
    for i in pick:
        m = metas[i]
        path = os.path.join(str(capsweep.DEFAULT_CAPTURES), m["model"], f"{m['task']}_{m['seq_index']}.L{m['layer']}.pt")
        obj_heads = torch.load(path, map_location="cpu", weights_only=False)["original_head_ids"]
        head_index = [int(h) for h in obj_heads].index(int(m["head"]))
        q, k, v, scale, meta = h2lab.load_capture(path, head_index, "cpu", torch.float32)
        res, _ = unit_stats(q, k, scale, int(q.shape[0]), m["task"], qs_all.get((m["model"], f"{m['task']}_{m['seq_index']}")))
        ref = stats[i]
        same_nan = bool((np.isfinite(res) == np.isfinite(ref)).all())
        ds = float(np.nanmax(np.abs(res[..., set_keys] - ref[..., set_keys])))
        dm = float(np.nanmax(np.abs(res[..., mass_keys] - ref[..., mass_keys])))
        worst_set, worst_mass = max(worst_set, ds), max(worst_mass, dm)
        rows.append(dict(unit=m["unit"], same_nan=same_nan, max_set_diff=ds, max_mass_diff=dm))
    ok = all(r["same_nan"] for r in rows) and worst_set <= args.tol_set and worst_mass <= args.tol_mass
    rep = dict(units=len(rows), max_set_diff=worst_set, max_mass_diff=worst_mass, tol_set=args.tol_set,
               tol_mass=args.tol_mass, ok=ok, rows=rows)
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(rep, fh, indent=1)
    print(json.dumps({k: rep[k] for k in ("units", "max_set_diff", "max_mass_diff", "ok")}))
    return 0 if ok else 1


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd = argv.pop(0) if argv and not argv[0].startswith("-") else "sweep"
    ap = argparse.ArgumentParser(prog=f"set_overlap.py {cmd}")
    if cmd == "sweep":
        ap.add_argument("--captures", default=str(capsweep.DEFAULT_CAPTURES))
        ap.add_argument("--models", default="llama,qwen")
        ap.add_argument("--split", default="dev", choices=("dev", "test", "all"))
        ap.add_argument("--tasks", default="")
        ap.add_argument("--layers", default="")
        ap.add_argument("--threads", type=int, default=8)
        ap.add_argument("--workers", type=int, default=1)
        ap.add_argument("--limit-files", type=int, default=0)
        ap.add_argument("--progress", type=int, default=20)
        ap.add_argument("--out", required=True)
        args = ap.parse_args(argv)
        os.makedirs(args.out, exist_ok=True)
        torch.set_num_threads(args.threads)
        run_sweep(args)
    elif cmd == "aggregate":
        ap.add_argument("--run", default="")
        ap.add_argument("--units", default="", help="consolidated units npz (instead of --run shards)")
        ap.add_argument("--units-out", default="", help="write the consolidated units npz here")
        ap.add_argument("--split", default="dev", choices=("dev", "test", "all"))
        ap.add_argument("--out", required=True)
        args = ap.parse_args(argv)
        aggregate(args)
    elif cmd == "recheck":
        ap.add_argument("--units", required=True)
        ap.add_argument("--sample", type=int, default=6)
        ap.add_argument("--seed", type=int, default=20260926)
        ap.add_argument("--threads", type=int, default=1)
        ap.add_argument("--tol-set", type=float, default=0.0)
        ap.add_argument("--tol-mass", type=float, default=1e-6)
        ap.add_argument("--out", default="")
        args = ap.parse_args(argv)
        raise SystemExit(recheck(args))
    else:
        raise SystemExit(f"unknown command {cmd!r} (sweep | aggregate | recheck)")


if __name__ == "__main__":
    main()
