"""CPU tests of the S57 baseline arms of anchor_gate_r3b / fd_anchor_run_r3b (round-1 plan step S57).

Run (from the repository root, after `source code/env.sh`):
    OMP_NUM_THREADS=4 python3 code/round1/S57/tests_s57_baselines.py [--quick | --hook] [--json OUT.json]
--quick skips the d=128 / N >= 2600 cases, the N=16384 cost and feasibility section; --hook is a lighter subset for
code/round1/repro_hooks/S57.sh (golden on four shapes, the reference comparison on two shapes, costs, S47 agreement,
single-layer causality; no model-level test).

Sections
  A  golden: every r2 / S15 / S73 arm through anchor_gate_r3b equals the frozen S73 version of anchor_gate_r3
     (code/round1/S57/frozen_r3_s73/, sha256 d7cad7b1...): torch.equal outputs, every r3 stats key identical, the new keys
     are exactly the S57 keys; units through fd_anchor_run_r3b + anchor_gate_r3b equal units through the frozen r3
     runner + gate on tiny Llama / Qwen3 (every r3 unit and per_layer field, timing excluded)
  B  new arms vs an independent per-(head, block) float64 loop reference written from the r3b docstring
     (fp32 relative error per row <= 1e-5); the ResKV-style entries of the reference are evaluated with
     b6_baselines.reskv_logits / combine_multi (S47's code)
  C  agreement with S47's operator-level implementation (code/anchor/b6_baselines.py) on synthetic windows: QuoKA-style
     (b) rows n_a in {1, 4} with drop / zero-order, MomentKV-style m1u with a1 / a4 / qb4, from S47's functions
     (outputs, rel <= 1e-5) and from b6_baselines.analyze (per-row L2/Vmax errors)
  D  cost_pairs = closed form: r3 ledger + budget_map.pairs_terms (S72) terms, exactly (float ==), over many (N, offset,
     gate_tail, selector, remainder) configurations; whole-prefill cost_frac at N = 16384 (quoka vs fixed_mean_1/4@a4
     +0.049%, S72)
  E  unit tests of the specification (S72 11.2, 11.4, 11.5): a one-query block has representative row q_0; dot scoring
     with n_a = 1 is anchor-1 (outputs torch.equal); cosine scoring with equal key norms is anchor-1; MomentKV-style
     exact for |O| = 1 and for equal logits inside O; ResKV-style with one key per cluster and the gate off is exact
  F  causality: single-layer perturbation matrix (S15 method) for the new arms, both ResKV-style regimes (refit, frozen);
     model-level prefix test on tiny Llama / Qwen3 (logits and every layer's K/V at positions <= b0+p torch.equal for
     the causal arms)
  G  runner: arm grammar, file names, apply_config reset, run_unit fields, main() with --prereg, resume
  H  N = 16384 (not --quick): one layer, Hq = 2, d = 128, every new arm: cost_frac = closed form, time, peak RSS
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import resource
import sys
import tempfile
import time
from fractions import Fraction

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
ANCHOR = os.path.join(REPO, "code", "anchor")
FROZEN = os.path.join(HERE, "frozen_r3_s73")
for _p in (os.path.join(REPO, "code", "round1", "S72"), os.path.join(REPO, "code", "tools"),
           os.path.join(REPO, "code", "main_campaign", "code"), ANCHOR):
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)

import anchor_gate_r3b as g                    # noqa: E402  (module under test)
import fd_anchor_run_r3b as R                  # noqa: E402
import tests_anchor_gate_r3 as T15             # noqa: E402  (S15 arm lists)
import tests_fd_anchor_run_r3 as F15           # noqa: E402  (S15 tiny models)
import b6_baselines as bb                      # noqa: E402  (S47 operator-level implementation)
import budget_map as bm                        # noqa: E402  (S72 cost terms)
import capsweep                                # noqa: E402


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


g3 = _load("anchor_gate_r3_s73", os.path.join(FROZEN, "anchor_gate_r3.py"))
R3 = _load("fd_anchor_run_r3_s73", os.path.join(FROZEN, "fd_anchor_run_r3.py"))
S57_KEYS = {"s57_version", "sel_rows", "remainder_family", "quoka", "cluster", "entry_weight_mean", "s57_cost_note"}
S57_UNIT_KEYS = {"s57_version", "sel_rows", "quoka_rows", "quoka_rows_hist", "remainder_token", "cluster",
                 "entry_weight_mean", "causality", "cost_note"}
A4 = [0, 10, 21, 31]
PREV4 = [0, -1, -11, -22]

RESULTS = []
TABLES = {}
HOOK = False


def check(name, cond, extra=""):
    RESULTS.append(dict(name=name, passed=bool(cond), detail=str(extra)))
    print(("PASS " if cond else "FAIL ") + name + ((" | " + str(extra)) if extra else ""), flush=True)
    return bool(cond)


# pristine CONFIGs captured at import: run_unit / apply_config mutate the module CONFIG (the last unit's arm would
# otherwise leak into later gate_layer calls, e.g. block_offset or sel_rows)
PRISTINE = {m.__name__: {k_: (list(v_) if isinstance(v_, list) else v_) for k_, v_ in m.CONFIG.items()} for m in (g, g3)}


def cfg_of(mod, **kw):
    c = dict(PRISTINE[mod.__name__])
    c.update(block=32, selector="fixed", level=1 / 4, remainder="mean", anchors=[0],
             log_reference=False, head_chunk=None, elem_budget=4.0e7, predictor=None, report_rows=None)
    c.update(kw)
    return c


def run_gate(mod, q, k, v, scale, **kw):
    return mod.gate_layer(q, k, v, scale, cfg_of(mod, **kw))


def rnd(seed, Hq, N, d, amp=1.0):
    gen = torch.Generator().manual_seed(seed)
    return tuple(torch.randn(Hq, N, d, generator=gen) * a for a in (amp, amp, 1.0))


def row_rel(o, ref):
    """max over rows of ||o - ref|| / ||ref|| (float64)."""
    o, ref = o.double(), ref.double()
    return float(((o - ref).norm(dim=-1) / ref.norm(dim=-1).clamp_min(1e-12)).max())


# ============================================================================ grid and reference
def ref_grid(N, block, offset, gate_tail):
    L0 = min(offset + block, N)
    rows = [(0, L0, "dense")]
    s = offset + block
    if N >= offset + block:
        while s + block <= N:
            rows.append((s, block, "gated"))
            s += block
        if s < N:
            rows.append((s, N - s, "gated" if gate_tail else "dense"))
    return rows


def ref_fit(K, r, iters):
    """Lloyd k-means from the docstring: initial centres K[floor((c + 1/2) s / r)], full squared distances, ties to the
    lowest index, empty cluster keeps its centre.  Returns (assign of the last iteration, centres)."""
    s = K.shape[0]
    C = K[[int(math.floor((c + 0.5) * s / r)) for c in range(r)]].clone()
    a = None
    for _ in range(iters):
        dist = ((K[:, None, :] - C[None, :, :]) ** 2).sum(-1)
        a = dist.argmin(dim=1)
        for c in range(r):
            mem = a == c
            if bool(mem.any()):
                C[c] = K[mem].mean(0)
    return a, C


def ref_gate_s57(q, k, v, scale, block=32, selector="fixed", level=0.25, remainder="mean", anchors=(0,),
                 sel_rows="anchors", quoka_rows=4, quoka_score="cos", cluster_r=16, cluster_gate=True,
                 cluster_fit=2048, cluster_iters=4, block_offset=0, gate_tail=False, center="full",
                 dtype=torch.float64, kmeans_dtype=None, **_ignored):
    """Per-(head, block) loop of anchor_gate_r3b written from its docstring (shares no intermediate with gate_layer).
    Returns (out [Hq,N,d] in dtype, cost_pairs)."""
    offset = block_offset
    kdt = kmeans_dtype or dtype
    q, k, v = q.to(dtype), k.to(dtype), v.to(dtype)
    Hq, N, d = q.shape
    out = torch.zeros(Hq, N, d, dtype=dtype)
    cost = 0.0
    F = offset + block * max(1, (cluster_fit - offset) // block)
    first = offset + block
    for h in range(Hq):
        fits = {}

        def fit_at(s_):
            if s_ not in fits:
                fits[s_] = ref_fit(k[h, :s_].to(kdt), cluster_r, cluster_iters)
            return fits[s_]

        for s, L, kind in ref_grid(N, block, offset, gate_tail):
            if kind == "dense":
                S = (q[h, s:s + L] @ k[h, :s + L].T) * scale
                S = S.masked_fill(torch.arange(s + L)[None, :] > (torch.arange(L)[:, None] + s), float("-inf"))
                out[h, s:s + L] = torch.softmax(S, dim=-1) @ v[h, :s + L]
                cost += L * s + L * (L + 1) / 2.0
                continue
            qb, kb, vb = q[h, s:s + L], k[h, s:s + L], v[h, s:s + L]
            kh, vh = k[h, :s], v[h, :s]
            qa = qb[0]
            sa = scale * (kh @ qa)
            pa = torch.softmax(sa, dim=0)
            lse = torch.logsumexp(sa, dim=0)
            kbar = pa @ kh
            # ---- selector
            if sel_rows == "quoka":
                n_q = min(quoka_rows, L)
                mq = qb.mean(0)
                cos = [float(qb[t] @ mq / (qb[t].norm() * mq.norm())) for t in range(L)]
                reps = [0] + sorted(range(1, L), key=lambda t: (cos[t], t))[:n_q - 1]
                if quoka_score == "cos":
                    kn = kh / kh.norm(dim=1, keepdim=True)
                    score = torch.stack([kn @ (qb[t] / qb[t].norm()) for t in reps]).amax(0)
                else:
                    score = torch.stack([scale * (kh @ qb[t]) for t in reps]).amax(0)
                nrows = n_q
            else:
                eff = [int(a) for a in anchors if int(a) < L] or [0]
                eff = eff if all(s + a >= 0 for a in eff if a < 0) else [0]
                nrows = len(set(eff) | {0})
                score = torch.stack([pa if a == 0 else torch.softmax(scale * (kh @ q[h, s + a]), dim=0)
                                     for a in eff]).amax(0)
            m = min(max(1, round(level * s)), s) if selector == "fixed" else min(int(level), s)
            order = torch.argsort(score, descending=True, stable=True)
            Hidx, Oidx = order[:m], order[m:]
            # ---- cost
            summary = (d + 1) / (2.0 * d) if remainder == "mean" else 0.0
            cost += s * (nrows + summary) + L * m + L * (L + 1) / 2.0
            if sel_rows == "quoka":
                cost += (2 * L + 1) / 2.0 + L / 2.0 + nrows / 2.0
            if remainder == "m1u":
                new = s if s == first else block
                cost += (new + m) * d / 2.0 + d / 2.0 + L * (d + 1) / 2.0
            if remainder == "rk":
                cost += (cluster_iters * cluster_r * s / 2.0 if s <= F else block * cluster_r / 2.0) + L * cluster_r
            # ---- remainder statistics
            if remainder == "mean":
                po = torch.zeros(s, dtype=dtype)
                po[Oidx] = pa[Oidx]
                T = float(po.sum()) if m < s else 0.0
                mu = (po @ vh) / T if T > 0 else torch.zeros(d, dtype=dtype)
                kc = ((po @ kh) / T if T >= g.CENTER_T_MIN else kbar) if center == "remainder" else kbar
            elif remainder == "m1u":
                nO = s - m
                if nO > 0:
                    KO, VO = kh[Oidx], vh[Oidx]
                    kbu, vbu = KO.mean(0), VO.mean(0)
                    St = (VO - vbu).T @ (KO - kbu)                     # [dv,d]
            elif remainder == "rk":
                if s <= F:
                    a_s, _ = fit_at(s)
                    assign = a_s
                else:
                    aF, CF = fit_at(F)
                    rest = k[h, F:s].to(kdt)
                    near = ((rest[:, None, :] - CF[None]) ** 2).sum(-1).argmin(dim=1)
                    assign = torch.cat([aF, near])
                aO = assign[Oidx]
                r = cluster_r
                counts = torch.zeros(r, dtype=torch.long)
                Cc = torch.zeros(r, d, dtype=dtype)
                Vc = torch.zeros(r, d, dtype=dtype)
                for c in range(r):
                    mem = Oidx[aO == c]
                    counts[c] = int(mem.numel())
                    if mem.numel():
                        Cc[c] = kh[mem].mean(0)
                        Vc[c] = vh[mem].mean(0)
            # ---- rows
            lH_all = scale * (qb @ kh[Hidx].T)                                # [L,m]
            for i in range(L):
                lg = torch.cat([lH_all[i], scale * (kb[:i + 1] @ qb[i])])
                vl = torch.cat([vh[Hidx], vb[:i + 1]])
                if remainder == "rk":
                    M = lg.max()
                    E = torch.exp(lg - M)
                    num, Z = (E @ vl)[None, :], E.sum()[None]
                    extra = bb.reskv_logits(qb[i:i + 1], scale, Cc, counts, Z, cluster_gate)
                    out[h, s + i] = bb.combine_multi(M[None], num, Z, extra, Vc)[0]
                    continue
                if remainder == "mean" and T > 0:
                    lg = torch.cat([lg, (lse + math.log(T) + scale * ((qb[i] - qa) @ kc)).view(1)])
                    vl = torch.cat([vl, mu.view(1, d)])
                if remainder == "m1u" and s - m > 0:
                    lg = torch.cat([lg, (math.log(s - m) + scale * (qb[i] @ kbu)).view(1)])
                    vl = torch.cat([vl, (vbu + scale * (St @ qb[i]) / (s - m)).view(1, d)])
                out[h, s + i] = torch.softmax(lg, dim=0) @ vl
    return out, cost


def closed_form_s57(N, d, block=32, selector="fixed", level=0.25, remainder="mean", anchors=(0,), sel_rows="anchors",
                    quoka_rows=4, cluster_r=16, cluster_fit=2048, cluster_iters=4, block_offset=0, gate_tail=False,
                    **_ignored):
    """Key-pair ledger per head from code/tools/cost_ledger (via budget_map.pairs_terms of S72), as Fraction:
    dense blocks L s + L(L+1)/2; gated blocks = pairs_terms(method, s, m, n_a, Lb = L) with method quoka_style /
    ours / momentkv_prefix / reskv_prefix; momentkv_prefix with new = s for the first gated block of an offset grid;
    reskv_prefix with the fit (iters r s / 2) instead of the new-key assignment for s <= F."""
    offset = block_offset
    F = offset + block * max(1, (cluster_fit - offset) // block)
    first = offset + block
    c = Fraction(0)
    for s, L, kind in ref_grid(N, block, offset, gate_tail):
        if kind == "dense":
            c += Fraction(L * s) + Fraction(L * (L + 1), 2)
            continue
        m = min(max(1, round(level * s)), s) if selector == "fixed" else min(int(level), s)
        if sel_rows == "quoka":
            n_a = min(quoka_rows, L)
        else:
            eff = [int(a) for a in anchors if int(a) < L] or [0]
            eff = eff if all(s + a >= 0 for a in eff if a < 0) else [0]
            n_a = len(set(eff) | {0})
        kw = dict(n_a=n_a, d=d, dv=d, Lb=L)
        if remainder in ("mean", "drop"):
            t = bm.pairs_terms("quoka_style" if sel_rows == "quoka" else "ours", s, m, remainder=remainder, **kw)
        elif remainder == "m1u":
            t = bm.pairs_terms("momentkv_prefix", s, m, **kw)
            new = s if s == first else block                  # keys added since the previous gated block
            t["moment_maintenance"] = Fraction((new + m) * d * d, 2 * d)   # = budget_map's (L + m) when new = L
        else:
            t = bm.pairs_terms("reskv_prefix", s, m, r=cluster_r, n_fit_amortized=(s if s <= F else 0), **kw)
            t["centroid_fit_amortized"] = Fraction(cluster_iters * cluster_r * s * d, 2 * d) if s <= F else Fraction(0)
            t["new_key_assignment"] = Fraction(0) if s <= F else Fraction(block * cluster_r * d, 2 * d)
        if sel_rows == "quoka" and remainder not in ("mean", "drop"):
            extra = bm.pairs_terms("quoka_style", s, m, remainder="drop", **kw)
            for key in ("rep_query_subselection", "key_normalization_amortized", "rep_query_normalization"):
                t[key] = extra[key]
        c += sum(t.values())
    return c


# ============================================================================ A  golden
GOLD_ARMS = {}
GOLD_ARMS.update({"e2e_r2 " + n: kw for n, kw in T15.E2E_R2_ARMS.items()})
GOLD_ARMS.update({"S15 C " + n: kw for n, kw in T15.C_ARMS})
GOLD_ARMS.update({"S15 causal " + n: kw for n, kw in T15.CAUSAL.items()})
GOLD_ARMS.update({"S15 look-ahead " + n: kw for n, kw in T15.LOOKAHEAD.items()})
GOLD_ARMS["pred(real features)"] = dict(selector="pred", level=0.03, predictor=T15.PRED_REAL)
GOLD_ARMS["tail_drop 0.2 @a4"] = dict(selector="tail", level=0.2, remainder="drop", anchors=A4)
GOLD_ARMS.update({
    "S73 o5 @a4": dict(anchors=A4, block_offset=5),
    "S73 o13 gt @prev4": dict(anchors=PREV4, block_offset=13, gate_tail=True),
    "S73 gt [0] drop": dict(remainder="drop", gate_tail=True),
    "S73 dsum @a4": dict(anchors=A4, tail_sum="direct"),
    "S73 dsum ctr @a4": dict(anchors=A4, tail_sum="direct", center="remainder"),
    "S73 o7 gt prog4 dsum": dict(anchors=A4, progressive=True, block_offset=7, gate_tail=True, tail_sum="direct"),
    "S73 tail@prev4 0.2 o3 gt": dict(selector="tail", level=0.2, anchors=PREV4, block_offset=3, gate_tail=True),
    "S73 fixed_abs 12 o9 gt": dict(selector="fixed_abs", level=12, block_offset=9, gate_tail=True),
})
S57_DEFAULTS = dict(sel_rows="anchors", quoka_rows=4, quoka_score="cos", cluster_r=16, cluster_gate=True,
                    cluster_fit=2048, cluster_iters=4)


def golden_cases(quick):
    cases = [(4, 200, 16, 1.2, 1), (4, 250, 16, 1.0, 2), (2, 31, 16, 1.0, 3), (2, 65, 16, 1.0, 4),
             (4, 520, 16, 1.0, 5), (2, 1000, 32, 0.7, 6)]
    if HOOK:
        cases = cases[:4]
    if not quick:
        cases.append((2, 4096, 128, 0.12, 7))
    return cases


def section_a(quick, golden_out=None):
    n_cfg, bad = 0, []
    manifest = []
    for Hq, N, d, amp, seed in golden_cases(quick):
        q, k, v = rnd(5700 + seed, Hq, N, d, amp)
        sc = d ** -0.5
        for name, kw in GOLD_ARMS.items():
            if kw.get("block", 32) == 8 and N < 16:
                continue
            common = dict(log_reference=True, report_rows=(max(0, N - 40), N), deliver_dtype=torch.bfloat16)
            o1, s1 = run_gate(g3, q, k, v, sc, **kw, **common)
            o2, s2 = run_gate(g, q, k, v, sc, **kw, **common)
            o3, s3 = run_gate(g, q, k, v, sc, **kw, **common, **S57_DEFAULTS)
            dk = [x for x in s1 if s1[x] != s2.get(x, object()) or s1[x] != s3.get(x, object())]
            newk = set(s2) - set(s1)
            ok = torch.equal(o1, o2) and torch.equal(o1, o3) and not dk and newk == S57_KEYS
            n_cfg += 1
            if not ok:
                bad.append(f"{name} N={N}: equal={torch.equal(o1, o2)}/{torch.equal(o1, o3)} diff_keys={dk} new={newk}")
            if golden_out is not None:
                manifest.append(dict(arm=name, Hq=Hq, N=N, d=d, seed=5700 + seed, amp=amp,
                                     out_sha256=__import__("hashlib").sha256(o1.numpy().tobytes()).hexdigest(),
                                     cost_pairs=s1["cost_pairs"], cost_frac=s1["cost_frac"]))
    check("A golden gate_layer: frozen r3 (S73 version) vs r3b with S57 defaults (implicit and explicit): torch.equal "
          "outputs, every r3 stats key identical, new keys = the 7 S57 keys", not bad,
          f"{n_cfg} (arm, shape) configs; " + "; ".join(bad[:5]))
    TABLES["golden_gate_configs"] = n_cfg
    if golden_out is not None:
        with open(golden_out, "w") as f:
            json.dump(dict(source="code/round1/S57/frozen_r3_s73/anchor_gate_r3.py",
                           source_sha256=__import__("hashlib").sha256(
                               open(os.path.join(FROZEN, "anchor_gate_r3.py"), "rb").read()).hexdigest(),
                           torch=torch.__version__, threads=torch.get_num_threads(),
                           note="sha256 of the float32 output bytes of the frozen S73 gate (golden before S57); "
                                "bitwise values can depend on the BLAS thread count",
                           configs=manifest), f, indent=1)
    return n_cfg


GOLD_UNIT_ARMS = (list(F15.E2E_R2_ARMS) + list(F15.NEW_ARMS)
                  + ["fixed_mean_1/4@prev4@o13@gt", "fixed_mean_1/4_ctr_dsum@a4", "fixed_abs_drop_8@prog4",
                     "tail_mean_0.2@prev4", "fixed_drop_1/4@a4@o5"])


def section_a_units():
    tok = F15.TinyTok()
    ids = F15.prompt_ids()
    mrow = dict(seq_id="niah_0", workload="niah", answer=1234567, model="tiny", question_start=120)
    n, bad = 0, []
    for fam in ("llama", "qwen3"):
        m1 = F15.tiny_model(fam)
        m2 = F15.tiny_model(fam)
        for arm in GOLD_UNIT_ARMS:
            F15.use_gate(g3, m1)
            a = R3.run_unit(m1, tok, ids, mrow, arm, g3)
            F15.use_gate(g, m2)
            b = R.run_unit(m2, tok, ids, mrow, arm, g)
            diff = [x for x in a if x not in ("timing", "per_layer") and a[x] != b.get(x, object())]
            pl = []
            for la, lb in zip(a["per_layer"], b["per_layer"]):
                pl += [x for x in la if la[x] != lb.get(x, object())]
                if set(lb) - set(la) != S57_KEYS:
                    pl.append("new per_layer keys " + str(sorted(set(lb) - set(la))))
            newu = set(b) - set(a)
            ok = not diff and not pl and len(a["per_layer"]) == len(b["per_layer"]) and newu == S57_UNIT_KEYS
            n += 1
            if not ok:
                bad.append(f"{fam} {arm}: diff={diff} per_layer={sorted(set(pl))} new={newu}")
    check("A golden units: frozen r3 runner+gate vs r3b runner+gate on tiny Llama/Qwen3: every r3 unit field and "
          "per_layer field identical (timing excluded); new keys only the S57 keys", not bad,
          f"{n} (model, arm) units; " + "; ".join(bad[:4]))
    TABLES["golden_units"] = n


# ============================================================================ B  reference
NEW_CFGS = {
    "quoka mean": dict(sel_rows="quoka"),
    "quoka drop": dict(sel_rows="quoka", remainder="drop"),
    "quoka mean 1/16": dict(sel_rows="quoka", level=1 / 16),
    "quoka n_a=1 mean": dict(sel_rows="quoka", quoka_rows=1),
    "quoka n_a=8 drop 1/8": dict(sel_rows="quoka", quoka_rows=8, remainder="drop", level=1 / 8),
    "quoka dot mean": dict(sel_rows="quoka", quoka_score="dot"),
    "quoka ctr": dict(sel_rows="quoka", center="remainder"),
    "quoka dsum": dict(sel_rows="quoka", tail_sum="direct"),
    "quoka fixed_abs 20": dict(sel_rows="quoka", selector="fixed_abs", level=20),
    "quoka block 8": dict(sel_rows="quoka", block=8),
    "quoka o5 gt": dict(sel_rows="quoka", block_offset=5, gate_tail=True),
    "m1u [0]": dict(remainder="m1u"),
    "m1u a4": dict(remainder="m1u", anchors=A4),
    "m1u prev4 1/16": dict(remainder="m1u", anchors=PREV4, level=1 / 16),
    "m1u quoka": dict(remainder="m1u", sel_rows="quoka"),
    "m1u fixed_abs 30": dict(remainder="m1u", selector="fixed_abs", level=30),
    "m1u o7 gt a4": dict(remainder="m1u", anchors=A4, block_offset=7, gate_tail=True),
    "m1u block 8": dict(remainder="m1u", block=8),
    "rk16 a4 fit96": dict(remainder="rk", anchors=A4, cluster_fit=96),
    "rk16off a4 fit96": dict(remainder="rk", anchors=A4, cluster_fit=96, cluster_gate=False),
    "rk4 [0] fit200": dict(remainder="rk", cluster_r=4, cluster_fit=200),
    "rk4off prev4 fit64": dict(remainder="rk", cluster_r=4, anchors=PREV4, cluster_fit=64, cluster_gate=False),
    "rk16off quoka fit128": dict(remainder="rk", sel_rows="quoka", cluster_fit=128, cluster_gate=False),
    "rk16 fixed_abs 40 fit96": dict(remainder="rk", selector="fixed_abs", level=40, cluster_fit=96),
    "rk16off o13 gt a4 fit100": dict(remainder="rk", anchors=A4, cluster_fit=100, cluster_gate=False,
                                     block_offset=13, gate_tail=True),
    "rk8 default fit (all refit)": dict(remainder="rk", cluster_r=8, anchors=A4),
    "rk16off 1/16 fit96": dict(remainder="rk", level=1 / 16, cluster_fit=96, cluster_gate=False),
}


def section_b(quick):
    shapes = [(2, 200, 16, 1.2, 1), (2, 250, 16, 1.0, 2), (2, 300, 16, 1.5, 3), (1, 520, 32, 1.0, 4)]
    if HOOK:
        shapes = shapes[:2]
    if not quick and not HOOK:
        shapes += [(1, 2600, 32, 0.8, 5), (1, 1024, 128, 0.15, 6)]
    table, worst, n, bad = {}, 0.0, 0, []
    for Hq, N, d, amp, seed in shapes:
        q, k, v = rnd(5800 + seed, Hq, N, d, amp)
        sc = d ** -0.5
        for name, kw in NEW_CFGS.items():
            if N >= 1024 and name.startswith("quoka n_a=8"):
                continue
            o, st = run_gate(g, q, k, v, sc, **kw)
            ref, cref = ref_gate_s57(q, k, v, sc, **kw)
            e = row_rel(o, ref)
            cf = float(closed_form_s57(N, d, **kw)) * Hq
            ok = e <= 1e-5 and st["cost_pairs"] == cref == cf
            if not ok and kw.get("remainder") == "rk":
                # k-means assignments can flip between the float32 gate and the float64 reference at near-ties:
                # rerun the reference with float32 k-means (the representation's precision) and report both
                ref2, _ = ref_gate_s57(q, k, v, sc, kmeans_dtype=torch.float32, **kw)
                e2 = row_rel(o, ref2)
                table[f"{name} N={N} d={d} (f32 k-means ref)"] = e2
                ok = e2 <= 1e-5 and st["cost_pairs"] == cref == cf
            table[f"{name} N={N} d={d}"] = e
            worst = max(worst, e)
            n += 1
            if not ok:
                bad.append(f"{name} N={N}: rel={e:.2e} cost {st['cost_pairs']} ref {cref} closed {cf}")
    check("B new arms vs float64 loop reference: max per-row relative error <= 1e-5, cost_pairs == reference == closed "
          "form", not bad, f"{n} (arm, shape) configs, worst {worst:.2e}; " + "; ".join(bad[:4]))
    TABLES["reference_rel_err"] = table
    TABLES["reference_worst"] = worst


# ============================================================================ C  S47 agreement
def s47_outputs(q, k, v, scale, start, frac):
    """S47's formulas (b6_baselines functions and the analyze lines) on one window -> {key: output [32,d]}."""
    ctx = capsweep.Ctx(q, k, v, scale, start, 32, None, "syn", dict(model="syn"))
    Dn = ctx.dense()
    qw, kh, vh, lh, lc, vc = (Dn[x] for x in ("qw", "kh", "vh", "lh", "lc", "vc"))
    N, L = Dn["nh"], 32
    m = max(1, int(round(frac * N)))
    t0 = bb._Tilt(qw[0], kh, qw, scale)
    orders = {"a1": torch.argsort(t0.w, descending=True, stable=True)}
    score4 = t0.w.clone()
    for pos in bb.ANCHORS4[1:]:
        score4 = torch.maximum(score4, torch.softmax(lh[pos], dim=0))
    orders["a4"] = torch.argsort(score4, descending=True, stable=True)
    kn = kh / torch.linalg.norm(kh, dim=1, keepdim=True).clamp_min(1e-30)
    for name, n_a in (("qb1", 1), ("qb4", 4)):
        reps = bb.quoka_reps(qw, n_a, False)
        orders[name] = torch.argsort(bb.quoka_score(qw, kh, lh, reps, "cos", kn), descending=True, stable=True)
    kmean_all, vmean_all = kh.mean(dim=0), vh.mean(dim=0)
    kcu, vcu = kh - kmean_all, vh - vmean_all
    res = {}
    for s_, order in orders.items():
        H, O = order[:m], order[m:]
        lg = torch.cat([lh[:, H], lc], dim=1)
        M = lg.max(dim=1).values
        E = torch.exp(lg - M[:, None])
        num = E @ torch.cat([vh[H], vc])
        Z = E.sum(dim=1)
        res[f"{s_}.drop"] = bb.combine(M, num, Z)
        w = t0.w.double()
        T = float(w[O].sum())
        mu = ((t0.w[:, None] * vh).double()[O].sum(0) / T).to(q.dtype)
        res[f"{s_}.zo"] = bb.combine(M, num, Z, t0.lse + math.log(T) + t0.c_full, mu[None, :].expand(L, -1))
        nO = N - m
        Uk, Uv = kcu[O].sum(0).double(), vcu[O].sum(0).double()
        UA = (kcu[O].T @ vcu[O]).double()
        kbu = kmean_all + (Uk / nO).to(q.dtype)
        vbu = vmean_all + (Uv / nO).to(q.dtype)
        Ckv = (UA / nO - torch.outer(Uk / nO, Uv / nO)).to(q.dtype)
        res[f"{s_}.m1u"] = bb.combine(M, num, Z, math.log(nO) + scale * (qw @ kbu), vbu[None, :] + scale * (qw @ Ckv))
    return res, ctx


GATE_OF = {"a1": dict(), "a4": dict(anchors=A4), "qb1": dict(sel_rows="quoka", quoka_rows=1),
           "qb4": dict(sel_rows="quoka", quoka_rows=4)}
REM_OF = {"drop": dict(remainder="drop"), "zo": dict(remainder="mean"), "m1u": dict(remainder="m1u")}


def section_c(quick):
    cases = [(288, 16, 1.2, 1, 1 / 4), (512, 32, 1.0, 2, 1 / 4), (512, 32, 1.0, 3, 1 / 16), (1024, 64, 0.5, 4, 1 / 4)]
    if HOOK:
        cases = cases[:2]
    if not quick and not HOOK:
        cases.append((2048, 128, 0.15, 5, 1 / 4))
    out_tab, bad_o, bad_e, n = {}, [], [], 0
    worst_o = worst_e = 0.0
    for start, d, amp, seed, frac in cases:
        gen = torch.Generator().manual_seed(5900 + seed)
        n_tok = start + 32
        base = torch.randn(n_tok, d, generator=gen)
        k = base * torch.linspace(2.0, 0.3, d) * amp
        q = (0.6 * torch.randn(n_tok, d, generator=gen) + 0.5 * k.mean(0)) * amp
        v = torch.randn(n_tok, d, generator=gen)
        sc = d ** -0.5
        s47, ctx = s47_outputs(q, k, v, sc, start, frac)
        tag = f"f{frac:.6f}"
        an = bb.analyze(ctx, fracs=[frac])
        for key, o_ref in s47.items():
            sel, rem = key.split(".")
            o, _ = run_gate(g, q[None], k[None], v[None], sc, level=frac, **GATE_OF[sel], **REM_OF[rem])
            og = o[0, start:start + 32]
            e = row_rel(og, o_ref)
            err_g = ctx.err(og)
            err_s = an["errors"][f"{sel}.{tag}.{rem}"]
            de = float(np.max(np.abs(err_g - err_s) / np.maximum(np.abs(err_s), 1e-3)))
            out_tab[f"{key} start={start} d={d} f={frac:g}"] = dict(out_rel=e, err_rel=de,
                                                                    err_mean_gate=float(err_g.mean()),
                                                                    err_mean_s47=float(err_s.mean()))
            worst_o, worst_e = max(worst_o, e), max(worst_e, de)
            n += 1
            if e > 1e-5:
                bad_o.append(f"{key} start={start}: {e:.2e}")
            if de > 1e-4:
                bad_e.append(f"{key} start={start}: {de:.2e}")
    check("C S47 agreement (outputs): QuoKA-style (b) n_a in {1,4}, a1/a4/qb4 with drop / zero-order / MomentKV-style "
          "vs b6_baselines functions, per-row rel <= 1e-5", not bad_o,
          f"{n} (cell, window) cases, worst {worst_o:.2e}; " + "; ".join(bad_o[:4]))
    check("C S47 agreement (pipeline): per-row L2/Vmax error of the gate block vs b6_baselines.analyze, rel <= 1e-4 "
          "(floor 1e-3)", not bad_e, f"worst {worst_e:.2e}; " + "; ".join(bad_e[:4]))
    TABLES["s47_agreement"] = out_tab


# ============================================================================ D  costs
def section_d(quick):
    n, bad = 0, []
    Ns = [31, 32, 33, 63, 64, 65, 100, 200, 250, 300, 520]
    for N in Ns:
        for o in (0, 5, 13):
            for gt in (False, True):
                for name, kw in NEW_CFGS.items():
                    blk = kw.get("block", 32)
                    if o >= blk:
                        continue
                    kw2 = dict(kw, block_offset=o, gate_tail=gt)
                    if "block_offset" in kw and kw["block_offset"] != o:
                        continue
                    q, k, v = rnd(6000 + N + o, 1, N, 16)
                    _, st = run_gate(g, q, k, v, 0.25, **kw2)
                    cf = float(closed_form_s57(N, 16, **kw2))
                    n += 1
                    if st["cost_pairs"] != cf:
                        bad.append(f"{name} N={N} o={o} gt={gt}: {st['cost_pairs']} vs {cf}")
    check("D cost_pairs == closed form (r3 ledger + budget_map.pairs_terms of S72), float ==", not bad,
          f"{n} configs; " + "; ".join(bad[:4]))
    # whole-prefill at N=16384 from the closed form (d = dv = 128) and the S72 numbers
    tab = {}
    N = 16384
    ex = Fraction(N * (N + 1), 2)
    for name, kw in (("fixed_mean_1/4@a4", dict(anchors=A4)), ("fixed_drop_1/4@a4", dict(anchors=A4, remainder="drop")),
                     ("quoka_mean_1/4", dict(sel_rows="quoka")), ("quoka_drop_1/4", dict(sel_rows="quoka", remainder="drop")),
                     ("fixed_m1u_1/4@a4", dict(remainder="m1u", anchors=A4)),
                     ("fixed_rk16_1/4@a4 (= rk16off)", dict(remainder="rk", anchors=A4)),
                     ("fixed_rk4_1/4@a4", dict(remainder="rk", anchors=A4, cluster_r=4)),
                     ("quoka_rk16_1/4", dict(remainder="rk", sel_rows="quoka")),
                     ("fixed_m1u_1/4@prev4", dict(remainder="m1u", anchors=PREV4)),
                     ("fixed_rk16_1/4@prev4", dict(remainder="rk", anchors=PREV4)),
                     ("fixed_mean_1/16@a4", dict(anchors=A4, level=1 / 16)),
                     ("quoka_mean_1/16", dict(sel_rows="quoka", level=1 / 16)),
                     ("fixed_rk16_1/16@a4", dict(remainder="rk", anchors=A4, level=1 / 16)),
                     ("fixed_m1u_1/16@a4", dict(remainder="m1u", anchors=A4, level=1 / 16))):
        tab[name] = float(closed_form_s57(N, 128, **kw) / ex)
    rel = tab["quoka_mean_1/4"] / tab["fixed_mean_1/4@a4"] - 1
    reld = tab["quoka_drop_1/4"] / tab["fixed_drop_1/4@a4"] - 1
    s72 = float(bm.prefill_frac("quoka_style", N, 0.25, n_a=4, remainder="mean"))
    check("D N=16384 closed form: quoka_mean_1/4 = budget_map.prefill_frac (S72 .392166), +0.049% vs "
          "fixed_mean_1/4@a4 (.391974), both quoka arms within 1% of the matching @a4 arm",
          abs(tab["quoka_mean_1/4"] - s72) < 1e-15 and round(tab["quoka_mean_1/4"], 6) == 0.392166
          and round(tab["fixed_mean_1/4@a4"], 6) == 0.391974 and abs(rel) <= 0.01 and abs(reld) <= 0.01,
          f"quoka_mean {tab['quoka_mean_1/4']:.6f} vs {tab['fixed_mean_1/4@a4']:.6f} ({100 * rel:+.3f}%); "
          f"quoka_drop {tab['quoka_drop_1/4']:.6f} vs {tab['fixed_drop_1/4@a4']:.6f} ({100 * reld:+.3f}%)")
    TABLES["cost_frac_16384"] = tab
    TABLES["quoka_vs_a4_rel"] = dict(mean=rel, drop=reld)


# ============================================================================ E  specification unit tests
def section_e():
    # one-query block: representative row is q_0 (quoka_rows_of on L = 1, and a 1-row gated tail block)
    qb = torch.randn(3, 5, 1, 16)
    check("E QuoKA-style: a block with one query has representative row q_0", bool((g.quoka_rows_of(qb, 1) == 0).all()))
    q, k, v = rnd(6101, 2, 225, 16, 1.2)                        # 225 = 7 blocks + a 1-row tail
    o1, st = run_gate(g, q, k, v, 0.25, sel_rows="quoka", quoka_score="dot", gate_tail=True)
    o2, _ = run_gate(g, q, k, v, 0.25, gate_tail=True)
    check("E QuoKA-style (dot, n_a = 4): the 1-row gated tail block has n_a = 1 and equals anchor-1",
          torch.equal(o1[:, 224:], o2[:, 224:]) and st["tail_block"]["rows"] == 1)
    # dot scoring with n_a = 1 == anchor-1; cosine with equal key norms == anchor-1
    ok_dot = ok_cos = True
    for seed in range(3):
        q, k, v = rnd(6110 + seed, 2, 300, 16, 1.2)
        for rem in ("mean", "drop", "m1u"):
            a, _ = run_gate(g, q, k, v, 0.25, sel_rows="quoka", quoka_rows=1, quoka_score="dot", remainder=rem)
            b, _ = run_gate(g, q, k, v, 0.25, remainder=rem)
            ok_dot &= torch.equal(a, b)
            kn = k / k.norm(dim=-1, keepdim=True) * 3.0
            a, _ = run_gate(g, q, kn, v, 0.25, sel_rows="quoka", quoka_rows=1, remainder=rem)
            b, _ = run_gate(g, q, kn, v, 0.25, remainder=rem)
            ok_cos &= torch.equal(a, b)
    check("E QuoKA-style: dot scoring with n_a = 1 gives the anchor-1 arm (outputs torch.equal; mean/drop/m1u)", ok_dot)
    check("E QuoKA-style: cosine scoring with equal key norms gives the anchor-1 arm (torch.equal)", ok_cos)
    # MomentKV-style: |O| = 1 exact; equal logits inside O exact
    q, k, v = rnd(6120, 2, 64, 16, 1.0)
    ex = T15.exact_head
    o, _ = run_gate(g, q, k, v, 0.25, remainder="m1u", selector="fixed_abs", level=31)
    e1 = max(row_rel(o[h], ex(q[h], k[h], v[h], 0.25)) for h in range(2))
    d = 16
    gen = torch.Generator().manual_seed(6121)
    qq = torch.zeros(2, 96, d)
    qq[..., :8] = torch.randn(2, 96, 8, generator=gen)
    kk = torch.randn(2, 96, d, generator=gen)
    kk[:, :64, :8] = torch.randn(2, 1, 8, generator=gen)       # history keys: equal in the q-subspace
    vv = torch.randn(2, 96, d, generator=gen)
    o, _ = run_gate(g, qq, kk, vv, 0.25, remainder="m1u", level=1 / 8)
    e2 = max(row_rel(o[h, 32:96], ex(qq[h], kk[h], vv[h], 0.25)[32:96]) for h in range(2))
    check("E MomentKV-style: exact when |O| = 1 (fixed_abs 31 at s_b = 32) and when the logits inside O are equal",
          e1 <= 1e-5 and e2 <= 1e-5, f"|O|=1 rel {e1:.1e}; equal logits rel {e2:.1e}")
    # ResKV-style: one key per cluster (r >= s_b, every block refits) with the gate off is exact; with the gate on not
    q, k, v = rnd(6130, 2, 64, 16, 1.0)
    o, _ = run_gate(g, q, k, v, 0.25, block=8, remainder="rk", cluster_r=64, cluster_gate=False, level=1 / 4)
    ref = torch.stack([ex(q[h], k[h], v[h], 0.25) for h in range(2)])
    e3 = row_rel(o, ref)
    o2, _ = run_gate(g, q, k, v, 0.25, block=8, remainder="rk", cluster_r=64, cluster_gate=True, level=1 / 4)
    e4 = row_rel(o2, ref)
    check("E ResKV-style: r >= |history| (one key per cluster), gate off == exact attention; the gate on breaks it",
          e3 <= 1e-5 and e4 > 1e-3, f"gate off rel {e3:.1e}; gate on rel {e4:.1e}")
    # m >= s_b: the new remainders degenerate to exact attention
    q, k, v = rnd(6140, 2, 128, 16, 1.0)
    ref = torch.stack([ex(q[h], k[h], v[h], 0.25) for h in range(2)])
    es = {}
    for name, kw in (("m1u", dict(remainder="m1u")), ("rk16", dict(remainder="rk", cluster_fit=64)),
                     ("quoka mean", dict(sel_rows="quoka"))):
        o, _ = run_gate(g, q, k, v, 0.25, selector="fixed_abs", level=10 ** 6, **kw)
        es[name] = row_rel(o, ref)
    check("E m >= s_b: m1u, rk and quoka arms are exact attention", max(es.values()) <= 1e-5, str(es))
    # invalid configurations are refused
    refused = 0
    for kw in (dict(sel_rows="quoka", anchors=A4), dict(sel_rows="quoka", selector="tail", level=0.1),
               dict(remainder="m1u", progressive=True, anchors=A4), dict(remainder="rk", center="remainder"),
               dict(remainder="m1u", tail_sum="direct"), dict(sel_rows="bogus"), dict(remainder="rk", cluster_r=0),
               dict(sel_rows="quoka", quoka_rows=40), dict(sel_rows="quoka", quoka_score="l2")):
        try:
            run_gate(g, q, k, v, 0.25, **kw)
        except ValueError:
            refused += 1
    check("E invalid S57 configurations are refused (9 cases)", refused == 9, f"{refused}/9")


# ============================================================================ F  causality
CAUSAL_NEW = {
    "m1u [0]": dict(remainder="m1u"), "m1u @prev4": dict(remainder="m1u", anchors=PREV4),
    "m1u fixed_abs 20": dict(remainder="m1u", selector="fixed_abs", level=20),
    "rk16 [0] fit96": dict(remainder="rk", cluster_fit=96),
    "rk16off @prev4 fit96": dict(remainder="rk", anchors=PREV4, cluster_fit=96, cluster_gate=False),
    "rk4 [0] fit200": dict(remainder="rk", cluster_r=4, cluster_fit=200),
    "rk4off fixed_abs 30 fit64": dict(remainder="rk", cluster_r=4, selector="fixed_abs", level=30, cluster_fit=64,
                                      cluster_gate=False),
    "m1u @prev4 o5 gt": dict(remainder="m1u", anchors=PREV4, block_offset=5, gate_tail=True),
    "rk16off @prev4 o9 gt fit96": dict(remainder="rk", anchors=PREV4, block_offset=9, gate_tail=True,
                                       cluster_fit=96, cluster_gate=False),
}
LOOKAHEAD_NEW = {
    "quoka mean": dict(sel_rows="quoka"), "quoka drop": dict(sel_rows="quoka", remainder="drop"),
    "m1u @a4": dict(remainder="m1u", anchors=A4), "rk16off @a4 fit96": dict(remainder="rk", anchors=A4, cluster_fit=96,
                                                                            cluster_gate=False),
    "quoka rk16 fit96": dict(sel_rows="quoka", remainder="rk", cluster_fit=96),
}


def section_f():
    matrix = {}
    ts = [1, 5, 10, 11, 15, 21, 22, 31]
    for b0 in (64, 160):                                            # rk fit96: block 64 refits, block 160 frozen
        for name, kw in CAUSAL_NEW.items():
            ok, n = True, 0
            for seed in (0, 1, 2):
                q, k, v = T15._data(seed)
                o1, _ = run_gate(g, q, k, v, 0.25, **kw)
                for t in ts:
                    for kind in ("random", "needle"):
                        q2, k2, v2 = T15._needle(q, k, v, b0, t, kind, kw, 100 * seed + t)
                        o2, _ = run_gate(g, q2, k2, v2, 0.25, **kw)
                        ok &= torch.equal(o1[:, :b0 + t], o2[:, :b0 + t])
                        n += 1
            matrix[f"{name} b0={b0}"] = dict(kind="causal", cases=n, all_rows_before_t_torch_equal=bool(ok))
            check(f"F causal {name} b0={b0}: rows < t torch.equal ({n} perturbations)", ok)
        for name, kw in LOOKAHEAD_NEW.items():
            det, n, row0 = 0, 0, []
            for seed in (0, 1, 2):
                q, k, v = T15._data(seed)
                o1, _ = run_gate(g, q, k, v, 0.25, **kw)
                for t in (10, 21, 31):
                    for kind in ("needle", "random"):
                        q2, k2, v2 = T15._needle(q, k, v, b0, t, kind, kw, 100 * seed + t)
                        o2, _ = run_gate(g, q2, k2, v2, 0.25, **kw)
                        dif = (o1 - o2).norm(dim=-1).amax(dim=0)
                        det += float(dif[b0 + 1:b0 + t].max()) > 1e-5
                        row0.append(float(dif[b0]))
                        n += 1
            matrix[f"{name} b0={b0}"] = dict(kind="lookahead", cases=n, detected=det, row0_max=max(row0))
            check(f"F look-ahead {name} b0={b0}: dependency detected in rows 1..t-1 (>1e-5)", det >= 1,
                  f"{det}/{n}; row0 max {max(row0):.1e}")
    TABLES["causality_single_layer"] = matrix
    return matrix


def _forward(model, ids, arm, fit=None):
    R.apply_config(g, arm)
    if fit is not None:
        g.CONFIG["cluster_fit"] = fit
    with torch.no_grad():
        o = model(input_ids=torch.tensor(ids).view(1, -1), use_cache=True)
    ks, vs = F15._kv(o.past_key_values)
    n_gated = sum(1 for row in g.CONFIG["log"] if sum(v_ for kk, v_ in row["frac_hist"].items() if kk != "dense") > 0)
    return o.logits[0].float(), [x[0].float() for x in ks], [x[0].float() for x in vs], n_gated


MODEL_CAUSAL = ["fixed_m1u_1/4", "fixed_m1u_1/4@prev4", "fixed_rk16_1/4", "fixed_rk16off_1/4@prev4",
                "fixed_rk4off_1/4", "fixed_abs_m1u_8"]
MODEL_LOOKAHEAD = ["quoka_mean_1/4", "quoka_drop_1/4", "fixed_m1u_1/4@a4", "fixed_rk16off_1/4@a4"]


def section_f_model():
    b0, n_tok = 64, 4 * 32 + 10
    rng = np.random.default_rng(20260925)
    x = rng.integers(3, 250, size=n_tok).astype(np.int64)
    recs = []
    for fam in ("llama", "qwen3"):
        model = F15.use_gate(g, F15.tiny_model(fam))
        n_layers = len(model.model.layers)
        for p in (5, 12):
            lastp = b0 + p
            x2 = x.copy()
            x2[lastp + 1:b0 + 32] = (x[lastp + 1:b0 + 32] + 1 + rng.integers(0, 200, size=b0 + 32 - lastp - 1)) % 250 + 3
            for arm in MODEL_CAUSAL + MODEL_LOOKAHEAD:
                for fit in ((None, 64) if "rk" in arm else (None,)):
                    l1, k1, v1, ng = _forward(model, x, arm, fit)
                    l2, k2, v2, _ = _forward(model, x2, arm, fit)
                    sl = slice(0, lastp + 1)
                    eq = torch.equal(l1[sl], l2[sl]) and all(torch.equal(k1[i][:, sl], k2[i][:, sl]) and
                                                             torch.equal(v1[i][:, sl], v2[i][:, sl])
                                                             for i in range(n_layers))
                    d_l = float((l1[sl] - l2[sl]).abs().max())
                    d_kv = max(float(torch.maximum((k1[i][:, sl] - k2[i][:, sl]).abs().max(),
                                                   (v1[i][:, sl] - v2[i][:, sl]).abs().max())) for i in range(n_layers))
                    l0 = float(torch.maximum((k1[0][:, sl] - k2[0][:, sl]).abs().max(), (v1[0][:, sl] - v2[0][:, sl]).abs().max()))
                    kind = "causal" if arm in MODEL_CAUSAL else "lookahead"
                    tag = f"{fam} p={p} {arm}" + (f" fit={fit}" if fit else "")
                    recs.append(dict(model=fam, p=p, arm=arm, fit=fit, kind=kind, torch_equal=eq, logit_max=d_l,
                                     kv_max=d_kv, layer0_kv_max=l0, gated_layers=ng, n_layers=n_layers))
                    if kind == "causal":
                        check(f"F model prefix causal {tag}: logits and K/V at positions <= {lastp} torch.equal",
                              eq and ng == n_layers, f"gated_layers={ng}")
                    else:
                        check(f"F model prefix look-ahead {tag}: changed (>1e-5), layer-0 K/V unchanged",
                              (d_l > 1e-5 or d_kv > 1e-5) and l0 == 0.0 and ng == n_layers,
                              f"logit {d_l:.1e} kv {d_kv:.1e}")
    TABLES["causality_model_level"] = recs


# ============================================================================ G  runner
def section_g(tmp):
    tok = F15.TinyTok()
    ids = F15.prompt_ids()
    mrow = dict(seq_id="niah_0", workload="niah", answer=1234567, model="tiny", question_start=120)
    model = F15.use_gate(g, F15.tiny_model("llama"))
    n_layers = len(model.model.layers)
    arms = ["quoka_mean_1/4", "quoka_drop_1/4", "fixed_m1u_1/4@a4", "fixed_rk16off_1/4@a4", "fixed_rk16_1/4@a4",
            "fixed_rk4off_1/4@prev4", "quoka_rk16off_1/4", "quoka_mean_1/4@o5@gt", "quoka_mean_1/4_ctr",
            "fixed_abs_rk4_16", "quoka16_mean_1/4@b64"]
    ok_all, det = True, []
    for arm in arms:
        res = R.run_unit(model, tok, ids, mrow, arm, g)
        spec = R.parse_arm(arm)
        per = res["per_layer"]
        cond = (res["n_layers_logged"] == n_layers and res["validation"]["passed"] and 0 < res["cost_frac"] <= 2.0
                and res["sel_rows"] == spec["sel_rows"] and res["causality"] == spec["causality"]
                and all(r["sel_rows"] == spec["sel_rows"] and r["remainder"] == spec["remainder"] for r in per)
                and res["remainder_token"] == spec["rem_token"] and res["s57_version"] == "r3b")
        if spec["sel_rows"] == "quoka":
            cond &= (res["quoka_rows"] == spec["quoka_rows"] and sum(res["quoka_rows_hist"])
                     == sum(r["quoka"]["n_head_blocks"] for r in per) * (min(spec["quoka_rows"], res["block"]) - 1))
        if spec["remainder"] == "rk":
            cond &= (res["cluster"]["r"] == spec["cluster_r"] and res["cluster"]["gate"] == spec["cluster_gate"]
                     and (res["cluster"]["gate_mean"] is None) == (not spec["cluster_gate"])
                     and res["entry_weight_mean"] is not None)
        ok_all &= cond
        det.append(f"{arm}: cost {res['cost_frac']:.3f} {res['causality']}")
    check("G run_unit with the S57 arms on tiny Llama: structural gates pass, unit and per_layer S57 fields consistent",
          ok_all, "; ".join(det))
    # apply_config resets the S57 options (no leak into the next unit)
    R.apply_config(g, "fixed_rk4off_1/4@a4")
    R.apply_config(g, "fixed_mean_1/4@a4")
    leak = {k_: g.CONFIG[k_] for k_ in R.S57_CONFIG_DEFAULTS if g.CONFIG[k_] != R.S57_CONFIG_DEFAULTS[k_]}
    R.apply_config(g, "quoka_drop_1/4")
    q_ok = g.CONFIG["sel_rows"] == "quoka" and g.CONFIG["quoka_rows"] == 4
    R.apply_config(g, "exact")
    check("G apply_config: S57 options reset to the defaults for r3 arms and set for S57 arms", not leak and q_ok
          and g.CONFIG["sel_rows"] == "anchors", str(leak))
    # frozen r3 gate refuses S57 arms
    try:
        R.apply_config(g3, "quoka_mean_1/4")
        check("G an S57 arm with a gate module without S57 options is refused", False)
    except ValueError:
        check("G an S57 arm with a gate module without S57 options is refused", True)
    # main(): file names, --prereg in provenance, resume
    base = os.path.join(tmp, "exp")
    wl = os.path.join(base, "wl", "fd_smoke")
    os.makedirs(wl, exist_ok=True)
    meta = [dict(seq_id="niah_0", workload="niah", answer=1234567, model="tiny"),
            dict(seq_id="fwe_0", workload="fwe", top3=["a", "b", "c"], model="tiny")]
    for row in meta:
        np.save(os.path.join(wl, row["seq_id"] + ".npy"), F15.prompt_ids())
    json.dump(meta, open(os.path.join(wl, "meta.json"), "w"))
    json.dump(dict(schema_version=1, model="tiny", model_snapshot="tiny@0"), open(os.path.join(wl, "model_manifest.json"), "w"))
    note = os.path.join(tmp, "17b_fake.md")
    open(note, "w").write("prereg note\n")
    orig = R.load_model
    R.load_model = lambda manifest, device="cpu": (model, tok)
    try:
        out = os.path.join(tmp, "out")
        arms_s = "quoka_mean_1/4,quoka_drop_1/4,fixed_rk16off_1/4@a4"
        rc = R.main(["--base", base, "--run", "fd_smoke", "--out", out, "--device", "cpu", "--arms", arms_s,
                     "--prereg", note])
        files = sorted(os.listdir(out))
        want = sorted(f"{s}.{a}.json" for s in ("niah_0", "fwe_0")
                      for a in ("quoka_mean_1-4", "quoka_drop_1-4", "fixed_rk16off_1-4_a4"))
        check("G main r3b: outputs and file names", rc == 0 and files == want, str(files))
        row = json.load(open(os.path.join(out, "niah_0.quoka_mean_1-4.json")))
        srcs = row["provenance"]["source_sha256"]
        sha = lambda p: __import__("hashlib").sha256(open(p, "rb").read()).hexdigest()
        check("G main r3b: provenance records fd_anchor_run_r3b.py, anchor_gate_r3b.py and the --prereg sha256",
              srcs.get("fd_anchor_run_r3b.py") == sha(os.path.join(ANCHOR, "fd_anchor_run_r3b.py"))
              and srcs.get("anchor_gate_r3b.py") == sha(os.path.join(ANCHOR, "anchor_gate_r3b.py"))
              and row["gate_module"] == "anchor_gate_r3b" and row["provenance"]["prereg"] == {note: sha(note)},
              str(row["provenance"]["prereg"]))
        mt = {f: os.path.getmtime(os.path.join(out, f)) for f in files}
        R.main(["--base", base, "--run", "fd_smoke", "--out", out, "--device", "cpu", "--arms", arms_s, "--prereg", note])
        check("G main r3b: resume rewrites nothing", mt == {f: os.path.getmtime(os.path.join(out, f)) for f in files})
        try:
            R.main(["--base", base, "--run", "fd_smoke", "--out", out, "--device", "cpu", "--arms", arms_s,
                    "--prereg", os.path.join(tmp, "missing.md")])
            check("G main r3b: a missing --prereg file stops the run", False)
        except SystemExit as exc:
            check("G main r3b: a missing --prereg file stops the run", "prereg" in str(exc))
    finally:
        R.load_model = orig


# ============================================================================ H  N = 16384
def section_h():
    N, d, Hq = 16384, 128, 2
    q, k, v = rnd(6500, Hq, N, d, 0.15)
    sc = d ** -0.5
    tab = {}
    bad = []
    for name, kw in (("quoka_mean_1/4", dict(sel_rows="quoka")), ("quoka_drop_1/4", dict(sel_rows="quoka", remainder="drop")),
                     ("fixed_m1u_1/4@a4", dict(remainder="m1u", anchors=A4)),
                     ("fixed_rk16off_1/4@a4", dict(remainder="rk", anchors=A4, cluster_gate=False)),
                     ("fixed_rk16_1/4@a4", dict(remainder="rk", anchors=A4)),
                     ("fixed_rk4off_1/4@a4", dict(remainder="rk", anchors=A4, cluster_r=4, cluster_gate=False)),
                     ("fixed_mean_1/4@a4 (r3 arm, timing reference)", dict(anchors=A4))):
        t0 = time.time()
        o, st = run_gate(g, q, k, v, sc, **kw)
        dt = time.time() - t0
        cf = float(closed_form_s57(N, d, **kw) * Hq / (Hq * Fraction(N * (N + 1), 2)))
        tab[name] = dict(cost_frac=st["cost_frac"], closed_form=round(cf, 6), seconds=round(dt, 1),
                         finite=bool(torch.isfinite(o).all()), entry_weight_mean=st.get("entry_weight_mean"),
                         cluster=st.get("cluster"))
        if not (abs(st["cost_frac"] - cf) < 1e-5 and torch.isfinite(o).all()):
            bad.append(name)
    tab["peak_rss_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2)
    check("H N=16384 (one layer, Hq=2, d=128): every new arm finite and cost_frac == closed form", not bad,
          json.dumps({k_: (v_["cost_frac"], v_["seconds"]) for k_, v_ in tab.items() if isinstance(v_, dict)}))
    TABLES["n16384"] = tab


# ============================================================================ main
def main(argv=None):
    global HOOK
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--hook", action="store_true")
    ap.add_argument("--json")
    ap.add_argument("--golden-out", help="write the golden manifest of the frozen r3 outputs")
    ap.add_argument("--only", help="comma list of sections (a,au,b,c,d,e,f,fm,g,h)")
    a = ap.parse_args(argv)
    HOOK = a.hook
    quick = a.quick or a.hook
    only = set(a.only.split(",")) if a.only else None
    want = lambda s: only is None or s in only
    t0 = time.time()
    torch.manual_seed(0)
    timing = {}
    with tempfile.TemporaryDirectory() as tmp:
        for tag, fn in (("a", lambda: section_a(quick, a.golden_out)), ("au", section_a_units),
                        ("b", lambda: section_b(quick)), ("c", lambda: section_c(quick)), ("d", lambda: section_d(quick)),
                        ("e", section_e), ("f", section_f), ("fm", section_f_model), ("g", lambda: section_g(tmp)),
                        ("h", section_h)):
            if not want(tag):
                continue
            if HOOK and tag in ("au", "fm", "g", "h"):
                continue
            if quick and tag == "h":
                continue
            t1 = time.time()
            fn()
            timing[tag] = round(time.time() - t1, 1)
    n_fail = sum(not r["passed"] for r in RESULTS)
    print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} passed in {time.time() - t0:.0f} s", flush=True)
    if a.json:
        import hashlib
        import transformers
        meta = dict(torch=torch.__version__, transformers=transformers.__version__, threads=torch.get_num_threads(),
                    mode=("hook" if a.hook else "quick" if a.quick else "full"), only=a.only, seconds=timing,
                    source_sha256={f: hashlib.sha256(open(p, "rb").read()).hexdigest() for f, p in (
                        ("anchor_gate_r3b.py", os.path.join(ANCHOR, "anchor_gate_r3b.py")),
                        ("fd_anchor_run_r3b.py", os.path.join(ANCHOR, "fd_anchor_run_r3b.py")),
                        ("frozen anchor_gate_r3.py", os.path.join(FROZEN, "anchor_gate_r3.py")),
                        ("frozen fd_anchor_run_r3.py", os.path.join(FROZEN, "fd_anchor_run_r3.py")),
                        ("tests_s57_baselines.py", os.path.abspath(__file__)),
                        ("b6_baselines.py", os.path.join(ANCHOR, "b6_baselines.py")),
                        ("budget_map.py", os.path.join(REPO, "code", "round1", "S72", "budget_map.py")))})
        with open(a.json, "w") as f:
            json.dump(dict(meta=meta, n=len(RESULTS), failed=n_fail, checks=RESULTS, tables=TABLES), f, indent=1,
                      default=str)
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
