"""CPU tests of the S73 options of anchor_gate_r3 / fd_anchor_run_r3 (round-1 plan step S73).

Run (from the repository root, after `source code/env.sh`):
    OMP_NUM_THREADS=4 python3 code/round1/S73/tests_s73_options.py [--quick] [--json OUT.json]
    (S73_MODULE_DIR=<dir> tests the anchor_gate_r3.py / fd_anchor_run_r3.py found there instead of code/anchor)
--quick skips the N=16384 gate_layer runs (behavioural grid check on the real layout, cost_frac check), the
d=128 golden case and the model-level prefix test.

Sections
  A  golden: with block_offset=0, gate_tail=False, tail_sum="prefix" (the defaults), every r2 and S15 arm gives
     torch.equal outputs and identical values of every stats key of the S15 version (frozen in
     code/round1/S73/frozen_r3_s15/); units through the S15 runner+gate and the S73 runner+gate on tiny
     Llama/Qwen3 are identical in every S15 field and every S15 per_layer field (timing excluded).
  B  block_offset / gate_tail: grid helpers; the grid gate_layer really uses, detected by perturbing single
     query rows; in-block position of the question rows = (question_start - o) mod 32 (all 400 e2e inputs,
     behavioural check at N=16384); batched vs an independent loop reference; cost vs closed form (first
     block o+32 rows) and the N=16384 cost_frac table; single-layer causality matrix at o != 0 (full blocks
     and the gated tail block); gate_tail: forced_dense_blocks = Hq (first block only), earlier rows
     unchanged, anchors truncated to the existing rows.
  C  tail_sum="direct": vs a float64 loop reference on the S15 small-T construction (both centres); output
     change on S68's gate cases (group 4 of tests_theory_identities.py run with tail_sum prefix and direct);
     batched vs loop; boundary cases; causality unchanged.
  D  runner: arm grammar and file names, run_unit with S73 arms (forced_dense per layer, question_block),
     main(), model-level prefix test for S73 arms.
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import math
import os
import sys
import tempfile
import time
import types

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
ANCHOR = os.path.join(REPO, "code", "anchor")
MOD_DIR = os.environ.get("S73_MODULE_DIR") or ANCHOR
FROZEN = os.path.join(HERE, "frozen_r3_s15")
for _p in (os.path.join(REPO, "code", "main_campaign", "code"), ANCHOR, MOD_DIR):
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)

import anchor_gate_r3 as g                     # noqa: E402  (module under test)
import fd_anchor_run_r3 as R                   # noqa: E402
assert os.path.dirname(os.path.abspath(g.__file__)) == os.path.abspath(MOD_DIR), g.__file__
assert os.path.dirname(os.path.abspath(R.__file__)) == os.path.abspath(MOD_DIR), R.__file__
import tests_anchor_gate_r3 as T15             # noqa: E402  (S15 helpers: arms, data, needles)
import tests_fd_anchor_run_r3 as F15           # noqa: E402  (S15 helpers: tiny models)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


g15 = _load("anchor_gate_r3_s15", os.path.join(FROZEN, "anchor_gate_r3.py"))
R15 = _load("fd_anchor_run_r3_s15", os.path.join(FROZEN, "fd_anchor_run_r3.py"))
S73_KEYS = {"block_offset", "gate_tail", "tail_sum", "tail_block", "n_candidate_blocks"}
S73_UNIT_KEYS = {"block_offset", "gate_tail", "tail_sum", "question_block"}

RESULTS = []
TABLES = {}


def check(name, cond, extra=""):
    RESULTS.append(dict(name=name, passed=bool(cond), detail=str(extra)))
    print(("PASS " if cond else "FAIL ") + name + ((" | " + str(extra)) if extra else ""), flush=True)
    return bool(cond)


def cfg_of(mod, **kw):
    c = dict(mod.CONFIG)
    c.update(block=32, selector="fixed", level=1 / 4, remainder="mean", anchors=[0],
             log_reference=False, head_chunk=None, elem_budget=4.0e7, predictor=None, report_rows=None)
    c.update(kw)
    return c


def run_gate(mod, q, k, v, scale, **kw):
    return mod.gate_layer(q, k, v, scale, cfg_of(mod, **kw))


def rnd(seed, Hq, N, d, amp=1.0):
    gen = torch.Generator().manual_seed(seed)
    return tuple(torch.randn(Hq, N, d, generator=gen) * a for a in (amp, amp, 1.0))


# ============================================================================ loop reference
def ref_grid(N, block, offset, gate_tail):
    """Written independently of anchor_gate_r3._grid: [(start, L, kind)]."""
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


def ref_gate_s73(q, k, v, scale, block=32, selector="fixed", level=0.25, remainder="mean", anchors=(0,),
                 center="full", progressive=False, offset=0, gate_tail=False, dtype=torch.float32):
    """Per-(head, block) loop from the r3 + S73 docstrings (shares no intermediate with gate_layer).  T, S0 and
    mu_out are direct masked sums in `dtype` (the representation; with dtype=float64 it is the reference both
    tail_sum forms are measured against).  Returns (out [Hq,N,d] float32, cost_pairs)."""
    q, k, v = q.to(dtype), k.to(dtype), v.to(dtype)
    Hq, N, d = q.shape
    out = torch.zeros(Hq, N, d, dtype=dtype)
    summary = (d + 1) / (2.0 * d) if remainder == "mean" else 0.0
    cost = 0.0
    for h in range(Hq):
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
            eff = [int(a) for a in anchors if int(a) < L] or [0]
            eff = eff if all(s + a >= 0 for a in eff if a < 0) else [0]
            nrows = len(set(eff) | {0})

            def p_of(a):
                return pa if a == 0 else torch.softmax(scale * (kh @ q[h, s + a]), dim=0)

            if progressive:
                subs = sorted(set(eff))
                groups = [(r0, (subs + [L])[j + 1], [a for a in subs if a <= r0]) for j, r0 in enumerate(subs)]
            else:
                groups = [(0, L, eff)]
            if selector == "fixed":
                m, dense = min(max(1, round(level * s)), s), False
            elif selector == "fixed_abs":
                m, dense = min(int(level), s), False
            elif selector == "tail":
                score = torch.stack([p_of(a) for a in eff]).amax(0)
                order = torch.argsort(score, descending=True)
                m, dense = s, True
                for f in g.FRACS:
                    mf = min(max(1, round(f * s)), s)
                    tmax = 0.0 if mf >= s else max(float(1.0 - p_of(a)[order[:mf]].sum()) for a in eff)
                    if tmax <= level:
                        m, dense = mf, False
                        break
            else:
                raise ValueError(selector)
            if dense:
                S = (qb @ k[h, :s + L].T) * scale
                S = S.masked_fill(torch.arange(s + L)[None, :] > (torch.arange(L)[:, None] + s), float("-inf"))
                out[h, s:s + L] = torch.softmax(S, dim=-1) @ v[h, :s + L]
                cost += L * s + L * (L + 1) / 2.0
                continue
            cost += s * (nrows + summary) + L * m + L * (L + 1) / 2.0
            for r0, r1, aset in groups:
                score = torch.stack([p_of(a) for a in aset]).amax(0)
                order = torch.argsort(score, descending=True)
                Hidx = order[:m]
                inH = torch.zeros(s, dtype=torch.bool)
                inH[Hidx] = True
                po = pa * (~inH)
                T = float(po.sum()) if m < s else 0.0
                mu = (po @ vh) / T if T > 0 else torch.zeros(d, dtype=dtype)
                if center == "remainder":
                    kc = (po @ kh) / T if T >= g.CENTER_T_MIN else kbar
                else:
                    kc = kbar
                for i in range(r0, r1):
                    qi = qb[i]
                    lg = [scale * (kh[Hidx] @ qi), scale * (kb[:i + 1] @ qi)]
                    vl = [vh[Hidx], vb[:i + 1]]
                    if remainder == "mean" and T > 0:
                        lg.append((lse + math.log(T) + scale * ((qi - qa) @ kc)).view(1))
                        vl.append(mu.view(1, d))
                    w = torch.softmax(torch.cat(lg), dim=0)
                    out[h, s + i] = w @ torch.cat(vl)
    return out.float(), cost


def closed_form_cost(N, block, d, remainder, offset, gate_tail, m_of_s, nrows_of):
    """Key-pair ledger per head: first block (o+block rows) and dense blocks L s + L(L+1)/2; gated blocks
    s (n_rows + summary) + L m + L(L+1)/2 with n_rows = nrows_of(s, L)."""
    summary = (d + 1) / (2.0 * d) if remainder == "mean" else 0.0
    c = 0.0
    for s, L, kind in ref_grid(N, block, offset, gate_tail):
        if kind == "dense":
            c += L * s + L * (L + 1) / 2.0
        else:
            c += s * (nrows_of(s, L) + summary) + L * m_of_s(s) + L * (L + 1) / 2.0
    return c


# ============================================================================ A  golden
GOLD_ARMS = {}
GOLD_ARMS.update({"e2e_r2 " + n: kw for n, kw in T15.E2E_R2_ARMS.items()})
GOLD_ARMS.update({"S15 C " + n: kw for n, kw in T15.C_ARMS})
GOLD_ARMS.update({"S15 causal " + n: kw for n, kw in T15.CAUSAL.items()})
GOLD_ARMS.update({"S15 look-ahead " + n: kw for n, kw in T15.LOOKAHEAD.items()})
GOLD_ARMS["pred(real features)"] = dict(selector="pred", level=0.03, predictor=T15.PRED_REAL)
GOLD_ARMS["tail_drop 0.2 @a4"] = dict(selector="tail", level=0.2, remainder="drop", anchors=T15.A4)


HOOK = False                                         # --hook: lighter golden and loop sections (repro hook)


def section_a(quick):
    cases = [(4, 200, 16, 1.2, 1), (4, 250, 16, 1.0, 2), (2, 31, 16, 1.0, 3), (2, 65, 16, 1.0, 4),
             (4, 520, 16, 1.0, 5), (2, 1000, 32, 0.7, 6)]
    if HOOK:
        cases = cases[:4]
    if not quick:
        cases.append((2, 4096, 128, 0.12, 7))
    n_cfg, bad = 0, []
    for Hq, N, d, amp, seed in cases:
        q, k, v = rnd(2000 + seed, Hq, N, d, amp)
        sc = d ** -0.5
        for name, kw in GOLD_ARMS.items():
            if kw.get("block", 32) == 8 and N < 16:
                continue
            common = dict(log_reference=True, report_rows=(max(0, N - 40), N), deliver_dtype=torch.bfloat16)
            o1, s1 = run_gate(g15, q, k, v, sc, **kw, **common)
            o2, s2 = run_gate(g, q, k, v, sc, **kw, **common)
            o3, s3 = run_gate(g, q, k, v, sc, **kw, **common, block_offset=0, gate_tail=False, tail_sum="prefix")
            dk = [x for x in s1 if s1[x] != s2.get(x, object()) or s1[x] != s3.get(x, object())]
            newk = set(s2) - set(s1)
            ok = torch.equal(o1, o2) and torch.equal(o1, o3) and not dk and newk == S73_KEYS
            n_cfg += 1
            if not ok:
                bad.append(f"{name} N={N}: equal={torch.equal(o1, o2)}/{torch.equal(o1, o3)} diff_keys={dk} new={newk}")
    check("A golden gate_layer: S15 version vs S73 defaults (implicit and explicit): torch.equal outputs and every "
          "S15 stats key identical; new keys only the 5 S73 keys",
          not bad, f"{n_cfg} (arm, shape) configs; " + "; ".join(bad[:5]))
    TABLES["golden_gate_configs"] = n_cfg
    return n_cfg


def section_a_units():
    tok = F15.TinyTok()
    ids = F15.prompt_ids()
    mrow = dict(seq_id="niah_0", workload="niah", answer=1234567, model="tiny", question_start=120)
    arms = list(F15.E2E_R2_ARMS) + list(F15.NEW_ARMS) + ["fixed_abs_drop_8@prog4", "tail_mean_0.2@prev4"]
    n, bad = 0, []
    for fam in ("llama", "qwen3"):
        m1 = F15.tiny_model(fam)
        m2 = F15.tiny_model(fam)
        for arm in arms:
            F15.use_gate(g15, m1)
            a = R15.run_unit(m1, tok, ids, mrow, arm, g15)
            F15.use_gate(g, m2)
            b = R.run_unit(m2, tok, ids, mrow, arm, g)
            diff = [x for x in a if x not in ("timing", "per_layer") and a[x] != b.get(x, object())]
            pl = []
            for la, lb in zip(a["per_layer"], b["per_layer"]):
                pl += [x for x in la if la[x] != lb.get(x, object())]
                if set(lb) - set(la) != S73_KEYS:
                    pl.append("new per_layer keys " + str(sorted(set(lb) - set(la))))
            newu = set(b) - set(a)
            ok = not diff and not pl and len(a["per_layer"]) == len(b["per_layer"]) and newu == S73_UNIT_KEYS
            n += 1
            if not ok:
                bad.append(f"{fam} {arm}: diff={diff} per_layer={sorted(set(pl))} new={newu}")
    check("A golden units: S15 runner+gate vs S73 runner+gate on tiny Llama/Qwen3: every S15 unit field and "
          "per_layer field identical (timing excluded); new keys only the S73 keys",
          not bad, f"{n} (model, arm) units; " + "; ".join(bad[:4]))
    TABLES["golden_units"] = n


# ============================================================================ B  offset / gate_tail
def section_b_grid():
    ok_all, n = True, 0
    for block in (8, 32):
        for N in list(range(1, 3 * block + 3)) + [200, 250, 16384]:
            for o in sorted({0, 1, block // 2, block - 1}):
                for gt in (False, True):
                    got = [(s, L, k.replace("first_", "").replace("tail_", "")) for s, L, k in g.block_grid(N, block, o, gt)]
                    ref = ref_grid(N, block, o, gt)
                    ok = got == ref and sum(L for _, L, _ in got) == N
                    ok &= all(s0 + L0 == s1 for (s0, L0, _), (s1, _, _) in zip(got, got[1:]))
                    for s, L, kind in got[1:]:
                        ok &= (s - o) % block == 0
                    for i in sorted({0, min(N - 1, o + block), N - 1, N // 2}):
                        pos = g.row_block_position(i, N, block, o, gt)
                        if pos["kind"] != "first_dense":
                            ok &= pos["pos_in_block"] == (i - o) % block
                    ok_all &= ok
                    n += 1
    check("B block_grid == independent grid, partition of [0,N), starts = o mod block, pos_in_block = (i-o) mod block",
          ok_all, f"{n} (block, N, o, gate_tail) cases")


def changed_rows(q, k, v, sc, xs, **kw):
    """Rows of a single-head sequence (q,k,v [1,N,d]) that change when q_x alone is perturbed, for every x in xs.
    The perturbations are batched as heads (head 0 unperturbed, head 1+i perturbs q at xs[i]); heads are
    independent in gate_layer, and 'changed' means max|d| > 1e-5 (the perturbation moves affected rows by
    O(1e-1)).  Returns {x: [rows]}."""
    n = len(xs)
    qq = q.expand(n + 1, -1, -1).clone()
    for i, x in enumerate(xs):
        qq[1 + i, x] += 2.5
    o, _ = run_gate(g, qq, k.expand(n + 1, -1, -1).contiguous(), v.expand(n + 1, -1, -1).contiguous(), sc, **kw)
    return {x: ((o[1 + i] - o[0]).abs().amax(dim=-1) > 1e-5).nonzero().flatten().tolist() for i, x in enumerate(xs)}


def detect_grid(q, k, v, sc, **kw):
    """Blocks gate_layer actually uses, from single-row query perturbations of every row: perturbing q_x of a
    gated block's first row changes every row of that block (it is the selection/tilt anchor); any other q_x
    changes row x only.  Returns [(start, length, contiguous)] of the detected gated blocks."""
    N = q.shape[1]
    ch = changed_rows(q, k, v, sc, list(range(N)), **kw)
    found = []
    for x in range(N):
        if not set(ch[x]) <= {x}:                   # row 0 does not change at all (its output is v_0)
            found.append((x, len(ch[x]), ch[x] == list(range(x, x + len(ch[x])))))
    return found


def section_b_detect(quick):
    rows, ok_all = [], True
    N, d = 200, 16
    q, k, v = rnd(71, 1, N, d, 1.3)
    for o in (0, 5, 16, 31):
        for gt in (False, True):
            got = detect_grid(q, k, v, d ** -0.5, block_offset=o, gate_tail=gt)
            want = [(s, L) for s, L, kind in g.block_grid(N, 32, o, gt) if kind in ("gated", "tail_gated")]
            ok = [(s, L) for s, L, _ in got] == want and all(c for _, _, c in got)
            ok_all &= ok
            rows.append(dict(N=N, offset=o, gate_tail=gt, detected=[(s, L) for s, L, _ in got], expected=want))
    check("B grid used by gate_layer (detected by single-row query perturbation) == block_grid, N=200, "
          "o in {0,5,16,31}, gate_tail off/on", ok_all, json.dumps(rows[:2]))
    TABLES["grid_detection_N200"] = rows
    # real e2e inputs (data/wl/fd_*_16k: meta.json synthetic + meta_lb.json LongBench, N from the .npy; the
    # runner's question rows are [question_start, N), LongBench [N-48, N)): in-block position of the first
    # question row = (question_start - o) mod 32 for every o; plus where the question rows sit under the
    # current grid (o = 0, gate_tail off)
    metas = []
    for wdir in sorted(glob.glob(os.path.join(REPO, "data", "wl", "fd_*_16k"))):
        run = os.path.basename(wdir)
        for name in ("meta.json", "meta_lb.json"):
            if os.path.exists(os.path.join(wdir, name)):
                for row in json.load(open(os.path.join(wdir, name))):
                    n_tok = int(np.load(os.path.join(wdir, row["seq_id"] + ".npy"), mmap_mode="r").shape[0])
                    metas.append((run, row, n_tok))
    ok_pos, n_pos = True, 0
    summary = {}
    cur = {}
    for run, row, N in metas:
        qs = row.get("question_start")
        qs = int(qs) if qs is not None else max(0, N - 48)
        wl = "lb" if row["workload"].startswith("lb_") else row["workload"]
        _, nb0, tl0 = g._grid(N, 32, 0)
        c = cur.setdefault((run, wl), dict(n=0, N_mod_32_nonzero=0, question_rows=0, question_rows_in_dense_tail=0,
                                           inputs_with_question_rows_in_dense_tail=0, question_start_pos=set()))
        c["n"] += 1
        c["N_mod_32_nonzero"] += int(N % 32 != 0)
        c["question_rows"] += N - qs
        n_dense = max(0, N - max(qs, N - tl0)) if tl0 else 0
        c["question_rows_in_dense_tail"] += n_dense
        c["inputs_with_question_rows_in_dense_tail"] += int(n_dense > 0)
        c["question_start_pos"].add(g.row_block_position(qs, N, 32, 0, False)["pos_in_block"])
        for o in range(32):
            for gt in (False, True):
                pos = g.row_block_position(int(qs), N, 32, o, gt)
                ok_pos &= pos["pos_in_block"] == (int(qs) - o) % 32 and pos["kind"] in ("gated", "tail_gated", "tail_dense")
                n_pos += 1
                if gt:
                    key = (run, wl, o)
                    summary.setdefault(key, []).append((pos["pos_in_block"], pos["block_len"], pos["kind"]))
    check("B first question row of every e2e input (400): pos_in_block == (question_start - o) mod 32 for o in 0..31",
          ok_pos and len(metas) == 400, f"{len(metas)} inputs, {n_pos} (input, o, gate_tail) cases")
    TABLES["e2e_question_rows_current_grid"] = [dict(run=r, workload=w, **dict(v_, question_start_pos=sorted(v_["question_start_pos"])))
                                                for (r, w), v_ in sorted(cur.items())]
    tab = []
    for (run, wl, o), vals in sorted(summary.items()):
        if o not in (0, 1, 5, 8, 12, 13, 17, 18, 19, 25, 31):
            continue
        pos = sorted({p for p, _, _ in vals})
        lens = sorted({L for _, L, _ in vals})
        kinds = sorted({kk for _, _, kk in vals})
        tab.append(dict(run=run, workload=wl, offset=o, n=len(vals), question_start_pos=pos, block_len=lens,
                        kind=kinds))
    TABLES["e2e_question_block_by_offset_gate_tail"] = tab
    if quick:
        return
    # behavioural check on the real layout (N=16384, d=16, one head): the block that holds the question row
    # starts at question_start - ((question_start - o) mod 32)
    N, d = 16384, 16
    q, k, v = rnd(73, 1, N, d, 1.0)
    sc = d ** -0.5
    beh = []
    ok_b = True
    for qs in (16370, 16357, 16364):                 # NIAH row 18, FWE row 5, VT row 12 of the last block
        for o, gt in ((0, False), (13, True), (18, True), (25, True), (13, False)):
            s = qs - ((qs - o) % 32)
            ch = changed_rows(q, k, v, sc, [s - 1, s, s + 1], block_offset=o, gate_tail=gt)
            res = {x - s: rows_ for x, rows_ in ch.items()}
            pos = g.row_block_position(qs, N, 32, o, gt)
            gated = pos["kind"] in ("gated", "tail_gated")
            want_s = list(range(s, s + pos["block_len"])) if gated else [s]
            ok = res[0] == want_s and res[1] == [s + 1] and (res[-1] == [s - 1] or len(res[-1]) > 1)
            ok_b &= ok
            beh.append(dict(question_start=qs, offset=o, gate_tail=gt, block_start=s, block_len=pos["block_len"],
                            kind=pos["kind"], pos_in_block=qs - s, rows_changed_by_q_s=len(res[0]),
                            ok=bool(ok)))
    check("B N=16384: perturbing q at question_start - ((question_start - o) mod 32) changes exactly the block that "
          "holds the question (gated) or only itself (dense tail), q at the next row only itself", ok_b,
          json.dumps(beh[:3]))
    TABLES["grid_detection_N16384"] = beh


B_ARMS = [
    ("[0] mean", dict()), ("[0] drop", dict(remainder="drop")), ("@a4 mean", dict(anchors=T15.A4)),
    ("@a4 drop 1/8", dict(anchors=T15.A4, remainder="drop", level=1 / 8)),
    ("@prev4 mean", dict(anchors=[0, -1, -11, -22])), ("@prev4 1/16", dict(anchors=[0, -1, -11, -22], level=1 / 16)),
    ("@prog4 mean", dict(anchors=T15.A4, progressive=True)),
    ("@prog4 fixed_abs 12", dict(anchors=T15.A4, progressive=True, selector="fixed_abs", level=12)),
    ("fixed_abs 8", dict(selector="fixed_abs", level=8)), ("ctr [0]", dict(center="remainder")),
    ("ctr @a4", dict(center="remainder", anchors=T15.A4)), ("[10] (0 absent)", dict(anchors=[10])),
    ("tail@a1 0.5", dict(selector="tail", level=0.5)), ("tail@a4 0.2", dict(selector="tail", level=0.2, anchors=T15.A4)),
    ("@b8 [0]", dict(block=8)), ("@b8 prev [0,-1]", dict(block=8, anchors=[0, -1])),
]


def section_b_loop():
    worst_o, worst_c, n, bad = 0.0, 0.0, 0, []
    for Hq, Hkv, N, d, seed in [(4, 2, 250, 16, 81), (2, 2, 200, 16, 82), (2, 2, 264, 16, 83)][:1 if HOOK else 3]:
        gen = torch.Generator().manual_seed(seed)
        q = torch.randn(Hq, N, d, generator=gen)
        k = torch.randn(Hkv, N, d, generator=gen).repeat_interleave(Hq // Hkv, dim=0)
        v = torch.randn(Hkv, N, d, generator=gen).repeat_interleave(Hq // Hkv, dim=0)
        sc = d ** -0.5
        for name, kw in B_ARMS:
            blk = kw.get("block", 32)
            for o in sorted({0, 3, blk // 2, blk - 1}):
                for gt in (False, True):
                    for ts in ("prefix", "direct"):
                        if ts == "direct" and (kw.get("remainder") == "drop" or o not in (0, blk - 1)):
                            continue
                        c = cfg_of(g, **kw, block_offset=o, gate_tail=gt, tail_sum=ts)
                        out, st = g.gate_layer(q, k, v, sc, c)
                        ro, rc = ref_gate_s73(q, k, v, sc, c["block"], c["selector"], c["level"], c["remainder"],
                                              c["anchors"], c.get("center", "full"), c.get("progressive", False),
                                              o, gt)
                        md = float((out - ro).abs().max())
                        dc = abs(st["cost_pairs"] - rc)
                        worst_o, worst_c = max(worst_o, md), max(worst_c, dc / max(rc, 1.0))
                        n += 1
                        if not (md < 2e-5 and dc < 1e-6 * max(1.0, rc)):
                            bad.append(f"{name} N={N} o={o} gt={gt} {ts}: maxdiff={md:.2e} cost {st['cost_pairs']} vs {rc}")
    check("B batched == loop reference with block_offset / gate_tail / tail_sum: outputs < 2e-5, cost_pairs == loop",
          not bad, f"{n} configs; max|d|={worst_o:.2e} max rel cost diff={worst_c:.1e} " + "; ".join(bad[:4]))
    TABLES["loop_reference"] = dict(configs=n, max_abs_diff=worst_o, max_rel_cost_diff=worst_c)


def section_b_cost(quick):
    sys.path.insert(0, os.path.join(REPO, "code", "tools"))
    import cost_ledger as CL
    Hq, N, d = 2, 520, 16
    q, k, v = rnd(91, Hq, N, d)
    ok_all, n = True, 0
    for name, kw, nrows_fn in [
            ("[0] mean", dict(), lambda a: 1), ("@a4 mean", dict(anchors=T15.A4), None),
            ("@prev4 drop", dict(anchors=[0, -1, -11, -22], remainder="drop"), None),
            ("@prog4 mean", dict(anchors=T15.A4, progressive=True), None)]:
        anchors = kw.get("anchors", [0])
        for o in (0, 1, 7, 16, 31):
            for gt in (False, True):
                _, st = run_gate(g, q, k, v, d ** -0.5, **kw, block_offset=o, gate_tail=gt)
                cf = Hq * closed_form_cost(N, 32, d, kw.get("remainder", "mean"), o, gt,
                                           lambda s: min(max(1, round(0.25 * s)), s),
                                           lambda s, L: len(set([a for a in anchors if a < L] or [0]) | {0}))
                ok = abs(st["cost_pairs"] - cf) < 1e-6
                L0 = min(o + 32, N)
                ok &= st["forced_dense_blocks"] == Hq * (1 if (gt or (N - o) % 32 == 0) else 2)
                ok_all &= ok
                n += 1
    check("B cost_pairs == closed form (first block o+32 rows, gated tail L_t m + L_t(L_t+1)/2 with the existing "
          "anchors), forced_dense_blocks", ok_all, f"{n} configs")
    # o = 0, gate_tail off: identical to S09 cost_ledger (the S15 check), whatever N
    _, st = run_gate(g, q, k, v, d ** -0.5, anchors=T15.A4)
    led = float(CL.keypair_prefill_pairs(N, 0.25, 4, "mean", d=d, dv=d, L=32)) * Hq
    check("B o=0: cost_pairs == S09 cost_ledger (@a4 1/4, N=520)", abs(st["cost_pairs"] - led) < 1e-6)
    # N = 16384 (e2e length) cost_frac table for S71 (closed form, d = d_v = 128, frac 1/4)
    tab = {}
    arms = {"@a1 mean": ([0], "mean"), "@a4 mean": (T15.A4, "mean"), "@prev4 mean": ([0, -1, -11, -22], "mean"),
            "@a4 drop": (T15.A4, "drop")}
    for name, (anchors, rem) in arms.items():
        for o in (0, 1, 5, 8, 12, 13, 17, 18, 19, 25, 31):
            for gt in (False, True):
                cf = closed_form_cost(16384, 32, 128, rem, o, gt, lambda s: min(max(1, round(0.25 * s)), s),
                                      lambda s, L, A=anchors: len(set([a for a in A if a < L] or [0]) | {0}))
                tab[f"{name} o={o} gate_tail={gt}"] = round(cf / (16384 * 16385 / 2.0), 6)
    TABLES["cost_frac_16384_frac1_4"] = tab
    base = tab["@a4 mean o=0 gate_tail=False"]
    spread_gt = max(abs(v_ - base) for kk, v_ in tab.items() if kk.startswith("@a4 mean") and kk.endswith("True"))
    spread_off = max(abs(v_ - base) for kk, v_ in tab.items() if kk.startswith("@a4 mean") and kk.endswith("False"))
    TABLES["cost_frac_16384_spread"] = dict(o0=base, max_abs_diff_gate_tail=spread_gt, max_abs_diff_dense_tail=spread_off)
    check("B N=16384 @a4 mean 1/4: o=0 closed-form cost_frac = .39197 (S15); offsets recorded (dense partial tail "
          "without gate_tail; per-block anchor-row and summary overhead of a short gated tail with it)",
          abs(base - 0.39197) < 5e-6, f"o=0 {base}; max |diff| gate_tail {spread_gt:.1e}, dense tail {spread_off:.1e}")
    if not quick:
        qq, kk, vv = rnd(92, 1, 16384, 128, 0.3)
        for o, gt in ((13, True), (18, False)):
            _, st = run_gate(g, qq, kk, vv, 128 ** -0.5, anchors=T15.A4, block_offset=o, gate_tail=gt)
            want = tab[f"@a4 mean o={o} gate_tail={gt}"]
            check(f"B N=16384 gate_layer cost_frac == closed form (@a4, o={o}, gate_tail={gt})",
                  abs(st["cost_pairs"] / st["exact_pairs"] - want) < 1e-6,
                  f"{st['cost_pairs'] / st['exact_pairs']:.6f} vs {want}")


def section_b_causality():
    matrix = {}
    N = 256
    for o in (5, 16, 27):
        b0 = o + 4 * 32                              # a full candidate block
        s_t = o + ((N - o) // 32) * 32               # gated tail block (gate_tail=True)
        L_t = N - s_t
        for gt in (False, True):
            for name, kw in T15.CAUSAL.items():
                blk = kw.get("block", 32)
                if blk != 32:
                    continue                         # @b8 needs its own offsets (< 8); covered by the loop test
                kw2 = dict(kw, block_offset=o, gate_tail=gt)
                ok, n = True, 0
                for seed in (0, 1):
                    q, k, v = T15._data(seed, N=N)
                    o1, _ = run_gate(g, q, k, v, 0.25, **kw2)
                    sites = [(b0, t) for t in (1, 10, 11, 21, 31)]
                    if gt:
                        sites += [(s_t, t) for t in sorted({1, L_t // 2, L_t - 1}) if 0 < t < L_t]
                    for bs, t in sites:
                        for kind in ("random", "needle"):
                            q2, k2, v2 = T15._needle(q, k, v, bs, t, kind, kw2, 100 * seed + t)
                            o2, _ = run_gate(g, q2, k2, v2, 0.25, **kw2)
                            ok &= torch.equal(o1[:, :bs + t], o2[:, :bs + t])
                            n += 1
                key = f"causal {name} o={o} gate_tail={gt}"
                matrix[key] = dict(kind="causal", cases=n, all_rows_before_t_torch_equal=bool(ok))
                check(f"B causality {key}: rows < t torch.equal", ok, f"{n} perturbations")
            for name, kw in T15.LOOKAHEAD.items():
                if name.startswith("pred"):
                    continue
                kw2 = dict(kw, block_offset=o, gate_tail=gt)
                drop = kw.get("remainder") == "drop"
                det, n, row0 = 0, 0, []
                row0_ok = True
                tail_rec = []
                for seed in (0, 1):
                    q, k, v = T15._data(seed, N=N)
                    vmax = float(v.norm(dim=-1).max())
                    o1, _ = run_gate(g, q, k, v, 0.25, **kw2)
                    for t in (10, 21, 31):
                        for kind in ("needle", "random"):
                            q2, k2, v2 = T15._needle(q, k, v, b0, t, kind, kw2, 100 * seed + t)
                            o2, _ = run_gate(g, q2, k2, v2, 0.25, **kw2)
                            dif = (o1 - o2).norm(dim=-1).amax(dim=0)
                            det += float(dif[b0 + 1:b0 + t].max()) > 1e-5
                            row0.append(float(dif[b0]))
                            if not drop:
                                row0_ok &= float(dif[b0]) <= 1e-6 * vmax
                            n += 1
                    if gt:                            # the gated tail block: look-ahead only through anchors that exist
                        exist = [a for a in kw.get("anchors", [0]) if 0 < a < L_t]
                        for t in exist + [L_t - 1]:
                            q2, k2, v2 = T15._needle(q, k, v, s_t, t, "needle", kw2, 7 + seed + t)
                            o2, _ = run_gate(g, q2, k2, v2, 0.25, **kw2)
                            dif = (o1 - o2).norm(dim=-1).amax(dim=0)
                            earlier = float(dif[s_t + 1:s_t + t].max()) if t > 1 else 0.0
                            tail_rec.append(dict(t=t, anchor=t in exist, earlier_rows_max=earlier,
                                                 before_block_equal=bool(torch.equal(o1[:, :s_t], o2[:, :s_t]))))
                key = f"look-ahead {name} o={o} gate_tail={gt}"
                ok_t = all(r["before_block_equal"] and ((r["earlier_rows_max"] > 1e-5) == r["anchor"])
                           for r in tail_rec)
                matrix[key] = dict(kind="lookahead", cases=n, detected=det, row0_max=max(row0),
                                   tail_block=dict(start=s_t, rows=L_t, cases=tail_rec) if gt else None)
                ok = det >= 1 and (max(row0) > 1e-3 if drop else row0_ok) and ok_t
                check(f"B causality {key}: dependency detected in rows 1..t-1; row 0 "
                      + ("changes (drop)" if drop else "<= 1e-6 max||v||")
                      + ("; tail block: earlier rows change iff t is an existing anchor" if gt else ""),
                      ok, f"detected {det}/{n}; row0 max={max(row0):.2e}")
    TABLES["causality_matrix_offset"] = matrix
    return matrix


def section_b_gate_tail():
    ok_fd, ok_prefix, ok_cost, n = True, True, True, 0
    for N in (40, 70, 200, 250):
        q, k, v = rnd(95 + N, 3, N, 16, 1.2)
        sc = 0.25
        for o in (0, 3, 16, 31):
            L0, nb, tl = g._grid(N, 32, o)
            for name, kw in list(T15.CAUSAL.items()) + [(n_, kw_) for n_, kw_ in T15.LOOKAHEAD.items()]:
                blk = kw.get("block", 32)
                if o >= blk:
                    continue
                a, sa = run_gate(g, q, k, v, sc, **kw, block_offset=o, gate_tail=False)
                b, sb = run_gate(g, q, k, v, sc, **kw, block_offset=o, gate_tail=True)
                _, nbb, tlb = g._grid(N, blk, o)
                s_t = o + nbb * blk
                ok_fd &= sb["forced_dense_blocks"] == 3 and bool(torch.isfinite(b).all())
                if tlb > 0:
                    ok_prefix &= torch.equal(a[:, :s_t], b[:, :s_t])
                    ok_cost &= sb["tail_block"]["gated"] and sa["tail_block"]["gated"] is False
                else:
                    ok_prefix &= torch.equal(a, b) and sa["cost_pairs"] == sb["cost_pairs"]
                n += 1
    check("B gate_tail: forced_dense_blocks == Hq (first block only) in every layer call (incl. pred, tail, "
          "progressive, @b8)", ok_fd, f"{n} configs")
    check("B gate_tail: rows before the tail block torch.equal to gate_tail off; no tail block -> identical output "
          "and cost", ok_prefix and ok_cost)
    # anchors truncated: tail block of 5 rows under @a4 == the [0] arm on that block; 15 rows use {0, 10}
    N, o = 197, 0                                     # tail [192, 197): 5 rows
    q, k, v = rnd(97, 2, N, 16, 1.2)
    a4, st4 = run_gate(g, q, k, v, 0.25, anchors=T15.A4, gate_tail=True)
    a1, st1 = run_gate(g, q, k, v, 0.25, anchors=[0], gate_tail=True)
    c4 = closed_form_cost(N, 32, 16, "mean", 0, True, lambda s: min(max(1, round(0.25 * s)), s),
                          lambda s, L: len(set([a for a in T15.A4 if a < L] or [0]) | {0})) * 2
    check("B gate_tail anchors truncated: 5-row tail block under @a4 == [0] arm (torch.equal), tail anchors [0], "
          "cost counts 1 anchor row there",
          torch.equal(a4[:, 192:], a1[:, 192:]) and st4["tail_block"]["anchors"] == [0]
          and abs(st4["cost_pairs"] - c4) < 1e-6)
    N = 207                                           # tail [192, 207): 15 rows, anchors {0, 10}
    q, k, v = rnd(98, 2, N, 16, 1.2)
    _, st = run_gate(g, q, k, v, 0.25, anchors=T15.A4, gate_tail=True)
    check("B gate_tail: 15-row tail block keeps anchors {0, 10}", st["tail_block"]["anchors"] == [0, 10])
    # exactness and constant values with offset + gate_tail
    q, k, v = rnd(99, 2, 250, 16)
    ex = torch.stack([T15.exact_head(q[h].double(), k[h].double(), v[h].double(), 0.25) for h in range(2)]).float()
    worst = 0.0
    for kw in (dict(), dict(anchors=T15.A4), dict(anchors=[0, -1, -11, -22]), dict(anchors=T15.A4, progressive=True)):
        o_, st = run_gate(g, q, k, v, 0.25, **kw, level=1.0, block_offset=13, gate_tail=True)
        worst = max(worst, float((o_ - ex).abs().max()))
    check("B m >= s_b with o=13 + gate_tail: exact attention on every row (4 anchor sets)", worst < 1e-5, f"{worst:.1e}")
    const = torch.full((2, 250, 16), 0.37)
    const[..., 1::2] = -1.25
    worst = 0.0
    for name, kw in list(T15.CAUSAL.items()) + list(T15.LOOKAHEAD.items()):
        for ts in ("prefix", "direct"):
            if ts == "direct" and kw.get("remainder") == "drop":
                continue
            o_, _ = run_gate(g, q, k, const, 0.25, **kw, block_offset=min(5, kw.get("block", 32) - 1),
                             gate_tail=True, tail_sum=ts)
            worst = max(worst, float((o_ - const).abs().max()))
    check("B values all equal -> every arm returns that value with offset + gate_tail (prefix and direct)",
          worst <= 1e-5 * 1.25, f"max|d|={worst:.1e}")


# ============================================================================ C  tail_sum direct
def section_c_tiny_T():
    rows = {}
    for gap in (6.0, 8.0, 10.0, 12.0, 22.0):
        q, k, v, sc = T15.tiny_T_data(gap)
        tmin = 1.0
        for b in range(1, 8):
            s = b * 32
            pa = torch.softmax(sc * (k[0, :s] @ q[0, s]).double(), dim=0)
            tmin = min(tmin, float(torch.sort(pa, descending=True).values[round(0.25 * s):].sum()))
        row = dict(T_min_float64=tmin)
        for center in ("full", "remainder"):
            ref, _ = ref_gate_s73(q, k, v, sc, center=center, dtype=torch.float64)
            for ts in ("prefix", "direct"):
                o_, st = run_gate(g, q, k, v, sc, center=center, tail_sum=ts)
                row[f"{center}/{ts}"] = float((o_ - ref).abs().max())
                row[f"{center}/{ts}/tail_mean"] = st["tail_mean"]
        o_p, _ = run_gate(g, q, k, v, sc, center="remainder", tail_sum="prefix")
        o_d, _ = run_gate(g, q, k, v, sc, center="remainder", tail_sum="direct")
        row["remainder: direct - prefix"] = float((o_d - o_p).abs().max())
        rows[f"gap{gap:g}"] = row
    TABLES["tiny_T_vs_float64"] = rows
    print("   max|gate - float64 loop| by tail mass (S15 construction, frac 1/4):")
    for kk, r in rows.items():
        print(f"   T>={r['T_min_float64']:.1e}: full prefix {r['full/prefix']:.1e} direct {r['full/direct']:.1e} | "
              f"ctr prefix {r['remainder/prefix']:.1e} direct {r['remainder/direct']:.1e}")
    mod = [r for kk, r in rows.items() if kk != "gap22"]
    check("C tail_sum=direct, center=remainder: max|gate - float64 reference| <= 2e-6 at T ~ 7e-3 .. 2e-5 "
          "(prefix form: grows ~ eps/T)",
          all(r["remainder/direct"] <= 2e-6 for r in mod)
          and max(r["remainder/prefix"] for r in mod) > 10 * max(r["remainder/direct"] for r in mod),
          "; ".join(f"T>={r['T_min_float64']:.1e}: prefix {r['remainder/prefix']:.1e} direct {r['remainder/direct']:.1e}"
                    for r in mod))
    check("C tail_sum=direct, center=full: <= 1e-6 at every T (as prefix)", all(r["full/direct"] <= 1e-6 for r in rows.values()))
    r22 = rows["gap22"]
    check("C T ~ 1e-9 (S15 F construction): direct keeps T > 0 (tail_mean) where prefix clips to ~0 or loses digits; "
          "both finite and <= 1e-6 from the float64 reference with center=full",
          r22["full/direct"] <= 1e-6 and r22["full/prefix"] <= 1e-5 and r22["full/direct/tail_mean"] > 0,
          f"tail_mean prefix {r22['full/prefix/tail_mean']:.2e} direct {r22['full/direct/tail_mean']:.2e}")
    return rows


def section_c_s68():
    import tests_theory_identities as TI
    out = {}
    calls = {}
    for ts in ("prefix", "direct"):
        rec = []
        P = types.ModuleType(f"anchor_gate_r3[tail_sum={ts}]")
        P.CONFIG = dict(g.CONFIG, tail_sum=ts)

        def gl(q, k, v, scale, cfg=None, _rec=rec):
            o_, st = g.gate_layer(q, k, v, scale, cfg)
            _rec.append((o_.clone(), st.get("tail_mean"), (cfg or {}).get("tail_sum")))
            return o_, st
        P.gate_layer = gl
        TI.REC = TI.Recorder()
        TI.group4_gate(P)
        calls[ts] = rec
        out[ts] = {t["name"]: dict(pass_=t["pass"], max_dev=t["max_dev"], info=t["info"], known=t["known_defect"])
                   for t in TI.REC.results()}
    labels = ([f"N={n}" for n in (1, 31, 33, 63, 65)] + ["equal values mean", "equal values drop", "equal values tail"]
              + ["zero values"] + ["ties equal a", "ties equal b", "ties differ a", "ties differ b"]
              + ["GQA both heads", "GQA head 0", "GQA head 1"] + ["budget rule", "budget f=1.5"]
              + ["tail mass below fp32 resolution"])
    ok_n = len(calls["prefix"]) == len(calls["direct"]) == len(labels)
    ok_n &= all(c[2] == "prefix" for c in calls["prefix"]) and all(c[2] == "direct" for c in calls["direct"])
    per_call = []
    for lab, a, b in zip(labels, calls["prefix"], calls["direct"]):
        per_call.append(dict(case=lab, max_abs_output_change=float((a[0] - b[0]).abs().max()),
                             tail_mean_prefix=a[1], tail_mean_direct=b[1]))
    tests = {}
    for name in out["prefix"]:
        a, b = out["prefix"][name], out["direct"].get(name, {})
        tests[name] = dict(pass_prefix=a["pass_"], pass_direct=b.get("pass_"), max_dev_prefix=a["max_dev"],
                           max_dev_direct=b.get("max_dev"))
    tail_rec = dict(prefix=out["prefix"]["gate_tail_below_fp32_resolution_record"]["info"],
                    direct=out["direct"]["gate_tail_below_fp32_resolution_record"]["info"])
    TABLES["s68_cases_prefix_vs_direct"] = dict(per_call=per_call, tests=tests, tail_below_fp32=tail_rec)
    print("   S68 group-4 cases, max|direct - prefix| of the output:")
    for r in per_call:
        print(f"   {r['case']:34s} {r['max_abs_output_change']:.2e}  tail_mean {r['tail_mean_prefix']} -> {r['tail_mean_direct']}")
    check("C S68 group-4 gate cases run with tail_sum prefix and direct (19 gate_layer calls each, same inputs)", ok_n)
    check("C S68 gate tests: every gate test passes under both forms",
          all(t["pass_prefix"] and t["pass_direct"] for n_, t in tests.items() if n_.startswith("gate")),
          json.dumps({n_: (t["pass_prefix"], t["pass_direct"]) for n_, t in tests.items() if n_.startswith("gate")
                      and not (t["pass_prefix"] and t["pass_direct"])}))
    tp, td = tail_rec["prefix"], tail_rec["direct"]
    check("C S68 'tail mass below fp32 resolution' case: direct keeps T (tail_mean within 1% of T_float64) where "
          "prefix clips it to 0; the output stays within fp32 level (<= 1e-6 rel.) of the float64 representation",
          tp["T_fp32_tail_mean"] == 0.0 and td["T_fp32_tail_mean"] > 0
          and abs(td["T_fp32_tail_mean"] - td["T_float64"]) <= 1e-2 * td["T_float64"]
          and td["max_rel_diff_fp32_vs_float64_representation"] <= 1e-6,
          f"T_float64 {td['T_float64']:.3e}; tail_mean prefix {tp['T_fp32_tail_mean']:.3e} direct "
          f"{td['T_fp32_tail_mean']:.3e}; rel diff vs float64 repr prefix "
          f"{tp['max_rel_diff_fp32_vs_float64_representation']:.2e} direct {td['max_rel_diff_fp32_vs_float64_representation']:.2e}")
    return TABLES["s68_cases_prefix_vs_direct"]


def section_c_misc():
    # direct vs prefix on generic data: small change (T is not small here)
    rows = {}
    for Hq, N, d, amp, seed in [(4, 1000, 32, 0.7, 101), (2, 4096, 64, 0.25, 102)]:
        q, k, v = rnd(seed, Hq, N, d, amp)
        for name, kw in (("[0] 1/4", dict()), ("@a4 1/4", dict(anchors=T15.A4)), ("@a4 1/32", dict(anchors=T15.A4, level=1 / 32)),
                         ("_ctr@a4 1/4", dict(anchors=T15.A4, center="remainder")),
                         ("@prog4 1/4", dict(anchors=T15.A4, progressive=True)),
                         ("tail 0.05 @a4", dict(selector="tail", level=0.05, anchors=T15.A4)),
                         ("pred(real)", dict(selector="pred", level=0.03, predictor=T15.PRED_REAL))):
            a, sa = run_gate(g, q, k, v, d ** -0.5, **kw)
            b, sb = run_gate(g, q, k, v, d ** -0.5, **kw, tail_sum="direct")
            rows[f"{name} N={N} d={d}"] = dict(max_abs_change=float((a - b).abs().max()),
                                               tail_mean_prefix=sa["tail_mean"], tail_mean_direct=sb["tail_mean"],
                                               cost_equal=sa["cost_pairs"] == sb["cost_pairs"])
    TABLES["direct_vs_prefix_generic"] = rows
    worst = max(r["max_abs_change"] for kk, r in rows.items() if not kk.startswith("pred") and not kk.startswith("tail"))
    check("C direct vs prefix on generic random data (T not small): max|change| <= 1e-5, identical cost (fixed arms)",
          worst <= 1e-5 and all(r["cost_equal"] for kk, r in rows.items() if not kk.startswith(("pred", "tail"))),
          f"max|change|={worst:.1e}")
    # boundary: m >= s_b exact, T = 0 finite
    q, k, v = rnd(103, 2, 200, 16)
    ex = torch.stack([T15.exact_head(q[h].double(), k[h].double(), v[h].double(), 0.25) for h in range(2)]).float()
    worst = 0.0
    for kw in (dict(), dict(anchors=T15.A4), dict(anchors=T15.A4, progressive=True), dict(center="remainder"),
               dict(selector="fixed_abs", level=10 ** 6)):
        kw2 = dict(kw)
        if kw2.get("selector") != "fixed_abs":
            kw2["level"] = 1.0
        o_, st = run_gate(g, q, k, v, 0.25, **kw2, tail_sum="direct")
        worst = max(worst, float((o_ - ex).abs().max()))
        worst = max(worst, 0.0 if st["tail_mean"] == 0.0 else 1.0)
    check("C direct: m >= s_b -> T = 0 and exact attention (5 configs)", worst < 1e-5, f"{worst:.1e}")
    # causality unchanged under direct
    ok, n = True, 0
    for name, kw in T15.CAUSAL.items():
        if kw.get("remainder") == "drop":
            continue
        q, k, v = T15._data(0)
        o1, _ = run_gate(g, q, k, v, 0.25, **kw, tail_sum="direct")
        for t in (1, 10, 21, 31):
            q2, k2, v2 = T15._needle(q, k, v, 160, t, "needle", kw, t)
            o2, _ = run_gate(g, q2, k2, v2, 0.25, **kw, tail_sum="direct")
            ok &= torch.equal(o1[:, :160 + t], o2[:, :160 + t])
            n += 1
    check("C direct: every causal S15 arm stays causal (rows < t torch.equal)", ok, f"{n} perturbations")
    # invalid options rejected
    bad_ok = True
    for kw in (dict(block_offset=32), dict(block_offset=-1), dict(tail_sum="log"), dict(block=8, block_offset=8)):
        try:
            run_gate(g, q, k, v, 0.25, **kw)
            bad_ok = False
        except ValueError:
            pass
    check("C invalid block_offset / tail_sum rejected", bad_ok)


# ============================================================================ D  runner
def section_d_parse():
    good = {
        "fixed_mean_1/4@o13": dict(block_offset=13, gate_tail=False, tail_sum="prefix", anchors=[0]),
        "fixed_mean_1/4@prev4@o13@gt": dict(block_offset=13, gate_tail=True, anchors=[0, -1, -11, -22]),
        "fixed_mean_1/4@a4@gt": dict(block_offset=0, gate_tail=True, anchors=[0, 10, 21, 31]),
        "fixed_mean_1/4_dsum": dict(tail_sum="direct", center="full"),
        "fixed_mean_1/4_ctr_dsum@a4": dict(tail_sum="direct", center="remainder", anchors=[0, 10, 21, 31]),
        "fixed_abs_64@prog4@o5@gt": dict(selector="fixed_abs", progressive=True, block_offset=5, gate_tail=True),
        "tail_mean_0.1@a4@o31": dict(selector="tail", block_offset=31),
        "fixed_mean_1/4@b8@o3": dict(block=8, block_offset=3),
        "pred_eps0.03_dsum@gt": dict(selector="pred", tail_sum="direct", gate_tail=True),
    }
    ok = True
    for arm, want in good.items():
        p = R.parse_arm(arm)
        ok &= all(p.get(kk) == vv for kk, vv in want.items()) and p["r3_only"] and p["s73_only"]
    names = {"fixed_mean_1/4@prev4@o13@gt": "fixed_mean_1-4_prev4_o13_gt", "fixed_mean_1/4_ctr_dsum@a4": "fixed_mean_1-4_ctr_dsum_a4",
             "fixed_mean_1/4@o5": "fixed_mean_1-4_o5"}
    ok &= all(R.arm_filename(a) == f for a, f in names.items())
    # S15 / r2 names: unchanged parse, S73 options off
    for arm in F15.E2E_R2_ARMS + F15.NEW_ARMS + ["pred_eps0.03", "fixed_mean_1/128@a8"]:
        a, b = R15.parse_arm(arm), R.parse_arm(arm)
        ok &= {kk: b[kk] for kk in a} == a and b["block_offset"] == 0 and not b["gate_tail"] \
            and b["tail_sum"] == "prefix" and not b["s73_only"]
    check("D parse: S73 names (@o<k>, @gt, _dsum) and file names; every r2/S15 name parses as in S15", ok)
    bad_ok = True
    for bad in ("fixed_mean_1/4@o0", "fixed_mean_1/4@o05", "fixed_mean_1/4@gt@o3", "fixed_mean_1/4@o3@a4",
                "fixed_mean_1/4@gt@gt", "fixed_drop_1/4_dsum", "fixed_mean_1/4_dsum_ctr", "exact@gt", "exact@o3",
                "exact_dsum", "fixed_mean_1/4@b8@o8", "fixed_mean_1/4@a4@a4", "fixed_mean_1/4@x3"):
        try:
            R.parse_arm(bad)
            bad_ok = False
            print("   accepted:", bad)
        except ValueError:
            pass
    try:
        R.apply_config(g, "fixed_mean_1/4@o40")
        bad_ok = False
    except ValueError:
        pass
    try:
        R.apply_config(g15, "fixed_mean_1/4@o3")          # S15 gate has no S73 options
        bad_ok = False
    except ValueError:
        pass
    check("D parse rejects invalid / non-canonical S73 names; offset >= block and a gate without S73 options refused", bad_ok)
    # no leak: an S73 arm followed by an S15 arm resets the options
    R.apply_config(g, "fixed_mean_1/4_dsum@a4@o7@gt")
    R.apply_config(g, "fixed_mean_1/4@a4")
    check("D apply_config resets block_offset / gate_tail / tail_sum for the next unit",
          g.CONFIG["block_offset"] == 0 and g.CONFIG["gate_tail"] is False and g.CONFIG["tail_sum"] == "prefix")
    g.CONFIG.update(mode="sdpa")


def section_d_units(tmp):
    tok = F15.TinyTok()
    ids = F15.prompt_ids()                                  # 138 tokens
    mrow = dict(seq_id="niah_0", workload="niah", answer=1234567, model="tiny", question_start=120)
    model = F15.use_gate(g, F15.tiny_model("llama"))
    rows = {}
    ok = True
    for arm in ("fixed_mean_1/4@gt", "fixed_mean_1/4@prev4@o16@gt", "fixed_mean_1/4@o16", "fixed_mean_1/4_dsum",
                "fixed_mean_1/4_ctr_dsum@a4@o5@gt", "fixed_drop_1/8@a4@o13@gt", "fixed_abs_8@prog4@o5@gt",
                "tail_mean_0.9@a4@o27@gt"):
        res = R.run_unit(model, tok, ids, mrow, arm, g)
        spec = R.parse_arm(arm)
        per = res["per_layer"]
        _, nb, tl = g._grid(138, 32, spec["block_offset"])
        want_fd = 4 if (spec["gate_tail"] or tl == 0) else 8
        qb = res["question_block"]
        cond = (all(r["forced_dense_blocks"] == want_fd for r in per) and 0 < res["cost_frac"] <= 1
                and res["block_offset"] == spec["block_offset"] and res["gate_tail"] == spec["gate_tail"]
                and res["tail_sum"] == spec["tail_sum"] and all(r["block_offset"] == spec["block_offset"] for r in per)
                and qb["first_row"]["pos_in_block"] == (120 - spec["block_offset"]) % 32
                and (qb["first_row"]["kind"] == "tail_gated") == (spec["gate_tail"] and tl > 0 and 120 >= 138 - tl))
        ok &= cond
        rows[arm] = dict(cost_frac=round(res["cost_frac"], 5), forced_dense_per_layer=per[0]["forced_dense_blocks"],
                         question_block=qb, tail_block=per[0]["tail_block"])
        if not cond:
            print("   unit", arm, rows[arm])
    TABLES["tiny_units"] = rows
    check("D run_unit S73 arms (tiny Llama, 138 tokens, 4 heads): per layer forced_dense_blocks = 4 with @gt "
          "(first block only), question_block pos = (120 - o) mod 32, options recorded", ok)
    base = os.path.join(tmp, "exp")
    wl = os.path.join(base, "wl", "fd_smoke")
    os.makedirs(wl, exist_ok=True)
    np.save(os.path.join(wl, "niah_0.npy"), ids)
    json.dump([mrow], open(os.path.join(wl, "meta.json"), "w"))
    json.dump(dict(schema_version=1, model="tiny", model_snapshot="tiny@0"), open(os.path.join(wl, "model_manifest.json"), "w"))
    orig = R.load_model
    R.load_model = lambda manifest, device="cpu": (model, tok)
    try:
        out = os.path.join(tmp, "out")
        rc = R.main(["--base", base, "--run", "fd_smoke", "--out", out, "--device", "cpu",
                     "--arms", "fixed_mean_1/4@prev4@o13@gt,fixed_mean_1/4_dsum@a4"])
        files = sorted(os.listdir(out))
        want = sorted(["niah_0.fixed_mean_1-4_prev4_o13_gt.json", "niah_0.fixed_mean_1-4_dsum_a4.json"])
        row = json.load(open(os.path.join(out, "niah_0.fixed_mean_1-4_prev4_o13_gt.json")))
        check("D main(): S73 arm names in the file names; unit records block_offset / gate_tail / question_block",
              rc == 0 and files == want and row["block_offset"] == 13 and row["gate_tail"] is True
              and row["question_block"]["first_row"]["pos_in_block"] == (120 - 13) % 32, str(files))
    finally:
        R.load_model = orig


def section_d_prefix():
    """Model-level prefix test (as S15 (b)) for S73 arms: tokens changed only after position b0 + p inside one
    gated block (a full block or the gated tail block); causal arms keep logits and every layer's K/V at
    positions <= b0 + p torch.equal; the look-ahead @a4 arm changes some."""
    n_tok = 4 * 32 + 10
    rng = np.random.default_rng(20260925)
    x = rng.integers(3, 250, size=n_tok).astype(np.int64)
    arms = {"fixed_mean_1/4@o16@gt": "causal", "fixed_mean_1/4@prev4@o5@gt": "causal",
            "fixed_drop_1/4@prev4@o16@gt": "causal", "fixed_mean_1/4@prog4@o16@gt": "causal",
            "fixed_mean_1/4_dsum": "causal", "fixed_mean_1/4_ctr_dsum@o16@gt": "causal",
            "fixed_mean_1/4@gt": "causal", "fixed_mean_1/4@a4@o16@gt": "lookahead"}
    records = []
    ok = True
    for fam in ("llama", "qwen3"):
        model = F15.use_gate(g, F15.tiny_model(fam))
        nl = len(model.model.layers)
        for arm, kind in arms.items():
            o = R.parse_arm(arm)["block_offset"]
            grid = g.block_grid(n_tok, 32, o, R.parse_arm(arm)["gate_tail"])
            gated = [(s, L) for s, L, kk in grid if kk in ("gated", "tail_gated")]
            sites = [gated[0]] + ([gated[-1]] if gated[-1] != gated[0] and gated[-1][1] > 6 else [])
            for b0, L in sites:
                p = 5
                x2 = x.copy()
                end = b0 + L
                x2[b0 + p + 1:end] = (x[b0 + p + 1:end] + 1 + rng.integers(0, 200, size=end - b0 - p - 1)) % 250 + 3
                l1, k1, v1, _ = F15._forward(model, x, arm)
                l2, k2, v2, _ = F15._forward(model, x2, arm)
                sl = slice(0, b0 + p + 1)
                eq = torch.equal(l1[sl], l2[sl]) and all(torch.equal(k1[i][:, sl], k2[i][:, sl]) and
                                                         torch.equal(v1[i][:, sl], v2[i][:, sl]) for i in range(nl))
                mx = max(float((k1[i][:, sl] - k2[i][:, sl]).abs().max()) for i in range(nl))
                good = eq if kind == "causal" else (not eq and mx > 1e-5)
                ok &= good
                records.append(dict(model=fam, arm=arm, kind=kind, block_start=b0, block_len=L, p=p,
                                    prefix_torch_equal=bool(eq), kv_max_abs_diff=mx, ok=bool(good)))
    check("D model-level prefix test for S73 arms (tiny Llama/Qwen3): causal arms bit-identical at positions "
          "<= b0+p (full and gated tail blocks), @a4@o16@gt changes", ok,
          f"{len(records)} records; " + json.dumps([r for r in records if not r["ok"]][:3]))
    TABLES["model_prefix_s73"] = records


# ============================================================================ main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--json")
    ap.add_argument("--only", help="comma-separated section-name prefixes to run (development)")
    ap.add_argument("--hook", action="store_true", help="--quick with fewer golden shapes and loop datasets")
    args = ap.parse_args(argv)
    global HOOK
    HOOK = bool(args.hook)
    if HOOK:
        args.quick = True
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    import transformers
    import hashlib
    t0 = time.time()
    print(f"S73 option tests: torch {torch.__version__}, transformers {transformers.__version__}; module {g.__file__}")
    steps = [("A golden gate_layer", lambda: section_a(args.quick)), ("A golden units", section_a_units),
             ("B grid helpers", section_b_grid), ("B grid detection", lambda: section_b_detect(args.quick)),
             ("B loop reference", section_b_loop), ("B cost", lambda: section_b_cost(args.quick)),
             ("B causality o != 0", section_b_causality), ("B gate_tail", section_b_gate_tail),
             ("C tiny T", section_c_tiny_T), ("C S68 cases", section_c_s68), ("C misc", section_c_misc),
             ("D parse", section_d_parse)]
    timing = {}
    only = [x.strip() for x in (args.only or "").split(",") if x.strip()]
    if only:
        steps = [(n_, f_) for n_, f_ in steps if any(n_.startswith(o_) for o_ in only)]
    for name, fn in steps:
        print("==", name)
        t = time.time()
        fn()
        timing[name] = round(time.time() - t, 1)
    if not only or any("D units".startswith(o_) for o_ in only):
        with tempfile.TemporaryDirectory() as tmp:
            print("== D units")
            t = time.time()
            section_d_units(tmp)
            timing["D units"] = round(time.time() - t, 1)
    if not args.quick and (not only or any("D model".startswith(o_) for o_ in only)):
        print("== D model-level prefix")
        t = time.time()
        section_d_prefix()
        timing["D model prefix"] = round(time.time() - t, 1)
    n_ok = sum(r["passed"] for r in RESULTS)
    print(f"\n{n_ok}/{len(RESULTS)} passed ({time.time() - t0:.0f} s)")
    if args.json:
        sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
        out = dict(step="S73", script="code/round1/S73/tests_s73_options.py", quick=bool(args.quick), hook=HOOK,
                   torch=torch.__version__, transformers=transformers.__version__,
                   threads=torch.get_num_threads(), seconds=round(time.time() - t0, 1), timing=timing,
                   source_sha256={(os.path.relpath(p, REPO) if os.path.abspath(p).startswith(REPO + os.sep)
                                   else "scratch/" + os.path.basename(p)): sha(p)
                                  for p in (g.__file__, R.__file__, os.path.join(FROZEN, "anchor_gate_r3.py"),
                                            os.path.join(FROZEN, "fd_anchor_run_r3.py"), os.path.abspath(__file__))},
                   module_dir=os.path.relpath(MOD_DIR, REPO) if MOD_DIR.startswith(REPO) else "scratch",
                   passed=n_ok, total=len(RESULTS), checks=RESULTS, tables=TABLES)
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    return 0 if n_ok == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
