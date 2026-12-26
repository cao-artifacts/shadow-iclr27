"""CPU tests for capsweep / capagg / rankstats (plan step S07).

Run:  source code/env.sh && OMP_NUM_THREADS=4 python3 code/anchor/tests_capsweep.py [--real]
Exit 0 iff every check passes. The default set uses synthetic captures written to a temp directory
(about 10 s, incl. one 2-worker spawn pool); --real adds a bitwise check on one real capture file
from data/captures (quarter window vs custom window at the quarter start, b4 analyzer).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np                                   # noqa: E402
import torch                                         # noqa: E402
from scipy.stats import spearmanr                    # noqa: E402

import b4_aggregate                                  # noqa: E402
import capagg                                        # noqa: E402
import capsweep                                      # noqa: E402
import h2lab                                         # noqa: E402
import rankstats                                     # noqa: E402

OK = []


def check(name, cond, extra=""):
    OK.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name + ((" | " + extra) if extra else ""), flush=True)


# ------------------------------------------------------------------ h2lab primitives
def test_softmax_output():
    g = torch.Generator().manual_seed(1)
    m, nh, dv = 6, 40, 5
    lh = torch.randn(m, nh, generator=g, dtype=torch.float64) * 3
    lc = torch.randn(m, m, generator=g, dtype=torch.float64)
    lc = torch.where(torch.tril(torch.ones(m, m, dtype=torch.bool)), lc, torch.full_like(lc, float("-inf")))
    vh = torch.randn(nh, dv, generator=g, dtype=torch.float64)
    vc = torch.randn(m, dv, generator=g, dtype=torch.float64)
    out, p = h2lab.softmax_output(lh, lc, vh, vc)
    p_ref = torch.softmax(torch.cat([lh, lc], 1), dim=1)
    out_ref = p_ref @ torch.cat([vh, vc], 0)
    check("softmax_output: output = softmax(logits) @ V", torch.allclose(out, out_ref, atol=1e-13, rtol=0),
          f"max {float((out - out_ref).abs().max()):.1e}")
    check("softmax_output: p rows sum to 1, -inf entries get 0",
          torch.allclose(p.sum(1), torch.ones(m, dtype=torch.float64), atol=1e-14) and
          bool((p[:, nh:][~torch.tril(torch.ones(m, m, dtype=torch.bool))] == 0).all()))
    big = lh + 800.0                                   # shift invariance, no overflow
    out2, _ = h2lab.softmax_output(big, lc + 800.0, vh, vc)
    check("softmax_output: shift invariant without overflow", torch.allclose(out2, out, atol=1e-12) and bool(torch.isfinite(out2).all()))
    # all-history-masked row (drop arm with no exact key) still valid through the causal block
    out3, p3 = h2lab.softmax_output(torch.full_like(lh, float("-inf")), lc, vh, vc)
    check("softmax_output: history all -inf keeps finite output", bool(torch.isfinite(out3).all()) and float(p3[:, :nh].abs().max()) == 0.0)


def test_topk_mask():
    g = torch.Generator().manual_seed(2)
    s = torch.randn(50, generator=g)
    mask = h2lab.topk_mask(s, 7)
    top = set(torch.argsort(s, descending=True)[:7].tolist())
    check("topk_mask shared: exactly the 7 largest", mask.dtype == torch.bool and int(mask.sum()) == 7 and set(torch.nonzero(mask).flatten().tolist()) == top)
    S = torch.randn(4, 30, generator=g)
    M = h2lab.topk_mask(S, 5)
    rows_ok = all(set(torch.nonzero(M[i]).flatten().tolist()) == set(torch.argsort(S[i], descending=True)[:5].tolist()) for i in range(4))
    check("topk_mask per-query: each row its own top 5", M.shape == S.shape and rows_ok and bool((M.sum(1) == 5).all()))
    check("topk_mask: m > N selects all", bool(h2lab.topk_mask(s, 500).all()))
    check("topk_mask: m = 0 selects none", int(h2lab.topk_mask(s, 0).sum()) == 0)


# ------------------------------------------------------------------ windows
def test_window_specs():
    try:
        capsweep._check_window_spec_matches_h2lab()
        ok = True
    except AssertionError:
        ok = False
    check("WindowSpec quarter/late (L=32) == h2lab.window_spec", ok)
    specs = capsweep.parse_windows("quarter,late,quarter:64,late:128,start=100,start=100:256")
    names = [w.name for w in specs]
    check("parse_windows names", names == ["quarter", "late", "quarter.L64", "late.L128", "s100.L32", "s100.L256"], str(names))
    n = 1000
    check("quarter:L keeps the quarter start (b1 convention)", specs[2].resolve(n) == ("quarter.L64", 224, 64))
    check("late:L ends where the 32-query late window ends", specs[3].resolve(n) == ("late.L128", 992 - 128, 128))
    check("out-of-bounds windows resolve to None",
          capsweep.WindowSpec("start", 32, 990).resolve(n) is None and capsweep.WindowSpec("start", 32, 0).resolve(n) is None
          and capsweep.WindowSpec("quarter", 256).resolve(300) is None)


# ------------------------------------------------------------------ synthetic captures
def write_synthetic(root, n=900, d=16, layers=(0, 1), seqs=(4, 5)):
    """Captures in the runpod_capture format (two heads) plus a matching geometry npz."""
    g = torch.Generator().manual_seed(7)
    os.makedirs(os.path.join(root, "caps", "llama"), exist_ok=True)
    geom = {}
    for layer in layers:
        for seq in seqs:
            q = torch.randn(2, n, d, generator=g) * 1.5
            k = torch.randn(2, n, d, generator=g) + 0.5 * torch.randn(1, 1, d, generator=g)
            v = torch.randn(2, n, d, generator=g)
            obj = dict(Q=q.to(torch.bfloat16), K=k.to(torch.bfloat16), V=v.to(torch.bfloat16), scale=1 / math.sqrt(d),
                       seq_id=f"fwe_{seq}", layer=layer, model_family="llama", original_head_ids=[0, 12],
                       input_tokens=n, head_dim=d)
            torch.save(obj, os.path.join(root, "caps", "llama", f"fwe_{seq}.L{layer}.pt"))
        rng = np.random.default_rng(layer)
        for h in (0, 1):
            a = rng.standard_normal((d, d))
            cov = a @ a.T / d + np.eye(d)
            w, u = np.linalg.eigh(cov)
            geom[f"llama.L{layer}.h{h}.root"] = (u * np.sqrt(w)) @ u.T
            geom[f"llama.L{layer}.h{h}.invroot"] = (u / np.sqrt(w)) @ u.T
            geom[f"llama.L{layer}.h{h}.global_basis"] = np.linalg.qr(rng.standard_normal((d, d)))[0]
            geom[f"llama.L{layer}.h{h}.global_spectrum"] = np.sort(rng.random(d))[::-1]
    np.savez(os.path.join(root, "geom.npz"), **geom)
    return os.path.join(root, "caps"), os.path.join(root, "geom.npz")


def sweep_args(caps, geom, out, **kw):
    ap = argparse.ArgumentParser()
    capsweep.add_sweep_args(ap)
    ap.add_argument("--out")
    args = ap.parse_args(["--out", out, "--captures", caps, "--geometry", geom, "--models", "llama", "--progress", "0"])
    for key, val in kw.items():
        setattr(args, key, val)
    os.makedirs(out, exist_ok=True)
    return args


def rows_by(root, model="llama"):
    with open(os.path.join(root, model, "summary.jsonl")) as fh:
        return {(r["unit"], r["window"]): r for r in map(json.loads, fh)}


def test_driver_synthetic(tmp):
    caps, geom = write_synthetic(tmp)
    n = 900
    qstart = (n // 4 // 32) * 32
    # quarter window vs custom window at the quarter start, same pass: bitwise equal errors
    a1 = sweep_args(caps, geom, os.path.join(tmp, "s1"), windows=f"quarter,late,start={qstart},start=880", save_npz=True,
                    f64_spotcheck=2)
    info = capsweep.run_sweep(a1)
    rows = rows_by(a1.out)
    same, total = 0, 0
    for (unit, win), r in rows.items():
        if win != "quarter":
            continue
        c = rows[(unit, f"s{qstart}.L32")]
        total += 1
        za = np.load(os.path.join(a1.out, "llama", f"{unit}.quarter.npz"))
        zb = np.load(os.path.join(a1.out, "llama", f"{unit}.s{qstart}.L32.npz"))
        arrays_equal = za.files == zb.files and all(np.array_equal(za[f], zb[f]) for f in za.files)
        same += int(r["err_mean"] == c["err_mean"] and r["scalars"] == c["scalars"] and r["q_start"] == c["q_start"] and arrays_equal)
    check("custom window at the quarter start == quarter window (bitwise, all err/vec arrays)", total == 8 and same == total, f"{same}/{total}")
    check("out-of-bounds custom window skipped and counted", info["skipped"].get("s880.L32:out_of_bounds") == 8, str(info["skipped"]))
    r0 = next(iter(rows.values()))
    check("summary rows carry every b4 field", all(f in r0 for f in capsweep.ROW_FIELDS_B4) and r0["cluster"] in ("fwe:4", "fwe:5"))
    # driver == direct b4_confirm.analyze on the same tensors
    import b4_confirm
    geoms = capsweep.load_geometry(geom)
    q, k, v, scale, meta = h2lab.load_capture(os.path.join(caps, "llama", "fwe_4.L1.pt"), 1, "cpu")
    direct = b4_confirm.analyze(q, k, v, scale, qstart, 32, geoms["llama.L1.h1"], "llama.L1.h1")
    drv = rows[("llama.fwe_4.L1.h12", "quarter")]
    check("driver row == b4_confirm.analyze called directly", all(drv["err_mean"][kk] == float(np.mean(a)) for kk, a in direct["errors"].items()))
    # f64 spot check recorded and small
    with open(os.path.join(a1.out, "f64_spotcheck.jsonl")) as fh:
        spots = [json.loads(line) for line in fh]
    # (spot windows are drawn before bounds are known, so an out-of-bounds draw records nothing;
    #  top-m and eigenbasis keys can flip between fp32 and fp64 on bf16-quantised synthetic data,
    #  so only the selection-free anchor_only.r0 key is held to a tolerance here)
    check("f64 spot check: records written, anchor_only.r0 fp32-fp64 mean diff < 1e-5",
          1 <= len(spots) <= 2 and all(s["analyzers"]["b4"]["per_key"]["anchor_only.r0"]["mean_abs"] < 1e-5 for s in spots),
          str([s["analyzers"]["b4"]["per_key"]["anchor_only.r0"]["mean_abs"] for s in spots]))
    # dense() in Ctx reproduces b4's reference
    ctx = capsweep.Ctx(q, k, v, scale, qstart, 32, geoms["llama.L1.h1"], "llama.L1.h1", {})
    e_ctx = ctx.err(h2lab.softmax_output(torch.full_like(ctx.dense()["lh"], float("-inf")), ctx.dense()["lc"], ctx.dense()["vh"], ctx.dense()["vc"])[0])
    base_err = ctx.err(ctx.dense()["ref"])
    check("Ctx.err(ref) == 0 and drop-all error finite", float(np.abs(base_err).max()) == 0.0 and bool(np.isfinite(e_ctx).all()))
    # two analyzers in one pass -> separate roots; a user analyzer via module:function
    mod_dir = os.path.join(tmp, "mods")
    os.makedirs(mod_dir, exist_ok=True)
    with open(os.path.join(mod_dir, "toy_an.py"), "w") as fh:
        fh.write("import numpy as np\n"
                 "def analyze(ctx):\n"
                 "    d = ctx.dense()\n"
                 "    return dict(errors={'zero': np.zeros(ctx.length)}, scalars={'nh': int(d['nh'])}, vectors={})\n")
    with open(os.path.join(mod_dir, "toy_geom.py"), "w") as fh:
        fh.write("import os\n"
                 "from b0_sweep import load_geometry\n"
                 "import capsweep\n"
                 "_G = {}\n"
                 "def build(info):\n"
                 "    path = os.environ['CAPSWEEP_TEST_GEOM']\n"
                 "    if path not in _G:\n"
                 "        _G[path] = load_geometry(path)\n"
                 "    return _G[path][info['identity']]\n"
                 "def late_only(ctx):\n"
                 "    if ctx.window != 'late':\n"
                 "        raise capsweep.SkipWindow('not late')\n"
                 "    return dict(errors={}, scalars={'q_len': ctx.length}, vectors={})\n")
    sys.path.insert(0, mod_dir)
    # geometry_builder hook: a builder that returns the npz geometry gives the same rows as --geometry
    os.environ["CAPSWEEP_TEST_GEOM"] = geom
    ag = sweep_args(caps, "none", os.path.join(tmp, "sg"), windows="quarter", geometry_builder="toy_geom:build")
    capsweep.run_sweep(ag)
    rg = rows_by(ag.out)
    check("geometry_builder hook (no --geometry) == npz geometry, bitwise",
          len(rg) == 8 and all(rg[key]["err_mean"] == rows[key]["err_mean"] and rg[key]["scalars"] == rows[key]["scalars"] for key in rg))
    # an analyzer may skip a window by raising SkipWindow; the skip is counted, not written
    ask = sweep_args(caps, geom, os.path.join(tmp, "ssk"), windows="quarter,late", analyzer=["lo=toy_geom:late_only"])
    info_sk = capsweep.run_sweep(ask)
    rsk = rows_by(ask.out)
    check("SkipWindow: skipped windows counted, others written",
          len(rsk) == 8 and all(w == "late" for _, w in rsk) and info_sk["skipped"] == {"lo:quarter:skip:not late": 8},
          str(info_sk["skipped"]))
    a2 = sweep_args(caps, geom, os.path.join(tmp, "s2"), windows="quarter", analyzer=["b4", "toy=toy_an:analyze"])
    capsweep.run_sweep(a2)
    rb4, rtoy = rows_by(os.path.join(a2.out, "b4")), rows_by(os.path.join(a2.out, "toy"))
    check("two analyzers, one pass: b4 rows identical to the single-analyzer run",
          all(rb4[key]["err_mean"] == rows[key]["err_mean"] for key in rb4) and len(rb4) == 8 and len(rtoy) == 8)
    # process pool gives the same rows as a single process with the same per-process thread count
    # (the intra-op thread count changes fp32 reduction order, so 8 vs 1 threads agree only to ~1e-7)
    a3 = sweep_args(caps, geom, os.path.join(tmp, "s3"), windows="quarter,late", workers=2, threads=2)
    capsweep.run_sweep(a3)
    a3s = sweep_args(caps, geom, os.path.join(tmp, "s3s"), windows="quarter,late", workers=1, threads=1)
    capsweep.run_sweep(a3s)
    rp, rs1 = rows_by(a3.out), rows_by(a3s.out)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    check("process pool (2 workers x 1 thread) == single process (1 thread), bitwise",
          all(rp[key]["err_mean"] == rs1[key]["err_mean"] for key in rp) and len(rp) == 16)
    dmax = max(abs(rp[key]["err_mean"][kk] - rows[key]["err_mean"][kk]) for key in rp for kk in rp[key]["err_mean"])
    check("1-thread vs default-thread rows agree to 1e-6", dmax <= 1e-6, f"max {dmax:.1e}")
    # resume skips existing windows
    a4 = sweep_args(caps, geom, a3.out, windows="quarter,late,quarter:64", resume=True)
    info4 = capsweep.run_sweep(a4)
    with open(os.path.join(a3.out, "llama", "summary.jsonl")) as fh:
        n_rows = sum(1 for _ in fh)
    check("--resume adds only the new windows", info4["rows_written"] == {"b4.llama": 8} and n_rows == 24, str(info4["rows_written"]))


def test_real_capture():
    caps = str(capsweep.DEFAULT_CAPTURES)
    path = os.path.join(caps, "llama", "fwe_4.L0.pt")
    if not os.path.exists(path):
        check("real capture available", False, path)
        return
    import b4_confirm
    geoms = capsweep.load_geometry(str(capsweep.DEFAULT_GEOMETRY))
    q, k, v, scale, _ = h2lab.load_capture(path, 0, "cpu")
    (_, qs, ln), _ = h2lab.window_spec(q.shape[0])
    ws = capsweep.WindowSpec("start", 32, qs).resolve(q.shape[0])
    a = b4_confirm.analyze(q, k, v, scale, qs, ln, geoms["llama.L0.h0"], "llama.L0.h0")
    b = b4_confirm.analyze(q, k, v, scale, ws[1], ws[2], geoms["llama.L0.h0"], "llama.L0.h0")
    eq = all(np.array_equal(a["errors"][kk], b["errors"][kk]) for kk in a["errors"]) and a["scalars"] == b["scalars"]
    check("real capture: start=quarter window bitwise == quarter window (b4)", eq and ws[1] == qs)


# ------------------------------------------------------------------ rankstats / capagg
def test_rankstats():
    check("spearman((0,0,1),(0,1,0)) == -0.5 (average ranks)", abs(rankstats.spearman([0, 0, 1], [0, 1, 0]) + 0.5) < 1e-15)
    check("the archived two-argsort rule gives +0.5 on the same input", abs(b4_aggregate.spearman([0, 0, 1], [0, 1, 0]) - 0.5) < 1e-15)
    check("constant input -> NaN", math.isnan(rankstats.spearman([1, 1, 1, 1], [1, 2, 3, 4])) and math.isnan(rankstats.spearman([1, 2, 3], [5, 5, 5])))
    check("n = 2 -> NaN", math.isnan(rankstats.spearman([1, 2], [2, 1])))
    check("non-finite pairs dropped", abs(rankstats.spearman([1, 2, np.nan, 3, np.inf], [1, 2, 5, 3, 0]) - 1.0) < 1e-15)
    check("fewer than 3 finite pairs -> NaN", math.isnan(rankstats.spearman([1, np.nan, 3, np.nan], [1, 2, np.nan, 4])))
    rng = np.random.default_rng(20260925)
    worst = 0.0
    for _ in range(300):
        n = int(rng.integers(3, 400))
        xs = rng.integers(0, int(rng.integers(2, 12)), n).astype(float)     # heavy ties
        ys = np.where(rng.random(n) < 0.5, rng.integers(0, 5, n), rng.standard_normal(n))
        if np.ptp(xs) == 0 or np.ptp(ys) == 0:
            continue
        worst = max(worst, abs(rankstats.spearman(xs, ys) - spearmanr(xs, ys).statistic))
    check("random tied data: |rankstats - scipy.spearmanr| <= 1e-12", worst <= 1e-12, f"max {worst:.1e}")
    z = rng.standard_normal(200)
    y = z**3 + rng.standard_normal(200)
    check("no ties: equals the archived two-argsort rule", abs(rankstats.spearman(z, y) - b4_aggregate.spearman(z, y)) < 1e-12)


def test_capagg():
    check("capagg re-exports the b4 aggregation unchanged",
          capagg.cluster_bootstrap is b4_aggregate.cluster_bootstrap and capagg.level_cluster_stat is b4_aggregate.level_cluster_stat
          and capagg.paired_cluster_stat is b4_aggregate.paired_cluster_stat)
    check("capagg.spearman is the average-rank version", capagg.spearman is rankstats.spearman)
    rows = [dict(cluster=f"t{t}:{s}", err_mean={"a": 0.01 * t + 0.001 * s + 0.0001 * w, "b": 0.02}) for t in range(3) for s in range(4) for w in range(2)]
    st = capagg.level_cluster_stat(rows, "a")
    check("level_cluster_stat: task-equal cluster mean", abs(st["estimate"] - (0.01 + 0.0015 + 0.00005)) < 1e-12 and st["clusters"] == 12)
    pt = capagg.paired_cluster_stat(rows, "a", "b")
    check("paired_cluster_stat: mean of a-b", abs(pt["estimate"] - (st["estimate"] - 0.02)) < 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    test_softmax_output()
    test_topk_mask()
    test_window_specs()
    test_rankstats()
    test_capagg()
    with tempfile.TemporaryDirectory() as tmp:
        test_driver_synthetic(tmp)
    if args.real:
        test_real_capture()
    print(f"{sum(OK)}/{len(OK)} checks passed")
    sys.exit(0 if all(OK) else 1)


if __name__ == "__main__":
    main()
