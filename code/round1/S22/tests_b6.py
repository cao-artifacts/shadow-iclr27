"""CPU checks for the S22 analyzer b6_subspace (about 1 minute, 1 thread).

 1. float32 path = b4_confirm.analyze on the same window (local/global/random r8, anchor-only, restricted 1/128):
    |d err_mean| <= 1e-6 for bases that do not depend on the eigensolver precision, <= 1e-5 for local/restricted.
 2. b2_mechanism.analyze on the same window: energy share (3 budgets) within 1e-5, restricted r8 errors within 1e-5.
 3. Batch output = h2lab.softmax_output for a random basis (float32): max |d| <= 1e-6 per row error.
 4. angles(): identical subspaces give 0; a rotation inside the span gives 0; orthogonal gives 90 degrees.
 5. TV of the anchor-only distribution to dense equals a direct computation.
 6. per-window invariants: lev_check_ok, shuffle M bit-identical, rank-m chain, capture >= energy share,
    self-centre identity residual < 1e-10, J_O PSD (min eig >= -1e-12 lambda_1).
 7. determinism: two calls give identical scalars and errors.
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path[:0] = [str(HERE), str(REPO / "code" / "anchor")]
import b2_mechanism  # noqa: E402
import b4_confirm  # noqa: E402
import b6_subspace  # noqa: E402
import capsweep  # noqa: E402
import h2lab  # noqa: E402
from b0_sweep import load_geometry  # noqa: E402

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
FAIL = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  {detail}" if detail else ""))
    if not ok:
        FAIL.append(name)


def make_ctx(model, task, seq, layer, head_index, wname, geoms):
    path = REPO / "data" / "captures" / model / f"{task}_{seq}.L{layer}.pt"
    q, k, v, scale, meta = h2lab.load_capture(str(path), head_index, "cpu", torch.float32)
    spec = dict((n, (s, l)) for n, s, l in h2lab.window_spec(q.shape[0]))
    start, length = spec[wname]
    identity = f"{model}.L{layer}.h{head_index}"
    unit = f"{model}.{task}_{seq}.L{layer}.h{meta['original_head_id']}"
    info = dict(model=model, task=task, seq_index=seq, layer=layer, head_index=head_index,
                head=meta["original_head_id"], window=wname, unit=unit, meta=meta, n=q.shape[0])
    return capsweep.Ctx(q, k, v, scale, start, length, geoms[identity], identity, info)


def main():
    geoms = load_geometry(str(REPO / "data" / "geometry_compact.npz"))
    cases = [("llama", "lb_hotpotqa", 5, 3, 0, "quarter"), ("qwen", "niah", 6, 20, 1, "quarter")]
    for case in cases:
        ctx = make_ctx(*case, geoms)
        name = ".".join(str(c) for c in case)
        res = b6_subspace.analyze(ctx)
        em = {k: float(np.mean(v)) for k, v in res["errors"].items()}
        s = res["scalars"]
        # 1. b4_confirm
        b4 = b4_confirm.analyze(ctx.q, ctx.k, ctx.v, ctx.scale, ctx.start, ctx.length, ctx.geom, ctx.identity)
        b4m = {k: float(np.mean(v)) for k, v in b4["errors"].items()}
        for mine, ref, tol in (("global.r8.exactexp", "global.r8.exactexp", 1e-6),
                               ("random.r8.exactexp", "random.r8.exactexp", 1e-6),
                               ("anchor_only.r0", "anchor_only.r0", 1e-6),
                               ("local.r8.exactexp", "local.r8.exactexp", 1e-5),
                               ("f0.007812.restricted.r8", "local.r8.exactexp.restricted_f128", 1e-5)):
            dlt = abs(em[mine] - b4m[ref])
            check(f"{name} b4 {mine}", dlt <= tol, f"|d|={dlt:.1e}")
        # 2. b2_mechanism
        b2 = b2_mechanism.analyze(ctx.q, ctx.k, ctx.v, ctx.scale, ctx.start, ctx.length, ctx.geom)
        b2m = {k: float(np.mean(v)) for k, v in b2["errors"].items()}
        for frac in b6_subspace.FRACS:
            tag = b6_subspace.ftag(frac)
            dE = abs(s[f"{tag}.r8.E"] - b2["scalars"][f"{tag}.top8_energy_from_topm"])
            dR = abs(em[f"{tag}.restricted.r8"] - b2m[f"{tag}.local8_restricted"])
            check(f"{name} b2 {tag} energy share / restricted", dE <= 1e-5 and dR <= 1e-5, f"{dE:.1e} {dR:.1e}")
        # 3. Batch vs h2lab.softmax_output
        d = ctx.dense()
        rb = torch.as_tensor(h2lab.random_basis(128, ctx.identity), dtype=torch.float32)[:, :8]
        a = d["qw"][0]
        sa = ctx.scale * (d["kh"] @ a)
        wa = torch.softmax(sa, dim=0)
        kbar = wa @ d["kh"]
        vt = math.sqrt(ctx.scale) * (d["kh"] - kbar) @ torch.as_tensor(ctx.geom["root"], dtype=torch.float32)
        ut = math.sqrt(ctx.scale) * (d["qw"] - a) @ torch.as_tensor(ctx.geom["invroot"], dtype=torch.float32)
        base = sa[None, :] + ctx.scale * ((d["qw"] - a) @ kbar)[:, None]
        t = (ut @ rb) @ (vt @ rb).T
        ref_err = ctx.err(h2lab.softmax_output(base + t, d["lc"], d["vh"], d["vc"])[0])
        dmax = float(np.max(np.abs(ref_err - res["errors"]["random.r8.exactexp"])))
        check(f"{name} batched softmax == h2lab.softmax_output", dmax <= 1e-6, f"max row |d|={dmax:.1e}")
        # 5. TV anchor-only vs dense, direct
        qa = torch.softmax(base, dim=1)
        qd = torch.softmax(base + ut @ vt.T, dim=1)
        tv = (0.5 * (qa - qd).abs().sum(dim=1))[1:].double().numpy()
        dtv = float(np.max(np.abs(tv - res["vectors"]["tv.anchor_only.r0~dense"])))
        check(f"{name} TV anchor-only~dense direct", dtv <= 1e-6, f"{dtv:.1e}")
        # 6. invariants
        for frac in b6_subspace.FRACS:
            tag = b6_subspace.ftag(frac)
            ok = s[f"{tag}.lev_check_ok"] == 1
            ok &= all(s[f"{tag}.shuf.M_equal{i}"] == 1 for i in range(3))
            ok &= s[f"{tag}.r8.cap"] >= s[f"{tag}.r8.E"] - 1e-10
            ok &= s[f"{tag}.self.identity_resid"] < 1e-10
            ok &= s[f"{tag}.JO_min_eig"] >= -1e-12 * s["J_eig"][0]
            tol = 1e-9 * s["J_trace"]
            if s[f"{tag}.m"] < 128:
                ok &= s[f"{tag}.tailspec_m"] <= s[f"{tag}.span_resid"] + tol
                ok &= s[f"{tag}.span_resid"] <= s[f"{tag}.JO_tr"] + tol <= s[f"{tag}.TBw2"] + 2 * tol
            ok &= abs(s[f"{tag}.r8.PmPH_2"] - s[f"{tag}.r8.sin2"]) < 1e-8
            ok &= abs(s[f"{tag}.r8.PmPH_F"] - math.sqrt(2) * s[f"{tag}.r8.sinF"]) < 1e-8
            check(f"{name} {tag} invariants (lev, shuffle M, chain, capture>=E, identity, PSD, projector norms)", ok)
        # 7. determinism
        res2 = b6_subspace.analyze(ctx)
        same = res2["scalars"] == res["scalars"] and all(np.array_equal(res2["errors"][k], v) for k, v in res["errors"].items())
        check(f"{name} deterministic", same)
    # 4. angles
    rng = np.random.default_rng(0)
    q8 = torch.as_tensor(np.linalg.qr(rng.standard_normal((128, 8)))[0])
    rot = torch.as_tensor(np.linalg.qr(rng.standard_normal((8, 8)))[0])
    a0 = b6_subspace.angles(q8, q8)
    a1 = b6_subspace.angles(q8, q8 @ rot)
    full = torch.as_tensor(np.linalg.qr(rng.standard_normal((128, 16)))[0])
    a2 = b6_subspace.angles(full[:, :8], full[:, 8:])
    check("angles identical/rotated/orthogonal", a0["maxang"] < 1e-5 and a1["maxang"] < 1e-5 and abs(a2["maxang"] - 90) < 1e-6
          and abs(a2["sinF"] - math.sqrt(8)) < 1e-9)
    print(f"{'ALL PASS' if not FAIL else str(len(FAIL)) + ' FAILED'}")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
