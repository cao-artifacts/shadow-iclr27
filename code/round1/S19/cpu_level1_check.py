#!/usr/bin/env python3
"""Round-1 plan step S19, method 6: CPU check that level=1 (arm fixed_mean_1/1@a4) runs through the
archived round-2 code before it is used on the GPU as a numerical-noise arm (fp32 full exact set
vs bf16 SDPA).

Checks, all with the unchanged code/anchor/anchor_gate.py and fd_anchor_run.py:
  1. parse_arm("fixed_mean_1/1@a4") gives selector=fixed, level=1.0, remainder=mean, 4 anchors.
  2. gate_layer on random fp32 [Hq,N,d] tensors (N=512, 1000; d=16) with level=1: the output equals a
     float64 dense causal softmax to fp32 rounding (every history key is in the exact set, the
     remainder has zero mass), and the stats are finite.
  3. run_unit on the tiny random Llama of tests_fd_anchor_run.py (N=480): validation passes, every
     layer is logged, outputs/cost fields are finite, the greedy tokens equal the exact arm's.
Writes a JSON report (--out). Exit code 0 = all checks pass.
"""
import argparse, json, math, os, sys, time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "code", "anchor"))
os.environ.setdefault("FD_CODE_DIR", os.path.join(REPO, "code", "main_campaign", "code"))

import fd_anchor_run as R                 # noqa: E402
import tests_fd_anchor_run as T           # noqa: E402  (tiny_model, TinyTok)


def dense_ref(q, k, v, scale):
    q64, k64, v64 = q.double(), k.double(), v.double()
    N = q.shape[1]
    s = torch.einsum("hnd,hmd->hnm", q64, k64) * scale
    s = s.masked_fill(torch.triu(torch.ones(N, N, dtype=torch.bool), 1), -math.inf)
    return torch.softmax(s, -1) @ v64


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    rep = dict(step="S19", check="level=1 (fixed_mean_1/1@a4) CPU run-through",
               torch=torch.__version__, checks={})
    ok = True

    spec = R.parse_arm("fixed_mean_1/1@a4")
    c1 = (spec["selector"] == "fixed" and spec["level"] == 1.0 and spec["remainder"] == "mean"
          and spec["anchors"] == [0, 10, 21, 31])
    rep["checks"]["parse_arm"] = dict(spec=spec, ok=bool(c1))
    ok &= c1

    gate = R.load_gate("anchor_gate")
    layer_rows = []
    for N in (512, 1000):
        torch.manual_seed(N)
        Hq, d = 4, 16
        q, k, v = (torch.randn(Hq, N, d) * 1.5 for _ in range(3))
        scale = d ** -0.5
        cfg = dict(gate.CONFIG)
        cfg.update(mode="cut", block=32, selector="fixed", level=1.0, remainder="mean",
                   anchors=[0, 10, 21, 31], log_reference=False, report_rows=None)
        out, st = gate.gate_layer(q, k, v, scale, cfg)
        ref = dense_ref(q, k, v, scale)
        err = float((out.double() - ref).abs().max())
        rel = float(((out.double() - ref).norm(dim=-1) / ref.norm(dim=-1).clamp_min(1e-30)).max())
        finite = bool(torch.isfinite(out).all())
        good = finite and err < 1e-5
        layer_rows.append(dict(N=N, Hq=Hq, d=d, max_abs_vs_float64=err, max_row_rel=rel,
                               cost_frac=st.get("cost_frac"), finite=finite, ok=good))
        ok &= good
    rep["checks"]["gate_layer_level1_vs_float64_dense"] = layer_rows

    model = T.tiny_model()
    gate.attach(model)
    tok = T.TinyTok()
    ids = (np.arange(3, 483, dtype=np.int64) * 7) % 250
    mrow = dict(seq_id="niah_0", workload="niah", answer=1234567, N=len(ids), model="tiny/random-llama")
    t0 = time.time()
    ex = R.run_unit(model, tok, ids, mrow, "exact", gate)
    r1 = R.run_unit(model, tok, ids, mrow, "fixed_mean_1/1@a4", gate)
    fields = ("cost_frac", "fallback_frac", "eps_del_mean", "eps_del_max")
    fin = all(r1[f] is not None and math.isfinite(r1[f]) for f in fields)
    c3 = (r1["validation"]["passed"] and r1["n_layers_logged"] == len(model.model.layers)
          and fin and r1["gen_ids"] == ex["gen_ids"])
    rep["checks"]["run_unit_tiny_llama"] = dict(
        N=len(ids), n_layers_logged=r1["n_layers_logged"], validation=r1["validation"]["passed"],
        frac_hist=r1["frac_hist"], **{f: r1[f] for f in fields},
        rel_question_mean=r1["rel_question_mean"], gen_ids_equal_exact=r1["gen_ids"] == ex["gen_ids"],
        seconds=round(time.time() - t0, 2), ok=bool(c3))
    ok &= c3
    rep["all_ok"] = bool(ok)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1, ensure_ascii=False, default=str)
        f.write("\n")
    print(json.dumps(rep, indent=1, default=str))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
