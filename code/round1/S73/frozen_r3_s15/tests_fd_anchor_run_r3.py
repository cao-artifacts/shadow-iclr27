"""CPU tests of fd_anchor_run_r3 + anchor_gate_r3 on tiny random HF models (round-1 plan step S15).

Run (from the repository root, after `source code/env.sh`; works with transformers 4.57.6 and 5.x):
    OMP_NUM_THREADS=8 python3 code/anchor/tests_fd_anchor_run_r3.py [--causality-json OUT.json] [--json CHECKS.json]

Tests
  parse / shards      r3 arm grammar (r2 names parse to the r2 CONFIG), file names carry the block
  run_unit / main     structural gates, new arms, resume, .failed isolation, teacher-forcing plumbing
  r2 == r3 units      the 8 e2e_r2 arms through fd_anchor_run(r2)+anchor_gate vs fd_anchor_run_r3+anchor_gate_r3
                      on tiny Llama and Qwen3: gen_ids, cost_pairs and every r2 unit field and every r2
                      per_layer field identical (timing excluded)
  new fields (c)      abs_report / vrms_report / rel_report_p50/p90/p99 against an independent per-row
                      float64 recomputation (atol 1e-6) from the captured per-layer q/k/v and output
  teacher forcing     exact arm: TF log-probs == one full-sequence forward (atol 1e-4); cut arm: TF ==
                      step-by-step forced decode (atol 1e-4); greedy output unchanged with TF on;
                      gold / exact_gen targets
  model prefix (b)    tiny Llama and Qwen3 (3 layers, hidden 64, 4 query heads, 2 KV heads, head_dim 16),
                      length 4*32+10, block start 64, p in {5, 12}; x' differs from x only in (64+p, 95].
                      exact and causal arms: logits and every layer's K/V at positions <= 64+p torch.equal;
                      look-ahead arms: >= 1 (layer, position) with max|d| > 1e-5 and layer-0 K/V unchanged;
                      per (layer, position) max|d| recorded (> 1e-5 "changed", <= 1e-6 "float-level").
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time

import numpy as np
import torch

SELF_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SELF_DIR)

import fd_anchor_run as R2            # noqa: E402  (r2 runner, read-only baseline)
import fd_anchor_run_r3 as R          # noqa: E402
import fd_anchor_stats as S           # noqa: E402

CODE_DIR = R.add_project_code_path()
import fulldepth                      # noqa: E402
import anchor_gate as G2              # noqa: E402
import anchor_gate_r3 as G            # noqa: E402

CHECKS = []
E2E_R2_ARMS = ["exact", "fixed_mean_1/4", "fixed_mean_1/4@a4", "fixed_mean_1/8@a4", "fixed_mean_1/32@a4",
               "fixed_drop_1/8@a4", "tail_mean_0.05@a4", "tail_mean_0.1@a4"]
NEW_ARMS = ["fixed_mean_1/4@prev4", "fixed_drop_1/4@prev4", "fixed_mean_1/4@b8", "fixed_mean_1/4@prog4",
            "fixed_drop_1/8@prog4", "fixed_abs_8", "fixed_abs_drop_8", "fixed_mean_1/4_ctr",
            "fixed_mean_1/4_ctr@a4", "tail_mean_0.9@a1", "fixed_mean_1/4@a4"]


def check(name, cond, extra=""):
    CHECKS.append(dict(name=name, passed=bool(cond), detail=str(extra)))
    print(("PASS " if cond else "FAIL ") + name + ((" | " + str(extra)) if extra else ""), flush=True)
    if not cond:
        raise AssertionError(name + " " + str(extra))


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


class TinyTok:
    """eos_token_id, decode and encode (encode only for the gold teacher-forcing target)."""
    eos_token_id = None

    def decode(self, ids, skip_special_tokens=False):
        return " ".join(str(int(i) % 97) for i in ids)     # never a newline: decode runs max_new steps

    def encode(self, text, add_special_tokens=False):
        return [3 + (ord(c) % 200) for c in text]


def tiny_model(family="llama", layers=3):
    from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM
    common = dict(vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=layers,
                  num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
                  attn_implementation="sdpa")
    torch.manual_seed(0)
    if family == "llama":
        model = LlamaForCausalLM(LlamaConfig(**common))
    else:
        model = Qwen3ForCausalLM(Qwen3Config(head_dim=16, **common))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def use_gate(gate, model):
    """The HF AttentionInterface registry is global and keyed by name ("anchor_gate" for r2 and r3):
    point it at `gate` before each run and make sure the model uses it."""
    from transformers import AttentionInterface
    gate.attach(model)
    AttentionInterface.register("anchor_gate", gate.anchor_gate_attention)
    return model


def prompt_ids(n=4 * 32 + 10, seed=7):
    rng = np.random.default_rng(seed)
    return rng.integers(3, 250, size=n).astype(np.int64)


# ============================================================================ parse / shards
def test_parse_arm():
    for arm in E2E_R2_ARMS + ["pred_eps0.03", "tail_drop_0.2", "fixed_mean_1/128@a8"]:
        a, b = R2.parse_arm(arm), R.parse_arm(arm)
        check(f"parse r2 name {arm}: r2 CONFIG keys identical, r3 defaults",
              {k: b[k] for k in a} == a and b["center"] == "full" and not b["progressive"]
              and b["block"] is None and not b["r3_only"])
    p = R.parse_arm("fixed_mean_1/4@prev4")
    check("parse @prev4", p["anchors"] == [0, -1, -11, -22] and p["r3_only"])
    p = R.parse_arm("fixed_mean_1/4@b8")
    check("parse @b8", p["block"] == 8 and p["anchors"] == [0] and R.arm_filename("fixed_mean_1/4@b8") == "fixed_mean_1-4_b8")
    p = R.parse_arm("fixed_drop_1/8@prog4")
    check("parse @prog4", p["progressive"] and p["anchors"] == [0, 10, 21, 31] and p["remainder"] == "drop")
    p = R.parse_arm("fixed_abs_512")
    check("parse fixed_abs_<M>", p["selector"] == "fixed_abs" and p["level"] == 512.0 and p["remainder"] == "mean")
    p = R.parse_arm("fixed_abs_drop_64@prog4")
    check("parse fixed_abs_drop_<M>@prog4", p["selector"] == "fixed_abs" and p["remainder"] == "drop" and p["progressive"])
    p = R.parse_arm("fixed_mean_1/4_ctr@a4")
    check("parse _ctr@a4", p["center"] == "remainder" and p["anchors"] == [0, 10, 21, 31]
          and R.arm_filename("fixed_mean_1/4_ctr@a4") == "fixed_mean_1-4_ctr_a4")
    bad_ok = True
    for bad in ("fixed_mean", "tail_mean_0.1@prog4", "pred_eps0.03@prog4", "fixed_drop_1/4_ctr",
                "exact_ctr", "exact@b8", "fixed_mean_1/4@prev3", "fixed_mean_1/4@b1", "fixed_abs_0",
                "fixed_mean_1/4@a3"):
        try:
            R.parse_arm(bad)
            bad_ok = False
            print("   accepted:", bad)
        except ValueError:
            pass
    check("parse rejects invalid r3 names", bad_ok)
    try:
        R.apply_config(G2, "fixed_mean_1/4@prog4")
        check("r3-only arm refused with the r2 gate module", False)
    except ValueError:
        check("r3-only arm refused with the r2 gate module", True)
    finally:
        G2.CONFIG.update(mode="sdpa")


def test_shards():
    meta = [dict(seq_id=f"niah_{i}", workload="niah") for i in range(7)]
    arms = ["exact", "fixed_mean_1/8@prev4"]
    full = R.unit_list(meta, arms, 0, 1)
    parts = [R.unit_list(meta, arms, s, 3) for s in range(3)]
    flat = [u for part in parts for u in part]
    check("shards partition", sorted(flat) == sorted(full) and len(set(flat)) == 14)


# ============================================================================ r2 == r3 units
R2_UNIT_SKIP = {"timing"}


def test_r2_equivalence():
    tok = TinyTok()
    ids = prompt_ids()
    mrow = dict(seq_id="niah_0", workload="niah", answer=1234567, model="tiny")
    for fam in ("llama", "qwen3"):
        m2 = tiny_model(fam)
        m3 = tiny_model(fam)
        for arm in E2E_R2_ARMS:
            use_gate(G2, m2)
            a = R2.run_unit(m2, tok, ids, mrow, arm, G2)
            use_gate(G, m3)
            b = R.run_unit(m3, tok, ids, mrow, arm, G)
            keys = [k for k in a if k not in R2_UNIT_SKIP]
            diff = [k for k in keys if k != "per_layer" and a[k] != b.get(k)]
            pl_diff = []
            for la, lb in zip(a["per_layer"], b["per_layer"]):
                pl_diff += [k for k in la if la[k] != lb.get(k)]
            gated = [row["frac_hist"] for row in a["per_layer"]]
            check(f"r2==r3 unit {fam} {arm}: every r2 field and per_layer field identical",
                  not diff and not pl_diff and len(a["per_layer"]) == len(b["per_layer"]),
                  f"diff={diff} per_layer_diff={sorted(set(pl_diff))} cost={a['cost_pairs']} gen={a['gen_ids'][:4]}"
                  + (f" frac_hist[0]={gated[0]}" if gated else ""))


# ============================================================================ run_unit / main
def test_run_unit_and_main(tmp):
    tok = TinyTok()
    ids = prompt_ids()
    mrow = dict(seq_id="niah_0", workload="niah", answer=1234567, model="tiny")
    model = use_gate(G, tiny_model("llama"))
    n_layers = len(model.model.layers)
    for arm in NEW_ARMS:
        res = R.run_unit(model, tok, ids, mrow, arm, G)
        spec = R.parse_arm(arm)
        blk = spec["block"] or 32
        per = res["per_layer"]
        cond = (res["n_layers_logged"] == n_layers and res["block"] == blk and all(r["block"] == blk for r in per)
                and all(r["anchors"] == spec["anchors"] for r in per) and res["center"] == spec["center"]
                and res["progressive"] == spec["progressive"] and 0 < res["cost_frac"] < 1
                and res["abs_question_mean"] is not None and res["rel_question_p99_max"] is not None
                and res["gate_version"] == "r3" and res["teacher_force"] is None)
        check(f"run_unit r3 {arm}", cond, f"cost_frac={res['cost_frac']:.4f} block={res['block']}")
    # structural gate still refuses a model without the interface
    bare = tiny_model("llama")
    try:
        R.run_unit(bare, tok, ids, mrow, "exact", G)
        check("structural gate refuses a bare model", False)
    except RuntimeError as exc:
        check("structural gate refuses a bare model", "prefill" in str(exc))

    # main(): base/wl layout, new arm names, block in the file name, resume, .failed, teacher forcing
    base = os.path.join(tmp, "exp")
    wl = os.path.join(base, "wl", "fd_smoke")
    os.makedirs(wl, exist_ok=True)
    meta = [dict(seq_id="niah_0", workload="niah", answer=1234567, model="tiny"),
            dict(seq_id="fwe_0", workload="fwe", top3=["a", "b", "c"], model="tiny")]
    for row in meta:
        np.save(os.path.join(wl, row["seq_id"] + ".npy"), prompt_ids())
    json.dump(meta, open(os.path.join(wl, "meta.json"), "w"))
    json.dump(dict(schema_version=1, model="tiny", model_snapshot="tiny@0"), open(os.path.join(wl, "model_manifest.json"), "w"))
    orig = R.load_model
    R.load_model = lambda manifest, device="cpu": (model, tok)
    try:
        out = os.path.join(tmp, "out")
        rc = R.main(["--base", base, "--run", "fd_smoke", "--out", out, "--device", "cpu",
                     "--arms", "exact,fixed_mean_1/4@b8,fixed_abs_8@prog4", "--teacher-force", "gold"])
        files = sorted(os.listdir(out))
        want = sorted(f"{s}.{a}.json" for s in ("niah_0", "fwe_0") for a in ("exact", "fixed_mean_1-4_b8", "fixed_abs_8_prog4"))
        check("main r3: outputs and file names (block in name)", rc == 0 and files == want, str(files))
        row = json.load(open(os.path.join(out, "niah_0.fixed_mean_1-4_b8.json")))
        srcs = row["provenance"]["source_sha256"]
        check("main r3: provenance records fd_anchor_run_r3.py and anchor_gate_r3.py",
              srcs.get("fd_anchor_run_r3.py") == sha(os.path.join(SELF_DIR, "fd_anchor_run_r3.py"))
              and srcs.get("anchor_gate_r3.py") == sha(os.path.join(SELF_DIR, "anchor_gate_r3.py"))
              and row["gate_module"] == "anchor_gate_r3" and row["block"] == 8, str(srcs))
        tf = row["teacher_force"]
        check("main r3: gold teacher forcing on niah", tf["defined"] and tf["mode"] == "gold"
              and tf["target_ids"] == tok.encode(" 1234567") and len(tf["logprobs"]) == tf["n"])
        tf2 = json.load(open(os.path.join(out, "fwe_0.exact.json")))["teacher_force"]
        check("main r3: gold undefined on fwe", tf2 == dict(mode="gold", defined=False,
                                                            note="gold log-likelihood is defined for niah/vt only"))
        mt = {f: os.path.getmtime(os.path.join(out, f)) for f in files}
        R.main(["--base", base, "--run", "fd_smoke", "--out", out, "--device", "cpu",
                "--arms", "exact,fixed_mean_1/4@b8,fixed_abs_8@prog4", "--teacher-force", "gold"])
        check("main r3: resume rewrites nothing", mt == {f: os.path.getmtime(os.path.join(out, f)) for f in files})
        # exact_gen: target from a fake e2e_r2 exact directory; the input sha must match
        exdir = os.path.join(tmp, "e2e_r2_fake")
        os.makedirs(exdir)
        in_sha = sha(os.path.join(wl, "niah_0.npy"))
        json.dump(dict(seq_id="niah_0", arm="exact", gen_ids=[5, 6, 7, 8], provenance=dict(input_sha256=in_sha)),
                  open(os.path.join(exdir, "niah_0.exact.json"), "w"))
        json.dump(dict(seq_id="fwe_0", arm="exact", gen_ids=[5], provenance=dict(input_sha256="0" * 64)),
                  open(os.path.join(exdir, "fwe_0.exact.json"), "w"))
        out2 = os.path.join(tmp, "out2")
        R.main(["--base", base, "--run", "fd_smoke", "--out", out2, "--device", "cpu", "--arms", "fixed_mean_1/4@prev4",
                "--teacher-force", "exact_gen", "--tf-exact-dir", exdir])
        row = json.load(open(os.path.join(out2, "niah_0.fixed_mean_1-4_prev4.json")))
        check("main r3: exact_gen target = gen_ids of the exact unit",
              row["teacher_force"]["target_ids"] == [5, 6, 7, 8] and row["teacher_force"]["source"] == "niah_0.exact.json")
        check("main r3: exact_gen with mismatching input sha -> .failed",
              os.path.exists(os.path.join(out2, "fwe_0.fixed_mean_1-4_prev4.failed")))
    finally:
        R.load_model = orig


# ============================================================================ new fields (c)
def test_new_fields():
    captured = []
    orig = G.gate_layer

    def spy(q, k, v, scale, cfg=None):
        o, st = orig(q, k, v, scale, cfg)
        captured.append((q.clone(), k.clone(), v.clone(), float(scale), dict(cfg), o.clone(), st))
        return o, st

    tok = TinyTok()
    ids = prompt_ids(4 * 32 + 20, seed=11)
    mrow = dict(seq_id="vt_0", workload="vt", answer=77, model="tiny", question_start=4 * 32 + 20 - 27)
    worst = 0.0
    for fam in ("llama", "qwen3"):
        model = use_gate(G, tiny_model(fam))
        for arm in ("fixed_mean_1/4@prev4", "fixed_drop_1/8@a4", "fixed_mean_1/4@prog4"):
            captured.clear()
            G.gate_layer = spy
            try:
                res = R.run_unit(model, tok, ids, mrow, arm, G)
            finally:
                G.gate_layer = orig
            for (q, k, v, sc, cfg, o, st) in captured:
                r0, r1 = cfg["report_rows"]
                delivered = o.to(cfg["deliver_dtype"]).float().double().numpy()
                ref = torch.nn.functional.scaled_dot_product_attention(
                    q.to(torch.bfloat16).unsqueeze(0), k.to(torch.bfloat16).unsqueeze(0),
                    v.to(torch.bfloat16).unsqueeze(0), is_causal=True).float().squeeze(0).double().numpy()
                vv = v.double().numpy()
                Hq = q.shape[0]
                abs_h, vrms_h, pooled = [], [], []
                for h in range(Hq):
                    a_list, r_list = [], []
                    for i in range(r0, r1):
                        err = float(np.linalg.norm(delivered[h, i] - ref[h, i]))
                        rms = float(np.sqrt(np.mean([np.dot(vv[h, j], vv[h, j]) for j in range(i + 1)])))
                        a_list.append(err)
                        r_list.append(err / rms)
                        pooled.append(err / max(float(np.linalg.norm(ref[h, i])), 1e-9))
                    abs_h.append(np.mean(a_list))
                    vrms_h.append(np.mean(r_list))
                qs = np.percentile(np.array(pooled), [50, 90, 99])       # linear interpolation
                dev = max(np.max(np.abs(np.array(abs_h) - np.array(st["abs_report"]))),
                          np.max(np.abs(np.array(vrms_h) - np.array(st["vrms_report"]))),
                          abs(qs[0] - st["rel_report_p50"]), abs(qs[1] - st["rel_report_p90"]),
                          abs(qs[2] - st["rel_report_p99"]))
                # r2 field for reference: per-head mean relative error over the same rows
                dev_old = np.max(np.abs(np.array([np.mean(pooled[h * (r1 - r0):(h + 1) * (r1 - r0)]) for h in range(Hq)])
                                        - np.array(st["rel_report"])) / np.maximum(np.array(st["rel_report"]), 1e-12))
                worst = max(worst, float(dev))
                check(f"new fields == per-row float64 recomputation {fam} {arm} layer {st['layer']}",
                      dev <= 1e-6 and dev_old <= 1e-4, f"max dev={dev:.2e} (old rel_report rel dev {dev_old:.1e})")
            agg = float(np.mean([np.mean(r["abs_report"]) for r in res["per_layer"]]))
            check(f"unit aggregates {fam} {arm}", abs(agg - res["abs_question_mean"]) < 1e-12
                  and res["rel_question_p99_max"] == max(r["rel_report_p99"] for r in res["per_layer"]))
    return worst


# ============================================================================ teacher forcing
def test_teacher_forcing():
    tok = TinyTok()
    ids = prompt_ids(4 * 32 + 10, seed=3)
    mrow = dict(seq_id="niah_0", workload="niah", answer=90210, model="tiny")
    target = [17, 3, 99, 250, 4, 8, 16]
    worst = {}
    for fam in ("llama", "qwen3"):
        model = use_gate(G, tiny_model(fam))
        base = R.run_unit(model, tok, ids, mrow, "exact", G)
        res = R.run_unit(model, tok, ids, mrow, "exact", G, teacher_force_mode="exact_gen", tf_target=target)
        G.CONFIG["mode"] = "sdpa"
        full = torch.tensor(np.concatenate([ids, target])).view(1, -1)
        with torch.no_grad():
            lg = model(input_ids=full).logits[0].float()
        lsm = torch.log_softmax(lg, dim=-1)
        n = len(ids)
        ref = np.array([float(lsm[n - 1 + i, t]) for i, t in enumerate(target)])
        d_full = float(np.max(np.abs(ref - np.array(res["teacher_force"]["logprobs"]))))
        check(f"TF exact arm == one full-sequence forward ({fam})", d_full <= 1e-4, f"max|d|={d_full:.2e}")
        same = all(base[k] == res[k] for k in ("gen_ids", "validation", "decode_calls", "cost_pairs"))
        check(f"TF leaves greedy output and structural record unchanged ({fam})", same)
        # cut arm: TF (one pass) vs forced step-by-step decode (Nq = 1 each step, exact SDPA)
        arm = "fixed_mean_1/4@prev4"
        res2 = R.run_unit(model, tok, ids, mrow, arm, G, teacher_force_mode="exact_gen", tf_target=target)
        R.apply_config(G, arm)
        x = torch.tensor(ids).view(1, -1)
        with torch.no_grad():
            o = model(input_ids=x, use_cache=True, logits_to_keep=1)
            pkv = o.past_key_values
            steps = [float(torch.log_softmax(o.logits[0, -1].float(), -1)[target[0]])]
            for i in range(len(target) - 1):
                o = model(input_ids=torch.tensor([[target[i]]]), past_key_values=pkv, use_cache=True,
                          cache_position=torch.tensor([n + i]))
                pkv = o.past_key_values
                steps.append(float(torch.log_softmax(o.logits[0, -1].float(), -1)[target[i + 1]]))
        d_step = float(np.max(np.abs(np.array(steps) - np.array(res2["teacher_force"]["logprobs"]))))
        check(f"TF cut arm {arm} == forced step-by-step decode ({fam})", d_step <= 1e-4, f"max|d|={d_step:.2e}")
        res3 = R.run_unit(model, tok, ids, mrow, arm, G, teacher_force_mode="gold")
        check(f"TF gold target = encode(' 90210') ({fam})",
              res3["teacher_force"]["target_ids"] == tok.encode(" 90210") and res3["teacher_force"]["template"] == " {answer}")
        one = R.run_unit(model, tok, ids, mrow, arm, G, teacher_force_mode="exact_gen", tf_target=[42])
        check(f"TF single-token target ({fam})", one["teacher_force"]["n"] == 1
              and len(one["teacher_force"]["logprobs"]) == 1 and np.isfinite(one["teacher_force"]["logprobs"][0]))
        two = R.run_unit(model, tok, ids, mrow, arm, G, teacher_force_mode="exact_gen", tf_target=target[:2])
        check(f"TF two-token target (decode path) == prefix of the long target ({fam})",
              float(np.max(np.abs(np.array(two["teacher_force"]["logprobs"]) - np.array(res2["teacher_force"]["logprobs"][:2])))) <= 1e-4)
        worst[fam] = dict(full_forward=d_full, step_decode=d_step)
    return worst


# ============================================================================ model prefix (b)
CAUSAL_ARMS = ["fixed_mean_1/4", "fixed_drop_1/4", "fixed_mean_1/4@prev4", "fixed_drop_1/4@prev4",
               "fixed_mean_1/4@b8", "fixed_mean_1/4@prog4", "fixed_drop_1/4@prog4", "fixed_abs_8",
               "fixed_mean_1/4_ctr", "tail_mean_0.9@a1"]
LOOKAHEAD_ARMS = ["fixed_mean_1/4@a4", "fixed_drop_1/8@a4", "tail_mean_0.9@a4", "fixed_mean_1/4_ctr@a4"]


def _kv(pkv):
    if hasattr(pkv, "layers"):
        return [lay.keys for lay in pkv.layers], [lay.values for lay in pkv.layers]
    return [pkv.key_cache[i] for i in range(len(pkv))], [pkv.value_cache[i] for i in range(len(pkv))]


def _forward(model, ids, arm):
    R.apply_config(G, arm)
    with torch.no_grad():
        o = model(input_ids=torch.tensor(ids).view(1, -1), use_cache=True)
    ks, vs = _kv(o.past_key_values)
    hists = [row["frac_hist"] for row in G.CONFIG["log"]]
    return o.logits[0].float(), [x[0].float() for x in ks], [x[0].float() for x in vs], hists


def test_model_prefix():
    import transformers
    b0, n_tok = 64, 4 * 32 + 10
    rng = np.random.default_rng(20260925)
    x = rng.integers(3, 250, size=n_tok).astype(np.int64)
    records = []
    for fam in ("llama", "qwen3"):
        model = use_gate(G, tiny_model(fam))
        n_layers = len(model.model.layers)
        for p in (5, 12):
            lastp = b0 + p                                         # positions 0..lastp must not move
            x2 = x.copy()
            x2[lastp + 1:b0 + 32] = (x[lastp + 1:b0 + 32] + 1 + rng.integers(0, 200, size=b0 + 32 - lastp - 1)) % 250 + 3
            assert (x2[lastp + 1:b0 + 32] != x[lastp + 1:b0 + 32]).all() and (x2[:lastp + 1] == x[:lastp + 1]).all()
            assert (x2[b0 + 32:] == x[b0 + 32:]).all()
            for arm in ["exact"] + CAUSAL_ARMS + LOOKAHEAD_ARMS:
                l1, k1, v1, h1 = _forward(model, x, arm)
                l2, k2, v2, h2 = _forward(model, x2, arm)
                sl = slice(0, lastp + 1)
                eq_logits = torch.equal(l1[sl], l2[sl])
                eq_kv = all(torch.equal(k1[i][:, sl], k2[i][:, sl]) and torch.equal(v1[i][:, sl], v2[i][:, sl])
                            for i in range(n_layers))
                d_logit = (l1[sl] - l2[sl]).abs().amax(dim=-1)
                per_layer = []
                for i in range(n_layers):
                    dk = (k1[i][:, sl] - k2[i][:, sl]).abs().amax(dim=(0, 2))
                    dv = (v1[i][:, sl] - v2[i][:, sl]).abs().amax(dim=(0, 2))
                    per_layer.append(torch.maximum(dk, dv))
                allkv = torch.stack(per_layer)                     # [layers, positions]
                changed = int((allkv > 1e-5).sum()) + int((d_logit > 1e-5).sum())
                floatlvl = int(((allkv > 0) & (allkv <= 1e-6)).sum()) + int(((d_logit > 0) & (d_logit <= 1e-6)).sum())
                between = int(((allkv > 1e-6) & (allkv <= 1e-5)).sum()) + int(((d_logit > 1e-6) & (d_logit <= 1e-5)).sum())
                gated_layers = sum(1 for hh in h1 if sum(v for kk, v in hh.items() if kk != "dense")
                                   > 0) if h1 else 0
                kind = "exact" if arm == "exact" else ("causal" if arm in CAUSAL_ARMS else "lookahead")
                rec = dict(model=fam, p=p, block_start=b0, last_checked_position=lastp, arm=arm, kind=kind,
                           logits_torch_equal=eq_logits, kv_torch_equal_all_layers=eq_kv,
                           n_changed_gt_1e5=changed, n_float_level_le_1e6=floatlvl, n_between=between,
                           layer0_kv_max=float(per_layer[0].max()),
                           block_first_kv_max_per_layer=[float(per_layer[i][b0]) for i in range(n_layers)],
                           block_first_logit_max=float(d_logit[b0]),
                           gated_layers_x=gated_layers, n_layers=n_layers,
                           kv_max_abs_diff=[[float(v) for v in per_layer[i].tolist()] for i in range(n_layers)],
                           logits_max_abs_diff=[float(v) for v in d_logit.tolist()])
                records.append(rec)
                tag = f"{fam} p={p} {arm}"
                if kind in ("exact", "causal"):
                    check(f"prefix {kind} {tag}: logits and every layer's K/V at positions <= {lastp} torch.equal",
                          eq_logits and eq_kv and (kind == "exact" or gated_layers == n_layers),
                          f"gated_layers={gated_layers}")
                else:
                    check(f"prefix look-ahead {tag}: >= 1 changed (layer, position) and layer-0 K/V unchanged",
                          changed >= 1 and rec["layer0_kv_max"] == 0.0 and gated_layers == n_layers,
                          f"changed={changed} float-level={floatlvl} block-first per layer={rec['block_first_kv_max_per_layer']}"
                          f" logit@b0={rec['block_first_logit_max']:.1e}")
    meta = dict(torch=torch.__version__, transformers=transformers.__version__,
                source_sha256={f: sha(os.path.join(SELF_DIR, f)) for f in
                               ("anchor_gate_r3.py", "fd_anchor_run_r3.py", "tests_fd_anchor_run_r3.py")},
                config=dict(layers=3, hidden=64, q_heads=4, kv_heads=2, head_dim=16, vocab=256, n_tokens=n_tok,
                            block_start=b0, p=[5, 12], perturbed="(block_start + p, 95]", seed_tokens=20260925,
                            dtype="float32", device="cpu"),
                thresholds=dict(changed=">1e-5", float_level="<=1e-6"))
    return meta, records


# ============================================================================ stats (unchanged file)
def test_stats(tmp):
    root = os.path.join(tmp, "stats", "fd_smoke")
    os.makedirs(root, exist_ok=True)
    rng = np.random.default_rng(0)
    for arm, quality, cost in (("exact", 1.0, 1.0), ("fixed_mean_1/4@prev4", 0.9, 0.39)):
        spec = R.parse_arm(arm)
        for task in ("niah", "vt", "fwe", "lb_hotpotqa", "lb_2wikimqa"):
            for i in range(8):
                good = float(rng.random() < quality)
                json.dump(dict(seq_id=f"{task}_{i}", workload=task, arm=arm, selector=spec["selector"],
                               level=spec["level"], remainder=spec["remainder"], correct=bool(good),
                               partial=good, cost_frac=cost, fallback_frac=0.0, eps_del_max=0.02),
                          open(os.path.join(root, f"{task}_{i}.{R.arm_filename(arm)}.json"), "w"))
    S.main(["--out", os.path.join(tmp, "stats"), "--run", "fd_smoke", "--md", os.path.join(tmp, "s.md"),
            "--png", os.path.join(tmp, "s.png"), "--json", os.path.join(tmp, "s.json")])
    rows = {r["arm"]: r for r in json.load(open(os.path.join(tmp, "s.json")))}
    check("fd_anchor_stats reads r3 arm names", "fixed_mean_1/4@prev4" in rows and rows["fixed_mean_1/4@prev4"]["n_pairs"] == 40)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--causality-json", help="write the model-level prefix records here")
    ap.add_argument("--json", help="write every check here")
    ap.add_argument("--skip-prefix", action="store_true")
    args = ap.parse_args(argv)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    import transformers
    print(f"fd_anchor_run_r3 tests: torch {torch.__version__}, transformers {transformers.__version__}")
    t0 = time.time()
    out = {}
    ok = True
    try:
        test_parse_arm()
        test_shards()
        with tempfile.TemporaryDirectory() as tmp:
            test_run_unit_and_main(tmp)
            test_stats(tmp)
        test_r2_equivalence()
        out["new_fields_max_dev"] = test_new_fields()
        out["teacher_forcing_max_dev"] = test_teacher_forcing()
        if not args.skip_prefix:
            meta, recs = test_model_prefix()
            if args.causality_json:
                with open(args.causality_json, "w", encoding="utf-8") as f:
                    json.dump(dict(meta=meta, records=recs), f, indent=1)
    except AssertionError as exc:
        ok = False
        print("STOPPED at first failure:", exc)
    n_ok = sum(c["passed"] for c in CHECKS)
    print(f"\n{n_ok}/{len(CHECKS)} checks passed ({time.time() - t0:.0f} s)")
    if args.json:
        out.update(checks=CHECKS, passed=n_ok, total=len(CHECKS), ok=ok,
                   torch=torch.__version__, transformers=transformers.__version__)
        json.dump(out, open(args.json, "w"), indent=1)
    if ok:
        print("ALL TESTS PASSED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
