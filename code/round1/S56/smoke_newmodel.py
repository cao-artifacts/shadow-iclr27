#!/usr/bin/env python3
"""S56 step 0, GPU smoke of the new model (runs ON THE POD in the flattened code dir).

  python smoke_newmodel.py --base DIR --run fd_mistral7b_16k_fresh_pilot --seqs niah_X,lb_hotpotqa_Y --out smoke.json

Spec (S56 step 0): take 2 inputs of the new model;
  (1) the exact arm through the interface is bit-identical to sdpa: the model is first run twice with its
      native sdpa attention (prefill with logits_to_keep=1 and greedy decoding exactly as fd_anchor_run_r3f.run_unit),
      then anchor_gate_r3f is attached with the exact arm and the same forward is repeated twice; the prefill logits
      and every layer's K/V after prefill must be torch.equal to the native run and the generated ids equal; the
      runner's exact unit must pass its structural gates and generate the same ids.  Decode-step logits: the native
      sdpa decode itself is not bit-reproducible run to run on the GPU (first try of this smoke, 2026-09-25: native
      vs native differs by up to 1 bf16 ulp of the logits at decode steps while prefill logits and K/V are equal), so
      the criterion there is "no larger than the native run-to-run difference" (max |native - gate| over decode steps
      <= max |native - native'| pooled over the inputs), as in the S33 0b standard ("bit-equal or within run noise");
  (2) fixed_mean_1@a4 (every history key exact, i.e. the gate's fp32 path) relative to exact:
      rel_question_mean <= 3e-3 (the unit's mean over layers of the per-layer relative L2 error on the question
      rows against the in-layer dense reference);
  (3) the per-layer gates pass (validation.passed of both units: every layer prefills exactly once, every decode
      step uses the exact backend, the gated arm logs every layer once).
The inputs are pilot items (never in any confirmation set).  Scores are recorded but are exact-arm scores only.
"""
import argparse
import json
import os
import sys
import time

SELF_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SELF_DIR)
import fd_anchor_run_r3f as RF  # noqa: E402


def greedy(model, ids, max_new, tok, record_kv=True):
    import torch
    n = int(ids.shape[1])
    eos = {tok.eos_token_id} - {None}
    with torch.no_grad():
        o = model(input_ids=ids, use_cache=True, logits_to_keep=1)
        pkv = o.past_key_values
        kv = None
        if record_kv:
            kv = []
            for li in range(len(model.model.layers)):
                if hasattr(pkv, "layers"):
                    kv.append((pkv.layers[li].keys.clone(), pkv.layers[li].values.clone()))
                else:
                    kv.append((pkv.key_cache[li].clone(), pkv.value_cache[li].clone()))
        logits = [o.logits[0, -1].float().clone()]
        nxt = o.logits[0, -1].argmax()
        gen = [int(nxt)]
        for step in range(max_new - 1):
            if gen[-1] in eos or "\n" in tok.decode(gen, skip_special_tokens=True):
                break
            o = model(input_ids=nxt.view(1, 1), past_key_values=pkv, use_cache=True,
                      cache_position=torch.tensor([n + step], device=ids.device))
            pkv = o.past_key_values
            logits.append(o.logits[0, -1].float().clone())
            nxt = o.logits[0, -1].argmax()
            gen.append(int(nxt))
    return gen, logits, kv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--seqs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rel-max", type=float, default=3e-3)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    import numpy as np
    import torch
    import transformers
    RF.add_project_code_path()
    fresh = RF.fresh_tasks_module()
    gate = RF.load_gate("anchor_gate_r3f")
    wl_dir, meta, manifest = RF.load_inputs(a.base, a.run)
    by_id = {m["seq_id"]: m for m in meta}
    seqs = a.seqs.split(",")
    model, tok = RF.load_model(manifest, a.device)
    dev = next(model.parameters()).device
    t0 = time.time()
    native = {}
    for sid in seqs:
        arr = np.load(os.path.join(wl_dir, sid + ".npy"), allow_pickle=False)
        ids = torch.from_numpy(arr.astype(np.int64)).to(dev).unsqueeze(0)
        max_new = fresh.max_new_fresh(by_id[sid]["workload"])
        native[sid] = (ids, max_new) + greedy(model, ids, max_new, tok) + (greedy(model, ids, max_new, tok, record_kv=False),)
    impl_native = model.config._attn_implementation
    gate.attach(model)
    res = dict(step="S56", kind="new-model smoke (step 0)", run=a.run, model=manifest.get("model_snapshot"),
               impl_native=impl_native, impl_gate=model.config._attn_implementation,
               sliding_layers=gate.sliding_layers(model)[0], model_type=model.config.model_type,
               versions=dict(torch=torch.__version__, transformers=transformers.__version__, numpy=np.__version__,
                             gpu=(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")),
               source_sha256=RF.source_sha256(RF.add_project_code_path(), "anchor_gate_r3f"),
               rel_max=a.rel_max, inputs={})
    ok_all = True
    gated = {}
    for sid in seqs:
        ids, max_new = native[sid][:2]
        RF.apply_config(gate, "exact")
        b1 = greedy(model, ids, max_new, tok)
        RF.apply_config(gate, "exact")
        b2 = greedy(model, ids, max_new, tok, record_kv=False)
        gated[sid] = (b1, b2)

    def step_diffs(la, lb):
        return [float((x - y).abs().max()) for x, y in zip(la, lb)] if len(la) == len(lb) else None
    noise = []
    for sid in seqs:
        l0, l0b = native[sid][3], native[sid][5][1]
        d = step_diffs(l0, l0b)
        noise += (d or [])[1:]
    noise_floor = max(noise) if noise else 0.0
    res["decode_noise_floor_native_vs_native"] = noise_floor
    for sid in seqs:
        ids, max_new, g0, l0, kv0, (g0b, l0b, _) = native[sid]
        (g1, l1, kv1), (g2, l2, _) = gated[sid]
        prefill_equal = bool(torch.equal(l0[0], l1[0]))
        same_kv = all(torch.equal(x[0], y[0]) and torch.equal(x[1], y[1]) for x, y in zip(kv0, kv1))
        d_ng = step_diffs(l0, l1)
        same_logits = bool(d_ng is not None and all(v == 0.0 for v in d_ng))
        max_abs = max(d_ng[1:]) if d_ng and len(d_ng) > 1 else 0.0
        decode_ok = bool(d_ng is not None and max_abs <= noise_floor)
        del kv1
        arr = np.load(os.path.join(wl_dir, sid + ".npy"), allow_pickle=False)
        ex = RF.run_unit(model, tok, arr, by_id[sid], "exact", gate, teacher_force_mode="gold")
        one = RF.run_unit(model, tok, arr, by_id[sid], "fixed_mean_1@a4", gate, teacher_force_mode="gold")
        r = dict(workload=by_id[sid]["workload"], N=int(len(arr)), max_new=max_new,
                 exact_interface_equals_sdpa=dict(prefill_logits_equal=prefill_equal,
                                                  kv_all_layers_equal=bool(same_kv), gen_ids_equal=(g0 == g1),
                                                  all_step_logits_equal=same_logits, n_logit_steps=len(l0),
                                                  decode_max_abs_native_vs_gate=max_abs,
                                                  decode_steps_native_vs_gate=d_ng,
                                                  decode_steps_native_vs_native=step_diffs(l0, l0b),
                                                  decode_steps_gate_vs_gate=step_diffs(l1, l2),
                                                  decode_within_native_noise=decode_ok,
                                                  native_gen_repeat_equal=(g0 == g0b), gate_gen_repeat_equal=(g1 == g2),
                                                  runner_exact_gen_equal=(ex["gen_ids"] == g0)),
                 exact_unit=dict(validation_passed=ex["validation"]["passed"], gen_text=ex["gen_text"],
                                 correct=ex["correct"], partial=ex["partial"], timing=ex["timing"],
                                 teacher_force=(ex["teacher_force"] or {}).get("defined")),
                 fixed_mean_1_a4=dict(validation_passed=one["validation"]["passed"],
                                      n_layers_logged=one["n_layers_logged"],
                                      rel_question_mean=one["rel_question_mean"],
                                      rel_question_max=one["rel_question_max"],
                                      rel_question_p99_max=one["rel_question_p99_max"],
                                      eps_del_mean=one["eps_del_mean"], eps_del_max=one["eps_del_max"],
                                      cost_frac=one["cost_frac"], gen_ids_equal_exact=(one["gen_ids"] == ex["gen_ids"]),
                                      timing=one["timing"]))
        r["pass"] = bool(prefill_equal and same_kv and decode_ok and g0 == g1 and ex["gen_ids"] == g0
                         and ex["validation"]["passed"] and one["validation"]["passed"]
                         and one["n_layers_logged"] == len(model.model.layers)
                         and one["rel_question_mean"] is not None and one["rel_question_mean"] <= a.rel_max)
        ok_all = ok_all and r["pass"]
        res["inputs"][sid] = r
        print(sid, json.dumps({k: v for k, v in r["exact_interface_equals_sdpa"].items() if not k.startswith("decode_steps")}), "rel", one["rel_question_mean"], "pass", r["pass"],
              flush=True)
    res["pass"] = bool(ok_all and len(res["inputs"]) == 2)
    res["elapsed_s"] = round(time.time() - t0, 1)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print("SMOKE", "PASS" if res["pass"] else "FAIL", flush=True)
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
