"""CPU tests of the S56 step-0 patch (round-1 plan step S56): anchor_gate_r3f + fd_anchor_run_r3f + fresh_registry.

Run (repository root, `source code/env.sh`; transformers 4.57.6 or 5.x, torch CPU):
    OMP_NUM_THREADS=8 python3 code/round1/S56/tests_s56_patch.py [--json CHECKS.json]

Tests
  golden        tiny Llama and Qwen3 (3 layers): every arm S56 runs plus two more r3 arms through
                fd_anchor_run_r3 + anchor_gate_r3 vs fd_anchor_run_r3f + anchor_gate_r3f: every unit field
                (timing excluded) and every per_layer field identical, gen_ids identical
  whitelist     r3 refuses mistral; r3f accepts llama / qwen3 / mistral (sliding_window None), refuses
                mistral with sliding_window=4096, qwen3 with use_sliding_window=True, an unknown model_type;
                accepts qwen3 whose sliding_window field is set but use_sliding_window is False (all layers
                full attention: the r3 field-only check refused it); the runtime guard refuses a call that
                carries sliding_window
  mistral       tiny Mistral: exact through the interface == native sdpa (prefill logits, K/V of every layer
                and every greedy decode step torch.equal); fixed_mean_1@a4 rel_question_mean <= 3e-3 and
                validation passed; the S56 arms (exact, fixed_mean_1/4@a4, @prog4, fixed_mean_1/4) pass the
                structural gates with 0 < cost_frac < 1
  fresh tasks   main() on a fake wl dir with meta.json + meta_lb.json + meta_newtask.json: all 4 workloads
                run, max_new 12 / 32 / 64 / 32, trec and passage scored by fresh_tasks, provenance records
                fd_anchor_run_r3f.py, anchor_gate_r3f.py, anchor_gate_r3.py, fresh_tasks.py, fulldepth*.py
                and the --prereg file; old tasks: score_fresh == fulldepth.score, max_new_fresh == MAX_NEW
  registry      fresh_registry.register(): prereg_analysis.load_arm / endpoint work on trec/passage units;
                re-registering is idempotent; a conflicting entry raises
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
import tempfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
for _p in (HERE, os.path.join(REPO, "code", "anchor"), os.path.join(REPO, "code", "main_campaign", "code"),
           os.path.join(REPO, "code", "fresh"), os.path.join(REPO, "code", "round1", "S18")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.environ.setdefault("FD_CODE_DIR", os.path.join(REPO, "code", "main_campaign", "code"))

import fd_anchor_run_r3 as R3         # noqa: E402
import fd_anchor_run_r3f as RF        # noqa: E402
import anchor_gate_r3 as G3           # noqa: E402
import anchor_gate_r3f as GF          # noqa: E402
import fresh_tasks                    # noqa: E402
import fulldepth                      # noqa: E402

CHECKS = []
GOLDEN_ARMS = ["exact", "fixed_mean_1/4@a4", "fixed_mean_1/4@prog4", "fixed_mean_1/4",
               "fixed_mean_1/4@prev4", "fixed_drop_1/4@a4"]
S56_ARMS = ["exact", "fixed_mean_1/4@a4", "fixed_mean_1/4@prog4", "fixed_mean_1/4"]
SKIP = {"timing", "gate_module", "provenance", "job", "code_dir", "versions", "gpu_memory", "run"}


def check(name, cond, extra=""):
    CHECKS.append(dict(name=name, passed=bool(cond), detail=str(extra)))
    print(("PASS " if cond else "FAIL ") + name + ((" | " + str(extra)) if extra else ""), flush=True)
    if not cond:
        raise AssertionError(name + " " + str(extra))


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


class TinyTok:
    eos_token_id = None

    def decode(self, ids, skip_special_tokens=False):
        return " ".join(str(int(i) % 97) for i in ids)

    def encode(self, text, add_special_tokens=False):
        return [3 + (ord(c) % 200) for c in text]


def tiny_model(family="llama", layers=3, **extra):
    from transformers import (LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM,
                              MistralConfig, MistralForCausalLM)
    common = dict(vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=layers,
                  num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
                  attn_implementation="sdpa")
    torch.manual_seed(0)
    if family == "llama":
        model = LlamaForCausalLM(LlamaConfig(**common, **extra))
    elif family == "qwen3":
        model = Qwen3ForCausalLM(Qwen3Config(head_dim=16, **common, **extra))
    elif family == "mistral":
        extra.setdefault("sliding_window", None)
        model = MistralForCausalLM(MistralConfig(head_dim=16, **common, **extra))
    else:
        raise ValueError(family)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def use(gate_mod, model):
    """The AttentionInterface registry is global: point "anchor_gate" at this module's entry."""
    from transformers import AttentionInterface
    gate_mod.attach(model)
    entry = getattr(gate_mod, "anchor_gate_attention_r3f", None) or gate_mod.anchor_gate_attention
    AttentionInterface.register("anchor_gate", entry)
    return model


def prompt_ids(n=4 * 32 + 10, seed=7):
    rng = np.random.default_rng(seed)
    return rng.integers(3, 250, size=n).astype(np.int64)


def unit_diff(a, b):
    keys = sorted((set(a) | set(b)) - SKIP)
    diff = [k for k in keys if k != "per_layer" and a.get(k) != b.get(k)]
    pl = []
    for la, lb in zip(a.get("per_layer") or [], b.get("per_layer") or []):
        pl += [k for k in set(la) | set(lb) if la.get(k) != lb.get(k)]
    if len(a.get("per_layer") or []) != len(b.get("per_layer") or []):
        pl.append("per_layer length")
    return diff, sorted(set(pl))


# ============================================================================ golden
def test_golden():
    tok = TinyTok()
    ids = prompt_ids()
    mrow = dict(seq_id="niah_0", workload="niah", answer=1234567, model="tiny", question_start=120)
    for fam in ("llama", "qwen3"):
        m3, mf = tiny_model(fam), tiny_model(fam)
        for arm in GOLDEN_ARMS:
            use(G3, m3)
            a = R3.run_unit(m3, tok, ids, mrow, arm, G3, teacher_force_mode="gold")
            use(GF, mf)
            b = RF.run_unit(mf, tok, ids, mrow, arm, GF, teacher_force_mode="gold")
            d, pl = unit_diff(a, b)
            check(f"golden {fam} {arm}: r3 == r3f (all unit and per_layer fields)", not d and not pl
                  and a["gen_ids"] == b["gen_ids"], f"diff={d} per_layer={pl} cost={a['cost_frac']:.4f}")
    check("r3f re-exports the base CONFIG object", GF.CONFIG is G3.CONFIG and GF.gate_layer is G3.gate_layer
          and GF.R3_VERSION == G3.R3_VERSION and GF.R3_OPTIONS == G3.R3_OPTIONS)
    check("r3f checks the base sha256", GF.BASE_SHA256 == sha(G3.__file__))


# ============================================================================ whitelist
def test_whitelist():
    try:
        G3.attach(tiny_model("mistral"))
        check("r3 refuses mistral (the gap S56 closes)", False)
    except ValueError:
        check("r3 refuses mistral (the gap S56 closes)", True)
    for fam in ("llama", "qwen3", "mistral"):
        m = tiny_model(fam)
        GF.attach(m)
        check(f"r3f accepts {fam}", m.config._attn_implementation == "anchor_gate" and GF.sliding_layers(m)[0] == [])
    for label, fam, extra in (("mistral sliding_window=4096", "mistral", dict(sliding_window=4096)),
                              ("qwen3 use_sliding_window=True", "qwen3",
                               dict(use_sliding_window=True, sliding_window=64, max_window_layers=1))):
        m = tiny_model(fam, **extra)
        try:
            GF.attach(m)
            check(f"r3f refuses {label}", False)
        except ValueError as exc:
            check(f"r3f refuses {label}", "sliding-window" in str(exc), str(exc))
    m = tiny_model("qwen3", use_sliding_window=False, sliding_window=64)
    lt = getattr(m.config, "layer_types", None)
    try:
        G3.attach(copy.deepcopy(m))
        r3_refused = False
    except ValueError:
        r3_refused = True
    GF.attach(m)
    check("qwen3 with sliding_window field set but use_sliding_window False: r3f accepts (all layers full)",
          m.config._attn_implementation == "anchor_gate" and GF.sliding_layers(m)[0] == [],
          f"layer_types={lt} r3_refused={r3_refused}")
    m = tiny_model("llama")
    m.config.model_type = "gemma"
    try:
        GF.attach(m)
        check("r3f refuses an unknown model_type", False)
    except ValueError:
        check("r3f refuses an unknown model_type", True)
    try:
        GF.anchor_gate_attention_r3f(None, None, None, None, None, sliding_window=16)
        check("runtime guard refuses sliding_window", False)
    except ValueError as exc:
        check("runtime guard refuses sliding_window", "sliding_window" in str(exc))


# ============================================================================ mistral
def _greedy(model, ids, steps=6):
    with torch.no_grad():
        o = model(input_ids=ids, use_cache=True, logits_to_keep=1)
        pkv = o.past_key_values
        logits = [o.logits[0, -1].clone()]
        nxt = o.logits[0, -1].argmax()
        gen = [int(nxt)]
        for s in range(steps):
            o = model(input_ids=nxt.view(1, 1), past_key_values=pkv, use_cache=True,
                      cache_position=torch.tensor([ids.shape[1] + s]))
            pkv = o.past_key_values
            logits.append(o.logits[0, -1].clone())
            nxt = o.logits[0, -1].argmax()
            gen.append(int(nxt))
    kv = []
    for layer in range(len(model.model.layers)):
        if hasattr(pkv, "layers"):
            kv.append((pkv.layers[layer].keys.clone(), pkv.layers[layer].values.clone()))
        else:
            kv.append((pkv.key_cache[layer].clone(), pkv.value_cache[layer].clone()))
    return gen, logits, kv


def test_mistral():
    tok = TinyTok()
    arr = prompt_ids()
    ids = torch.from_numpy(arr).unsqueeze(0)
    native = tiny_model("mistral")
    gated = tiny_model("mistral")
    g0, l0, kv0 = _greedy(native, ids)
    use(GF, gated)
    RF.apply_config(GF, "exact")
    g1, l1, kv1 = _greedy(gated, ids)
    same_logits = all(torch.equal(a, b) for a, b in zip(l0, l1))
    same_kv = all(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) for a, b in zip(kv0, kv1))
    check("mistral exact via interface == native sdpa (logits of prefill + 6 decode steps, every layer's K/V)",
          same_logits and same_kv and g0 == g1, f"gen={g0}")
    mrow = dict(seq_id="niah_0", workload="niah", answer=1234567, model="tiny", question_start=120)
    ex = RF.run_unit(gated, tok, arr, mrow, "exact", GF, teacher_force_mode="gold")
    check("mistral exact unit: validation passed, gen_ids == native greedy",
          ex["validation"]["passed"] and ex["gen_ids"][:7] == g0[:7])
    one = RF.run_unit(gated, tok, arr, mrow, "fixed_mean_1@a4", GF, teacher_force_mode="gold")
    check("mistral fixed_mean_1@a4: rel_question_mean <= 3e-3, validation passed, every layer logged",
          one["validation"]["passed"] and one["rel_question_mean"] <= 3e-3
          and one["n_layers_logged"] == len(gated.model.layers),
          f"rel_question_mean={one['rel_question_mean']:.2e} eps_del_max={one['eps_del_max']:.2e}")
    for arm in S56_ARMS[1:]:
        r = RF.run_unit(gated, tok, arr, mrow, arm, GF, teacher_force_mode="gold")
        check(f"mistral {arm}: structural gates, 0 < cost_frac < 1, teacher forcing defined",
              r["validation"]["passed"] and 0 < r["cost_frac"] < 1 and r["teacher_force"]["defined"],
              f"cost_frac={r['cost_frac']:.4f}")


# ============================================================================ fresh tasks through main()
def test_fresh_main(tmp):
    tok = TinyTok()
    model = use(GF, tiny_model("mistral"))
    base = os.path.join(tmp, "exp")
    wl = os.path.join(base, "wl", "fd_tinymistral_16k_fresh_confirm")
    os.makedirs(wl)
    classes = ["Description", "Entity", "Abbreviation", "Human", "Location", "Numeric"]
    meta = [dict(seq_id="niah_0", workload="niah", answer=1234567, model="tiny", question_start=120)]
    meta_lb = [dict(seq_id="lb_hotpotqa_0", workload="lb_hotpotqa", answers=["Paris"], model="tiny")]
    meta_new = [dict(seq_id="trec_0", workload="trec", answers=["Human"], all_classes=classes, model="tiny"),
                dict(seq_id="passage_retrieval_en_0", workload="passage_retrieval_en", answers=["Paragraph 3"],
                     model="tiny")]
    for rows, name in ((meta, "meta.json"), (meta_lb, "meta_lb.json"), (meta_new, fresh_tasks.META_FILE)):
        json.dump(rows, open(os.path.join(wl, name), "w"))
        for row in rows:
            np.save(os.path.join(wl, row["seq_id"] + ".npy"), prompt_ids(seed=len(row["seq_id"])))
    json.dump(dict(schema_version=1, model="tiny", model_snapshot="tiny@0"),
              open(os.path.join(wl, "model_manifest.json"), "w"))
    prereg = os.path.join(tmp, "addendum.md")
    open(prereg, "w").write("addendum\n")
    orig = RF.load_model
    RF.load_model = lambda manifest, device="cpu": (model, tok)
    try:
        out = os.path.join(tmp, "out")
        rc = RF.main(["--base", base, "--run", "fd_tinymistral_16k_fresh_confirm", "--out", out, "--device", "cpu",
                      "--arms", "exact,fixed_mean_1/4@a4", "--teacher-force", "gold", "--prereg", prereg])
        files = sorted(f for f in os.listdir(out) if f.endswith(".json"))
        check("main r3f: 4 workloads x 2 arms written, no .failed", rc == 0 and len(files) == 8
              and not [f for f in os.listdir(out) if f.endswith(".failed")], str(files))
        want_max = {"niah_0": 12, "lb_hotpotqa_0": 32, "trec_0": 64, "passage_retrieval_en_0": 32}
        got = {}
        for f in files:
            row = json.load(open(os.path.join(out, f)))
            got[row["seq_id"]] = row["validation"]["max_new"]
        check("main r3f: max_new niah 12, lb 32, trec 64, passage 32", got == want_max, str(got))
        row = json.load(open(os.path.join(out, "trec_0.exact.json")))
        ref = fresh_tasks.score_trec(meta_new[0], row["gen_text"])
        check("main r3f: trec scored by fresh_tasks", "classes_found" in row and row["correct"] == ref["correct"]
              and row["partial"] == ref["partial"])
        row = json.load(open(os.path.join(out, "passage_retrieval_en_0.fixed_mean_1-4_a4.json")))
        check("main r3f: passage scored by fresh_tasks", "first_paragraph" in row)
        src = row["provenance"]["source_sha256"]
        want = {"fd_anchor_run_r3f.py": sha(os.path.join(HERE, "fd_anchor_run_r3f.py")),
                "anchor_gate_r3f.py": sha(os.path.join(HERE, "anchor_gate_r3f.py")),
                "anchor_gate_r3.py": sha(G3.__file__), "fresh_tasks.py": sha(fresh_tasks.__file__),
                "fulldepth.py": sha(fulldepth.__file__)}
        check("main r3f: provenance records runner, shim, base gate, fresh_tasks, fulldepth",
              all(src.get(k) == v for k, v in want.items()) and row["gate_module"] == "anchor_gate_r3f", str(src))
        check("main r3f: provenance.prereg records the --prereg file",
              row["provenance"]["prereg"] == {"addendum.md": sha(prereg)})
        check("main r3f: gold teacher forcing defined on niah only",
              json.load(open(os.path.join(out, "niah_0.exact.json")))["teacher_force"]["defined"]
              and not json.load(open(os.path.join(out, "trec_0.exact.json")))["teacher_force"]["defined"])
    finally:
        RF.load_model = orig
    # old tasks: dispatch is the archived code
    rows = [(dict(workload="niah", answer=1234567), "1234567\n"), (dict(workload="vt", answer=42), " 42"),
            (dict(workload="fwe", top3=["a", "b", "c"]), "a, b, c"),
            (dict(workload="lb_hotpotqa", answers=["Paris France"]), "paris")]
    check("score_fresh == fulldepth.score on the old tasks",
          all(fresh_tasks.score_fresh(r, t) == fulldepth.score(r, t) for r, t in rows))
    check("max_new_fresh == fulldepth.MAX_NEW on the old tasks",
          all(fresh_tasks.max_new_fresh(w) == fulldepth.MAX_NEW["lb" if w.startswith("lb_") else w]
              for w in ("niah", "vt", "fwe", "lb_hotpotqa", "lb_2wikimqa")))
    return out


# ============================================================================ analysis registry
def test_registry(out):
    import fresh_registry
    import fd_anchor_stats as S
    import prereg_analysis as P
    try:
        S.metric(dict(workload="trec", correct=True))
        check("before register: fd_anchor_stats.metric refuses trec", False)
    except ValueError:
        check("before register: fd_anchor_stats.metric refuses trec", True)
    reg = fresh_registry.register()
    reg2 = fresh_registry.register()
    check("register: trec/passage -> correct in fd_anchor_stats and fulldepth; idempotent",
          reg == reg2 and reg["fd_anchor_stats.PRIMARY"] == {"trec": "correct", "passage_retrieval_en": "correct"}
          and reg["fulldepth.MAX_NEW"] == {"trec": 64, "passage_retrieval_en": 32}, str(reg))
    a = P.load_arm(out, "fixed_mean_1/4@a4")
    b = P.load_arm(out, "exact")
    e = P.endpoint(a, b, ["lb_hotpotqa", "niah", "passage_retrieval_en", "trec"])
    check("prereg_analysis.endpoint runs on the new family", sorted(e["per_task"]) ==
          ["lb_hotpotqa", "niah", "passage_retrieval_en", "trec"] and e["n_per_task"]["trec"] == 1)
    S.PRIMARY["trec"] = "partial"
    try:
        fresh_registry.register()
        check("register refuses a conflicting entry", False)
    except RuntimeError:
        check("register refuses a conflicting entry", True)
    finally:
        S.PRIMARY["trec"] = "correct"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    torch.set_num_threads(min(8, torch.get_num_threads()))
    import transformers
    print(f"torch {torch.__version__} transformers {transformers.__version__}")
    with tempfile.TemporaryDirectory() as tmp:
        test_golden()
        test_whitelist()
        test_mistral()
        out = test_fresh_main(tmp)
        test_registry(out)
    n = len(CHECKS)
    print(f"ALL {n}/{n} PASS")
    if a.json:
        json.dump(dict(transformers=transformers.__version__, torch=torch.__version__, checks=CHECKS,
                       n=n, passed=sum(c["passed"] for c in CHECKS)), open(a.json, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
