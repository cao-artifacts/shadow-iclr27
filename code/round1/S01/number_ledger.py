"""S01 number ledger (acceptance (d), (i)): every number that the review1/review2 DIRECT edits, their
verification fixes and the 2026-09-25 closing edits put into tex/ is recomputed here from results/
(or from data/ inputs and configs, or from a closed form), formatted at the paper's precision, and
compared with the tex string; the string must also occur in each tex file the entry names.

Coverage: code/round1/S01/texnums.py lists every number occurrence that is new relative to
docs/archive/pre_review1_tex (whitespace-insensitive token diff). Each "sourced" occurrence (a
decimal, a percentage, >= 3 digits, or a number in running text) must be claimed by a ledger entry
(same file, same token) or by a STRUCTURAL rule (block length 32, budget fractions N/128, item and
row indices, statistical conventions such as 95% intervals); unclaimed occurrences fail the run.

Kinds: data (results/), input (data/ inputs, configs, code constants), closed (closed form from the
formulas stated in the paper), mixed.
Writes results/round1/S01/number_ledger.json. Exit 0 iff every entry matches, every string is found
in its files, and no sourced occurrence is unclaimed.
Run from anywhere: python3 code/round1/S01/number_ledger.py [--tex DIR]
"""
import argparse, collections, glob, json, math, os, re, sys
from math import comb

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import texnums  # noqa: E402

REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
RES = os.path.join(REPO, "results")
DATA = os.path.join(REPO, "data")
OUT = os.path.join(RES, "round1/S01")


def J(p):
    return json.load(open(os.path.join(RES, p)))


def f3(x):
    s = "%.3f" % x
    return s[1:] if s.startswith("0.") else ("-" + s[2:] if s.startswith("-0.") else s)


def f4(x):
    s = "%.4f" % x
    return s[1:] if s.startswith("0.") else ("-" + s[2:] if s.startswith("-0.") else s)


def p1(x):  # points / percent with one decimal
    return "%.1f" % (100 * x)


def p0(x):
    return "%d" % round(100 * x)


def comma(n):  # 16,357
    return "{:,}".format(int(n))


def tcomma(n):  # 1{,}824
    return "{:,}".format(int(n)).replace(",", "{,}")


# ------------------------------------------------------------------ loaders (cached)
_cache = {}


def cache(fn):
    def w():
        if fn.__name__ not in _cache:
            _cache[fn.__name__] = fn()
        return _cache[fn.__name__]
    return w


RUNS = {"llama": "fd_llama3b_16k", "qwen": "fd_qwen8b_16k"}
PRIMARY = {"niah": "correct", "vt": "correct", "fwe": "correct", "lb_hotpotqa": "partial",
           "lb_2wikimqa": "partial"}


@cache
def e2e_units():
    out = {}
    for m, run in RUNS.items():
        D = collections.defaultdict(dict)
        for p in glob.glob(os.path.join(RES, "e2e_r2", run, "*.json")):
            b = os.path.basename(p)
            if b.startswith(("summary", "partial")):
                continue
            r = json.load(open(p))
            if "arm" in r:
                D[r["arm"]][r["seq_id"]] = r
        out[m] = D
    return out


@cache
def e2e_summary():
    return {m: {r["arm"]: r for r in J(f"e2e_r2/{run}/summary.json")} for m, run in RUNS.items()}


@cache
def wl_meta():
    out = {}
    for m, run in RUNS.items():
        d = os.path.join(DATA, "wl", run)
        out[m] = {"syn": json.load(open(os.path.join(d, "meta.json"))),
                  "lb": json.load(open(os.path.join(d, "meta_lb.json"))),
                  "wm": json.load(open(os.path.join(d, "workload_manifest.json")))}
    return out


@cache
def b4():
    return J("b4_test/aggregate.json")


@cache
def b0():
    return J("b0/aggregate.json")


@cache
def b1():
    return J("b1/aggregate.json")


@cache
def a2():
    return J("diag/A2_decomposition.json")


def jsonl(pattern):
    for p in sorted(glob.glob(os.path.join(RES, pattern))):
        for line in open(p):
            yield json.loads(line)


@cache
def b2_rows():
    return {m: list(jsonl(f"b2/{m}/summary.jsonl")) for m in ("llama", "qwen")}


def median(xs):
    xs = sorted(xs)
    n = len(xs)
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def lvl(model, cand):
    rs = [r for r in b4()["levels"] if r[0] == model and r[1] == cand]
    assert len(rs) == 1, (model, cand)
    return float(rs[0][2])


def paired(model, key):
    rs = [r for r in b4()["paired"] if r[0] == model and r[1] == key]
    assert len(rs) == 1, (model, key)
    lo, hi = [float(v) for v in rs[0][3].strip("[]").split(",")]
    return float(rs[0][2]), lo, hi


MECH_COLS = ["model", "l8~gate", "ESS~l8", "ESS~gate", "g128", "lin128", "hat128", "t128", "t+at128",
             "t+ag128", "g16", "lin16", "hat16", "t16", "t+at16", "t+ag16"]


def mech(model, col):
    r = [x for x in b4()["mechanism"] if x[0] == model][0]
    return float(r[MECH_COLS.index(col)])


def r2(model, feats):
    r = [x for x in b4()["budget_predictor"] if x[0] == model and x[1] == feats][0]
    return float(r[2])


def gate0(model, rule, approx, col=0):
    r = [x for x in b0()["gate_table"] if x[0] == model and x[1] == rule and x[2] == approx][0]
    return float(r[3 + col].split("/")[0])


def dirt(model, basis, r, approx):
    x = [t for t in b0()["direction_table"] if t[0] == model and t[1] == basis and t[2] == r and t[3] == approx][0]
    return float(x[4])


# ------------------------------------------------------------------ ledger entries
E = []


def entry(eid, files, toks, kind, src, where=""):
    def deco(fn):
        E.append(dict(id=eid, files=files, toks=toks, kind=kind, src=src, calc=fn, where=where))
        return fn
    return deco


# ---- end to end (results/e2e_r2)
@entry("e2e.gap_four_anchor", ["abstract", "intro", "e2e", "conclusion"], ["1.8", "3.0"], "data",
       "e2e_r2/*/summary.json arm fixed_mean_1/4@a4: -100*diff (paired total vs exact)")
def _():
    s = e2e_summary()
    return [p1(-s[m]["fixed_mean_1/4@a4"]["diff"]) for m in ("llama", "qwen")]


@entry("e2e.ci_lower", ["abstract", "e2e"], ["5.6", "6.4"], "data",
       "e2e_r2/*/summary.json arm fixed_mean_1/4@a4: -100*lo (95% percentile interval, seed 20260726)")
def _():
    s = e2e_summary()
    return [p1(-s[m]["fixed_mean_1/4@a4"]["lo"]) for m in ("llama", "qwen")]


@entry("e2e.single_anchor_loss", ["abstract", "intro", "e2e", "conclusion"], ["12.3", "21.2"], "data",
       "e2e_r2/*/summary.json arm fixed_mean_1/4 (block-first anchor): -100*diff")
def _():
    s = e2e_summary()
    return [p1(-s[m]["fixed_mean_1/4"]["diff"]) for m in ("llama", "qwen")]


@entry("e2e.keypair_cost_abstract", ["abstract"], ["0.39"], "data",
       "e2e_r2/*/summary.json cost_frac of fixed_mean_1/4@a4, both models round to 0.39")
def _():
    s = e2e_summary()
    v = {"%.2f" % s[m]["fixed_mean_1/4@a4"]["cost_frac"] for m in ("llama", "qwen")}
    return [v.pop() if len(v) == 1 else "differs:%s" % sorted(v)]


@entry("e2e.keypair_cost", ["conclusion", "appendix"], [".300", ".393"], "data",
       "e2e_r2/*/summary.json cost_frac of fixed_mean_1/4 and fixed_mean_1/4@a4 (same to 3 decimals in both models)")
def _():
    s = e2e_summary()
    out = []
    for arm in ("fixed_mean_1/4", "fixed_mean_1/4@a4"):
        v = {f3(s[m][arm]["cost_frac"]) for m in ("llama", "qwen")}
        out.append(v.pop() if len(v) == 1 else "differs:%s" % sorted(v))
    return out


@entry("e2e.n_inputs", ["e2e", "appendix"], ["200"], "data",
       "number of unit JSONs per arm and model under results/e2e_r2 (every arm has the same count)")
def _():
    n = {len(v) for m in e2e_units().values() for v in m.values()}
    return [str(n.pop()) if len(n) == 1 else "differs:%s" % n]


def task_diffs(m, arm):
    U = e2e_units()[m]
    ex = U["exact"]
    d = collections.defaultdict(list)
    for sid, r in ex.items():
        t = r["workload"]
        d[t].append(float(U[arm][sid][PRIMARY[t]]) - float(r[PRIMARY[t]]))
    return d


@entry("e2e.qwen_niah_sign", ["e2e"], ["40", "6", ".031"], "data",
       "e2e_r2/fd_qwen8b_16k unit JSONs, NIAH: exact correct count, inputs failing under fixed_mean_1/4@a4, "
       "two-sided exact sign test on the 40 paired outcomes")
def _():
    U = e2e_units()["qwen"]
    ex, a4 = U["exact"], U["fixed_mean_1/4@a4"]
    niah = [s for s in ex if ex[s]["workload"] == "niah"]
    n_ok = sum(bool(ex[s]["correct"]) for s in niah)
    worse = sum(bool(ex[s]["correct"]) and not a4[s]["correct"] for s in niah)
    better = sum((not ex[s]["correct"]) and a4[s]["correct"] for s in niah)
    n, k = worse + better, min(worse, better)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
    return [str(n_ok), str(worse), f3(p)]


@entry("e2e.vt_gap", ["e2e"], ["5", "0.050", "0.000"], "data",
       "summary.json per_task.vt of fixed_mean_1/4@a4 vs exact: Llama difference 0, Qwen +5 points (0.050 vs 0.000)")
def _():
    s = e2e_summary()
    dl = s["llama"]["fixed_mean_1/4@a4"]["per_task"]["vt"] - s["llama"]["exact"]["per_task"]["vt"]
    q4, qe = s["qwen"]["fixed_mean_1/4@a4"]["per_task"]["vt"], s["qwen"]["exact"]["per_task"]["vt"]
    return ["%d" % round(100 * (q4 - qe)) if abs(dl) < 1e-12 else "llama-diff-%g" % dl,
            "%.3f" % q4, "%.3f" % qe]


@entry("e2e.gap_without_vt", ["e2e"], ["2.3", "5.0"], "data",
       "unit JSONs: mean over NIAH, FWE, HotpotQA, 2WikiMQA of the per-task mean paired difference fixed_mean_1/4@a4 - exact")
def _():
    out = []
    for m in ("llama", "qwen"):
        d = task_diffs(m, "fixed_mean_1/4@a4")
        out.append(p1(-sum(sum(v) / len(v) for t, v in d.items() if t != "vt") / 4))
    return out


@entry("e2e.appF_niah", ["appendix"], [".950", ".975", ".850", "1.000"], "data",
       "summary.json per_task.niah: Llama fixed_mean_1/4@a4 and exact, Qwen fixed_mean_1/4@a4 and exact")
def _():
    s = e2e_summary()
    return [f3(s["llama"]["fixed_mean_1/4@a4"]["per_task"]["niah"]),
            f3(s["llama"]["exact"]["per_task"]["niah"]),
            f3(s["qwen"]["fixed_mean_1/4@a4"]["per_task"]["niah"]),
            f3(s["qwen"]["exact"]["per_task"]["niah"])]


@entry("e2e.appF_failures", ["appendix"], ["6", "40", "1234567", ".063", "34"], "mixed",
       "Qwen NIAH unit JSONs (pred, gold, rel_question_mean of fixed_mean_1/4@a4) and data/wl/fd_qwen8b_16k/meta.json "
       "needles: 6 failures of the 40, how many return another needle of the same input / 1234567, mean "
       "question-row relative error of the failures and of the 34 correct inputs (equal to 3 decimals)")
def _():
    U = e2e_units()["qwen"]
    ex, a4 = U["exact"], U["fixed_mean_1/4@a4"]
    meta = {r["seq_id"]: r for r in wl_meta()["qwen"]["syn"]}
    niah = [s for s in ex if ex[s]["workload"] == "niah"]
    fails = [s for s in niah if ex[s]["correct"] and not a4[s]["correct"]]
    ok = [s for s in niah if ex[s]["correct"] and a4[s]["correct"]]
    other_needle = sum(int(a4[s]["pred"]) in set(meta[s]["needles"].values()) and
                       int(a4[s]["pred"]) != int(meta[s]["answer"]) for s in fails)
    magic = sum(str(a4[s]["pred"]).strip() == "1234567" for s in fails)
    rf = sum(a4[s]["rel_question_mean"] for s in fails) / len(fails)
    ro = sum(a4[s]["rel_question_mean"] for s in ok) / len(ok)
    same = f3(rf) == f3(ro)
    return [str(len(fails)), str(len(niah)),
            "1234567" if (magic == 2 and other_needle == 4) else "four/two:%d/%d" % (other_needle, magic),
            f3(rf) if same else "differ:%s/%s" % (f3(rf), f3(ro)), str(len(ok))]


@entry("e2e.fp32_vs_bf16", ["setup"], ["0.0016", "0.0022"], "data",
       "per_layer[*].verify_rel of every unit of the two gated arms of tab:e2e (fixed_mean_1/4, fixed_mean_1/4@a4), "
       "both models: min and max; the 'at least twenty times' check uses the smallest rel_all/rel_q of those arms")
def _():
    vals, reported = [], []
    for m in ("llama", "qwen"):
        for arm in ("fixed_mean_1/4", "fixed_mean_1/4@a4"):
            for r in e2e_units()[m][arm].values():
                vals += [l["verify_rel"] for l in r["per_layer"] if l.get("verify_rel") is not None]
            srow = e2e_summary()[m][arm]
            reported += [srow["rel_all"], srow["rel_q"]]
    lo, hi = min(vals), max(vals)
    ratio_ok = min(reported) / hi >= 20
    return ["%.4f" % lo, "%.4f" % hi if ratio_ok else "ratio<20"]


@entry("e2e.anchor_rows", ["e2e", "appendix"], ["10", "21", "31", "1", "30", "4"], "data",
       "unit JSON field anchors of every fixed_mean_1/4@a4 unit = [0, 10, 21, 31]; positions 1..30 lie strictly "
       "between the first and last anchor; 4 anchor rows")
def _():
    A = {tuple(r["anchors"]) for m in e2e_units().values() for r in m["fixed_mean_1/4@a4"].values()}
    if len(A) != 1:
        return ["anchors-differ"]
    a = A.pop()
    return [str(a[1]), str(a[2]), str(a[3]), str(a[0] + 1), str(a[3] - 1), str(len(a))]


@entry("e2e.question_start", ["appendix"], ["16,357", "16,370", "16,352"], "input",
       "data/wl/fd_*_16k/meta.json question_start over the 240 synthetic records (min, max); last block starts at 16384-32")
def _():
    qs = [r["question_start"] for m in wl_meta().values() for r in m["syn"]]
    n = {r["seq_len"] for m in wl_meta().values() for r in m["syn"]}
    return [comma(min(qs)), comma(max(qs)), comma(n.pop() - 32) if len(n) == 1 else "len-differs"]


@entry("e2e.question_rows", ["appendix"], ["120", "16{,}384", "18", "37", "40", "17", "5", "12", "8"], "input",
       "data/wl/fd_*_16k/meta.json: 120 synthetic records per model, all 16,384 tokens; question row = "
       "question_start - 16352 (NIAH 18 in 37 of 40 and 17 in 3, same in both models; FWE 5; VT 12 Llama, 8 Qwen)")
def _():
    W = wl_meta()
    n = {len(m["syn"]) for m in W.values()}
    L = {r["seq_len"] for m in W.values() for r in m["syn"]}
    rows = {m: collections.defaultdict(collections.Counter) for m in W}
    for m, d in W.items():
        for r in d["syn"]:
            rows[m][r["workload"]][r["question_start"] - (r["seq_len"] - 32)] += 1
    niah = [rows[m]["niah"] for m in W]
    same_niah = niah[0] == niah[1]
    c = niah[0].most_common()
    fwe = {k for m in W for k in rows[m]["fwe"]}
    vtl, vtq = set(rows["llama"]["vt"]), set(rows["qwen"]["vt"])
    return [str(n.pop()), tcomma(L.pop()), str(c[0][0]), str(c[0][1]), str(sum(niah[0].values())),
            str(c[1][0]) if same_niah and c[1][1] == 3 and len(c) == 2 else "niah-rows?",
            str(fwe.pop()) if len(fwe) == 1 else "fwe?", str(vtl.pop()) if len(vtl) == 1 else "vt?",
            str(vtq.pop()) if len(vtq) == 1 else "vt?"]


@entry("e2e.longbench_lengths", ["appendix"], ["4{,}194", "15{,}872", "63", "58", "80", "4.2", "16"], "input",
       "data/wl/fd_*_16k/meta_lb.json N: min/max over both models; count with N mod 32 != 0 per model "
       "(of 80); App G '200 inputs of 4.2K to 16K tokens' = min LongBench length and the 16,384 synthetic length")
def _():
    W = wl_meta()
    Ns = [r["N"] for m in W.values() for r in m["lb"]]
    nm = [sum(r["N"] % 32 != 0 for r in W[m]["lb"]) for m in ("llama", "qwen")]
    nlb = {len(W[m]["lb"]) for m in W}
    syn = {r["seq_len"] for m in W.values() for r in m["syn"]}
    return [tcomma(min(Ns)), tcomma(max(Ns)), str(nm[0]), str(nm[1]), str(nlb.pop()),
            "%.1f" % (min(Ns) / 1000), "%d" % (syn.pop() // 1024)]


@entry("e2e.longbench_overlap", ["appendix"], ["79", "80", "17", "39"], "input",
       "data/wl/fd_*_16k/meta_lb.json lb_id: records shared by the two models (of 80); the extra Qwen record is "
       "2WikiMQA item 17; items 17..39 of 2WikiMQA hold different records")
def _():
    W = wl_meta()
    ids = {m: {r["seq_id"]: r["lb_id"] for r in W[m]["lb"]} for m in W}
    shared = len(set(ids["llama"].values()) & set(ids["qwen"].values()))
    ql = set(ids["llama"].values())
    extra = [s for s, i in ids["qwen"].items() if i not in ql]
    diff_items = sorted(int(s.rsplit("_", 1)[1]) for s in ids["qwen"]
                        if s.startswith("lb_2wikimqa") and ids["qwen"][s] != ids["llama"].get(s))
    return [str(shared), str(len(ids["qwen"])),
            extra[0].rsplit("_", 1)[1] if len(extra) == 1 and extra[0].startswith("lb_2wikimqa") else "extra?",
            str(max(diff_items)) if diff_items == list(range(17, 40)) else "items?"]


@entry("e2e.inputs_config", ["appendix"], ["20260726", "40", "4096", "0", "7", "39"], "input",
       "data/wl/fd_*_16k/workload_manifest.json config (seed, n); LB_MIN_TOKENS in "
       "code/main_campaign/code/fulldepth.py and min LongBench N >= it; items 0..7 of every task are the "
       "same problems for both models (synthetic answers and lb_id equal) and are exactly the inputs of the "
       "operator-level captures (data/captures/*/capture_plan.json frozen_input_files_sha256 == "
       "workload_manifest files); e2e uses items 0..39")
def _():
    W = wl_meta()
    seeds = {m["wm"]["config"]["seed"] for m in W.values()}
    ns = {m["wm"]["config"]["n"] for m in W.values()}
    src = open(os.path.join(REPO, "code/main_campaign/code/fulldepth.py")).read()
    thr = int(re.search(r"LB_MIN_TOKENS\s*=\s*(\d+)", src).group(1))
    ok_thr = all(r["N"] >= thr for m in W.values() for r in m["lb"])
    # items 0..7 identical problems across models
    same = True
    for t in ("niah", "vt", "fwe"):
        for i in range(8):
            a = [r for r in W["llama"]["syn"] if r["seq_id"] == f"{t}_{i}"][0]
            b = [r for r in W["qwen"]["syn"] if r["seq_id"] == f"{t}_{i}"][0]
            key = {"niah": "answer", "vt": "answer", "fwe": "top3"}[t]
            same &= a[key] == b[key]
    for t in ("lb_hotpotqa", "lb_2wikimqa"):
        for i in range(8):
            a = [r for r in W["llama"]["lb"] if r["seq_id"] == f"{t}_{i}"][0]
            b = [r for r in W["qwen"]["lb"] if r["seq_id"] == f"{t}_{i}"][0]
            same &= a["lb_id"] == b["lb_id"]
    # captures read items 0..7 of these frozen inputs
    cap_ok = True
    for m, run in RUNS.items():
        cp = json.load(open(os.path.join(DATA, "captures", m, "capture_plan.json")))
        wm = W[m]["wm"]["files"]
        lbm = json.load(open(os.path.join(DATA, "wl", run, "longbench_manifest.json")))["input_sha256"]
        seqs = cp["selected_sequences"]
        cap_ok &= sorted({int(s.rsplit("_", 1)[1]) for s in seqs}) == list(range(8)) and len(seqs) == 40
        for s in seqs:
            h = wm.get(s + ".npy") or lbm.get(s)
            cap_ok &= cp["frozen_input_files_sha256"].get(s + ".npy") == h
    items = sorted({int(r["seq_id"].rsplit("_", 1)[1]) for m in W.values() for r in m["syn"] + m["lb"]})
    return [str(seeds.pop()), str(ns.pop()), str(thr) if ok_thr else "threshold?",
            "0" if same and cap_ok else "items-0-7?", "7" if same and cap_ok else "items-0-7?",
            str(items[-1]) if items == list(range(40)) else "items?"]


@entry("e2e.fwe_vocab", ["appendix"], ["40"], "input",
       "data/wl/fd_*_16k/meta.json FWE records: size of word_pool (40 words; also 8 NIAH needles, VT 12 chains "
       "of 4 nodes and 3 hops, top-3 answer, checked but written as words in the text)")
def _():
    W = wl_meta()
    pools = {len(r["word_pool"]) for m in W.values() for r in m["syn"] if r["workload"] == "fwe"}
    needles = {len(r["needles"]) for m in W.values() for r in m["syn"] if r["workload"] == "niah"}
    vt = {(int(r["n_chains"]), int(r["nodes_per_chain"]), int(r["hop_count"]))
          for m in W.values() for r in m["syn"] if r["workload"] == "vt"}
    top = {len(r["top3"]) for m in W.values() for r in m["syn"] if r["workload"] == "fwe"}
    ok = needles == {8} and vt == {(12, 4, 3)} and top == {3}
    return [str(pools.pop()) if len(pools) == 1 and ok else "fwe/niah/vt?"]


@entry("e2e.budget_ratio", ["e2e"], ["32", "4{,}000"], "closed",
       "closed form: (N/4)/(N/128) = 32; N/4 at N = 16,384 is 4,096 keys ('about 4,000')")
def _():
    return [str(int((1 / 4) / (1 / 128))), tcomma(4000) if abs(16384 / 4 - 4000) / 4000 < 0.05 else "?"]


# ---- operator level, test split (results/b4_test/aggregate.json)
@entry("t.drop_levels", ["gated"], [".0239", ".0254", ".0377", ".0450"], "data",
       "b4_test levels: gate.query_own_topk.f0.007812.drop and gate.anchor_mass.f0.007812.drop (Llama, Qwen)")
def _():
    return [f4(lvl(m, "gate.query_own_topk.f0.007812.drop")) for m in ("llama", "qwen")] + \
           [f4(lvl(m, "gate.anchor_mass.f0.007812.drop")) for m in ("llama", "qwen")]


@entry("t.gate_vs_perquery", ["gated"], [".0033", ".0022", ".0043", ".0084", ".0076", ".0092"], "data",
       "b4_test paired '1/128 门控+摘要 vs 逐query top-k 丢弃' (estimate, 95% cluster-bootstrap interval)")
def _():
    out = []
    for m in ("llama", "qwen"):
        e, lo, hi = paired(m, "1/128 门控+摘要 vs 逐query top-k 丢弃")
        out += [f4(e), f4(lo), f4(hi)]
    return out


@entry("t.gate_vs_p2_and_reference", ["gated"], [".0423", ".0315", ".0100", ".0122"], "data",
       "b4_test paired '1/128 门控+摘要 vs 主战役 local r8 P₂' (sign flipped); gate.anchor_mass.f0.007812."
       "anchor_only minus gate.anchor_mass.f0.007812.local8_exactexp levels")
def _():
    out = [f4(-paired(m, "1/128 门控+摘要 vs 主战役 local r8 P₂")[0]) for m in ("llama", "qwen")]
    out += [f4(lvl(m, "gate.anchor_mass.f0.007812.anchor_only") - lvl(m, "gate.anchor_mass.f0.007812.local8_exactexp"))
            for m in ("llama", "qwen")]
    return out


@entry("t.p2_all_keys", ["paradox", "mechanism"], [".0695", ".0653", ".0205", ".0268"], "data",
       "b4_test levels local.r8.p2 and local.r8.exactexp (= diag/A2 main_table_test local_tilted.r8 means)")
def _():
    return [f4(lvl(m, "local.r8.p2")) for m in ("llama", "qwen")] + \
           [f4(lvl(m, "local.r8.exactexp")) for m in ("llama", "qwen")]


@entry("t.remainder_variants", ["paradox", "mechanism"], [".0228", ".0290", ".0172", ".0216", ".0272", ".0338"],
       "data", "b4_test levels gate.anchor_mass.f0.007812.{local8_p2, local8_exactexp, anchor_only}")
def _():
    return [f4(lvl(m, "gate.anchor_mass.f0.007812." + a)) for a in ("local8_p2", "local8_exactexp", "anchor_only")
            for m in ("llama", "qwen")]


@entry("t.ridge_r2", ["gated"], [".642", ".604", ".659", ".629", ".770", ".746"], "data",
       "b4_test budget_predictor R2 of feature sets tail_amp_gauss, tail_amp_disp, all_cheap_plus_hat")
def _():
    return ["%s" % f3(r2(m, f)) for f in ("tail_amp_gauss", "tail_amp_disp", "all_cheap_plus_hat")
            for m in ("llama", "qwen")]


@entry("t.mech_corr_mech", ["mechanism"], [".776", ".833"], "data",
       "b4_test mechanism column hat128: rho(true amplification, estimate on the 8 local directions), m=N/128")
def _():
    return [f3(mech(m, "hat128")) for m in ("llama", "qwen")]


@entry("t.mech_corr_appE", ["appendix"], [".574", ".605", ".645", ".556", ".660", ".445"], "data",
       "b4_test mechanism columns lin128, t+ag128, t128 (m=N/128, test split)")
def _():
    return [f3(mech(m, c)) for c in ("lin128", "t+ag128", "t128") for m in ("llama", "qwen")]


@entry("t.ridge_design", ["gated"], ["twelve", "six"], "mixed",
       "b4_test predictor_models['*.all_cheap'].model.mean has 12 entries (twelve features); FRACS in "
       "code/anchor/b4_confirm.py has six budgets from 1/128 to 1/4")
def _():
    pm = b4()["predictor_models"]
    nf = {len(pm[m + ".all_cheap"]["model"]["mean"]) for m in ("llama", "qwen")}
    src = open(os.path.join(REPO, "code/anchor/b4_confirm.py")).read()
    fr = re.search(r"FRACS\s*=\s*\(([^)]*)\)", src).group(1).split(",")
    words = {12: "twelve", 6: "six"}
    return [words.get(nf.pop(), "?") if len(nf) == 1 else "differs", words.get(len([x for x in fr if x.strip()]), "?")]


@entry("t.test_clusters", ["setup"], ["20"], "data",
       "b4_test aggregate eval_seqs (4 per task) x 5 tasks = 20 test items per model")
def _():
    return [str(len(b4()["eval_seqs"]) * 5)]


# ---- operator level, development split
@entry("d.perquery_zero_order", ["gated"], [".0162", ".0160", ".0288", ".0352"], "data",
       "b0 gate_table (development, window means) at 1/128: query_own_topk/anchor_only and anchor_mass/anchor_only")
def _():
    return [f4(gate0(m, "query_own_topk", "anchor_only")) for m in ("llama", "qwen")] + \
           [f4(gate0(m, "anchor_mass", "anchor_only")) for m in ("llama", "qwen")]


@entry("d.r_sweep_p2", ["appendix"], [".0765", ".0720", ".0733", ".0660", "1%", "8%"], "data",
       "b0 direction_table local p2 mean at r=1 and r=16; relative difference local vs global P2 at r in {4,8,16}: "
       "Llama within 1%, Qwen 4% to 8% below")
def _():
    out = [f4(dirt(m, "local", r, "p2")) for m in ("llama",) for r in (1, 16)] + \
          [f4(dirt(m, "local", r, "p2")) for m in ("qwen",) for r in (1, 16)]
    rl = [dirt("llama", "local", r, "p2") / dirt("llama", "global", r, "p2") - 1 for r in (4, 8, 16)]
    rq = [1 - dirt("qwen", "local", r, "p2") / dirt("qwen", "global", r, "p2") for r in (4, 8, 16)]
    out.append("1%" if max(abs(x) for x in rl) < 0.0125 else "llama:%s" % rl)
    out.append("8%" if (round(100 * min(rq)) == 4 and round(100 * max(rq)) == 8) else "qwen:%s" % rq)
    return out


@entry("d.identity_gap", ["appendix"], ["2.0", "4.8"], "data",
       "results/b0/{llama,qwen}/summary*.jsonl scalars.identity_gap, maximum over the 2240/2880 development windows "
       "(1.9646e-4, 4.8161e-5)")
def _():
    out = []
    for m in ("llama", "qwen"):
        mx = max(r["scalars"]["identity_gap"] for r in jsonl(f"b0/{m}/summary*.jsonl"))
        e = math.floor(math.log10(mx))
        out.append("%.1f" % (mx / 10 ** e))
    return out


@entry("d.qwen_layers", ["mechanism"], ["0", "2", "3", "20"], "data",
       "b0 layer_table (development medians), Qwen: three layers with the largest ESS; the layer with the "
       "largest diagnostic (local r8 exactexp) and gated (1/64 + anchor_only) error")
def _():
    rows = [r for r in b0()["layer_table"] if r[0] == "qwen"]
    top = sorted(rows, key=lambda r: -float(r[6]))[:3]
    w1 = max(rows, key=lambda r: float(r[2]))[1]
    w2 = max(rows, key=lambda r: float(r[4]))[1]
    t = sorted(r[1] for r in top)
    return [str(t[0]), str(t[1]), str(t[2]), str(w1) if w1 == w2 else "worst-differs"]


@entry("m.mass_share", ["mechanism", "intro"], ["93%", "89%", "97%", "90%"], "data",
       "b2 (development) median anchor tail mass T at 1/128 and 1/16: mass carried by the top keys = 1 - T "
       "(93% Llama, 89% Qwen at 1/128; 97% both at 1/16); intro 'about 90%' = both 1/128 values within 90 +- 3.5")
def _():
    out = []
    t = {}
    for m, rows in b2_rows().items():
        for f in ("0.007812", "0.062500"):
            t[(m, f)] = median([r["scalars"]["f%s.anchor_tail_mass" % f] for r in rows])
    out = [p0(1 - t[("llama", "0.007812")]) + "%", p0(1 - t[("qwen", "0.007812")]) + "%"]
    v16 = {p0(1 - t[(m, "0.062500")]) for m in ("llama", "qwen")}
    out.append(v16.pop() + "%" if len(v16) == 1 else "differs")
    out.append("90%" if all(abs(1 - t[(m, "0.007812")] - 0.90) <= 0.035 for m in ("llama", "qwen")) else "not~90")
    return out


@entry("m.tail_share_mass", ["mechanism", "appendix"], [".073", ".113", ".132", ".288", ".097", ".206"], "data",
       "b2 per-window summary (development, m=N/128): median anchor tail mass T; median of the window-mean "
       "history-conditional share outside the exact set (vec_mean outside_share_true); median window-mean full "
       "causal remainder mass pi (vec_mean p_out_true)")
def _():
    out = {}
    for m, rows in b2_rows().items():
        out[m] = (median([r["scalars"]["f0.007812.anchor_tail_mass"] for r in rows]),
                  median([r["vec_mean"]["f0.007812.outside_share_true"] for r in rows]),
                  median([r["vec_mean"]["f0.007812.p_out_true"] for r in rows]))
    return [f3(out[m][i]) for i in range(3) for m in ("llama", "qwen")]


@entry("m.pi_hat", ["mechanism", "appendix"], [".037"], "data",
       "b2 per-window summary, m=N/128: median over development windows of the window mean of p_out_hat "
       "(.0369 Llama, .0372 Qwen; both .037)")
def _():
    v = {f3(median([r["vec_mean"]["f0.007812.p_out_hat"] for r in rows])) for rows in b2_rows().values()}
    return [v.pop() if len(v) == 1 else "differs:%s" % v]


@entry("m.energy_below_mass", ["mechanism"], ["83%", "90%"], "data",
       "b2 per-window summary: share of development windows whose top-8 energy from the top m keys is below "
       "their mass 1 - T, at each of 1/128, 1/64, 1/16 and in both models (min 83.2%, max 89.9%)")
def _():
    fr = []
    for rows in b2_rows().values():
        for f in ("0.007812", "0.015625", "0.062500"):
            fr.append(sum(r["scalars"]["f%s.top8_energy_from_topm" % f] < 1 - r["scalars"]["f%s.anchor_tail_mass" % f]
                          for r in rows) / len(rows))
    return [p0(min(fr)) + "%", p0(max(fr)) + "%"]


@entry("m.history_range", ["appendix", "setup"], ["1{,}568", "16352"], "data",
       "scalars.history over all operator-level result sets (b0, b1, b2, b4_dev2, b4_test): minimum 1568 "
       "(Llama development; test minimum 1792) and maximum 16352")
def _():
    hs = []
    for s in ("b0", "b1", "b2", "b4_dev2", "b4_test"):
        for m in ("llama", "qwen"):
            hs += [r["scalars"]["history"] for r in jsonl(f"{s}/{m}/summary*.jsonl")]
    return [tcomma(min(hs)), str(max(hs))]


# ---- block length (results/b1/aggregate.json decay_table, development)
def decay():
    return {(r[0], r[1]): [float(x) for x in r[3:7]] for r in b1()["decay_table"] if r[2] == "first"}


def quartile_rows(L, q):
    return (q * L // 4, (q + 1) * L // 4 - 1)


@entry("b1.row_offsets", ["mechanism", "appendix"],
       [".0300", ".021", ".024", ".032", ".0201", ".020", ".032", "128", "255", "8", "127", "0", "63", "192", "64"], "data",
       "b1 decay_table (block-first anchor, m=N/64, zero-order, development means): Q3 of L=32 on Llama; rows "
       "128-255 = Q3/Q4 of L=256 (about .021); quartiles covering only rows 8-127 (min .024, max .032); Llama "
       "rows 0-7 (.0201) is the only lower one; all quartiles in [.020, .032]; row ranges of the quartiles")
def _():
    D = decay()
    q3_32 = D[("llama", 32)][2]
    late = [D[(m, 256)][q] for m in ("llama", "qwen") for q in (2, 3)]
    mid = []
    for m in ("llama", "qwen"):
        for L in (32, 64, 128, 256):
            for q in range(4):
                a, b = quartile_rows(L, q)
                if a >= 8 and b <= 127:
                    mid.append(D[(m, L)][q])
    allq = [x for v in D.values() for x in v]
    lower = [(m, L, q) for (m, L), v in D.items() for q, x in enumerate(v)
             if x < min(late) and not (quartile_rows(L, q)[0] >= 128)]
    only_llama_first8 = lower == [("llama", 32, 0)]
    return [f4(q3_32), f3(sum(late) / len(late)) if max(late) - min(late) < 0.001 else "late-spread",
            f3(min(mid)), f3(max(mid)), f4(D[("llama", 32)][0]) if only_llama_first8 else "lower:%s" % lower,
            f3(min(allq)), f3(max(allq)),
            str(quartile_rows(256, 2)[0]), str(quartile_rows(256, 3)[1]), "8", "127",
            str(quartile_rows(256, 0)[0]), str(quartile_rows(256, 0)[1]), str(quartile_rows(256, 3)[0]), "64"]


# ---- paradox (results/diag)
@entry("a2.p2_and_diag_means", ["paradox"], [".0806", ".0695", ".0810", ".0653", ".0701", ".0205", ".0749", ".0268"],
       "data", "diag/A2_decomposition.json main_table_test: actual_mean and exact_exp_mean of global.r1 and "
       "local_tilted.r8 (Llama, Qwen)")
def _():
    t = a2()["main_table_test"]
    out = []
    for m in ("llama", "qwen"):
        out += [f4(t[m + ".global.r1"]["actual_mean"]), f4(t[m + ".local_tilted.r8"]["actual_mean"])]
    for m in ("llama", "qwen"):
        out += [f4(t[m + ".global.r1"]["exact_exp_mean"]), f4(t[m + ".local_tilted.r8"]["exact_exp_mean"])]
    return out


@entry("a2.gap_growth", ["paradox"], ["4.3%", "34.4%", ".0105", ".0490", ".0061", ".0384"], "data",
       "diag/A2_decomposition.json direction_ok_poly_kills_test.all_candidates frac_dir_ok_poly_kills (Qwen global.r1, "
       "local_tilted.r8); actual_mean - exact_exp_mean of global.r1 and local_tilted.r8")
def _():
    a = a2()["direction_ok_poly_kills_test"]["all_candidates"]
    t = a2()["main_table_test"]
    out = [p1(a["qwen.global.r1"]["frac_dir_ok_poly_kills"]) + "%", p1(a["qwen.local_tilted.r8"]["frac_dir_ok_poly_kills"]) + "%"]
    for m in ("llama", "qwen"):
        for c in ("global.r1", "local_tilted.r8"):
            out.append(f4(t[m + "." + c]["actual_mean"] - t[m + "." + c]["exact_exp_mean"]))
    return out


@entry("a2.p2_beats_diagnostic", ["paradox", "appendix"], ["10.2%"], "data",
       "diag/A2_rows.npz block[:, local_tilted r8, :, normalized_error < projected_exact_exp_normalized_error], "
       "test windows (sequences 4-7), rows of both models pooled")
def _():
    import numpy as np
    z = np.load(os.path.join(RES, "diag/A2_rows.npz"))
    B, files = z["block"], z["files"]
    c = [i for i in range(len(z["cand_mode"])) if z["cand_mode"][i] == "local_tilted" and z["cand_rank"][i] == 8][0]
    fi = list(z["row_fields"])
    seq = np.array([int(re.search(r"_(\d+)\.L", f).group(1)) for f in files])
    msk = seq >= 4
    e = B[msk, c, :, fi.index("normalized_error")]
    x = B[msk, c, :, fi.index("projected_exact_exp_normalized_error")]
    return [p1(float((e < x).mean())) + "%"]


# ---- closed forms
@entry("c.p2_values", ["paradox"], ["18.5", "148"], "closed", "P2(5) = 1 + 5 + 25/2; exp(5)")
def _():
    return ["%.1f" % (1 + 5 + 12.5), "%d" % round(math.exp(5))]


@entry("c.four_key_example", ["appendix"], ["0.762"], "closed",
       "App B four-key example recomputed: exact output 2/3, P2 output 2/3, diagnostic tanh(1)")
def _():
    a = 2 / (3 * math.tanh(1)) - 1
    keys = [(2 * s, t) for s in (-1, 1) for t in (-1, 1)]
    bq = (0.5, 1.0)
    v = [s / 2 + a * t for s, t in keys]
    logit = [bq[0] * k[0] + bq[1] * k[1] for k in keys]
    exact = sum(math.exp(l) * vi for l, vi in zip(logit, v)) / sum(math.exp(l) for l in logit)
    tt = [k[0] / 2 for k in keys]  # projected interaction t = s
    diag = sum(math.exp(x) * vi for x, vi in zip(tt, v)) / sum(math.exp(x) for x in tt)
    P2 = lambda x: 1 + x + x * x / 2
    p2 = sum(P2(x) * vi for x, vi in zip(tt, v)) / sum(P2(x) for x in tt)
    ok = abs(exact - 2 / 3) < 1e-12 and abs(p2 - 2 / 3) < 1e-12
    return ["%.3f" % diag if ok else "example-fails"]


@entry("c.three_key_example", ["appendix"], ["0.01", "0.0099", "99%"], "closed",
       "App A three-key example: masses (1-eps, eps/2, eps/2) at (x,0), (0,y), (0,-y); tilted covariance "
       "diag(eps(1-eps)x^2, eps y^2) with eps=0.01, x=1, y=20")
def _():
    eps, x, y = 0.01, 1.0, 20.0
    pts = [((x, 0.0), 1 - eps), ((0.0, y), eps / 2), ((0.0, -y), eps / 2)]
    mu = [sum(w * p[i] for p, w in pts) for i in range(2)]
    c00 = sum(w * (p[0] - mu[0]) ** 2 for p, w in pts)
    c11 = sum(w * (p[1] - mu[1]) ** 2 for p, w in pts)
    return ["%.2f" % eps, "%.4f" % c00 if abs(c11 - 4) < 1e-9 else "c11?", "%d%%" % round(100 * (1 - eps))]


@entry("c.state_counts", ["paradox", "appendix", "gated"], ["45", "495", "3003", "12870"], "closed",
       "M_r = 1 + r + r(r+1)/2 at r=8; C(r+n, n) at r=8 for n=4, 6, 8")
def _():
    return [str(1 + 8 + 8 * 9 // 2), str(comb(12, 4)), str(comb(14, 6)), str(comb(16, 8))]


@entry("c.keypair_formula", ["setup"], ["256", "12", "36"], "closed",
       "setup: (n_a/32 + 1/64)N + m key pairs = (8 n_a + 4)N + 256 m dense-equivalent MACs at 2d = 256 per key pair "
       "(d = 128); n_a = 1 gives 12N, n_a = 4 gives 36N")
def _():
    d = 128
    return [str(2 * d), str(int((1 / 32 + 1 / 64) * 2 * d)), str(int((4 / 32 + 1 / 64) * 2 * d))]


@entry("c.appG_mac", ["appendix"], ["1088", "8192", "129", "252", "63", "87", "34%", "75", "29%"], "closed",
       "eq:app_cost_ours at d = d_v = 128, L = 32, m = N/4: constant 1056d + 32d = 1088d; exact key 64d = 8192 "
       "minus d_v+1 = 129; per query (8192-129)/32; at m=N/4; totals and ratios to 256N for n_a = 4 and 1")
def _():
    d = dv = 128
    per_key = (64 * d - dv - 1) / 32
    tot = lambda na: ((na + 1) * d + dv + 1) / 32 + per_key / 4
    return [str(1056 + 32), str(64 * d), str(dv + 1), "%d" % round(per_key), "%d" % round(per_key / 4),
            "%d" % round(tot(4)), "%d%%" % round(100 * tot(4) / 256), "%d" % round(tot(1)), "%d%%" % round(100 * tot(1) / 256)]


@entry("c.appG_keypair", ["appendix"], ["129", "256", ".297", ".391"], "closed",
       "key-pair account for large N at m = N/4: (n_a + 129/256 + 8)/32 for n_a = 1, 4")
def _():
    return ["129", "256", f3((1 + 129 / 256 + 8) / 32), f3((4 + 129 / 256 + 8) / 32)]


@entry("c.fixed_m_share", ["appendix"], [".047", ".094"], "closed",
       "((n_a+1)d + d_v + 1)/(64 d) at d = d_v = 128 for n_a = 1, 4")
def _():
    return [f3((2 * 128 + 129) / (64 * 128)), f3((5 * 128 + 129) / (64 * 128))]


def keypair_ratio(N, na, f=0.25, L=32, d=128, dv=128):
    """Key-pair account of code/anchor/anchor_gate.py for a whole prefill of N tokens (first block dense)."""
    cost = dense = 0.0
    for b in range(N // L):
        s = b * L
        tri = L * (L + 1) / 2
        dense += L * s + tri
        if b == 0:
            cost += tri
            continue
        m = min(s, max(1, round(f * s)))
        cost += na * s + s * (dv + 1) / (2 * d) + L * m + tri
    return cost / dense


@entry("c.table8", ["appendix"],
       ["10.0", "11.5", ".296", ".343", ".303", ".396", "39.5", "45.8", ".294", ".341", ".298", ".392", "78.8", "91.4",
        ".293", ".340", ".391", "157.5", "182.6", ".297", "314.8", "365.1"], "closed",
       "tab:app_cost from eq:app_cost_ours (dense = 64dN + 1056d) and the key-pair account of anchor_gate.py "
       "(block 0 dense, m_b = min(s_b, max(1, round(s_b/4)))); canonical script: code/tools/cost_ledger.py (S09)")
def _():
    d = dv = 128
    out = []
    for N in (4096, 16384, 32768, 65536, 131072):
        dense = 64 * d * N + 1056 * d
        mac = lambda na: ((na + 1) * d + dv + 1) * N + (64 * d - dv - 1) * (N // 4) + 1088 * d + 32 * (dv + 1)
        out.append(("%.1f" % (mac(1) / 1e6), "%.1f" % (mac(4) / 1e6), f3(mac(1) / dense), f3(mac(4) / dense),
                    f3(keypair_ratio(N, 1)), f3(keypair_ratio(N, 4))))
    # the table token list above is the sequence of values that are new relative to pre_review1 (texnums order,
    # repeated values listed once); rebuild that list from the rows
    seen, flat = set(), []
    for row in out:
        for v in row:
            if v not in seen:
                seen.add(v)
                flat.append(v)
    return flat


@entry("c.table8_rows", ["appendix"],
       ["4,096 & 33.7 M & 10.0 M & 11.5 M & .296 / .343 & .303 / .396",
        "16,384 & 134.4 M & 39.5 M & 45.8 M & .294 / .341 & .298 / .392",
        "32,768 & 268.6 M & 78.8 M & 91.4 M & .293 / .340 & .298 / .391",
        "65,536 & 537.0 M & 157.5 M & 182.6 M & .293 / .340 & .297 / .391",
        "131,072 & 1073.9 M & 314.8 M & 365.1 M & .293 / .340 & .297 / .391"], "closed",
       "all 30 cells of tab:app_cost rebuilt row by row (same formulas as c.table8, plus the dense column 64dN + 1056d)")
def _():
    d = dv = 128
    rows = []
    for N in (4096, 16384, 32768, 65536, 131072):
        dense = 64 * d * N + 1056 * d
        mac = lambda na: ((na + 1) * d + dv + 1) * N + (64 * d - dv - 1) * (N // 4) + 1088 * d + 32 * (dv + 1)
        rows.append("%s & %.1f M & %.1f M & %.1f M & %s / %s & %s / %s" % (
            comma(N), dense / 1e6, mac(1) / 1e6, mac(4) / 1e6, f3(mac(1) / dense), f3(mac(4) / dense),
            f3(keypair_ratio(N, 1)), f3(keypair_ratio(N, 4))))
    return rows


@entry("c.gated_budget", ["gated"], ["128", "0.016", "45"], "closed",
       "N/128 at the longest history N = 16352 (127.75, 'about 128'); summary cost (d_v+1)/(2d)/32 = 0.0157 N key "
       "pairs per query ('about 0.016N', twice N/128; equal-cost drop ~3x, ~5x with 32(d+d_v+1)... tighter count); "
       "45 states of P2 at r = 8")
def _():
    s = (129 / 256) / 32
    three = (1 / 128 + s) / (1 / 128)
    five = (1 / 128 + (128 + 129) / (256 * 32)) / (1 / 128)
    ok = round(three) == 3 and round(five) == 5 and round(s / (1 / 128)) == 2
    return ["%d" % round(16352 / 128), "%.3f" % s if ok else "ratios?", str(1 + 8 + 36)]


@entry("c.heads", ["setup", "appendix"], ["12", "16", "4", "128", "7%", "1{,}824", "672", "1{,}152"], "input",
       "data/structure_campaign_20260910/models/*.json configs (layers, query heads, KV heads, head_dim) and "
       "data/captures/*/capture_plan.json original_head_ids ([0,12], [0,16]): KV head = q // (H_q/H_kv); "
       "2 heads x (28+36) layers = 128 of 28*24 + 36*32 = 1,824 (7%)")
def _():
    cfg = {m: json.load(open(os.path.join(DATA, "structure_campaign_20260910/models/%s.json" % m)))["config"]
           for m in ("llama", "qwen")}
    heads = {m: json.load(open(os.path.join(DATA, "captures", m, "capture_plan.json")))["original_head_ids"]
             for m in ("llama", "qwen")}
    kv = {m: [h // (cfg[m]["num_attention_heads"] // cfg[m]["num_key_value_heads"]) for h in heads[m]] for m in cfg}
    ok = heads["llama"][1] == cfg["llama"]["num_attention_heads"] // 2 and heads["qwen"][1] == cfg["qwen"]["num_attention_heads"] // 2
    tot = {m: cfg[m]["num_hidden_layers"] * cfg[m]["num_attention_heads"] for m in cfg}
    pairs = sum(2 * cfg[m]["num_hidden_layers"] for m in cfg)
    kvs = {tuple(v) for v in kv.values()}
    return [str(heads["llama"][1]) if ok else "Hq/2?", str(heads["qwen"][1]),
            str(kvs.pop()[1]) if len(kvs) == 1 else "kv?", str(pairs), "%d%%" % round(100 * pairs / sum(tot.values())),
            tcomma(sum(tot.values())), str(tot["llama"]), tcomma(tot["qwen"])]


@entry("c.head_dim", ["appendix"], ["128"], "input",
       "data/structure_campaign_20260910/models/*.json head_dim (d = d_v = 128 in both models)")
def _():
    hd = {json.load(open(os.path.join(DATA, "structure_campaign_20260910/models/%s.json" % m)))["config"]["head_dim"]
          for m in ("llama", "qwen")}
    return [str(hd.pop()) if len(hd) == 1 else "differs"]


@entry("c.train_windows", ["appendix", "setup"], ["640", "20"], "input",
       "operator protocol: train split = sequences 0 and 1 of 5 tasks, 2 windows each (data/structure_campaign_20260910/"
       "protocol.json query_windows_per_head, queries_per_window) = 20 windows, 640 queries per head")
def _():
    p = json.load(open(os.path.join(DATA, "structure_campaign_20260910/protocol.json")))
    w = 5 * 2 * p["h2"]["query_windows_per_head"]
    return [str(w * p["h2"]["queries_per_window"]), str(w)]


# ------------------------------------------------------------------ structural occurrences
# (token regex, regex searched at the END of the text before the token, regex matched at the START of the
#  text after it, reason). Checked before the ledger entries.
STRUCTURAL = [
    (r"128|64|32|16|4", r"/\s*$", r"",
     "budget fraction or divisor (operator budgets N/128..N/4 = result keys f0.007812..f0.25; e2e level 0.25)"),
    (r"32", r"", r"(-query| queries| prompt tokens| tokens)",
     "block length L = 32 (unit JSON field block; operator windows of 32 queries)"),
    (r"32", r"(instead of|multiple of) $", r"", "block length L = 32"),
    (r"256|128|64|32", r"L\s*=\s*\$?$", r"", "block length of the App D sweep (b1 lengths 32, 64, 128, 256)"),
    (r"95", r"", r"\\% intervals", "95% intervals (percentile bootstrap)"),
    (r"2\.5", r"one-sided $", r"", "one-sided 2.5% level of the non-inferiority statement"),
    (r"3", r"the \$$", r"\\%\$ thresholds", "the 3% row threshold (definition)"),
    (r"0|12|16|4|1", r"(heads|sequences) (0 and )?$", r"", "head / sequence indices (capture_plan original_head_ids; "
     "train split = sequences 0 and 1)"),
    (r"0", r"which is row $", r"", "row index of the anchor (definition)"),
    (r"0", r"", r" and (12|16|4|1)\b", "head / sequence indices (capture_plan original_head_ids)"),
    (r"8|127", r"(rows|rows 8 to) $", r"", "row range of the quartiles (see b1.row_offsets)"),
    (r"16", r"", r"K tokens", "input length (16,384 tokens, see e2e.question_rows)"),
    (r"40", r"and $", r" of them are the operator-level", "8 items x 5 tasks = 40 operator-level sequences"),
    (r"4", r"The $", r"-anchor", "number of anchor rows (e2e.anchor_rows)"),
    (r"1", r"", r"(\\)?(,| )", None),  # placeholder, never used (kept for clarity)
]
STRUCTURAL = [r for r in STRUCTURAL if r[3]]


def structural(tok, pre, post):
    for tre, pre_re, post_re, why in STRUCTURAL:
        if not re.fullmatch(tre, tok):
            continue
        if pre_re and not re.search(pre_re, pre):
            continue
        if post_re and not re.match(post_re, post):
            continue
        return why
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tex", default=os.path.join(REPO, "tex"))
    ap.add_argument("--out", default=os.path.join(OUT, "number_ledger.json"))
    a = ap.parse_args()
    tex = {f: open(os.path.join(a.tex, f + ".tex")).read() for f in texnums.FILES}
    ntex = {f: " ".join(t.split()) for f, t in tex.items()}
    res, bad = [], 0
    for e in E:
        try:
            got = e["calc"]()
        except Exception as ex:  # noqa: BLE001
            got = ["ERROR %r" % ex]
        match = got == e["toks"]
        present = {t: [f for f in e["files"] if t.replace("%", "\\%") in (ntex[f] if " " in t else tex[f])]
                   for t in e["toks"] if len(t) > 2 or "." in t}
        ok = match and all(present.values())
        bad += not ok
        res.append(dict(id=e["id"], kind=e["kind"], files=e["files"], paper=e["toks"], computed=got,
                        match=match, present=present, ok=ok, source=e["src"]))
    # coverage of new number occurrences
    occ_rows, unclaimed = [], []
    for f in texnums.FILES:
        occ, _ = texnums.new_occurrences(open(os.path.join(REPO, "docs/archive/pre_review1_tex", f + ".tex")).read(), tex[f])
        for o in occ:
            if not o["sourced"]:
                continue
            tok = o["tok"]
            off = min(60, o["pos"])
            why = structural(tok, o["ctx"][:off], o["ctx"][off + len(tok):])
            key = tok + ("%" if o["pct"] else "")
            ids = [] if why else [e["id"] for e in E if f in e["files"] and key in e["toks"]]
            row = dict(file=f, line=o["line"], tok=tok + ("%" if o["pct"] else ""), ledger=ids, structural=why,
                       ctx=o["ctx"])
            occ_rows.append(row)
            if not ids and not why:
                unclaimed.append(row)
    # acceptance (i): the three round-2 numbers named in the S01 spec, at full precision
    spec_i = {"identity_gap_max": {m: max(r["scalars"]["identity_gap"] for r in jsonl(f"b0/{m}/summary*.jsonl"))
                                   for m in ("llama", "qwen")},
              "history_min": {"%s.%s" % (st, m): min(r["scalars"]["history"] for r in jsonl(f"{st}/{m}/summary*.jsonl"))
                              for st in ("b0", "b1", "b2", "b4_dev2", "b4_test") for m in ("llama", "qwen")},
              "p_out_hat_median_window_mean_1_128": {m: median([r["vec_mean"]["f0.007812.p_out_hat"] for r in rows])
                                                     for m, rows in b2_rows().items()}}
    summary = dict(n_entries=len(E), n_ok=len(E) - bad, n_failed=bad,
                   n_new_sourced_occurrences=len(occ_rows),
                   n_claimed_by_ledger=sum(bool(r["ledger"]) for r in occ_rows),
                   n_structural=sum(bool(r["structural"]) and not r["ledger"] for r in occ_rows),
                   n_unclaimed=len(unclaimed),
                   by_kind=dict(collections.Counter(r["kind"] for r in res)))
    json.dump(dict(summary=summary, spec_i=spec_i, entries=res, occurrences=occ_rows, unclaimed=unclaimed),
              open(a.out, "w"), indent=1, ensure_ascii=False)
    for r in res:
        if not r["ok"]:
            print("FAIL", r["id"], "paper", r["paper"], "computed", r["computed"], "present", r["present"])
    for u in unclaimed:
        print("UNCLAIMED %s:%s %s  ..%s" % (u["file"], u["line"], u["tok"], u["ctx"][30:110]))
    print(json.dumps(summary))
    print(json.dumps(spec_i))
    return 0 if bad == 0 and not unclaimed else 1


if __name__ == "__main__":
    sys.exit(main())
