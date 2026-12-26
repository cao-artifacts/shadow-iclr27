#!/usr/bin/env python3
"""claims_check: headline numbers of the manuscript against results/ (plan steps S67 and S65).

A generalization of code/tools/verify_numbers.py that does not depend on line anchors.  Every check
reads its values from a JSON file under results/ (or from model configs under data/), formats them at
the paper's precision, and then
  (a) OCC   requires every listed occurrence, a (file, quote template) pair whose template is filled
            with the formatted values, to be present in that file (whitespace-insensitive);
  (b) CTX   scans ALL of tex/*.tex with a context regex for the same quantity and requires every
            captured tuple to be one of the allowed tuples, so a stale or divergent copy of a headline
            number anywhere in the paper fails;
  (c) LOGIC asserts a condition on the data that a sentence depends on (e.g. the A2 paired CI of the
            P2 change lies below zero, so no sentence may say P2 gets worse on average).
Exit 0 iff every check passes.  --json writes the full record (values, sources, occurrences).

Usage: python3 code/tools/claims_check.py [--repo DIR] [--json F] [--quiet]
"""
import argparse, glob, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEF_REPO = os.path.abspath(os.path.join(HERE, "..", ".."))


def nl(x, nd):
    """paper decimal without leading zero: .0272, -.0423"""
    s = ("%." + str(nd) + "f") % x
    if s.startswith("0."):
        return s[1:]
    if s.startswith("-0."):
        return "-" + s[2:]
    return s


def pts(x, nd=1):
    return ("%." + str(nd) + "f") % (100 * x)


def pct(x, nd=1):
    return ("%." + str(nd) + "f") % (100 * x)


def lead(x, nd):
    return ("%." + str(nd) + "f") % x


def norm_ws(s):
    return re.sub(r"\s+", " ", s)


def fill(tpl, v):
    """fill {0}, {1}, ... only; LaTeX braces such as \\cref{sec:e2e} or 1{,}824 are left alone"""
    return re.sub(r"\{(\d+)\}", lambda m: v[int(m.group(1))], tpl)


class Ctx:
    def __init__(self, repo, texroot=None):
        self.repo = repo
        self.texroot = texroot or repo
        self._c = {}

    def J(self, rel):
        if rel not in self._c:
            self._c[rel] = json.load(open(os.path.join(self.repo, rel)))
        return self._c[rel]

    def tex(self, rel):
        key = "tex:" + rel
        if key not in self._c:
            raw = open(os.path.join(self.texroot, rel), encoding="utf-8").read()
            lines = [re.sub(r"(?<!\\)%.*$", "", ln) for ln in raw.split("\n")]
            self._c[key] = norm_ws("\n".join(lines))
        return self._c[key]

    def alltex(self):
        return {os.path.relpath(p, self.texroot): self.tex(os.path.relpath(p, self.texroot))
                for p in sorted(glob.glob(os.path.join(self.texroot, "tex", "*.tex")))}


def arm(ctx, model, name):
    f = {"llama": "results/e2e_r2/fd_llama3b_16k/summary.json", "qwen": "results/e2e_r2/fd_qwen8b_16k/summary.json"}[model]
    rows = [r for r in ctx.J(f) if r["arm"] == name]
    assert len(rows) == 1, (model, name)
    return rows[0]


def b4_level(ctx, model, cand):
    rows = [r for r in ctx.J("results/b4_test/aggregate.json")["levels"] if r[0] == model and r[1] == cand]
    assert len(rows) == 1, (model, cand)
    return float(rows[0][2])


def b4_paired(ctx, model, label):
    rows = [r for r in ctx.J("results/b4_test/aggregate.json")["paired"] if r[0] == model and r[1] == label]
    assert len(rows) == 1, (model, label)
    lo, hi = [float(v) for v in rows[0][3].strip("[]").split(",")]
    return float(rows[0][2]), lo, hi


def a2p(ctx, model):
    return ctx.J("results/diag/A2_paired.json")["test"]["pairs"]["global.r1->local_tilted.r8"][model]


def s53(ctx, key):
    return ctx.J("results/round1/S53/numbers.json")["paper"][key]


def s11(ctx, model):
    return ctx.J("results/round1/S11/null_energy_mass.json")["models"][model]["summary"]


CHECKS = []


def check(cid, desc, sources):
    def deco(fn):
        CHECKS.append(dict(id=cid, desc=desc, sources=sources, fn=fn))
        return fn
    return deco


# ---------------------------------------------------------------- end to end (results/e2e_r2)
@check("e2e.gap4", "four-anchor gap to exact, points (fixed_mean_1/4@a4, -diff)",
       "results/e2e_r2/fd_{llama3b,qwen8b}_16k/summary.json arm fixed_mean_1/4@a4 .diff")
def _(c):
    v = [pts(-arm(c, m, "fixed_mean_1/4@a4")["diff"]) for m in ("llama", "qwen")]
    occ = [("tex/abstract.tex", "the mean task score is {0} and {1} points below exact attention"),
           ("tex/intro.tex", "a gap of {0} and {1} points remains"),
           ("tex/conclusion.tex", "the five-task mean score is {0} and {1} points below exact attention"),
           ("tex/e2e.tex", "gap is {0} points on Llama-3.2-3B and {1} points on Qwen3-8B-Base")]
    ctxs = [(r"(\d+\.\d) and (\d+\.\d) points below exact attention", [tuple(v), ("6.2", "14.7")]),
            (r"gap of (\d+\.\d) and (\d+\.\d) points", [tuple(v)])]
    return v, occ, ctxs, []


@check("e2e.ci_low", "lower ends of the 95% intervals of the four-anchor gap, points (-lo)",
       "summary.json arm fixed_mean_1/4@a4 .lo")
def _(c):
    v = [pts(-arm(c, m, "fixed_mean_1/4@a4")["lo"]) for m in ("llama", "qwen")]
    occ = [("tex/abstract.tex", "95\\% intervals reach losses of {0} and {1} points"),
           ("tex/e2e.tex", "$-{0}$ points on Llama-3.2-3B and $-{1}$ points on Qwen3-8B-Base, are one-sided 97.5\\% lower bounds"),
           ("tex/e2e.tex", "margins above {0} and {1} points")]
    ctxs = [(r"reach losses of (\d+\.\d) and (\d+\.\d) points", [tuple(v)])]
    return v, occ, ctxs, []


@check("e2e.gap1", "single-anchor loss at m=N/4, points (fixed_mean_1/4, -diff)",
       "summary.json arm fixed_mean_1/4 .diff")
def _(c):
    v = [pts(-arm(c, m, "fixed_mean_1/4")["diff"]) for m in ("llama", "qwen")]
    occ = [("tex/abstract.tex", "against losses of {0} and {1} points when the first row of each block chooses alone"),
           ("tex/intro.tex", "most of the {0} and {1} points that the block-first row alone loses"),
           ("tex/conclusion.tex", "loses {0} and {1} points (\\cref{sec:e2e})"),
           ("tex/conclusion.tex", "of the {0} and {1} points, so part of the gain"),
           ("tex/e2e.tex", "falls {0} points below the exact reference on Llama-3.2-3B and {1} points on Qwen3-8B-Base")]
    ctxs = [(r"(?:loses|against losses of) (\d+\.\d) and (\d+\.\d) points", [tuple(v)]),
            (r"of the (\d+\.\d) and (\d+\.\d) points", [tuple(v)])]
    return v, occ, ctxs, []


@check("e2e.causal_recovered", "strictly causal four-row selector: points of the single-anchor loss recovered (E5)",
       "results/round1/S51/s51_numbers.json numbers.s33.recovered.short.value (from S33 unit JSONs)")
def _(c):
    x = c.J("results/round1/S51/s51_numbers.json")["numbers"]["s33.recovered.short"]["value"]
    v = ["%.1f" % x[0], "%.1f" % x[1]]
    occ = [("tex/abstract.tex", "recovers {0} and {1} of these points"),
           ("tex/intro.tex", "recovers {0} and {1} of those points"),
           ("tex/conclusion.tex", "recovers {0} and {1} of the 12.3 and 21.2 points"),
           ("tex/e2e.tex", "recovers {0} of the 12.3-point single-anchor loss on Llama-3.2-3B and {1} of the 21.2-point loss")]
    ctxs = [(r"recovers (\d+\.\d) and (\d+\.\d) of", [tuple(v)])]
    return v, occ, ctxs, []


@check("e2e.gap_n8", "four-anchor gap at m=N/8, points (fixed_mean_1/8@a4, -diff)",
       "summary.json arm fixed_mean_1/8@a4 .diff")
def _(c):
    v = [pts(-arm(c, m, "fixed_mean_1/8@a4")["diff"]) for m in ("llama", "qwen")]
    occ = [("tex/conclusion.tex", "the loss grows to {0} and {1} points"),
           ("tex/e2e.tex", "$-{0}$ [$-12.3$, $-0.5$] and $-{1}$ [$-18.9$, $-10.7$] points"),
           ("tex/e2e.tex", "at $N/8$ the total falls {0} and {1} points below exact attention")]
    return v, occ, [], []


@check("e2e.cost", "key-pair cost of the single-anchor and four-anchor arms at m=N/4",
       "summary.json cost_frac of fixed_mean_1/4 and fixed_mean_1/4@a4")
def _(c):
    c1 = [arm(c, m, "fixed_mean_1/4")["cost_frac"] for m in ("llama", "qwen")]
    c4 = [arm(c, m, "fixed_mean_1/4@a4")["cost_frac"] for m in ("llama", "qwen")]
    logic = [("same cost to 3 decimals in both models", nl(c1[0], 3) == nl(c1[1], 3) and nl(c4[0], 3) == nl(c4[1], 3)),
             ("four-anchor cost rounds to 0.39 in both models", lead(c4[0], 2) == lead(c4[1], 2) == "0.39"),
             ("the arms keep m = N/4", arm(c, "llama", "fixed_mean_1/4@a4")["level"] == 0.25 == arm(c, "qwen", "fixed_mean_1/4")["level"])]
    v = [nl(c1[0], 3), nl(c4[0], 3), lead(c4[0], 2)]
    occ = [("tex/abstract.tex", "at {2} of its key pairs"),
           ("tex/conclusion.tex", "($m = N/4$) and a lower key-pair cost ({0} against {1})"),
           ("tex/abstract.tex", "keeping a quarter of the history exactly")]
    return v, occ, [], logic


@check("e2e.relq", "question-row relative error, one against four anchor rows at m=N/4",
       "summary.json rel_q of fixed_mean_1/4 and fixed_mean_1/4@a4")
def _(c):
    v = [lead(arm(c, m, a)["rel_q"], 3) for m in ("llama", "qwen") for a in ("fixed_mean_1/4", "fixed_mean_1/4@a4")]
    occ = [("tex/e2e.tex", "drops from {0} to {1} on Llama and from {2} to {3} on Qwen")]
    return v, occ, [], []


@check("e2e.verify_rel", "fp32 dense path against the bf16 SDPA reference (last full block, both gated arms)",
       "results/paper_numbers.json e2e_r2_verify_rel (S08)")
def _(c):
    d = c.J("results/paper_numbers.json")["e2e_r2_verify_rel"]
    lo, hi = d["min"], d["max"]
    logic_ = None
    v = ["%.4f" % lo, "%.4f" % hi]
    occ = [("tex/setup.tex", "relative Frobenius norm of ${0}$ to ${1}$")]
    return v, occ, [], []


# ---------------------------------------------------------------- operator level (b4_test, A2)
@check("op.p2_diag", "local r=8 P2 and exact-exponential diagnostic, test means",
       "results/b4_test/aggregate.json levels local.r8.p2 / local.r8.exactexp (= diag/A2 main_table_test)")
def _(c):
    v = [nl(b4_level(c, m, k), 4) for k in ("local.r8.p2", "local.r8.exactexp") for m in ("llama", "qwen")]
    occ = [("tex/paradox.tex", "local $r=8$ $P_2$ gives ${0}$ and ${1}$ against ${2}$ and ${3}$ for the diagnostic"),
           ("tex/paradox.tex", "from $.0806$ to ${0}$ on Llama and from $.0810$ to ${1}$ on Qwen, while the diagnostic falls from $.0701$ to ${2}$ and from $.0749$ to ${3}$"),
           ("tex/paradox.tex", "moves the mean error from ${0}$ to $.0469$ on Llama and from ${1}$ to $.0488$ on Qwen, against ${2}$ and ${3}$ for the diagnostic"),
           ("tex/gated.tex", "against ${0}$ and ${1}$ for the few-direction $P_2$ summary"),
           ("tex/mechanism.tex", "${0}$ and ${1}$ for the same $P_2$ summary on every key"),
           ("tex/mechanism.tex", "close to the ${2}$ and ${3}$ attained by the basis computed from the full history")]
    return v, occ, [], []


@check("op.a2_means", "P2 and diagnostic at global r=1 (A2, test)", "results/diag/A2_paired.json test.pairs[global.r1->local_tilted.r8].<m>.with_anchor.mean_{P2,diag}_before")
def _(c):
    v = [nl(a2p(c, m)["with_anchor"]["mean_P2_before"]["estimate"], 4) for m in ("llama", "qwen")] + \
        [nl(a2p(c, m)["with_anchor"]["mean_diag_before"]["estimate"], 4) for m in ("llama", "qwen")]
    occ = [("tex/paradox.tex", "falls from ${0}$ to $.0695$ on Llama and from ${1}$ to $.0653$ on Qwen, while the diagnostic falls from ${2}$ to $.0205$ and from ${3}$ to $.0268$")]
    return v, occ, [], []


@check("op.a2_paired", "same-row paired change global r=1 -> local r=8 (P2 and diagnostic decreases, CI, rho, row shares)",
       "results/diag/A2_paired.json test.pairs[global.r1->local_tilted.r8].<m>: with_anchor.mean_dE_P2 (+ci95), "
       "with_anchor.mean_dE_diag, spearman_rows_1_31.pooled, row_fractions_rows_1_31.{p_diag_falls_P2_rises, "
       "p_prime_diag_falls_gt_.01_P2_rises_gt_.01} (S69)")
def _(c):
    L, Q = a2p(c, "llama"), a2p(c, "qwen")
    v = []
    for m in (L, Q):
        e = m["with_anchor"]["mean_dE_P2"]
        v += [nl(-e["estimate"], 4), nl(-e["ci95"][1], 4), nl(-e["ci95"][0], 4)]
    v += [nl(-L["with_anchor"]["mean_dE_diag"]["estimate"], 4), nl(-Q["with_anchor"]["mean_dE_diag"]["estimate"], 4)]
    v += ["%.2f" % L["spearman_rows_1_31"]["pooled"], "%.2f" % Q["spearman_rows_1_31"]["pooled"]]
    v = [x if not x.startswith("0.") else x[1:] for x in v]
    rf = lambda m, k: pct(m["row_fractions_rows_1_31"][k]["estimate"])
    v += [rf(L, "p_diag_falls_P2_rises"), rf(Q, "p_diag_falls_P2_rises"),
          rf(L, "p_prime_diag_falls_gt_.01_P2_rises_gt_.01"), rf(Q, "p_prime_diag_falls_gt_.01_P2_rises_gt_.01")]
    occ = [("tex/paradox.tex", "lowers the error of $P_2$ by ${0}$ [${1}$, ${2}$] on Llama and ${3}$ [${4}$, ${5}$] on Qwen, against ${6}$ and ${7}$ for the diagnostic"),
           ("tex/paradox.tex", "($\\rho = {8}$ and ${9}$)"),
           ("tex/paradox.tex", "on ${10}\\%$ and ${11}\\%$ of the rows after the first of each block the diagnostic error falls while the error of $P_2$ rises, and on ${12}\\%$ and ${13}\\%$ both change by more than $.01$")]
    logic = [("mean_dE_P2 CI entirely below 0 in both models (branch A): no sentence may say P2 worsens on average",
              L["with_anchor"]["mean_dE_P2"]["ci95"][1] < 0 and Q["with_anchor"]["mean_dE_P2"]["ci95"][1] < 0
              and c.J("results/diag/A2_paired.json")["branch"]["branch"] == "A")]
    ctxs = [(r"better directions make the (?:operator|summary) worse(?! on average\. On the same rows)", [])]
    return v, occ, ctxs, logic


@check("op.gate", "anchor gate at m=N/128 with the zero-order remainder, and its paired difference to local r=8 P2",
       "b4_test levels gate.anchor_mass.f0.007812.anchor_only; paired '1/128 门控+摘要 vs 主战役 local r8 P₂'")
def _(c):
    g = [nl(b4_level(c, m, "gate.anchor_mass.f0.007812.anchor_only"), 4) for m in ("llama", "qwen")]
    p = [b4_paired(c, m, "1/128 门控+摘要 vs 主战役 local r8 P₂") for m in ("llama", "qwen")]
    v = g + [nl(p[0][0], 4), nl(p[0][1], 4), nl(p[0][2], 4), nl(p[1][0], 4), nl(p[1][1], 4), nl(p[1][2], 4)]
    occ = [("tex/gated.tex", "reaches ${0}$ on Llama and ${1}$ on Qwen, against"),
           ("tex/gated.tex", "The paired difference is ${2}$ $[{3},{4}]$ and ${5}$ $[{6},{7}]$"),
           ("tex/mechanism.tex", "against ${0}$ and ${1}$ for the rank-one remainder")]
    return v, occ, [], []


@check("op.remainder_variants", "P2 remainder and exact-exponential remainder on r=8 outside the m=N/128 exact set",
       "b4_test levels gate.anchor_mass.f0.007812.{local8_p2, local8_exactexp}")
def _(c):
    v = [nl(b4_level(c, m, "gate.anchor_mass.f0.007812." + k), 4) for k in ("local8_p2", "local8_exactexp") for m in ("llama", "qwen")]
    occ = [("tex/paradox.tex", "the same $P_2$ gives ${0}$ and ${1}$, against ${2}$ and ${3}$ for an exact-exponential remainder"),
           ("tex/mechanism.tex", "reaches ${0}$ and ${1}$ on the test split"),
           ("tex/gated.tex", "gives ${2}$ and ${3}$ on the test split")]
    return v, occ, [], []


@check("op.restricted", "restricted basis (top 1/128 keys) diagnostic error and paired difference to the full-history basis",
       "b4_test levels local.r8.exactexp.restricted_f128; results/round1/S22 via S38 claims (sec51.err_change)")
def _(c):
    v = [nl(b4_level(c, m, "local.r8.exactexp.restricted_f128"), 4) for m in ("llama", "qwen")]
    occ = [("tex/mechanism.tex", "diagnostic errors of ${0}$ on Llama and ${1}$ on Qwen")]
    return v, occ, [], []


@check("mech.energy_mass", "energy share and mass share of the top 1/128 keys (development medians, fixed heads) and the intro roundings",
       "results/round1/S11/null_energy_mass.json models.<m>.summary['1/128'].{median_E, median_M}")
def _(c):
    E = [s11(c, m)["1/128"]["median_E"] for m in ("llama", "qwen")]
    M = [s11(c, m)["1/128"]["median_M"] for m in ("llama", "qwen")]
    v = ["%d" % round(100 * x) for x in E + M]
    occ = [("tex/mechanism.tex", "Its median over development windows is ${0}\\%$ (Llama) and ${1}\\%$ (Qwen) for the top $1/128$ keys"),
           ("tex/mechanism.tex", "carry a median ${2}\\%$ (Llama) and ${3}\\%$ (Qwen) of $p_a$"),
           ("tex/mechanism.tex", "but only ${0}\\%$ and ${1}\\%$ of the energy"),
           ("tex/mechanism.tex", "${2}\\%$ (Llama) and ${3}\\%$ (Qwen) at $1/128$"),
           ("tex/intro.tex", "these keys carry about 90\\% of the anchor mass and about 70\\% of the energy")]
    logic = [("'about 90%' covers both mass medians (within 5 points)", all(abs(100 * x - 90) <= 5 for x in M)),
             ("'about 70%' covers both energy medians (within 5 points)", all(abs(100 * x - 70) <= 5 for x in E)),
             ("energy share below mass share in both models", all(e < m for e, m in zip(E, M)))]
    return v, occ, [], logic


@check("mech.covar", "Spearman between the diagnostic error and the gate error at m=N/64 over test windows",
       "results/b4_test/aggregate.json mechanism[<m>][1] (fixed heads); results/round1/S53/numbers.json paper.rho_w (all heads)")
def _(c):
    mech = {r[0]: r for r in c.J("results/b4_test/aggregate.json")["mechanism"]}
    fx = [mech["llama"][1].replace("0.", ".", 1), mech["qwen"][1].replace("0.", ".", 1)]
    al = s53(c, "rho_w")
    logic = [("S53 fixed-head copy equals b4_test", s53(c, "rho_w_fixed") == fx)]
    v = fx + al
    occ = [("tex/mechanism.tex", "reaches ${0}$ on Llama and ${1}$ on Qwen"),
           ("tex/mechanism.tex", "is ${2}$ and ${3}$, against ${0}$ and ${1}$ for the fixed heads")]
    return v, occ, [], logic


@check("mech.allhead", "all-head shares: restricted basis within .003 / beats global (pooled and per model), energy and mass medians",
       "results/round1/S53/numbers.json paper.{A_pool,B_pool,A_all,B_all,E_p50,M_p50}")
def _(c):
    A, B, E, M = s53(c, "A_all"), s53(c, "B_all"), s53(c, "E_p50"), s53(c, "M_p50")
    v = [s53(c, "A_pool"), s53(c, "B_pool")] + A + B + E + M
    v = [x.replace("\\%", "") for x in v]
    occ = [("tex/conclusion.tex", "stays within $.003$ of the full-history basis in ${0}\\%$ of them and beats the global basis in ${1}\\%$"),
           ("tex/mechanism.tex", "stays within $.003$ of the full-history basis in ${2}\\%$ (Llama) and ${3}\\%$ (Qwen) of pairs"),
           ("tex/mechanism.tex", "beats the global basis in ${4}\\%$ and ${5}\\%$"),
           ("tex/mechanism.tex", "is ${6}\\%$ and ${7}\\%$, with ${8}\\%$ and ${9}\\%$ of the anchor mass")]
    return v, occ, [], []


@check("setup.heads", "head-layer counts: 2 fixed query heads x 64 layers = 128, of 28x24 + 36x32 = 1,824 (7%)",
       "data/structure_campaign_20260910/models/*.json (num_hidden_layers, num_attention_heads)")
def _(c):
    tot, lay = 0, 0
    for p in sorted(glob.glob(os.path.join(c.repo, "data/structure_campaign_20260910/models/*.json"))):
        d = json.load(open(p))
        cfg = d.get("config", d)
        nlay = cfg.get("num_hidden_layers") or cfg.get("n_layers")
        nh = cfg.get("num_attention_heads") or cfg.get("n_heads")
        tot += nlay * nh
        lay += nlay
    v = ["{:,}".format(tot).replace(",", "{,}"), str(2 * lay), "%d" % round(100.0 * 2 * lay / tot)]
    occ = [("tex/setup.tex", "These {1} head-layer pairs are {2}\\% of the {0} in the two models"),
           ("tex/abstract.tex", "In most of the {0} attention heads of the two models"),
           ("tex/abstract.tex", "Across two models, {1} attention heads"),
           ("tex/intro.tex", "Across two open models, {1} attention heads")]
    ctxs = [(r"(\d{1,2}\{,\}\d{3}) (?:attention|query) heads", [(v[0],)])]
    return v, occ, ctxs, []


@check("para.sign_split", "sign split of the P2-diagnostic gap (share closed by restoring e^t on t<0 / t>=0)",
       "results/round1/S40/s40_numbers.json numbers.ss.p2.<m>.{g_neg,g_pos} (from S21 aggregate sign_split.p2.with_anchor_rows)")
def _(c):
    d = c.J("results/round1/S40/s40_numbers.json")["numbers"]
    g = lambda m, k: nl(d["ss.p2.%s.%s" % (m, k)]["value"], 2)
    v = [g("llama", "g_neg"), g("qwen", "g_neg"), g("llama", "g_pos"), g("qwen", "g_pos")]
    occ = [("tex/paradox.tex", "closes ${0}$ of the gap between $P_2$ and the diagnostic on Llama and ${1}$ on Qwen, and on positive interactions alone ${2}$ and ${3}$")]
    logic = [("the larger departure differs between the models ('depends on the model')",
              (d["ss.p2.llama.g_neg"]["value"] > d["ss.p2.llama.g_pos"]["value"]) != (d["ss.p2.qwen.g_neg"]["value"] > d["ss.p2.qwen.g_pos"]["value"]))]
    return v, occ, [], logic


@check("mech.partial", "S41 partial rank correlation of the two errors (C+D+L), without the Vmax divisor, and the reference pairs",
       "results/round1/S41/b7_covariation/aggregate.json models.<m>.window['main|combined'|'norm:raw|combined'|'ref:*|none'], decision.branch")
def _(c):
    d = c.J("results/round1/S41/b7_covariation/aggregate.json")
    w = {m: d["models"][m]["window"] for m in ("llama", "qwen")}
    comb = [w[m]["main|combined"]["estimate"] for m in ("llama", "qwen")]
    raw = [w[m]["norm:raw|combined"]["estimate"] for m in ("llama", "qwen")]
    refs = [w[m][k]["estimate"] for m in ("llama", "qwen") for k in w[m] if k.startswith("ref:") and k.endswith("|none")]
    v = [nl(comb[0], 3), nl(comb[1], 3), nl(raw[0], 3), nl(raw[1], 3), nl(min(refs), 3), nl(max(refs), 3), nl(sum(comb) / 2, 2)]
    occ = [("tex/mechanism.tex", "leaves a partial rank correlation of ${0}$ on Llama and ${1}$ on Qwen, and measuring both errors without the shared $\\max_j \\lVert v_j \\rVert$ divisor gives ${2}$ and ${3}$, whereas other pairs of errors on the same windows correlate at only ${4}$ to ${5}$"),
           ("tex/appendix.tex", "leaves a partial rank correlation of ${6}$ in both models")]
    logic = [("preregistered branch is C", d["decision"]["branch"] == "C"),
             ("'.81 in both models' holds for each model at two decimals", nl(comb[0], 2) == nl(comb[1], 2) == v[6])]
    return v, occ, [], logic


def run(repo, quiet=False, texroot=None):
    ctx = Ctx(repo, texroot)
    alltex = ctx.alltex()
    out = []
    nfail = 0
    for ch in CHECKS:
        rec = dict(id=ch["id"], desc=ch["desc"], sources=ch["sources"], occ=[], ctx=[], logic=[], status="PASS")
        try:
            v, occ, ctxs, logic = ch["fn"](ctx)
        except Exception as e:  # a missing key or file is a failure, not a crash
            rec.update(status="FAIL", error="%s: %s" % (type(e).__name__, e))
            out.append(rec); nfail += 1
            continue
        if v is None:
            rec.update(status="SKIP", note="helper only")
            out.append(rec)
            continue
        rec["values"] = v
        for f, tpl in occ:
            s = norm_ws(fill(tpl, v))
            ok = s in ctx.tex(f)
            rec["occ"].append(dict(file=f, text=s, found=ok))
            if not ok:
                rec["status"] = "FAIL"
        for rx, allowed in ctxs:
            for f, t in alltex.items():
                for m in re.finditer(rx, t):
                    tup = tuple(m.groups())
                    ok = tup in [tuple(a) for a in allowed]
                    rec["ctx"].append(dict(file=f, regex=rx, captured=tup, ok=ok))
                    if not ok:
                        rec["status"] = "FAIL"
        for name, ok in logic:
            rec["logic"].append(dict(cond=name, ok=bool(ok)))
            if not ok:
                rec["status"] = "FAIL"
        if rec["status"] == "FAIL":
            nfail += 1
        out.append(rec)
    if not quiet:
        for r in out:
            print("%-4s %-22s %s" % (r["status"], r["id"], r.get("error", "")))
            for o in r["occ"]:
                if not o["found"]:
                    print("      missing in %s: %s" % (o["file"], o["text"]))
            for x in r["ctx"]:
                if not x["ok"]:
                    print("      divergent copy in %s: %s -> %s" % (x["file"], x["regex"], x["captured"]))
            for x in r["logic"]:
                if not x["ok"]:
                    print("      logic failed: %s" % x["cond"])
        print("claims_check: %d checks, %d FAIL" % (sum(r["status"] != "SKIP" for r in out), nfail))
    return out, nfail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=DEF_REPO)
    ap.add_argument("--tex-root", default=None, help="read main.tex and tex/ from here (default: --repo)")
    ap.add_argument("--json", default=None)
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    out, nfail = run(a.repo, a.quiet, a.tex_root)
    if a.json:
        json.dump(dict(n_checks=sum(r["status"] != "SKIP" for r in out), n_fail=nfail, checks=out), open(a.json, "w"), indent=1, ensure_ascii=False)
    sys.exit(1 if nfail else 0)


if __name__ == "__main__":
    main()
