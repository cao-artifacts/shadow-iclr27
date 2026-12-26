"""Independent check: paper numbers (tex) vs JSON under results/.

Each check reads the value straight from the JSON and formats it at the paper's precision.
Run from the repository root. Prints PASS/FAIL per item and a tally.

This is the audit of the AS-FOUND manuscript (2026-09-13): the quoted paper values and the
tex line anchors refer to that version, archived in
docs/archive/claude_private_paper/tex_as_found/ (the default TEX_DIR). Expected tally there:
63 checks, 50 PASS / 13 FAIL (the 13 real errors listed in docs/planning/audit/).
The current tex/ was revised on 2026-09-24 (docs/provenance/modifications.md), so the line
anchors no longer apply to it.   Usage: python3 code/tools/verify_numbers.py [TEX_DIR]
"""
import json, re, sys

R = "results/"
J = lambda p: json.load(open(R + p))
a2 = J("diag/A2_decomposition.json")
b0 = J("b0/aggregate.json"); b0p = J("b0/aggregate_partial.json")
b1 = J("b1/aggregate.json"); b2 = J("b2/aggregate.json"); b4 = J("b4_test/aggregate.json")
e2e = {"llama": J("e2e_r2/fd_llama3b_16k/summary.json"), "qwen": J("e2e_r2/fd_qwen8b_16k/summary.json")}
TEX_DIR = sys.argv[1] if len(sys.argv) > 1 else "docs/archive/claude_private_paper/tex_as_found"
TEX = {f: open("%s/%s.tex" % (TEX_DIR, f)).read().split("\n") for f in
       ["abstract", "intro", "setup", "paradox", "mechanism", "gated", "e2e", "appendix", "conclusion"]}

def row(table, *key):
    rs = [r for r in table if tuple(r[:len(key)]) == key]
    assert len(rs) == 1, (key, len(rs))
    return rs[0]

def num(s):  # "0.0288/0.73" -> 0.0288 ; "[0.1,0.2]" handled elsewhere
    return float(str(s).split("/")[0])

def f(x, nd):  # paper style: .0272 (drop leading 0), keep sign
    s = ("%." + str(nd) + "f") % x
    return s.replace("0.", ".", 1) if abs(x) < 1 else s

def pct(x, nd=1):
    return ("%." + str(nd) + "f") % (100 * x)

def ci(s):
    lo, hi = [float(v) for v in s.strip("[]").split(",")]
    return lo, hi

res = []
def check(cid, loc, paper, got, source):
    # also confirm the paper string occurs on the cited tex line(s)
    fn, lines = loc.split(":")
    a, b = (lines.split("-") + [lines])[:2]
    txt = " ".join(TEX[fn][int(a) - 1:int(b)])
    present = all(tok in txt for tok in paper.split(" | "))
    ok = (paper == got) and present
    res.append((cid, ok, loc, paper, got, source, present))

# ---------------- paradox: A2 (test) ----------------
t = a2["main_table_test"]
check("P1", "paradox:30", "1.15", "%.2f" % (100 * t["both.local_tilted.r8"]["exact_exp_median"]), "diag/A2 main_table_test both.local_tilted.r8 exact_exp_median")
check("P2", "paradox:31", "78.0", pct(t["both.local_tilted.r8"]["exact_exp_frac_le_0.03"]), "… exact_exp_frac_le_0.03")
check("P3", "paradox:31", "2.66 | 56.4", "%.2f | %s" % (100 * t["both.global.r8"]["exact_exp_median"], pct(t["both.global.r8"]["exact_exp_frac_le_0.03"])), "both.global.r8 exact_exp_*")
check("P4", "paradox:32", "6.11 | 29.5", "%.2f | %s" % (100 * t["both.random.r8"]["exact_exp_median"], pct(t["both.random.r8"]["exact_exp_frac_le_0.03"])), "both.random.r8 exact_exp_*")
check("P5", "paradox:34-35", "4.06 | 41.0", "%.2f | %s" % (100 * t["both.local_tilted.r8"]["actual_median"], pct(t["both.local_tilted.r8"]["actual_frac_le_0.03"])), "both.local_tilted.r8 actual_*")
check("P6", "paradox:35", "4.48 | 37.5", "%.2f | %s" % (100 * t["both.global.r8"]["actual_median"], pct(t["both.global.r8"]["actual_frac_le_0.03"])), "both.global.r8 actual_*")
d = a2["direction_ok_poly_kills_test"]
check("P7", "paradox:38", "41.0 | 34.4", "%s | %s" % (pct(d["llama.local_tilted.r8"]["frac_dir_ok_poly_kills"]), pct(d["qwen.local_tilted.r8"]["frac_dir_ok_poly_kills"])), "direction_ok_poly_kills_test {llama,qwen}.local_tilted.r8")
ac = d["all_candidates"]
check("P8", "paradox:39", "6.6 | 41.0", "%s | %s" % (pct(ac["llama.global.r1"]["frac_dir_ok_poly_kills"]), pct(ac["llama.local_tilted.r8"]["frac_dir_ok_poly_kills"])), "all_candidates llama.global.r1 / llama.local_tilted.r8 (Llama only)")
cr = a2["candidate_residual_medians_test"]
check("P9", "paradox:54-55", "2.7 | 5.7", "%.1f | %.1f" % (cr["both.local_tilted.r1"]["trunc_abs_max_median"], cr["both.local_tilted.r8"]["trunc_abs_max_median"]), "candidate_residual_medians_test both.local_tilted.r{1,8} trunc_abs_max_median")
# ---------------- paradox: b0 dev, partial vs final ----------------
def dt(tab, m, basis, r, impl): return num(row(tab, m, basis, r, impl)[4])
for src, tab in (("FINAL b0/aggregate.json", b0["direction_table"]), ("STALE b0/aggregate_partial.json", b0p["direction_table"])):
    check("P10" + ("f" if "FINAL" in src else "p"), "paradox:48-49", ".0751 | .0510 | .0626 | .0463",
          " | ".join(f(dt(tab, m, "local", 8, i), 4) for m, i in (("llama", "p2"), ("llama", "p4"), ("qwen", "p2"), ("qwen", "p4"))), src + " direction_table local r8 p2/p4 mean")
    check("P11" + ("f" if "FINAL" in src else "p"), "paradox:49", ".0202 | .0244",
          " | ".join(f(dt(tab, m, "local", 8, "exactexp"), 4) for m in ("llama", "qwen")), src + " local r8 exactexp mean")
    check("P12" + ("f" if "FINAL" in src else "p"), "paradox:50", ".0141 | .0168",
          " | ".join(f(dt(tab, m, "local", 16, "exactexp"), 4) for m in ("llama", "qwen")), src + " local r16 exactexp mean")
# ---------------- mechanism ----------------
lv = b4["levels"]; pr = b4["paired"]; mech = b4["mechanism"]
L = lambda m, c: row(lv, m, c)
check("M1", "mechanism:33", ".0223 | .0289", " | ".join(L(m, "local.r8.exactexp.restricted_f128")[2].replace("0.", ".", 1) for m in ("llama", "qwen")), "b4_test levels local.r8.exactexp.restricted_f128")
check("M2", "mechanism:34", ".0205 | .0268", " | ".join(L(m, "local.r8.exactexp")[2].replace("0.", ".", 1) for m in ("llama", "qwen")), "b4_test levels local.r8.exactexp")
P = lambda m, k: row(pr, m, k)
def pd(m, k):
    r = P(m, k); lo, hi = ci(r[3]); e = float(r[2])
    sg = lambda x: ("+" if x >= 0 else "-") + f(abs(x), 4)
    return "%s $[%s,%s]" % (sg(e), sg(lo), sg(hi))
k1 = "受限基 vs 全历史 local 基（精确指数）"; k2 = "受限基 vs global 基（精确指数）"
got = pd("llama", k1)
check("M3", "mechanism:35", "+.0017 | +.0014,+.0020", "%s | %s" % (got.split(" ")[0], got.split("[")[1][:-1]), "b4_test paired llama '%s'" % k1)
got = pd("qwen", k1)
check("M4", "mechanism:35", "+.0021 | +.0018,+.0024", "%s | %s" % (got.split(" ")[0], got.split("[")[1][:-1]), "b4_test paired qwen '%s'" % k1)
check("M5", "mechanism:36", ".0430 | .0487", " | ".join(L(m, "global.r8.exactexp")[2].replace("0.", ".", 1) for m in ("llama", "qwen")), "b4_test levels global.r8.exactexp")
got = pd("llama", k2)
check("M6", "mechanism:36-37", "-.0208 | -.0233,-.0184", "%s | %s" % (got.split(" ")[0], got.split("[")[1][:-1]), "b4_test paired llama '%s'" % k2)
got = pd("qwen", k2)
check("M7", "mechanism:37", "-.0198 | -.0221,-.0177", "%s | %s" % (got.split(" ")[0], got.split("[")[1][:-1]), "b4_test paired qwen '%s'" % k2)
rb = {r[0]: r for r in b2["restricted_basis"]}
check("M8", "mechanism:39-40", "70 | 72 | 89 | 92", " | ".join("%d" % round(100 * float(rb[m][c])) for c, m in ((7, "llama"), (7, "qwen"), (9, "llama"), (9, "qwen"))), "b2 restricted_basis cols E1/128, E1/16 (raw .699/.723/.886/.920)")
mm = {r[0]: r for r in mech}
check("M9", "mechanism:53", ".895 | .861", "%s | %s" % (mm["llama"][1][1:], mm["qwen"][1][1:]), "b4_test mechanism col l8~gate")
check("M10", "mechanism:55", ".637 | .394 | .620 | .450", "%s | %s | %s | %s" % (mm["llama"][2][1:], mm["qwen"][2][1:], mm["llama"][3][1:], mm["qwen"][3][1:]), "b4_test mechanism cols ESS~l8, ESS~gate")
ly = lambda m, l: row(b0["layer_table"], m, l)
r2 = ly("llama", 2); r12 = ly("llama", 12)
check("M11", "mechanism:59-60", "1.2 | .0030 | .0020 | 19.7 | .0642 | .0895", " | ".join([r2[6], r2[2][1:], r2[4][1:], r12[6], r12[2][1:], r12[4][1:]]), "b0 layer_table llama L2/L12 (ESS, loc8 exact, gate1/64+anchor)")
dec = lambda m, Lb: row(b1["decay_table"], m, Lb, "first")[3:7]
check("M12", "mechanism:71-73", ".0201 | .0252 | .0300 | .0289 | .0245 | .0297 | .0301 | .0285 | .0263 | .0245 | .0213 | .0207 | .0292 | .0249 | .0212 | .0210",
      " | ".join(v[1:] for m, Lb in (("llama", 32), ("qwen", 32), ("llama", 256), ("qwen", 256)) for v in dec(m, Lb)), "b1 decay_table first L32/L256 Q1-Q4")
ov = lambda m, Lb: float(row(b1["overlap_table"], m, Lb, "first")[4])
check("M13", "mechanism:77-78", ".40 | .22 | .45 | .29", " | ".join(f(ov(m, Lb), 2) for m in ("llama", "qwen") for Lb in (32, 256)), "b1 overlap_table first col 1/128 (raw .402/.224/.449/.287)")
la = lambda m, anc: num(row(b1["length_anchor_table"], m, 32, anc, "anchor_only")[5])
check("M14", "mechanism:82-83", ".0296 | .0310 | .0342 | .0380", " | ".join(f(la(m, a), 4) for m in ("llama", "qwen") for a in ("first", "prev")), "b1 length_anchor_table L32 {first,prev} anchor_only col 1/128")
rs = lambda m: row(b2["remainder_split"], m, "1/128")
check("M15", "mechanism:109-112", ".0393 | .0465 | .0288 | .0352 | .0256 | .0298 | .0252 | .0316",
      " | ".join(rs(m)[c][1:] for c in (2, 3, 4, 5) for m in ("llama", "qwen")), "b2 remainder_split 1/128 cols drop/anchor_only/true-mass/true-mean")
gt = lambda m, approx: row(b0["gate_table"], m, "anchor_mass", approx)
check("M16", "mechanism:114", ".0174 | .0215", " | ".join(f(num(gt(m, "local8_exactexp")[3]), 4) for m in ("llama", "qwen")), "b0 gate_table anchor_mass local8_exactexp 1/128")
check("M17", "mechanism:115-116", ".037 | .097 | .206", " | ".join([rs("llama")[7][1:], rs("llama")[6][1:], rs("qwen")[6][1:]]), "b2 remainder_split p_out hat / p_out true")
check("M18", "mechanism:124-126", ".660 | .445 | .868 | .720 | .480 | .707", " | ".join(mm[m][c][1:] for c in (7, 8) for m in ("llama", "qwen")) + " | " + " | ".join(mm[m][4][1:] for m in ("llama", "qwen")), "b4_test mechanism cols t128, t+at128, g128")
# ---------------- gated ----------------
def lvp(m, c): return L(m, c)[2].replace("0.", ".", 1)
for cid, ln, c, vals in (("G1", "66", "anchor_only.r0", ".0903 | .0899"), ("G2", "67", "local.r8.p2", ".0695 | .0653"),
                         ("G3", "68", "local.r8.exactexp", ".0205 | .0268"), ("G4", "70", "gate.anchor_mass.f0.007812.drop", ".0377 | .0450"),
                         ("G5", "71", "gate.anchor_mass.f0.007812.anchor_only", ".0272 | .0338"), ("G6", "72", "gate.anchor_mass.f0.007812.local8_exactexp", ".0172 | .0216"),
                         ("G7", "73", "gate.anchor_mass.f0.062500.anchor_only", ".0175 | .0192"), ("G8", "75", "gate.query_own_topk.f0.007812.drop", ".0239 | .0254")):
    check(cid, "gated:" + ln, vals, "%s | %s" % (lvp("llama", c), lvp("qwen", c)), "b4_test levels " + c)
kP = "1/128 门控+摘要 vs 主战役 local r8 P₂"
g = [pd(m, kP) for m in ("llama", "qwen")]
check("G9", "gated:25", " | ".join(x.split(" ")[0] + " | " + x.split("[")[1][:-1] for x in g).replace("$", ""),
      " | ".join(x.split(" ")[0] + " | " + x.split("[")[1][:-1] for x in g).replace("$", ""), "b4_test paired '%s'" % kP)
res[-1] = res[-1][:3] + ("-.0423 | -.0448,-.0402 | -.0315 | -.0333,-.0296",) + res[-1][4:]
res[-1] = (res[-1][0], res[-1][4] == res[-1][3], *res[-1][2:])
le = lambda m, c: pct(float(L(m, c)[4]))
check("G10", "gated:26-27", "41.2 | 75.1 | 40.9 | 67.8 | 84.5 | 82.8",
      " | ".join([le("llama", "local.r8.p2"), le("llama", "gate.anchor_mass.f0.007812.anchor_only"), le("qwen", "local.r8.p2"),
                  le("qwen", "gate.anchor_mass.f0.007812.anchor_only"), le("llama", "gate.anchor_mass.f0.062500.anchor_only"), le("qwen", "gate.anchor_mass.f0.062500.anchor_only")]),
      "b4_test levels le3% column")
g = [pd(m, "1/128：零阶摘要 vs 丢弃") for m in ("llama", "qwen")] + [P(m, "1/16：零阶摘要 vs 丢弃")[2] for m in ("llama", "qwen")]
check("G11", "gated:34-35", "-.0105 | -.0110,-.0100 | -.0112 | -.0115,-.0109 | -.0048 | -.0038",
      " | ".join(x.split(" ")[0] + " | " + x.split("[")[1][:-1] for x in g[:2]).replace("$", "") + " | " + " | ".join(x.replace("0.", ".", 1) for x in g[2:]),
      "b4_test paired '1/128：零阶摘要 vs 丢弃', '1/16：零阶摘要 vs 丢弃'")
bp = lambda m, fs: row(b4["budget_predictor"], m, fs)[2][1:]
check("G12", "gated:46-48", ".724 | .684 | .398 | .349 | .340 | .334", " | ".join(bp(m, fs) for fs in ("all_cheap", "tail_only", "ess_only") for m in ("llama", "qwen")), "b4_test budget_predictor R2 all_cheap/tail_only/ess_only")
# ---------------- e2e ----------------
arm = lambda m, a: [r for r in e2e[m] if r["arm"] == a][0]
E, A1, A4 = "exact", "fixed_mean_1/4", "fixed_mean_1/4@a4"
check("E1", "e2e:21", ".476 | .576", "%s | %s" % (f(arm("llama", E)["total"], 3), f(arm("qwen", E)["total"], 3)), "summary.json arm=exact total")
def erow(m, a):
    r = arm(m, a)
    s = lambda x: ("+" if x >= 0 else "-") + f(abs(x), 3)
    return "%s | %s | %s,%s | %s | %s" % (f(r["total"], 3), s(r["diff"]).replace("+", "", 0), s(r["lo"]), s(r["hi"]), f(r["cost_frac"], 3), f(r["rel_q"], 3))
check("E2", "e2e:22-23", ".353 | -.123 | -.180,-.068 | .300 | .139 | .364 | -.212 | -.255,-.166 | .300 | .149", erow("llama", A1) + " | " + erow("qwen", A1), "summary.json arm=fixed_mean_1/4 total/diff/lo/hi/cost_frac/rel_q")
res[-1] = (res[-1][0], res[-1][3] == res[-1][4], *res[-1][2:])  # tex uses $-$ markup; compare values only
check("E3", "e2e:24-25", ".458 | -.018 | -.056,+.020 | .393 | .059 | .546 | -.030 | -.064,+.003 | .393 | .045", erow("llama", A4) + " | " + erow("qwen", A4), "summary.json arm=fixed_mean_1/4@a4")
res[-1] = (res[-1][0], res[-1][3] == res[-1][4], *res[-1][2:])
pt = lambda m, a, k: arm(m, a)["per_task"][k]
check("E4", "e2e:55-57", "0.950 | 0.850 | 0.975 | 1.000 | 0.625 | 0.975 | 0.650 | 0.975 | 0.395 | 0.415 | 0.416 | 0.448 | 0.295 | 0.439 | 0.314 | 0.458",
      " | ".join("%.3f" % pt(m, a, k) for k in ("niah", "fwe", "lb_hotpotqa", "lb_2wikimqa") for a in (A4, E) for m in ("llama", "qwen")), "summary.json per_task (4 anchors vs exact)")
q = [arm(m, a)["rel_q"] for m in ("llama", "qwen") for a in (A1, A4)]
check("E5", "e2e:61", "2.4 to 3.3", "%.1f to %.1f" % (q[0] / q[1], q[2] / q[3]), "rel_q ratio 1-anchor/4-anchor from unrounded summary.json values")
check("E6", "e2e:61-62", "0.088 | 0.056 | 0.076 | 0.047", " | ".join("%.3f" % arm(m, a)["rel_all"] for m in ("llama", "qwen") for a in (A1, A4)), "summary.json rel_all")
check("E7", "e2e:48-49", "1.8 | 3.0", "%.1f | %.1f" % (-100 * arm("llama", A4)["diff"], -100 * arm("qwen", A4)["diff"]), "summary.json diff x100 (4 anchors)")
# ---------------- intro ----------------
check("I1", "intro:114", "70", "%d" % int(100 * float(rb["llama"][7])), "b2 restricted_basis E1/128 llama (truncated) -- text says 'over 70'")
res[-1] = (res[-1][0], float(rb["llama"][7]) > 0.70 and float(rb["qwen"][7]) > 0.70, res[-1][2], "over 70%", "%s / %s" % (rb["llama"][7], rb["qwen"][7]), res[-1][5], True)
# ---------------- appendix ----------------
# App B table: 50 cells vs b0 direction_table (final)
bad = []; n = 0
lines = TEX["appendix"][106:117]
for ln in lines:
    cells = [c.strip() for c in ln.replace("\\\\", "").split("&")]
    if len(cells) < 8: continue
    m = "llama" if "Llama" in ln or cells[0] == "" and lines.index(ln) < 5 else "qwen"
    m = "llama" if lines.index(ln) < 5 else "qwen"
    r = int(cells[1])
    want = [f(dt(b0["direction_table"], m, "local", r, "exactexp"), 4), pct(float(row(b0["direction_table"], m, "local", r, "exactexp")[6])) + "\\%",
            f(dt(b0["direction_table"], m, "local", r, "p2"), 4), pct(float(row(b0["direction_table"], m, "local", r, "p2")[6])) + "\\%",
            f(dt(b0["direction_table"], m, "global", r, "exactexp"), 4), f(dt(b0["direction_table"], m, "global", r, "p2"), 4)]
    for w, c in zip(want, cells[2:8]):
        n += 1
        if w != c: bad.append((m, r, c, w))
res.append(("A1", not bad, "appendix:107-117", "tab:app_r_sweep %d cells" % n, "%d mismatches %s" % (len(bad), bad[:3]), "b0 direction_table (final, 5120 windows)", True))
# App C layer table vs b0 layer_table
bad = []; n = 0
for i, ln in enumerate(TEX["appendix"][163:176]):
    cells = [c.strip() for c in ln.replace("\\\\", "").split("&")]
    if len(cells) < 7: continue
    m = "llama" if i < 6 else "qwen"
    r = ly(m, int(cells[1]))
    want = [r[6], r[2][1:], r[3][1:], r[4][1:], r[5][1:]]
    for w, c in zip(want, cells[2:7]):
        n += 1
        if w != c: bad.append((m, cells[1], c, w))
res.append(("A2", not bad, "appendix:164-176", "tab:app_layers %d cells" % n, "%d mismatches, e.g. %s" % (len(bad), bad[:4]), "b0 layer_table", True))
# App D decay table
bad = []; n = 0
for i, ln in enumerate(TEX["appendix"][210:227]):
    cells = [c.strip() for c in ln.replace("\\\\", "").split("&")]
    if len(cells) < 7: continue
    m = "llama" if i < 8 else "qwen"
    anc = re.sub(r"\\texttt\{(\w+)\}", r"\1", cells[2])
    r = row(b1["decay_table"], m, int(cells[1]), anc)
    for w, c in zip([v[1:] for v in r[3:7]], cells[3:7]):
        n += 1
        if w != c: bad.append((m, cells[1], anc, c, w))
res.append(("A3", not bad, "appendix:211-227", "tab:app_decay %d cells" % n, "%d mismatches %s" % (len(bad), bad[:3]), "b1 decay_table", True))
check("A4", "appendix:238", ".393 | .218 | .445 | .288", " | ".join(f(ov(m, Lb), 3) for m in ("llama", "qwen") for Lb in (32, 256)), "b1 overlap_table first col 1/128")
# App E counterfactual table
bad = []; n = 0
for i, ln in enumerate(TEX["appendix"][274:281]):
    cells = [c.strip() for c in ln.replace("\\\\", "").split("&")]
    if len(cells) < 7: continue
    m = "llama" if i < 3 else "qwen"
    fr = cells[1]
    r = row(b2["remainder_split"], m, fr)
    col = {"1/128": 3, "1/64": 4, "1/16": 6}[fr]
    want = [v[1:] for v in r[2:6]] + [f(num(gt(m, "local8_exactexp")[col]), 4)]
    for j, (w, c) in enumerate(zip(want, cells[2:7])):
        n += 1
        if w != c: bad.append((m, fr, ["drop", "zero", "omass", "omean", "diag"][j], c, w))
res.append(("A5", not bad, "appendix:275-281", "tab:app_counterfactuals %d cells" % n, "%d mismatches %s" % (len(bad), bad), "b2 remainder_split + b0 gate_table local8_exactexp", True))
ta = {(r[0], r[1]): r for r in b2["tail_amplification"]}
check("A6", "appendix:290", ".037", "%s (T median llama) / %s (qwen)" % (ta[("llama", "1/128")][5][1:], ta[("qwen", "1/128")][5][1:]), "b2 tail_amplification col tail (T) 1/128; .037 is p_out hat")
check("A7", "appendix:292", ".924 | .853", "%s | %s" % (mm["llama"][14][1:], mm["qwen"][14][1:]), "b4_test mechanism t+at16 (test); dev b2 rho(t·amp,e) 1/16 = %s/%s; rho(s,e) = %s/%s" % (ta[("llama", "1/16")][10], ta[("qwen", "1/16")][10], ta[("llama", "1/16")][9], ta[("qwen", "1/16")][9]))
# App F e2e breakdown (42 cells)
bad = []; n = 0
for i, ln in enumerate(TEX["appendix"][338:346]):
    cells = [c.strip() for c in ln.replace("\\\\", "").split("&")]
    if len(cells) < 9 or "Delta" in ln: continue
    m = "llama" if i < 4 else "qwen"
    a = E if "Exact" in cells[1] else (A1 if "1-Anchor" in cells[1] else A4)
    r = arm(m, a)
    want = ["%.3f" % r["cost_frac"] if a == E else f(r["cost_frac"], 3), f(r["total"], 3)] + \
           [("%.3f" % r["per_task"][k]) if r["per_task"][k] >= 1 else f(r["per_task"][k], 3) for k in ("niah", "fwe", "lb_hotpotqa", "lb_2wikimqa", "vt")]
    for w, c in zip(want, cells[2:9]):
        n += 1
        if w != c: bad.append((m, a, c, w))
res.append(("A8", not bad, "appendix:339-346", "tab:app_e2e_breakdown %d cells" % n, "%d mismatches %s" % (len(bad), bad[:3]), "e2e_r2 summary.json", True))

check("A9", "appendix:124", "2.5", "%.2f (llama) / %.2f (qwen) partial; %.2f / %.2f final" % (
    dt(b0p["direction_table"], "llama", "local", 8, "p4") / dt(b0p["direction_table"], "llama", "local", 8, "exactexp"),
    dt(b0p["direction_table"], "qwen", "local", 8, "p4") / dt(b0p["direction_table"], "qwen", "local", 8, "exactexp"),
    dt(b0["direction_table"], "llama", "local", 8, "p4") / dt(b0["direction_table"], "llama", "local", 8, "exactexp"),
    dt(b0["direction_table"], "qwen", "local", 8, "p4") / dt(b0["direction_table"], "qwen", "local", 8, "exactexp")), "ratio P2(t/2)^2 / diagnostic at r=8; paper claims >2.5x for both")
check("C1", "conclusion:14", "three points", "Llama %.2f / Qwen %.2f points" % (-100 * arm("llama", A4)["diff"], -100 * arm("qwen", A4)["diff"]), "summary.json diff (4 anchors); 'within three points'")
res[-1] = (res[-1][0], -100 * arm("qwen", A4)["diff"] <= 3.0, *res[-1][2:])
npass = sum(1 for r in res if r[1]); nfail = len(res) - npass
for r in res:
    print("%-4s %s  %-18s paper=[%s]  json=[%s]  <- %s" % (r[0], "PASS" if r[1] else "FAIL", r[2], r[3], r[4], r[5]))
print("TOTAL checks %d  PASS %d  FAIL %d" % (len(res), npass, nfail))
