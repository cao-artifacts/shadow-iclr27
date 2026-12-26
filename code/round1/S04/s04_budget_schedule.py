#!/usr/bin/env python3
"""S04: GPU budget table, pod groups and deadline arithmetic for the round-1 plan.

Reads the plan (reviews/round1.md section 4 table, GPU column) and the recorded H100 price
(code/runpod/ledger.json), applies the S04 decisions (pod group, submission-version landing,
execution under positioning A) and writes

    results/round1/S04/gpu_budget.json   machine-readable table + totals + deadline times
    results/round1/S04/gpu_budget.md     the same as Markdown (copied into revision_schedule.md)

Every total is asserted against the numbers the plan states (round1.md sections 1.1 and 5.1;
round1_steps.md S04 review2 amendment (a)), so a silent change of the plan table fails loudly.

Budget tracking for downstream GPU steps (run before opening a pod):

    python3 code/round1/S04/s04_budget_schedule.py --spent

sums gpu_hours of every code/runpod/**/ledger*.json created on or after 2026-09-25 (a pod that
has no gpu_hours yet counts gpu_count x hours since creation) and prints the remainder under the
approved cap. It writes nothing.
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
import os
import re
import sys

REPO = os.environ.get("ICLR_RANK_ROOT") or os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))

# ---------------------------------------------------------------- S04 decisions (see revision_schedule.md)
# group: pod group (round1.md 5.4; S04 spec); "sep" = own pod without model weights.
# landing: where the result lands if the author submits on 2026-09-25 ("pre" = in the submitted
#          version; "post" = discussion period / next version). Under the delegation every step
#          that is not closed by positioning A is EXECUTED regardless of landing.
# executed: False only for the positioning-B steps S58/S63 (decisions_round1.md 1.1).
DECISIONS = {
    "S19": dict(group="1", landing="pre", executed=True, note="first task on the group-1 pod; cross-pod smoke"),
    "S32": dict(group="1", landing="pre (P0 arms (1)(2)); post (P1 arm (3))", executed=True,
                note="P0 arms (1) fixed_drop_1/4@a4 and (2) fixed_drop_71/256@a4 first after S19"),
    "S33": dict(group="1", landing="pre if the causal selector gate is met by T-18 h (met: S15 DONE)", executed=True,
                note="0b token-level prefix test, then (a)(b)(c); (d) conditional"),
    "S34": dict(group="1", landing="post", executed=True, note="soft gate on S24 at m=1/4; same pod as S33"),
    "S35": dict(group="4", landing="post", executed=False, note="official FlexPrefill; SKIPPED 2026-09-25 per decisions_round1.md sec 6.2"),
    "S36": dict(group="2", landing="post", executed=True, note="all 1824 head-layer pairs"),
    "S37": dict(group="2", landing="post", executed=True, note="Llama to 128K, Qwen to 32K"),
    "S45": dict(group="sep", landing="post", executed=True, note="no weights; own 1xH100 SXM pod or group 2"),
    "S55": dict(group="4", landing="post", executed=True, note="Tier 1 first"),
    "S56": dict(group="3", landing="post", executed=True, note="not bound to S60's pod"),
    "S58": dict(group="5", landing="not executed", executed=False, note="positioning A"),
    "S60": dict(group="3", landing="post", executed=True, note="QuoKA-style arms core"),
    "S63": dict(group="5", landing="not executed", executed=False, note="positioning A"),
    "S71": dict(group="1 if group-1 results are home and >=12 h remain, else 3", landing="post", executed=True,
                note="lands via S61/S64"),
}

# Split and conditional arms, from the review2 fields of round1_steps.md (not in the section 4 table).
S32_SPLIT = {"P0": 3.0, "P1": 1.5}          # S32 review2: P0 arms (1)(2) ~3.0, P1 arm (3) ~1.5
CONDITIONAL = [                             # counted in the ~129.5 GPU-h ceiling
    dict(item="S32 (2') fixed_drop_17/64@a4", gpu_h=1.5, rule="only if (1) and (2) disagree, or after submission"),
    dict(item="S32 (4) fixed_drop_71/256 (single anchor, P2)", gpu_h=1.5, rule="optional"),
    dict(item="S33 (d) block=8 single anchor", gpu_h=5.0, rule="only if (c) fails non-inferiority and budget allows"),
]
OUTSIDE_CEILING = [                         # plan: "另计"; spec estimates, absorbed by the P3 hours freed by positioning A
    dict(item="S19 on a 4-GPU pod instead of 1xH100", gpu_h_extra=(2.5, 4.5), source="S19 field: 1.5 (1xH100); 4-6 on a 4-GPU pod"),
    dict(item="S19 optional fp32 noise arm", gpu_h_extra=(0.3, 0.3), source="S19 method 6"),
    dict(item="S60 re-run of our own arms", gpu_h_extra=(1.4, 1.4), source="S60 field"),
    dict(item="S35 optional MInference", gpu_h_extra=(1.0, 2.0), source="S35 field"),
    dict(item="S56 at n=1000 per model (if S18 picks it)", gpu_h_extra=(4.0, 4.0), source="S56 field: 20; ~24 at n=1000"),
]

EXPECT = dict(base=121.5, P0=12.8, P1=45.3, P2=29.4, P3=34.0, cond=8.0, ceiling=129.5)

# ICLR 2027 (conference skill data, audit C5): abstract 2026-09-18 23:59:59 AoE, paper 2026-09-25 23:59:59 AoE.
AOE = dt.timezone(dt.timedelta(hours=-12))
CEST = dt.timezone(dt.timedelta(hours=2))
DEADLINE = dt.datetime(2026, 9, 25, 23, 59, 59, tzinfo=AOE)
ABSTRACT_DEADLINE = dt.datetime(2026, 9, 18, 23, 59, 59, tzinfo=AOE)
MILESTONES = [  # (label, hours before deadline, rule source)
    ("S33 abandonment point (strict causal selector passes unit tests; else S33 lands post-submission)", 18, "S04 (e); round1.md 5.2"),
    ("group-1 results home; S71 may join the group-1 pod only before this point; S51 fallback after it", 12, "S04 review2 (b), fallback"),
    ("S68 (1)-(3) abandonment point (S68 already DONE)", 10, "S04 review2 (c); round1.md 5.2"),
]


def parse_plan_table(path: str) -> dict:
    rows = {}
    pat = re.compile(r"^\| (S\d\d) \| .*\| (P\d)(?:（[^|]*）)? \| ([^|]*?) \| [^|]* \| \d+ \|\s*$")
    for line in open(path, encoding="utf-8"):
        m = pat.match(line)
        if not m:
            continue
        step, prio, hg = m.group(1), m.group(2), m.group(3)
        g = re.search(r"/\s*([0-9.]+)\s*$", hg.strip())
        if not g:
            raise SystemExit(f"cannot parse GPU field of {step}: {hg!r}")
        rows[step] = dict(priority=prio, gpu_h=float(g.group(1)), field=hg.strip())
    if len(rows) != 75:
        raise SystemExit(f"expected 75 plan rows in {path}, parsed {len(rows)}")
    return rows


def h100_price(repo: str) -> float:
    d = json.load(open(os.path.join(repo, "code/runpod/ledger.json"), encoding="utf-8"))
    return float(d["cost_per_hr_usd"])


def fmt_t(t: dt.datetime) -> dict:
    return dict(utc=t.astimezone(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
                cest=t.astimezone(CEST).strftime("%Y-%m-%d %H:%M:%S CEST"),
                aoe=t.astimezone(AOE).strftime("%Y-%m-%d %H:%M:%S AoE"))


def build(repo: str, written_utc: dt.datetime) -> dict:
    plan = parse_plan_table(os.path.join(repo, "reviews/round1.md"))
    price = h100_price(repo)
    gpu_steps = {s: r for s, r in plan.items() if r["gpu_h"] > 0}
    if set(gpu_steps) != set(DECISIONS):
        raise SystemExit(f"GPU steps in plan {sorted(gpu_steps)} != decided {sorted(DECISIONS)}")
    table, by_prio = [], {"P0": 0.0, "P1": 0.0, "P2": 0.0, "P3": 0.0}
    for s in sorted(gpu_steps):
        r, d = gpu_steps[s], DECISIONS[s]
        if s == "S32":
            if abs(sum(S32_SPLIT.values()) - r["gpu_h"]) > 1e-9:
                raise SystemExit("S32 split does not add up to the plan field")
            parts = dict(S32_SPLIT)
        else:
            parts = {r["priority"]: r["gpu_h"]}
        for p, v in parts.items():
            by_prio[p] += v
        table.append(dict(step=s, priority=r["priority"] if s != "S32" else "P0 (3.0) + P1 (1.5)",
                          gpu_h=r["gpu_h"], plan_field=r["field"], **d))
    base = round(sum(by_prio.values()), 6)
    cond = round(sum(c["gpu_h"] for c in CONDITIONAL), 6)
    ceiling = round(base + cond, 6)
    not_exec = round(sum(t["gpu_h"] for t in table if not t["executed"]), 6)
    exp_lo, exp_hi = round(base - not_exec, 6), round(base - not_exec + cond, 6)
    out_lo = round(sum(o["gpu_h_extra"][0] for o in OUTSIDE_CEILING), 6)
    out_hi = round(sum(o["gpu_h_extra"][1] for o in OUTSIDE_CEILING), 6)
    pre_p0 = by_prio["P0"]
    checks = {
        "base == 121.5": abs(base - EXPECT["base"]) < 1e-9,
        "P0 == 12.8": abs(by_prio["P0"] - EXPECT["P0"]) < 1e-9,
        "P1 == 45.3": abs(by_prio["P1"] - EXPECT["P1"]) < 1e-9,
        "P2 == 29.4": abs(by_prio["P2"] - EXPECT["P2"]) < 1e-9,
        "P3 == 34": abs(by_prio["P3"] - EXPECT["P3"]) < 1e-9,
        "conditional == 8": abs(cond - EXPECT["cond"]) < 1e-9,
        "ceiling == 129.5": abs(ceiling - EXPECT["ceiling"]) < 1e-9,
        "expected (positioning A) + outside items <= ceiling": exp_hi + out_hi <= ceiling + 1e-9,
    }
    if not all(checks.values()):
        raise SystemExit(f"budget checks failed: {checks}")
    usd = lambda h: round(h * price, 2)
    ms = [dict(label=l, hours_before=h, source=src, **fmt_t(DEADLINE - dt.timedelta(hours=h))) for l, h, src in MILESTONES]
    remaining = (DEADLINE - written_utc).total_seconds() / 3600
    return dict(
        generated_by="code/round1/S04/s04_budget_schedule.py",
        written_utc=written_utc.strftime("%Y-%m-%d %H:%M UTC"),
        h100_usd_per_h=price, h100_price_source="code/runpod/ledger.json cost_per_hr_usd",
        per_step=table,
        totals=dict(by_priority=by_prio, base=base, base_usd=usd(base), conditional=CONDITIONAL, conditional_total=cond,
                    ceiling=ceiling, ceiling_usd=usd(ceiling),
                    not_executed_positioning_A=not_exec,
                    expected_positioning_A=[exp_lo, exp_hi], expected_positioning_A_usd=[usd(exp_lo), usd(exp_hi)],
                    outside_ceiling_items=OUTSIDE_CEILING, outside_ceiling_total=[out_lo, out_hi],
                    expected_with_outside=[round(exp_lo + out_lo, 6), round(exp_hi + out_hi, 6)],
                    expected_with_outside_usd=[usd(exp_lo + out_lo), usd(exp_hi + out_hi)],
                    headroom_under_ceiling_min=round(ceiling - exp_hi - out_hi, 6),
                    pre_submission_P0=pre_p0, pre_submission_P0_usd=usd(pre_p0)),
        checks=checks,
        deadline=dict(paper=fmt_t(DEADLINE), abstract=fmt_t(ABSTRACT_DEADLINE),
                      remaining_hours_at_write=round(remaining, 1), milestones=ms,
                      source="conference skill data (iclr.yml, iclr27) and docs/planning/audit/README.md C5"),
    )


def to_md(d: dict) -> str:
    t = d["totals"]
    L = ["| 步骤 | 优先级 | GPU-h（计划字段） | pod 组 | 09-25 投稿时的落地 | 执行 | 备注 |", "|---|---|---|---|---|---|---|"]
    for r in d["per_step"]:
        L.append(f"| {r['step']} | {r['priority']} | {r['gpu_h']:g} | {r['group']} | {r['landing']} | "
                 f"{'yes' if r['executed'] else 'no (positioning A)'} | {r['note']} |")
    L += ["", f"- base {t['base']:g} GPU-h (P0 {t['by_priority']['P0']:g}, P1 {t['by_priority']['P1']:g}, "
          f"P2 {t['by_priority']['P2']:g}, P3 {t['by_priority']['P3']:g}) = ${t['base_usd']:.2f} at ${d['h100_usd_per_h']}/H100-h",
          f"- conditional arms {t['conditional_total']:g} GPU-h; ceiling {t['ceiling']:g} GPU-h = ${t['ceiling_usd']:.2f}",
          f"- positioning A: not executed {t['not_executed_positioning_A']:g}; expected {t['expected_positioning_A'][0]:g}-"
          f"{t['expected_positioning_A'][1]:g} GPU-h (${t['expected_positioning_A_usd'][0]:.2f}-${t['expected_positioning_A_usd'][1]:.2f})",
          f"- items outside the ceiling (plan: 另计) {t['outside_ceiling_total'][0]:g}-{t['outside_ceiling_total'][1]:g} GPU-h; "
          f"expected incl. these {t['expected_with_outside'][0]:g}-{t['expected_with_outside'][1]:g} GPU-h "
          f"(${t['expected_with_outside_usd'][0]:.2f}-${t['expected_with_outside_usd'][1]:.2f}); headroom >= {t['headroom_under_ceiling_min']:g} GPU-h",
          f"- pre-submission (P0 only) {t['pre_submission_P0']:g} GPU-h = ${t['pre_submission_P0_usd']:.2f}",
          "", f"Deadline {d['deadline']['paper']['aoe']} = {d['deadline']['paper']['utc']} = {d['deadline']['paper']['cest']}; "
          f"remaining at write ({d['written_utc']}): {d['deadline']['remaining_hours_at_write']} h"]
    for m in d["deadline"]["milestones"]:
        L.append(f"- T-{m['hours_before']} h = {m['utc']} = {m['cest']}: {m['label']}")
    return "\n".join(L) + "\n"


def spent(repo: str) -> None:
    cut = dt.datetime(2026, 9, 25, tzinfo=dt.timezone.utc)
    now = dt.datetime.now(dt.timezone.utc)
    total, rows = 0.0, []
    for p in sorted(glob.glob(os.path.join(repo, "code/runpod/**/ledger*.json"), recursive=True)):
        try:
            d = json.load(open(p, encoding="utf-8"))
        except Exception as e:  # noqa: BLE001
            print(f"skip {p}: {e}")
            continue
        entries = d if isinstance(d, list) else d.get("pods", [d]) if isinstance(d, dict) else []
        for e in entries:
            c = e.get("created_iso")
            if not c:
                continue
            t0 = dt.datetime.fromisoformat(c.replace("Z", "+00:00"))
            if t0 < cut:
                continue
            if e.get("gpu_hours") is not None:
                h, how = float(e["gpu_hours"]), "ledger"
            else:
                h, how = (now - t0).total_seconds() / 3600 * int(e.get("gpu_count", 1)), "running estimate"
            total += h
            rows.append((os.path.relpath(p, repo), e.get("pod_id"), e.get("gpu"), round(h, 3), how))
    d = json.load(open(os.path.join(repo, "results/round1/S04/gpu_budget.json"), encoding="utf-8"))
    cap = d["totals"]["ceiling"]
    for r in rows:
        print(" | ".join(map(str, r)))
    print(f"spent since 2026-09-25: {total:.2f} GPU-h; ceiling {cap:g}; remaining {cap - total:.2f} GPU-h")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--out", default=None, help="output dir (default results/round1/S04)")
    ap.add_argument("--written-utc", default="2026-09-25T02:10:00+00:00",
                    help="timestamp recorded as the write time of the schedule (fixed for reproducibility)")
    ap.add_argument("--spent", action="store_true")
    a = ap.parse_args()
    if a.spent:
        spent(a.repo)
        return
    out = a.out or os.path.join(a.repo, "results/round1/S04")
    os.makedirs(out, exist_ok=True)
    d = build(a.repo, dt.datetime.fromisoformat(a.written_utc))
    with open(os.path.join(out, "gpu_budget.json"), "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1, ensure_ascii=False)
        f.write("\n")
    with open(os.path.join(out, "gpu_budget.md"), "w", encoding="utf-8") as f:
        f.write(to_md(d))
    print(to_md(d))
    print("checks:", "all PASS" if all(d["checks"].values()) else d["checks"])


if __name__ == "__main__":
    sys.exit(main())
