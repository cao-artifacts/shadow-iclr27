"""S01 acceptance (c)/(h): coverage table of every review item.

Rows come from reviews/round1_dispositions.md (sec. 1: 129 review1 ids; sec. 2: 138 review2 ids).
For every id the table gives where it went:
  edits   labels of the harmonized DIRECT edits whose `ids` contain it (results/round1/S01/inputs/
          review{1,2}_edits.json; labels match round1_dispositions.md 3.2 / 4.2 numbering)
  via     for "重复→X" rows, the ids it was merged into (their edits and steps are listed)
  steps   plan steps S01-S75 named in the "位置或步骤" column
  reason  for "不改" rows, the reason given in the table
MERGED gives the ids whose direct edit was recorded under another id during harmonize (named in the
dispositions or in the S01 spec). An id has a destination if it has edits, a merge target, steps,
or a no-change reason. Writes results/round1/S01/coverage.json; exit 1 if any id has none, or if a
"已直接修改" row has neither its own edit nor a documented merge.
"""
import json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from s01lib import REPO, OUT, load_edits

MERGED = {
    # review2 (round1_dispositions.md 4.1: "R2-D.13-random 并入 R2-D.13-cov 的编辑，R2-D.13-gqa 并入 R2-D.13-blocks 的编辑")
    "R2-D.13-random": ["R2-D.13-cov"],
    "R2-D.13-gqa": ["R2-D.13-blocks"],
    # review1: direct ids without an edit of their own; the S01 spec names D1.1-pi-normalization,
    # D1.1-root, E4, F4-floor, F4-inescapable, Q1, Q2, Q8, Q12, Q16, W4 (all "重复" rows except E4)
}


def parse_rows(txt, sec_start, sec_end, r2):
    sec = txt[txt.index(sec_start):txt.index(sec_end)]
    rows = []
    for line in sec.splitlines():
        if not re.match(r"\| \d+ \| ", line):
            continue
        cells = [c.strip() for c in re.split(r"(?<!\\)\|", line.strip().strip("|"))]
        if r2:
            num, rid, summ, valid, rel, disp, loc = cells[:7]
        else:
            num, rid, summ, valid, disp, loc = cells[:6]
            rel = ""
        rid = rid.split("（")[0].strip()
        rows.append(dict(n=int(num), id=rid, summary=summ, valid=valid, relation=rel,
                         disposition=disp, location=loc))
    return rows


def main():
    txt = open(os.path.join(REPO, "reviews/round1_dispositions.md")).read()
    rounds = {
        "review1": parse_rows(txt, "## 1. review1", "## 2. review2", False),
        "review2": parse_rows(txt, "## 2. review2", "## 3. round 1", True),
    }
    out, bad = {}, []
    for rnd, rows in rounds.items():
        E = load_edits(rnd)
        order = {e["label"]: e["k"] for e in E}
        by_id = {}
        for e in E:
            for i in e["ids"]:
                by_id.setdefault(i, []).append(e["label"])
        known = {r["id"] for r in rows}
        for r in rows:
            r["edits"] = by_id.get(r["id"], [])
            dup = re.search(r"重复→(.*)", r["disposition"])
            via = []
            if dup:
                via = [x.strip() for x in re.split(r"[、，,；;]", dup.group(1)) if x.strip()]
            via += MERGED.get(r["id"], [])
            r["via"] = via
            r["via_edits"] = sorted({l for v in via for l in by_id.get(v, [])}, key=order.get)
            r["steps"] = sorted(set(re.findall(r"S\d\d", r["location"])))
            r["reason"] = r["location"] if r["disposition"].startswith("不改") else ""
            if r["disposition"].startswith("不改") and not r["reason"].strip("— "):
                r["reason"] = r["disposition"]
            direct = r["disposition"].startswith("已直接修改")
            if direct and not r["edits"] and not r["via_edits"]:
                r["status"] = "DIRECT-WITHOUT-EDIT"
            elif r["edits"] or r["via"] or r["steps"] or r["reason"]:
                r["status"] = "OK"
            else:
                r["status"] = "NO-DESTINATION"
            if r["status"] != "OK":
                bad.append((rnd, r["id"], r["status"]))
        extra = sorted(i for i in by_id if i not in known)
        out[rnd] = {"n_rows": len(rows), "n_edits": len(E),
                    "edit_ids_not_in_table": {i: by_id[i] for i in extra},
                    "n_ok": sum(r["status"] == "OK" for r in rows), "rows": rows}
        print(rnd, "rows", len(rows), "ok", out[rnd]["n_ok"], "edit ids not in table", extra)
    out["problems"] = bad
    json.dump(out, open(os.path.join(OUT, "coverage.json"), "w"), indent=1, ensure_ascii=False)
    print("problems", bad)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
