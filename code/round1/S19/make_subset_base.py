#!/usr/bin/env python3
"""Round-1 plan step S19: build the smoke input base (runs on the pod or locally).

For each run in the selection JSON, creates <base>/wl/<run>/ with
  - a symlink to each selected <seq_id>.npy of the full input dir (bytes unchanged, so the runner's
    input_sha256 is computed on the archived file),
  - symlinks to model_manifest.json / workload_manifest.json / longbench_manifest.json,
  - meta.json and meta_lb.json that keep only the selected rows, each row unchanged.
The archived runner (fd_anchor_run.py) then runs exactly the selected units via --base <base>.

    python3 make_subset_base.py --selection smoke_selection.json --src <dir with wl/> --base <out base>
"""
import argparse, json, os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selection", required=True)
    ap.add_argument("--src", required=True, help="directory that contains wl/<run>/")
    ap.add_argument("--base", required=True)
    ap.add_argument("--only", help="comma-separated seq_ids per run as run:sid,... (re-runs)")
    a = ap.parse_args()
    sel = json.load(open(a.selection))
    only = None
    if a.only:
        only = {}
        for item in a.only.split(","):
            run, sid = item.split(":")
            only.setdefault(run, set()).add(sid)
    for run, r in sel["runs"].items():
        keep = set(r["seq_ids"]) if only is None else only.get(run, set())
        if not keep:
            continue
        src = os.path.abspath(os.path.join(a.src, "wl", run))
        dst = os.path.join(a.base, "wl", run)
        os.makedirs(dst, exist_ok=True)
        for fn in ("model_manifest.json", "workload_manifest.json", "longbench_manifest.json"):
            if os.path.exists(os.path.join(src, fn)) and not os.path.lexists(os.path.join(dst, fn)):
                os.symlink(os.path.join(src, fn), os.path.join(dst, fn))
        n = 0
        for fn in ("meta.json", "meta_lb.json"):
            p = os.path.join(src, fn)
            if not os.path.exists(p):
                continue
            rows = [m for m in json.load(open(p, encoding="utf-8")) if m["seq_id"] in keep]
            n += len(rows)
            with open(os.path.join(dst, fn), "w", encoding="utf-8") as f:
                json.dump(rows, f, indent=1, ensure_ascii=False)
        for sid in sorted(keep):
            link = os.path.join(dst, sid + ".npy")
            if not os.path.lexists(link):
                os.symlink(os.path.join(src, sid + ".npy"), link)
        assert n == len(keep), (run, n, len(keep))
        print(run, "rows", n, "->", dst)


if __name__ == "__main__":
    main()
