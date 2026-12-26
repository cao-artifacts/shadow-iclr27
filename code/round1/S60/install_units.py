#!/usr/bin/env python3
"""Plan step S60: move verified unit JSONs from a fetch staging dir (code/round1/S60/fetch.sh output, sha256-checked
against the pod manifest) into results/e2e_r3/<run>/, never overwriting a different existing file; copy the pod
manifests to results/round1/S60/manifests/.

  python3 code/round1/S60/install_units.py <stage dir> [<stage dir> ...]
Only unit files of the S60 arms (quoka_mean_1-4, quoka_drop_1-4, fixed_rk16off_1-4_a4) are installed; a .failed file
aborts.  Prints per-(run, arm tag) counts of installed / already present identical files.
"""
import filecmp, glob, os, shutil, sys

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
TAGS = ("quoka_mean_1-4", "quoka_drop_1-4", "fixed_rk16off_1-4_a4")
RUNS = ("fd_llama3b_16k", "fd_qwen8b_16k")


def main():
    man_dir = os.path.join(REPO, "results", "round1", "S60", "manifests")
    os.makedirs(man_dir, exist_ok=True)
    stats, bad = {}, 0
    for stage in sys.argv[1:]:
        for m in glob.glob(os.path.join(stage, "manifest.*.sha256")):
            dst = os.path.join(man_dir, os.path.basename(m))
            if not os.path.exists(dst):
                shutil.copy2(m, dst)
        if glob.glob(os.path.join(stage, "*", "*.failed")):
            sys.exit(f".failed files in {stage}")
        for run in RUNS:
            for f in sorted(glob.glob(os.path.join(stage, run, "*.json"))):
                tag = os.path.basename(f).split(".", 1)[1][:-len(".json")]
                if tag not in TAGS:
                    print("skip (not an S60 arm)", f); continue
                dst = os.path.join(REPO, "results", "e2e_r3", run, os.path.basename(f))
                k = (run, tag)
                stats.setdefault(k, [0, 0])
                if os.path.exists(dst):
                    if filecmp.cmp(f, dst, shallow=False):
                        stats[k][1] += 1
                    else:
                        print("DIFFERENT existing file kept:", dst); bad += 1
                    continue
                shutil.copy2(f, dst)
                stats[k][0] += 1
    for k in sorted(stats):
        print(k, "installed", stats[k][0], "already identical", stats[k][1])
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
