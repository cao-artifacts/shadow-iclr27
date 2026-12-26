"""Registers the S49 new task family in the analysis-side task tables (round-1 plan step S56, step 0).

The unit JSONs of the new family (LongBench trec, passage_retrieval_en) carry `correct` and `partial` from
code/fresh/fresh_tasks.py.  The registered analysis (code/round1/S18/prereg_analysis.py -> S08
code/anchor/fd_anchor_pertask.py -> fd_anchor_stats.metric) maps a unit to its primary metric through
fd_anchor_stats.PRIMARY, which knows only the five old tasks and raises on any other workload.  None of those
files may change (their sha256 are part of the preregistration), so the new family is registered here, at run
time, into the same dict objects:

  fd_anchor_stats.PRIMARY (== fd_anchor_pertask.PRIMARY)   trec -> correct, passage_retrieval_en -> correct
  fulldepth.PRIMARY, fulldepth.MAX_NEW                     same PRIMARY; MAX_NEW trec 64, passage 32

The values come from fresh_tasks.PRIMARY / MAX_NEW (17a sec. 6.4).  Existing entries are never changed (a
conflicting entry raises).  The runner side (fd_anchor_run_r3f.py) uses fresh_tasks.score_fresh /
max_new_fresh / load_meta_fresh directly.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
for _p in (os.path.join(REPO, "code", "fresh"), os.path.join(REPO, "code", "anchor"),
           os.path.join(REPO, "code", "main_campaign", "code")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def register():
    import fd_anchor_stats as S
    import fd_anchor_pertask as T
    import fresh_tasks
    import fulldepth
    if T.PRIMARY is not S.PRIMARY:
        raise RuntimeError("fd_anchor_pertask.PRIMARY is not fd_anchor_stats.PRIMARY")
    done = {}
    for table, values in ((S.PRIMARY, fresh_tasks.PRIMARY), (fulldepth.PRIMARY, fresh_tasks.PRIMARY),
                          (fulldepth.MAX_NEW, fresh_tasks.MAX_NEW)):
        for task, val in values.items():
            if task in table and table[task] != val:
                raise RuntimeError(f"conflicting registration for {task}: {table[task]} vs {val}")
            table[task] = val
    done["fd_anchor_stats.PRIMARY"] = {t: S.PRIMARY[t] for t in fresh_tasks.NEW_TASKS}
    done["fulldepth.PRIMARY"] = {t: fulldepth.PRIMARY[t] for t in fresh_tasks.NEW_TASKS}
    done["fulldepth.MAX_NEW"] = {t: fulldepth.MAX_NEW[t] for t in fresh_tasks.NEW_TASKS}
    return done


if __name__ == "__main__":
    import json
    print(json.dumps(register(), indent=1))
