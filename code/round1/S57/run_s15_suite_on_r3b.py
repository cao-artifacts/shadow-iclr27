"""Run the unmodified S15 single-layer suite (code/anchor/tests_anchor_gate_r3.py) against anchor_gate_r3b by aliasing
the module name anchor_gate_r3 -> anchor_gate_r3b (regression: r3b keeps every r3 behaviour; round-1 plan step S57).
    python3 code/round1/S57/run_s15_suite_on_r3b.py <repo> [--json OUT.json] [--quick]"""
import os
import runpy
import sys

REPO = sys.argv[1]
sys.path.insert(0, os.path.join(REPO, "code", "anchor"))
sys.path.insert(0, os.path.join(REPO, "code", "main_campaign", "code"))
import anchor_gate_r3b  # noqa: E402

sys.modules["anchor_gate_r3"] = anchor_gate_r3b
sys.argv = ["tests_anchor_gate_r3.py"] + sys.argv[2:]
runpy.run_path(os.path.join(REPO, "code", "anchor", "tests_anchor_gate_r3.py"), run_name="__main__")
