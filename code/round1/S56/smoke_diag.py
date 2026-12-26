#!/usr/bin/env python3
"""S56 smoke diagnostic: per-step logits equality for native sdpa (twice) vs the interface's exact arm (twice)."""
import json, os, sys, time
sys.path.insert(0, "/runpod-volume/s56/code_flat")
import numpy as np, torch
import fd_anchor_run_r3f as RF
import smoke_newmodel as SM
base, run, seqs, out = sys.argv[1], sys.argv[2], sys.argv[3].split(","), sys.argv[4]
RF.add_project_code_path(); fresh = RF.fresh_tasks_module(); gate = RF.load_gate("anchor_gate_r3f")
wl_dir, meta, manifest = RF.load_inputs(base, run); by = {m["seq_id"]: m for m in meta}
model, tok = RF.load_model(manifest, "cuda"); dev = next(model.parameters()).device
def run_once(sid):
    arr = np.load(os.path.join(wl_dir, sid + ".npy")); ids = torch.from_numpy(arr.astype(np.int64)).to(dev).unsqueeze(0)
    return SM.greedy(model, ids, fresh.max_new_fresh(by[sid]["workload"]), tok)
def cmp(a, b):
    g0, l0, kv0 = a; g1, l1, kv1 = b
    return dict(gen_equal=g0 == g1, n_steps=[len(l0), len(l1)],
                step_equal=[bool(torch.equal(x, y)) for x, y in zip(l0, l1)],
                step_maxabs=[float((x - y).abs().max()) for x, y in zip(l0, l1)],
                kv_equal=all(torch.equal(x[0], y[0]) and torch.equal(x[1], y[1]) for x, y in zip(kv0, kv1)))
res = {"gpu": torch.cuda.get_device_name(0), "cublas_ws": os.environ.get("CUBLAS_WORKSPACE_CONFIG")}
nat = {s: [run_once(s), run_once(s)] for s in seqs}
gate.attach(model)
for s in seqs:
    RF.apply_config(gate, "exact"); b1 = run_once(s); RF.apply_config(gate, "exact"); b2 = run_once(s)
    res[s] = dict(native_vs_native=cmp(nat[s][0], nat[s][1]), gate_vs_gate=cmp(b1, b2),
                  native_vs_gate=cmp(nat[s][0], b1), native2_vs_gate2=cmp(nat[s][1], b2))
    print(s, json.dumps({k: (v["gen_equal"], v["kv_equal"], v["step_equal"]) for k, v in res[s].items()}), flush=True)
json.dump(res, open(out, "w"), indent=1)
