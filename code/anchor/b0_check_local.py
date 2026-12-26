"""本地 CPU 核对：h2lab 的独立重建 vs 主战役保存的逐行数组（同一 unit/窗口）。"""
import sys, time, numpy as np, torch
sys.path.insert(0, 'claude.private/code')
import h2lab
from b0_sweep import load_geometry
CAP = 'results/runpod_20260908/full_recovery/pods/m0yhkkqf8y3o49/snapshots/d2e324da19464c37a5f26ac09e5d3e99/data/auxiliary/captures'
ARR = 'results/structure_campaign_20260910/h2/arrays'
geoms = load_geometry('claude.private/results/geometry_compact.npz')
torch.set_num_threads(4)
for model, fname, head_index in (('llama', 'fwe_0.L10.pt', 1), ('qwen', 'niah_2.L18.pt', 0)):
    q, k, v, scale, meta = h2lab.load_capture(f'{CAP}/{model}/{fname}', head_index, 'cpu', torch.float64)
    unit = f"{model}.{meta['seq_id']}.L{meta['layer']}.h{meta['original_head_id']}"
    identity = f"{model}.L{meta['layer']}.h{head_index}"
    for wi, (wname, start, length) in enumerate(h2lab.window_spec(q.shape[0])):
        t0 = time.time()
        res = h2lab.analyze_window(q, k, v, scale, start, length, geoms[identity], identity)
        with np.load(f'{ARR}/{unit}.w{wi}.npz') as a:
            print(f'{unit} {wname} start={start} identity_gap={res["scalars"]["identity_gap"]:.2e} wall={time.time()-t0:.1f}s')
            for mode, mine in (('local_tilted', 'local'), ('global', 'global'), ('random', 'random')):
                for r in (1, 2, 4, 8):
                    ee = np.abs(res['errors'][f'{mine}.r{r}.exactexp'] - a[f'{mode}.r{r}.projected_exact_exp_normalized_error']).max()
                    pe = np.abs(res['errors'][f'{mine}.r{r}.p2'] - a[f'{mode}.r{r}.normalized_error']).max()
                    print(f'   {mode:12s} r={r}: max|exactexp diff|={ee:.2e}  max|p2 diff|={pe:.2e}  mine exactexp mean={res["errors"][f"{mine}.r{r}.exactexp"].mean():.4f} theirs={a[f"{mode}.r{r}.projected_exact_exp_normalized_error"].mean():.4f}')
        print('   anchor_only.r0 mean', round(float(res['errors']['anchor_only.r0'].mean()),4), '| local.r16.exactexp mean', round(float(res['errors']['local.r16.exactexp'].mean()),4))
        for rule in h2lab.GATE_RULES:
            row = [f"{res['errors'][f'gate.{rule}.f{f:.6f}.anchor_only'].mean():.4f}/{res['errors'][f'gate.{rule}.f{f:.6f}.local8_p2'].mean():.4f}" for f in h2lab.GATE_FRACTIONS]
            print(f'   gate {rule:16s} (anchor_only/local8_p2) by frac 1/128..1/4: ' + '  '.join(row))
