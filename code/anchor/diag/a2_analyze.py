#!/usr/bin/env python3
"""A2 第二步：从 A2_rows.npz（行级）做方向 vs 截断分解，输出 A2_decomposition.json。

用法: OMP_NUM_THREADS=2 python3 a2_analyze.py --rows SCRATCH/A2_rows.npz --out claude.private/results/diag/A2_decomposition.json
聚合规则：cluster 内先对全部行求统计量，再任务内对 cluster 等权平均，再对 5 个任务等权平均。
行 = 一个窗口的一个 query；每窗口 32 行，第一行为 anchor（理论精确）。
"""
import argparse, json, os
import numpy as np

MODES = ['global', 'local_tilted', 'random']
RANKS = [1, 2, 4, 8]
CANDS = [(m, r) for m in MODES for r in RANKS]
TASKS = ['fwe', 'niah', 'vt', 'lb_hotpotqa', 'lb_2wikimqa']
SPLIT = {0: 'train', 1: 'train', 2: 'calibration', 3: 'calibration',
         4: 'test', 5: 'test', 6: 'test', 7: 'test'}
F_ERR, F_EXACT, F_PVP, F_TRUNC, F_PROJ = 0, 1, 2, 3, 4
ARRAYS = 'results/structure_campaign_20260910/h2/arrays'


def load(rows_path):
    d = np.load(rows_path)
    block = d['block']                       # (N,12,32,5)
    files = [str(x) for x in d['files']]
    meta = dict(model=[], task=[], seqidx=[], split=[], cluster=[], layer=[], head=[], window=[])
    for base in files:
        stem, window = base[:-4].rsplit('.', 1)
        model, rest = stem.split('.', 1)
        taskseq, layer, head = rest.split('.')
        task, seq = taskseq.rsplit('_', 1)
        seq = int(seq)
        meta['model'].append(model); meta['task'].append(task); meta['seqidx'].append(seq)
        meta['split'].append(SPLIT[seq]); meta['cluster'].append(f'{task}:{seq}')
        meta['layer'].append(int(layer[1:])); meta['head'].append(int(head[1:]))
        meta['window'].append(window)
    meta = {k: np.array(v) for k, v in meta.items()}
    return block, meta, files, d['q_start']


def cluster_task_mean(values_by_cluster):
    """cluster -> 标量；先任务内平均再任务等权。返回 (总均值, 每任务均值)"""
    per_task = {}
    for task in TASKS:
        vals = [v for c, v in values_by_cluster.items() if c.rsplit(':', 1)[0] == task]
        if vals:
            per_task[task] = float(np.mean(vals))
    overall = float(np.mean([per_task[t] for t in TASKS if t in per_task])) if per_task else None
    return overall, per_task


def agg(vals_flat, clusters_flat, stat):
    out = {}
    for c in np.unique(clusters_flat):
        v = vals_flat[clusters_flat == c]
        out[str(c)] = stat(v)
    return cluster_task_mean(out)


def main_table(block, meta, split, exclude_anchor=False):
    sel = meta['split'] == split
    res = {}
    for model in ['llama', 'qwen', 'both']:
        m = sel if model == 'both' else (sel & (meta['model'] == model))
        idx = np.where(m)[0]
        clusters = meta['cluster'][idx]
        sl = slice(1, 32) if exclude_anchor else slice(0, 32)
        nrow = 31 if exclude_anchor else 32
        cf = np.repeat(clusters, nrow)
        for c, (mode, rank) in enumerate(CANDS):
            sub = block[idx, c, sl, :]                      # (n, nrow, 5)
            err = sub[:, :, F_ERR].reshape(-1).astype(np.float64)
            ex = sub[:, :, F_EXACT].reshape(-1).astype(np.float64)
            entry = {}
            for name, v in (('actual', err), ('exact_exp', ex)):
                for stat_name, fn in (('mean', np.mean), ('median', np.median),
                                      ('frac_le_0.03', lambda a: float((a <= 0.03).mean())),
                                      ('frac_le_0.01', lambda a: float((a <= 0.01).mean()))):
                    o, pt = agg(v, cf, lambda a, fn=fn: float(fn(a)))
                    entry[f'{name}_{stat_name}'] = o
                    if stat_name == 'median':
                        entry[f'{name}_{stat_name}_per_task'] = pt
            o, pt = agg(sub[:, :, F_PVP].reshape(-1).astype(np.float64), cf, lambda a: float(np.mean(a)))
            entry['poly_vs_projected_mean'] = o
            entry['n_rows'] = int(len(err))
            res[f'{model}.{mode}.r{rank}'] = entry
    return res


def layer_profile(block, meta, split='test'):
    c8_local = CANDS.index(('local_tilted', 8))
    c8_global = CANDS.index(('global', 8))
    out = {}
    sel = meta['split'] == split
    for model in ['llama', 'qwen']:
        prof = []
        m = sel & (meta['model'] == model)
        for layer in sorted(set(meta['layer'][m].tolist())):
            idx = np.where(m & (meta['layer'] == layer))[0]
            sub = block[idx]
            e = dict(layer=int(layer), n_windows=int(len(idx)))
            for tag, c in (('local_r8', c8_local), ('global_r8', c8_global)):
                ex = sub[:, c, :, F_EXACT].reshape(-1).astype(np.float64)
                ac = sub[:, c, :, F_ERR].reshape(-1).astype(np.float64)
                tr = sub[:, c, :, F_TRUNC].reshape(-1).astype(np.float64)
                e[f'{tag}_exact_median'] = float(np.median(ex))
                e[f'{tag}_actual_median'] = float(np.median(ac))
                e[f'{tag}_exact_frac_le_0.03'] = float((ex <= 0.03).mean())
                e[f'{tag}_actual_frac_le_0.03'] = float((ac <= 0.03).mean())
                e[f'{tag}_trunc_abs_max_median'] = float(np.median(tr))
            prof.append(e)
        out[model] = prof
    return out


def task_window_profile(block, meta, qstart, split='test'):
    c_local8 = CANDS.index(('local_tilted', 8))
    c_glob8 = CANDS.index(('global', 8))
    out = {}
    sel = meta['split'] == split
    for model in ['llama', 'qwen']:
        for task in TASKS:
            for window in ['w0', 'w1']:
                idx = np.where(sel & (meta['model'] == model) & (meta['task'] == task)
                               & (meta['window'] == window))[0]
                if len(idx) == 0:
                    continue
                e = dict(n_windows=int(len(idx)),
                         history_length_median=float(np.median(qstart[idx])),
                         history_length_min=int(qstart[idx].min()),
                         history_length_max=int(qstart[idx].max()))
                for tag, c in (('local_r8', c_local8), ('global_r8', c_glob8)):
                    ex = block[idx, c, :, F_EXACT].reshape(-1).astype(np.float64)
                    ac = block[idx, c, :, F_ERR].reshape(-1).astype(np.float64)
                    tr = block[idx, c, :, F_TRUNC].reshape(-1).astype(np.float64)
                    pr = block[idx, c, :, F_PROJ].reshape(-1).astype(np.float64)
                    e[f'{tag}_exact_median'] = float(np.median(ex))
                    e[f'{tag}_actual_median'] = float(np.median(ac))
                    e[f'{tag}_exact_frac_le_0.03'] = float((ex <= 0.03).mean())
                    e[f'{tag}_actual_frac_le_0.03'] = float((ac <= 0.03).mean())
                    e[f'{tag}_trunc_abs_max_median'] = float(np.median(tr))
                    e[f'{tag}_proj_abs_max_median'] = float(np.median(pr))
                out[f'{model}.{task}.{window}'] = e
    return out


def direction_ok_poly_kills(block, meta, split='test'):
    out = {}
    sel = meta['split'] == split
    for c, (mode, rank) in enumerate(CANDS):
        if not (mode == 'local_tilted' and rank == 8):
            continue
        for model in ['llama', 'qwen', 'both']:
            m = sel if model == 'both' else (sel & (meta['model'] == model))
            idx = np.where(m)[0]
            ex = block[idx, c, :, F_EXACT].reshape(-1).astype(np.float64)
            ac = block[idx, c, :, F_ERR].reshape(-1).astype(np.float64)
            good_dir = ex <= 0.03
            out[f'{model}.{mode}.r{rank}'] = {
                'n_rows': int(len(ex)),
                'frac_exact_le_0.03': float(good_dir.mean()),
                'frac_actual_le_0.03': float((ac <= 0.03).mean()),
                'frac_dir_ok_poly_kills': float((good_dir & (ac > 0.03)).mean()),
                'conditional_poly_kills_given_dir_ok': float((ac[good_dir] > 0.03).mean()) if good_dir.any() else None,
                'frac_both_ok': float((good_dir & (ac <= 0.03)).mean()),
                'frac_dir_bad': float((~good_dir).mean())}
    # 同样口径给所有候选（较粗）
    allc = {}
    for c, (mode, rank) in enumerate(CANDS):
        for model in ['llama', 'qwen']:
            idx = np.where(sel & (meta['model'] == model))[0]
            ex = block[idx, c, :, F_EXACT].reshape(-1).astype(np.float64)
            ac = block[idx, c, :, F_ERR].reshape(-1).astype(np.float64)
            g = ex <= 0.03
            allc[f'{model}.{mode}.r{rank}'] = {
                'frac_dir_ok_poly_kills': float((g & (ac > 0.03)).mean()),
                'frac_exact_le_0.03': float(g.mean()),
                'frac_actual_le_0.03': float((ac <= 0.03).mean())}
    out['all_candidates'] = allc
    return out


def bin_stats(x, y, edges, ylabel):
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (x >= lo) & (x < hi)
        if m.sum() == 0:
            rows.append(dict(lo=lo, hi=hi, n=0))
            continue
        rows.append(dict(lo=lo, hi=float(hi), n=int(m.sum()),
                         frac_of_rows=float(m.mean()),
                         **{f'{ylabel}_median': float(np.median(y[m])),
                            f'{ylabel}_mean': float(np.mean(y[m])),
                            f'{ylabel}_p90': float(np.percentile(y[m], 90))}))
    return rows


def residual_relations(block, meta, split='test'):
    sel = np.where(meta['split'] == split)[0]
    out = {}
    tr_edges = [0, .25, .5, 1, 2, 3, 5, 8, np.inf]
    pr_edges = [0, 1, 2, 4, 8, 16, 32, np.inf]
    for scope, cands in (('local_r8', [CANDS.index(('local_tilted', 8))]),
                         ('global_r8', [CANDS.index(('global', 8))]),
                         ('all_candidates', list(range(12)))):
        tr = np.concatenate([block[sel, c, :, F_TRUNC].reshape(-1) for c in cands]).astype(np.float64)
        pr = np.concatenate([block[sel, c, :, F_PROJ].reshape(-1) for c in cands]).astype(np.float64)
        ac = np.concatenate([block[sel, c, :, F_ERR].reshape(-1) for c in cands]).astype(np.float64)
        ex = np.concatenate([block[sel, c, :, F_EXACT].reshape(-1) for c in cands]).astype(np.float64)
        delta = ac - ex
        out[scope] = dict(
            n_rows=int(len(tr)),
            truncation_bins_vs_actual_minus_exact=bin_stats(tr, delta, tr_edges, 'delta'),
            truncation_bins_vs_actual=bin_stats(tr, ac, tr_edges, 'actual'),
            projection_bins_vs_exact=bin_stats(pr, ex, pr_edges, 'exact'),
            spearman_trunc_delta=spearman(tr, delta),
            spearman_proj_exact=spearman(pr, ex),
            spearman_trunc_actual=spearman(tr, ac),
            delta_median=float(np.median(delta)),
            delta_frac_positive=float((delta > 0).mean()))
    return out


def spearman(a, b, cap=400000, seed=0):
    rng = np.random.default_rng(seed)
    if len(a) > cap:
        i = rng.choice(len(a), cap, replace=False)
        a, b = a[i], b[i]
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    ra -= ra.mean(); rb -= rb.mean()
    d = float(np.sqrt((ra**2).sum() * (rb**2).sum()))
    return float((ra * rb).sum() / d) if d > 0 else None


def random_baseline_check(block, meta, files, split='test'):
    """random 的 exact-exp 是否与 rank 无关（≈ 只用 anchor+线性项、r=0 的基线）。"""
    sel = np.where(meta['split'] == split)[0]
    out = {}
    for model in ['llama', 'qwen']:
        idx = sel[meta['model'][sel] == model]
        e = {}
        for mode in MODES:
            for rank in RANKS:
                c = CANDS.index((mode, rank))
                v = block[idx, c, :, F_EXACT].reshape(-1).astype(np.float64)
                e[f'{mode}.r{rank}_exact_median'] = float(np.median(v))
                e[f'{mode}.r{rank}_exact_frac_le_0.03'] = float((v <= 0.03).mean())
        # 逐行 random r1 vs r8 的相对差
        c1, c8 = CANDS.index(('random', 1)), CANDS.index(('random', 8))
        v1 = block[idx, c1, :, F_EXACT].reshape(-1).astype(np.float64)
        v8 = block[idx, c8, :, F_EXACT].reshape(-1).astype(np.float64)
        rel = np.abs(v8 - v1) / np.maximum(v1, 1e-12)
        e['random_r1_vs_r8_rowwise_relative_diff_median'] = float(np.median(rel))
        e['random_r1_vs_r8_rowwise_relative_diff_p90'] = float(np.percentile(rel, 90))
        e['random_r8_over_r1_median_ratio'] = float(np.median(v8) / np.median(v1))
        c8l = CANDS.index(('local_tilted', 8))
        e['local_r8_over_random_r8_median_ratio'] = float(
            np.median(block[idx, c8l, :, F_EXACT]) / np.median(v8))
        out[model] = e
    return out


def tail_trace_pass(meta, files, split='test', limit=None):
    """读取 features[:,1]=log_tail_trace，量化各 mode/r 去掉了多少交互方差。"""
    idx = [i for i in range(len(files)) if meta['split'][i] == split]
    if limit:
        idx = idx[::max(1, len(idx) // limit)]
    acc = {}
    for i in idx:
        z = np.load(os.path.join(ARRAYS, files[i]))
        model = meta['model'][i]
        for mode in MODES:
            for rank in RANKS:
                tail = float(np.expm1(z[f'{mode}.r{rank}.features'][0, 1]))
                acc.setdefault((model, mode, rank), []).append(tail)
        z.close()
    out = {}
    for model in ['llama', 'qwen']:
        e = {}
        for mode in MODES:
            for rank in RANKS:
                v = np.array(acc.get((model, mode, rank), []))
                if len(v):
                    e[f'{mode}.r{rank}_tail_trace_median'] = float(np.median(v))
        # 用 random r=1 的尾迹近似"全部交互方差"（随机方向几乎不去掉方差）
        base = np.array(acc[(model, 'random', 1)])
        for mode in MODES:
            for rank in RANKS:
                v = np.array(acc[(model, mode, rank)])
                e[f'{mode}.r{rank}_tail_over_random_r1'] = float(np.median(v / base))
        e['n_windows_sampled'] = len(acc[(model, 'random', 1)])
        out[model] = e
    return out


def candidate_residual_medians(block, meta, split='test'):
    """每候选的截断项/投影残差/多项式-投影差的分位数（行汇总，未做 cluster 加权）。"""
    out = {}
    sel = meta['split'] == split
    for model in ['llama', 'qwen', 'both']:
        m = sel if model == 'both' else (sel & (meta['model'] == model))
        idx = np.where(m)[0]
        for c, (mode, rank) in enumerate(CANDS):
            sub = block[idx, c].reshape(-1, 5).astype(np.float64)
            out[f'{model}.{mode}.r{rank}'] = dict(
                trunc_abs_max_median=float(np.median(sub[:, F_TRUNC])),
                trunc_abs_max_p90=float(np.percentile(sub[:, F_TRUNC], 90)),
                proj_abs_max_median=float(np.median(sub[:, F_PROJ])),
                proj_abs_max_p90=float(np.percentile(sub[:, F_PROJ], 90)),
                poly_vs_projected_median=float(np.median(sub[:, F_PVP])),
                poly_vs_projected_mean=float(np.mean(sub[:, F_PVP])),
                poly_vs_projected_p90=float(np.percentile(sub[:, F_PVP], 90)),
                actual_median=float(np.median(sub[:, F_ERR])),
                exact_median=float(np.median(sub[:, F_EXACT])))
    return out


def window_aggregate(block, meta, qstart, split='test'):
    """quarter (w0) 与 late (w1) 两个窗口位置的总体对比。"""
    out = {}
    sel = meta['split'] == split
    for model in ['llama', 'qwen', 'both']:
        m = sel if model == 'both' else (sel & (meta['model'] == model))
        for window in ['w0', 'w1']:
            idx = np.where(m & (meta['window'] == window))[0]
            e = dict(n_windows=int(len(idx)), history_length_median=float(np.median(qstart[idx])))
            for tag, cand in (('local_r8', ('local_tilted', 8)), ('global_r8', ('global', 8)),
                              ('random_r8', ('random', 8)), ('local_r1', ('local_tilted', 1))):
                c = CANDS.index(cand)
                ex = block[idx, c, :, F_EXACT].reshape(-1).astype(np.float64)
                ac = block[idx, c, :, F_ERR].reshape(-1).astype(np.float64)
                tr = block[idx, c, :, F_TRUNC].reshape(-1).astype(np.float64)
                pr = block[idx, c, :, F_PROJ].reshape(-1).astype(np.float64)
                e[f'{tag}_exact_median'] = float(np.median(ex))
                e[f'{tag}_actual_median'] = float(np.median(ac))
                e[f'{tag}_exact_frac_le_0.03'] = float((ex <= 0.03).mean())
                e[f'{tag}_actual_frac_le_0.03'] = float((ac <= 0.03).mean())
                e[f'{tag}_trunc_abs_max_median'] = float(np.median(tr))
                e[f'{tag}_proj_abs_max_median'] = float(np.median(pr))
            out[f'{model}.{window}'] = e
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rows', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--tail-limit', type=int, default=600)
    a = ap.parse_args()
    block, meta, files, qstart = load(a.rows)
    res = dict(
        source=dict(arrays=ARRAYS, rows_file=a.rows, n_windows=int(block.shape[0]),
                    rows_per_window=int(block.shape[2]), candidates=[f'{m}.r{r}' for m, r in CANDS],
                    aggregation='cluster 内对全部行求统计量 -> 任务内 cluster 等权 -> 5 任务等权',
                    anchor_note='每窗口第 1 行是 anchor（理论精确），默认包含；main_table_test_no_anchor 为剔除版'),
        main_table_test=main_table(block, meta, 'test'),
        main_table_test_no_anchor=main_table(block, meta, 'test', exclude_anchor=True),
        main_table_train=main_table(block, meta, 'train'),
        main_table_calibration=main_table(block, meta, 'calibration'),
        random_baseline_check=random_baseline_check(block, meta, files, 'test'),
        tail_trace=tail_trace_pass(meta, files, 'test', a.tail_limit),
        layer_profile_test=layer_profile(block, meta, 'test'),
        task_window_profile_test=task_window_profile(block, meta, qstart, 'test'),
        window_aggregate_test=window_aggregate(block, meta, qstart, 'test'),
        candidate_residual_medians_test=candidate_residual_medians(block, meta, 'test'),
        direction_ok_poly_kills_test=direction_ok_poly_kills(block, meta, 'test'),
        direction_ok_poly_kills_train=direction_ok_poly_kills(block, meta, 'train'),
        residual_relations_test=residual_relations(block, meta, 'test'),
    )
    with open(a.out, 'w') as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
