#!/usr/bin/env python3
"""A2 第一步：遍历 H2 全部窗口 npz，生成窗口×候选汇总表 + 行级紧凑数组。

用法：
  OMP_NUM_THREADS=2 python3 a2_extract.py --shard i --shards n --out DIR
  OMP_NUM_THREADS=2 python3 a2_extract.py --merge --shards n --out DIR

输出：
  DIR/A2_window_summary.csv        窗口×候选一行
  DIR/A2_rows.npz                  行级数组（10240, 12, 32）float32
只读主战役产物，不写任何 claude.private 之外的文件。
"""
import argparse, csv, glob, os, sys
import numpy as np

ARRAYS = 'results/structure_campaign_20260910/h2/arrays'
MODES = ['global', 'local_tilted', 'random']
RANKS = [1, 2, 4, 8]
CANDS = [(m, r) for m in MODES for r in RANKS]           # 12，顺序固定
ROW_FIELDS = ['normalized_error', 'projected_exact_exp_normalized_error',
              'polynomial_vs_projected_normalized_error',
              'truncation_abs_max', 'projection_abs_max']
SPLIT = {0: 'train', 1: 'train', 2: 'calibration', 3: 'calibration',
         4: 'test', 5: 'test', 6: 'test', 7: 'test'}

HEADER = (['unit', 'model', 'task', 'seqidx', 'split', 'cluster', 'layer', 'head',
           'window', 'q_start', 'mode', 'rank', 'n_rows']
          + [f'err_{s}' for s in ('mean', 'median', 'max', 'frac_le_0.01', 'frac_le_0.03', 'frac_le_0.10')]
          + [f'exact_{s}' for s in ('mean', 'median', 'max', 'frac_le_0.01', 'frac_le_0.03', 'frac_le_0.10')]
          + ['poly_vs_proj_mean',
             'trunc_abs_max_median', 'trunc_abs_max_max',
             'proj_abs_max_median', 'proj_abs_max_max',
             'safe_bound_median', 'explicit_kl_median', 'logratio_pos_tail_median'])


def parse_unit(path):
    """llama.fwe_0.L0.h12.w0.npz -> 元信息。task 自身可能含下划线（lb_hotpotqa）。"""
    base = os.path.basename(path)[:-4]                    # 去 .npz
    stem, window = base.rsplit('.', 1)                    # w0 / w1
    unit = stem
    model, rest = unit.split('.', 1)
    taskseq, layer, head = rest.split('.')
    task, seqidx = taskseq.rsplit('_', 1)
    seqidx = int(seqidx)
    return dict(unit=unit, model=model, task=task, seqidx=seqidx, split=SPLIT[seqidx],
                cluster=f'{task}:{seqidx}', layer=int(layer[1:]), head=int(head[1:]),
                window=window)


def stats(a):
    return [float(a.mean()), float(np.median(a)), float(a.max()),
            float((a <= 0.01).mean()), float((a <= 0.03).mean()), float((a <= 0.10).mean())]


def run_shard(files, out, shard):
    rows = []
    nf = len(files)
    block = np.zeros((nf, 12, 32, len(ROW_FIELDS)), dtype=np.float32)
    qstarts = np.zeros(nf, dtype=np.int64)
    for i, path in enumerate(files):
        meta = parse_unit(path)
        z = np.load(path)
        qi = z['query_indices']
        q_start = int(qi[0])
        qstarts[i] = q_start
        for c, (mode, rank) in enumerate(CANDS):
            key = f'{mode}.r{rank}'
            vals = {f: np.asarray(z[f'{key}.{f}'], dtype=np.float64) for f in ROW_FIELDS}
            for j, f in enumerate(ROW_FIELDS):
                block[i, c, :, j] = vals[f]
            err = vals['normalized_error']
            exact = vals['projected_exact_exp_normalized_error']
            trunc = vals['truncation_abs_max']
            proj = vals['projection_abs_max']
            rows.append([meta['unit'], meta['model'], meta['task'], meta['seqidx'], meta['split'],
                         meta['cluster'], meta['layer'], meta['head'], meta['window'], q_start,
                         mode, rank, len(err)]
                        + stats(err) + stats(exact)
                        + [float(vals['polynomial_vs_projected_normalized_error'].mean()),
                           float(np.median(trunc)), float(trunc.max()),
                           float(np.median(proj)), float(proj.max()),
                           float(np.median(z[f'{key}.safe_bound'])),
                           float(np.median(z[f'{key}.explicit_kl'])),
                           float(np.median(z[f'{key}.total_logratio_positive_tail']))])
        z.close()
    with open(os.path.join(out, f'part_{shard}.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(HEADER)
        w.writerows(rows)
    np.savez_compressed(os.path.join(out, f'part_{shard}.npz'),
                        block=block, q_start=qstarts,
                        files=np.array([os.path.basename(p) for p in files]))


def merge(out, shards, files):
    with open(os.path.join(out, 'A2_window_summary.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(HEADER)
        for s in range(shards):
            with open(os.path.join(out, f'part_{s}.csv')) as g:
                r = csv.reader(g)
                next(r)
                w.writerows(r)
    blocks, qs, fl = [], [], []
    for s in range(shards):
        d = np.load(os.path.join(out, f'part_{s}.npz'))
        blocks.append(d['block']); qs.append(d['q_start']); fl.append(d['files'])
    np.savez(os.path.join(out, 'A2_rows.npz'),
             block=np.concatenate(blocks), q_start=np.concatenate(qs),
             files=np.concatenate(fl),
             cand_mode=np.array([m for m, _ in CANDS]),
             cand_rank=np.array([r for _, r in CANDS]),
             row_fields=np.array(ROW_FIELDS))
    print('merged', sum(len(b) for b in blocks), 'windows')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--shards', type=int, default=4)
    ap.add_argument('--out', required=True)
    ap.add_argument('--merge', action='store_true')
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(ARRAYS, '*.npz')))
    assert len(files) == 10240, len(files)
    os.makedirs(a.out, exist_ok=True)
    if a.merge:
        merge(a.out, a.shards, files)
        return
    mine = [f for i, f in enumerate(files) if i % a.shards == a.shard]
    run_shard(mine, a.out, a.shard)
    print('shard', a.shard, 'done', len(mine))


if __name__ == '__main__':
    main()
