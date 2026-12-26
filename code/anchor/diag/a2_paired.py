#!/usr/bin/env python3
"""S69 (round 1, review2 R2-M2 / D.8.4 / Q4 / F.3.1): paired per-row changes of the diagnostic error
and of the P2 error when the directions improve, on the SAME rows.

Test split (seq 4-7) from results/diag/A2_rows.npz (field 0 = normalized_error = P2 error,
field 1 = projected_exact_exp_normalized_error = exact-exponential diagnostic):
  main pair (decides the branch)  global r1        -> local_tilted r8
  descriptive pairs               local_tilted r1  -> local_tilted r8
                                  global r8        -> local_tilted r8
                                  local_tilted r4  -> local_tilted r8
Dev supplement from results/b0/{llama,qwen}/*.npz: local r1 -> local r16, diagnostic = exactexp,
operator = p2 and, separately, p4 = P2(t/2)^2 (aligned with tab:app_r_sweep).

dE = error(second candidate) - error(first candidate), row by row (negative = better).
Conventions (fixed in reviews/round1_steps.md S69 before this script was written):
  * means and CIs: every window contributes its 32 rows INCLUDING the block-first anchor row (both
    errors ~0 there, dE = 0), the convention of the numbers printed in Sec. 4, so the mean dE equals
    the difference of the two printed means; the anchor-free means (= 32/31 times) are a sensitivity.
  * row fractions and Spearman: rows 1-31 of every block only (the anchor row is excluded).
      p      = Pr(dE_diag < 0  and dE_P2 > 0)
      p'     = Pr(dE_diag < -.01 and dE_P2 > +.01)
      p_cond = p / Pr(dE_diag < 0)          (ratio of the two aggregated fractions)
  * aggregation: statistic over all rows of a cluster (task:seq) -> clusters equal within task ->
    tasks equal (a2_analyze.cluster_task_mean); 95% cluster bootstrap, 2000 resamples of clusters
    within task, seed 202609102 (same draws as b4_aggregate.cluster_bootstrap; one set of draws is
    shared by all statistics of one model/split so that ratios are resampled coherently).
  * Spearman: average ranks over rows 1-31, pooled per model and per task, computed with
    rankstats.spearman (the shared module every round-1 script imports, S07) and cross-checked against
    scipy.stats.spearmanr (the function the S69 spec names; max |diff| stored in the JSON); rows are not
    independent, so it is descriptive only.
Branch (main pair only): A if both models have mean dE_P2 < 0 and CI upper < 0; B if both have
mean dE_P2 > 0 and CI lower > 0; C otherwise.

Usage:  source code/env.sh
        OMP_NUM_THREADS=8 python3 code/anchor/diag/a2_paired.py --repo . --out results/round1/S69
Writes <out>/A2_paired.json and <out>/A2_paired.md.
"""
import argparse
import glob
import hashlib
import json
import os
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a2_analyze as A  # noqa: E402  (load, cluster_task_mean, CANDS, TASKS, field indices)
from rankstats import spearman  # noqa: E402  (plan-wide average-rank Spearman, step S07; code/anchor)

SEED = 202609102
REPS = 2000
TEST_SEQS = (4, 5, 6, 7)
DEV_SEQS = (0, 1, 2, 3)
THR = 0.01
MAIN_PAIR = (('global', 1), ('local_tilted', 8))
TEST_PAIRS = [MAIN_PAIR,
              (('local_tilted', 1), ('local_tilted', 8)),
              (('global', 8), ('local_tilted', 8)),
              (('local_tilted', 4), ('local_tilted', 8))]
# acceptance (a): main_table_test values printed in Sec. 4 (actual_mean / exact_exp_mean)
PRINTED = {'llama.global.r1': ('.0806', '.0701'), 'llama.local_tilted.r8': ('.0695', '.0205'),
           'qwen.global.r1': ('.0810', '.0749'), 'qwen.local_tilted.r8': ('.0653', '.0268')}
DEV_KEYS = ['local.r1.exactexp', 'local.r1.p2', 'local.r1.p4',
            'local.r16.exactexp', 'local.r16.p2', 'local.r16.p4']


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def f4(x):
    """4-decimal string in the paper's style (.0123 / -.0123)."""
    s = f'{x:.4f}'
    return s.replace('0.', '.', 1)


class ClusterBoot:
    """Point estimate = a2_analyze.cluster_task_mean; bootstrap draws identical to
    b4_aggregate.cluster_bootstrap (tasks sorted, clusters sorted within task, one rng)."""

    def __init__(self, clusters, reps=REPS, seed=SEED):
        self.clusters = sorted(set(clusters))
        tasks = defaultdict(list)
        for c in self.clusters:
            tasks[c.split(':')[0]].append(c)
        self.tasks = dict(sorted(tasks.items()))
        rng = np.random.default_rng(seed)
        self.idx = {t: rng.integers(0, len(cs), size=(reps, len(cs))) for t, cs in self.tasks.items()}

    def samples(self, by_cluster):
        per_task = []
        for t, cs in self.tasks.items():
            v = np.array([by_cluster[c] for c in cs], dtype=np.float64)
            per_task.append(v[self.idx[t]].mean(axis=1))
        return np.mean(per_task, axis=0)

    def stat(self, by_cluster):
        est, per_task = A.cluster_task_mean(by_cluster)
        s = self.samples(by_cluster)
        lo, hi = np.quantile(s, [.025, .975]).tolist()
        return dict(estimate=est, ci95=[lo, hi], per_task=per_task), s


def per_cluster_mean(values, win_cluster):
    """values: (n_windows, n_rows) -> {cluster: mean over all rows of its windows}"""
    out = {}
    for c in np.unique(win_cluster):
        out[str(c)] = float(values[win_cluster == c].mean())
    return out


def paired_stats(ea_diag, ea_op, eb_diag, eb_op, win_cluster, win_task, boot):
    """e*_*: (n_windows, 32) float64 row errors of candidates a (before) and b (after)."""
    d_diag = eb_diag - ea_diag
    d_op = eb_op - ea_op
    res = {}
    # means, with anchor row (the Sec. 4 convention) and without it (sensitivity)
    for tag, sl in (('with_anchor', slice(0, 32)), ('no_anchor', slice(1, 32))):
        e = {}
        for name, v in (('mean_dE_diag', d_diag[:, sl]), ('mean_dE_P2', d_op[:, sl]),
                        ('mean_diag_before', ea_diag[:, sl]), ('mean_diag_after', eb_diag[:, sl]),
                        ('mean_P2_before', ea_op[:, sl]), ('mean_P2_after', eb_op[:, sl])):
            st, _ = boot.stat(per_cluster_mean(v, win_cluster))
            if not name.startswith('mean_dE'):
                st = dict(estimate=st['estimate'])
            e[name] = st
        res[tag] = e
    r = res['with_anchor']['mean_dE_P2']['estimate']
    res['no_over_with_anchor_ratio_dE_P2'] = (res['no_anchor']['mean_dE_P2']['estimate'] / r) if r else None
    # row fractions on rows 1-31
    dd, dp = d_diag[:, 1:], d_op[:, 1:]
    fr = {}
    samp = {}
    for name, mask in (('frac_diag_falls', dd < 0),
                       ('frac_P2_rises', dp > 0),
                       ('p_diag_falls_P2_rises', (dd < 0) & (dp > 0)),
                       ('p_prime_diag_falls_gt_.01_P2_rises_gt_.01', (dd < -THR) & (dp > THR)),
                       ('frac_both_fall', (dd < 0) & (dp < 0)),
                       ('frac_P2_rises_gt_.01', dp > THR),
                       ('frac_diag_falls_gt_.01', dd < -THR)):
            st, s = boot.stat(per_cluster_mean(mask.astype(np.float64), win_cluster))
            fr[name] = st
            samp[name] = s
    num, den = fr['p_diag_falls_P2_rises']['estimate'], fr['frac_diag_falls']['estimate']
    rs = samp['p_diag_falls_P2_rises'] / samp['frac_diag_falls']
    fr['p_cond_P2_rises_given_diag_falls'] = dict(
        estimate=num / den, ci95=np.quantile(rs, [.025, .975]).tolist(),
        definition='p / Pr(dE_diag<0), ratio of the two aggregated fractions; CI from the same resamples')
    numq, denq = fr['p_prime_diag_falls_gt_.01_P2_rises_gt_.01']['estimate'], fr['frac_diag_falls_gt_.01']['estimate']
    rq = samp['p_prime_diag_falls_gt_.01_P2_rises_gt_.01'] / samp['frac_diag_falls_gt_.01']
    fr['p_prime_cond_given_diag_falls_gt_.01'] = dict(
        estimate=numq / denq, ci95=np.quantile(rq, [.025, .975]).tolist(),
        definition="p' / Pr(dE_diag<-.01), same construction")
    res['row_fractions_rows_1_31'] = fr
    # Spearman over rows 1-31 (descriptive; rows are not independent)
    sp = {'pooled': spearman(dd.ravel(), dp.ravel()), 'per_task': {}}
    diffs = [abs(sp['pooled'] - float(spearmanr(dd.ravel(), dp.ravel()).correlation))]
    for t in A.TASKS:
        m = win_task == t
        if m.any():
            sp['per_task'][t] = spearman(dd[m].ravel(), dp[m].ravel())
            diffs.append(abs(sp['per_task'][t] - float(spearmanr(dd[m].ravel(), dp[m].ravel()).correlation)))
    sp['n_rows_pooled'] = int(dd.size)
    sp['max_abs_diff_vs_scipy_spearmanr'] = float(max(diffs))
    res['spearman_rows_1_31'] = sp
    res['n_windows'] = int(ea_diag.shape[0])
    res['n_clusters'] = len(boot.clusters)
    return res


def run_test(repo):
    rows_path = os.path.join(repo, 'results/diag/A2_rows.npz')
    block, meta, files, _ = A.load(rows_path)
    dec = json.load(open(os.path.join(repo, 'results/diag/A2_decomposition.json')))
    out = {'pairs': {}, 'check_main_table_test': {}}
    for model in ('llama', 'qwen'):
        idx = np.where((meta['split'] == 'test') & (meta['model'] == model))[0]
        assert sorted(set(meta['seqidx'][idx].tolist())) == list(TEST_SEQS)
        wc, wt = meta['cluster'][idx], meta['task'][idx]
        boot = ClusterBoot(wc.tolist())
        # acceptance (a): reproduce main_table_test actual_mean / exact_exp_mean (a2_analyze.agg convention)
        cf = np.repeat(wc, 32)
        for (mode, rank) in (('global', 1), ('local_tilted', 8)):
            c = A.CANDS.index((mode, rank))
            key = f'{model}.{mode}.r{rank}'
            got = {}
            for fld, name in ((A.F_ERR, 'actual_mean'), (A.F_EXACT, 'exact_exp_mean')):
                v = block[idx, c, :, fld].reshape(-1).astype(np.float64)
                got[name] = A.agg(v, cf, lambda a: float(np.mean(a)))[0]
            ref = dec['main_table_test'][key]
            out['check_main_table_test'][key] = dict(
                actual_mean=got['actual_mean'], exact_exp_mean=got['exact_exp_mean'],
                json_actual_mean=ref['actual_mean'], json_exact_exp_mean=ref['exact_exp_mean'],
                abs_diff_actual=abs(got['actual_mean'] - ref['actual_mean']),
                abs_diff_exact=abs(got['exact_exp_mean'] - ref['exact_exp_mean']),
                printed=list(PRINTED[key]),
                match_4dp=[f4(got['actual_mean']), f4(got['exact_exp_mean'])] == list(PRINTED[key]))
        for (a, b) in TEST_PAIRS:
            ca, cb = A.CANDS.index(a), A.CANDS.index(b)
            ea = block[idx, ca].astype(np.float64)   # (n, 32, 5)
            eb = block[idx, cb].astype(np.float64)
            st = paired_stats(ea[:, :, A.F_EXACT], ea[:, :, A.F_ERR], eb[:, :, A.F_EXACT], eb[:, :, A.F_ERR],
                              wc, wt, boot)
            key_a, key_b = f'{model}.{a[0]}.r{a[1]}', f'{model}.{b[0]}.r{b[1]}'
            if key_a in dec['main_table_test'] and key_b in dec['main_table_test']:
                ta, tb = dec['main_table_test'][key_a], dec['main_table_test'][key_b]
                st['check_vs_main_table_test'] = dict(
                    table_diff_P2=tb['actual_mean'] - ta['actual_mean'],
                    table_diff_diag=tb['exact_exp_mean'] - ta['exact_exp_mean'],
                    abs_err_P2=abs(st['with_anchor']['mean_dE_P2']['estimate'] - (tb['actual_mean'] - ta['actual_mean'])),
                    abs_err_diag=abs(st['with_anchor']['mean_dE_diag']['estimate'] - (tb['exact_exp_mean'] - ta['exact_exp_mean'])))
            out['pairs'].setdefault(f'{a[0]}.r{a[1]}->{b[0]}.r{b[1]}', {})[model] = st
        if model == 'llama':
            # the shared draws reproduce b4_aggregate.cluster_bootstrap exactly
            try:
                import b4_aggregate as B4
                v = block[idx, A.CANDS.index(MAIN_PAIR[1]), :, A.F_ERR].astype(np.float64) - \
                    block[idx, A.CANDS.index(MAIN_PAIR[0]), :, A.F_ERR].astype(np.float64)
                pc = per_cluster_mean(v, wc)
                ref = B4.cluster_bootstrap(pc)
                mine, _ = boot.stat(pc)
                out['check_bootstrap_equals_b4_aggregate'] = dict(
                    b4=ref['ci95'], here=mine['ci95'], identical=ref['ci95'] == mine['ci95'])
            except ImportError as exc:  # pragma: no cover
                out['check_bootstrap_equals_b4_aggregate'] = dict(error=str(exc))
    out['inputs'] = dict(rows=dict(path='results/diag/A2_rows.npz', sha256=sha256(rows_path)),
                         decomposition=dict(path='results/diag/A2_decomposition.json',
                                            sha256=sha256(os.path.join(repo, 'results/diag/A2_decomposition.json'))))
    return out


def load_b0(repo):
    data = {}
    for model in ('llama', 'qwen'):
        paths = sorted(glob.glob(os.path.join(repo, 'results/b0', model, '*.npz')))
        arr = {k: [] for k in DEV_KEYS}
        cl, tk = [], []
        for p in paths:
            base = os.path.basename(p)[:-4]
            _, taskseq, _layer, _head, _win = base.split('.')
            task, seq = taskseq.rsplit('_', 1)
            assert int(seq) in DEV_SEQS, p
            cl.append(f'{task}:{int(seq)}')
            tk.append(task)
            with np.load(p) as z:
                for k in DEV_KEYS:
                    arr[k].append(z['err.' + k])
        h = hashlib.sha256()
        for k in DEV_KEYS:
            arr[k] = np.stack(arr[k]).astype(np.float64)
            h.update(arr[k].tobytes())
        data[model] = dict(arr=arr, cluster=np.array(cl), task=np.array(tk), n_files=len(paths),
                           digest=h.hexdigest(),
                           names_digest=hashlib.sha256('\n'.join(os.path.basename(p) for p in paths).encode()).hexdigest())
    return data


def run_dev(repo):
    data = load_b0(repo)
    agg = json.load(open(os.path.join(repo, 'results/b0/aggregate.json')))
    table = {(r[0], r[1], r[2], r[3]): r[4] for r in agg['direction_table']}
    # full-precision reference: mean of per-window err_mean from summary_shard0.jsonl (b0_aggregate convention)
    out = {'pairs': {}, 'check_b0_direction_table': {}, 'inputs': {}}
    for model, d in data.items():
        rows = [json.loads(line) for line in open(os.path.join(repo, 'results/b0', model, 'summary_shard0.jsonl'))]
        for k in DEV_KEYS:
            basis, rr, impl = k.split('.')
            mine = float(d['arr'][k].mean())                       # pooled = cluster->task (balanced design)
            ref = float(np.mean([r['err_mean'][k] for r in rows]))
            out['check_b0_direction_table'][f'{model}.{k}'] = dict(
                mean_from_npz=mine, mean_of_summary_err_mean=ref, abs_diff=abs(mine - ref),
                table=table[(model, basis, int(rr[1:]), impl)],
                match_4dp=f'{mine:.4f}' == table[(model, basis, int(rr[1:]), impl)])
        boot = ClusterBoot(d['cluster'].tolist())
        for op in ('p2', 'p4'):
            a = d['arr']
            st = paired_stats(a['local.r1.exactexp'], a[f'local.r1.{op}'], a['local.r16.exactexp'], a[f'local.r16.{op}'],
                              d['cluster'], d['task'], boot)
            st['balanced_design_note'] = ('every dev cluster has the same number of windows, so the cluster->task '
                                          'mean equals the pooled window mean of b0_aggregate (tab:app_r_sweep)')
            out['pairs'].setdefault(f'local.r1->local.r16 [{op}]', {})[model] = st
        out['inputs'][model] = dict(n_npz=d['n_files'], sha256_of_extracted_float64_arrays=d['digest'],
                                    sha256_of_sorted_file_names=d['names_digest'],
                                    arrays=['err.' + k for k in DEV_KEYS])
    out['inputs']['aggregate'] = dict(path='results/b0/aggregate.json',
                                      sha256=sha256(os.path.join(repo, 'results/b0/aggregate.json')))
    return out


def branch(test):
    main = test['pairs'][f'{MAIN_PAIR[0][0]}.r{MAIN_PAIR[0][1]}->{MAIN_PAIR[1][0]}.r{MAIN_PAIR[1][1]}']
    v = {m: main[m]['with_anchor']['mean_dE_P2'] for m in ('llama', 'qwen')}
    if all(x['estimate'] < 0 and x['ci95'][1] < 0 for x in v.values()):
        br = 'A'
    elif all(x['estimate'] > 0 and x['ci95'][0] > 0 for x in v.values()):
        br = 'B'
    else:
        br = 'C'
    return dict(rule='main pair global.r1->local_tilted.r8 only, with-anchor convention: A if both models mean '
                     'dE_P2<0 and CI upper<0; B if both >0 and CI lower>0; C otherwise',
                decided_by={m: dict(mean_dE_P2=x['estimate'], ci95=x['ci95']) for m, x in v.items()},
                branch=br)


def text_numbers(test, dev):
    """Numbers for the pre-written sentences (magnitudes, paper style)."""
    main = test['pairs']['global.r1->local_tilted.r8']
    t = {}
    for m in ('llama', 'qwen'):
        w = main[m]['with_anchor']
        fr = main[m]['row_fractions_rows_1_31']
        t[m] = dict(
            X_P2_decrease=f4(-w['mean_dE_P2']['estimate']),
            X_ci_decrease=[f4(-w['mean_dE_P2']['ci95'][1]), f4(-w['mean_dE_P2']['ci95'][0])],
            Z_diag_decrease=f4(-w['mean_dE_diag']['estimate']),
            Z_ci_decrease=[f4(-w['mean_dE_diag']['ci95'][1]), f4(-w['mean_dE_diag']['ci95'][0])],
            rho=f"{main[m]['spearman_rows_1_31']['pooled']:.2f}".replace('0.', '.', 1),
            printed_difference_P2=f4(float(PRINTED[f'{m}.global.r1'][0]) - float(PRINTED[f'{m}.local_tilted.r8'][0])),
            printed_difference_diag=f4(float(PRINTED[f'{m}.global.r1'][1]) - float(PRINTED[f'{m}.local_tilted.r8'][1])),
            p_pct=f"{100 * fr['p_diag_falls_P2_rises']['estimate']:.1f}",
            p_prime_pct=f"{100 * fr['p_prime_diag_falls_gt_.01_P2_rises_gt_.01']['estimate']:.1f}",
            p_cond_pct=f"{100 * fr['p_cond_P2_rises_given_diag_falls']['estimate']:.1f}")
    t['convention'] = ('X, Z and their CIs: with-anchor means (Sec. 4 convention; X, Z equal the differences '
                       'of the unrounded main_table_test means, so they can differ from the difference of the '
                       'printed 4-decimal means by one unit in the last place, see printed_difference_*); '
                       'p, p\', rho: rows 1-31 of each block')
    return t


def write_md(res, path):
    L = ['# A2_paired: same-row paired changes (S69)', '',
         f"Branch (main pair only): **{res['branch']['branch']}** — {res['branch']['rule']}", '',
         'dE = after − before on the same row (negative = lower error). Means/CIs: 32 rows per window incl. the '
         'anchor row (Sec. 4 convention); `no-anchor` = rows 1–31 (= 32/31 ×). Fractions and Spearman: rows 1–31. '
         'Aggregation cluster→task equal; 95% cluster bootstrap within task, 2000 resamples, seed 202609102.', '']

    def ci(s):
        return f"{s['estimate']:+.4f} [{s['ci95'][0]:+.4f}, {s['ci95'][1]:+.4f}]"

    def pc(s):
        return f"{100 * s['estimate']:.1f}% [{100 * s['ci95'][0]:.1f}, {100 * s['ci95'][1]:.1f}]"
    for split, blk in (('Test split (A2_rows.npz, seq 4–7)', res['test']), ('Dev split (b0, seq 0–3)', res['dev'])):
        L += [f'## {split}', '',
              '| pair | model | mean dE_P2 (with anchor) | mean dE_diag (with anchor) | dE_P2 no-anchor | '
              'p: diag↓ & P2↑ | p′ (±.01) | p / Pr(diag↓) | Pr(diag↓) | Spearman (pooled) |',
              '|---|---|---|---|---|---|---|---|---|---|']
        for pair, per in blk['pairs'].items():
            for m, st in per.items():
                w, n, fr = st['with_anchor'], st['no_anchor'], st['row_fractions_rows_1_31']
                L.append(f"| {pair} | {m} | {ci(w['mean_dE_P2'])} | {ci(w['mean_dE_diag'])} | "
                         f"{n['mean_dE_P2']['estimate']:+.4f} | {pc(fr['p_diag_falls_P2_rises'])} | "
                         f"{pc(fr['p_prime_diag_falls_gt_.01_P2_rises_gt_.01'])} | "
                         f"{pc(fr['p_cond_P2_rises_given_diag_falls'])} | {pc(fr['frac_diag_falls'])} | "
                         f"{st['spearman_rows_1_31']['pooled']:.3f} |")
        L.append('')
        L += ['Per-task Spearman (rows 1–31):', '', '| pair | model | ' + ' | '.join(A.TASKS) + ' |',
              '|---|---|' + '---|' * len(A.TASKS)]
        for pair, per in blk['pairs'].items():
            for m, st in per.items():
                sp = st['spearman_rows_1_31']['per_task']
                L.append(f'| {pair} | {m} | ' + ' | '.join(f'{sp[t]:.3f}' for t in A.TASKS) + ' |')
        L += ['', 'Per-task mean dE_P2 / dE_diag (with anchor):', '',
              '| pair | model | ' + ' | '.join(A.TASKS) + ' |', '|---|---|' + '---|' * len(A.TASKS)]
        for pair, per in blk['pairs'].items():
            for m, st in per.items():
                a = st['with_anchor']['mean_dE_P2']['per_task']
                b = st['with_anchor']['mean_dE_diag']['per_task']
                L.append(f'| {pair} | {m} | ' + ' | '.join(f'{a[t]:+.4f} / {b[t]:+.4f}' for t in A.TASKS) + ' |')
        L.append('')
    L += ['## Checks', '', '| check | value |', '|---|---|']
    for k, v in res['test']['check_main_table_test'].items():
        L.append(f"| main_table_test {k} actual/exact_exp | {v['actual_mean']:.6f} / {v['exact_exp_mean']:.6f} "
                 f"(printed {v['printed'][0]} / {v['printed'][1]}, 4dp match {v['match_4dp']}, "
                 f"|Δ| {max(v['abs_diff_actual'], v['abs_diff_exact']):.1e}) |")
    for m, st in res['test']['pairs']['global.r1->local_tilted.r8'].items():
        c = st['check_vs_main_table_test']
        L.append(f"| main pair {m}: |mean dE − table difference| (P2 / diag) | {c['abs_err_P2']:.1e} / {c['abs_err_diag']:.1e} |")
    L.append(f"| bootstrap draws = b4_aggregate.cluster_bootstrap | {res['test']['check_bootstrap_equals_b4_aggregate'].get('identical')} |")
    for k, v in res['dev']['check_b0_direction_table'].items():
        L.append(f"| b0 direction_table {k} | {v['mean_from_npz']:.6f} (table {v['table']}, 4dp match {v['match_4dp']}, "
                 f"|Δ| vs summary {v['abs_diff']:.1e}) |")
    L += ['', '## Numbers for the pre-written sentence (branch ' + res['branch']['branch'] + ')', '',
          '```', json.dumps(res['text_numbers'], indent=1, ensure_ascii=False), '```', '']
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', default='.')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    repo = os.path.abspath(a.repo)
    os.makedirs(a.out, exist_ok=True)
    test = run_test(repo)
    dev = run_dev(repo)
    res = dict(
        meta=dict(step='S69', script='code/anchor/diag/a2_paired.py', seed=SEED, reps=REPS,
                  error_fields=dict(P2='normalized_error (A2 field 0) / b0 err.*.p2 or .p4',
                                    diag='projected_exact_exp_normalized_error (A2 field 1) / b0 err.*.exactexp'),
                  sign='dE = error(after) - error(before); negative = lower error',
                  text_convention=('paper text uses the WITH-ANCHOR means and CIs (32 rows per window, the '
                                   'convention of the Sec. 4 numbers); no_anchor means are a sensitivity '
                                   '(= 32/31 x); row fractions and Spearman use rows 1-31 only'),
                  aggregation='cluster (task:seq) -> task equal -> overall; 95% cluster bootstrap within task',
                  spearman=('average ranks (rankstats.spearman; cross-checked against scipy.stats.spearmanr), '
                            'rows 1-31, descriptive (rows not independent)')),
        branch=branch(test), test=test, dev=dev)
    res['text_numbers'] = text_numbers(test, dev)
    with open(os.path.join(a.out, 'A2_paired.json'), 'w', encoding='utf-8') as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)
    write_md(res, os.path.join(a.out, 'A2_paired.md'))
    print('branch', res['branch']['branch'], json.dumps(res['branch']['decided_by']))
    print('wrote', os.path.join(a.out, 'A2_paired.json'))


if __name__ == '__main__':
    main()
