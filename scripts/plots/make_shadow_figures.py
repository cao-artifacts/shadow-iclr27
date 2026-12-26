#!/usr/bin/env python3
"""只从新工作区的复制结果生成五张一排四栏的正文矢量图，并导出逐点来源。

shadow_teaser    §1  全文一图：固定秩 r=8 的方向收益 / 1/128 的基 / 精算同一支持的闭合 / 资源与任务边界
shadow_gap       §3  方向收益 / 秩扫描 / 状态预算 / 核两侧失真
shadow_geometry  §4  少数 key 的基 / 方差捕获 / 共享质量与 sink / 多项式的失败落在少数 key 上
shadow_budget    §5  同存储 / 同算术 / 每块浮点数前沿 / 预算随历史长度增长
shadow_model     §6  问题行需要的 key 数 / 开发集逐任务（两模型） / 新输入逐任务差值（三模型）

旧的两栏版本存档在 archive/make_shadow_figures_v1_two_panel.py。
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
import numpy as np

from style_kernel import apply_figure_style

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'figures'
MODELS = ('llama', 'qwen')
PALETTE = {'llama': '#0072B2', 'qwen': '#D55E00', 'mistral': '#009E73'}
LIGHT = {'llama': '#BFD3E6', 'qwen': '#F2C6A8'}
MARKERS = {'llama': 'o', 'qwen': 's', 'mistral': '^'}
NAMES = {'llama': 'Llama', 'qwen': 'Qwen', 'mistral': 'Mistral'}
GREY = '#6B6B6B'
SOURCES = {
 'paired': 'results/round1/S69/A2_paired.json',
 'kernels': 'results/round1/S21/e3_kernels/aggregate.json',
 'geometry': 'results/round1/S22/aggregate.json',
 'budget': 'results/round1/S75/aggregate.json',
 'numbers': 'results/paper_numbers.json',
 'capture': 'results/round1/S39/figure_data.json',
 'frontier': 'results/round1/S40/frontier.json',
 'scaling': 'results/round1/S27/aggregate.json',
 'e2e_llama': 'results/e2e_r2/fd_llama3b_16k/summary.json',
 'e2e_qwen': 'results/e2e_r2/fd_qwen8b_16k/summary.json',
 'pertask': 'results/round1/S08/pertask_stats.json',
 'fresh': 'results/shadow_fresh/summary.json',
 't6': 'results/round2/T6/aggregate.json',
}
WIDTH_MM, HEIGHT_MM = 140, 43


def load_sources():
    data, provenance = {}, {}
    for key, rel in SOURCES.items():
        p = ROOT / rel
        if not p.is_file() or p.is_symlink():
            raise RuntimeError(f'必须读取工作区内普通复制文件：{p}')
        raw = p.read_bytes()
        data[key] = json.loads(raw)
        provenance[key] = {'path': rel, 'sha256': hashlib.sha256(raw).hexdigest()}
    return data, provenance


# ----------------------------------------------------------------------------- 数据抽取
def extract(data):
    v = {'gap': {'paired': {}, 'kernels': {}, 'rsweep': {}, 'sign': {}},
         'geometry': {}, 'closure': {}, 'capture': {}, 'frontier': {}, 'scaling': {},
         'question': {}, 'dev_tasks': {}, 'fresh': {}}
    for model in MODELS:
        pair = data['paired']['test']['pairs']['global.r1->local_tilted.r8'][model]
        v['gap']['paired'][model] = {
            'source': f"paired:test.pairs.global.r1->local_tilted.r8.{model}.with_anchor",
            'n_windows': pair['n_windows'], 'n_clusters': pair['n_clusters'],
            'exact_exp': pair['with_anchor']['mean_dE_diag'], 'p2': pair['with_anchor']['mean_dE_P2']}
        pair8 = data['paired']['test']['pairs']['global.r8->local_tilted.r8'][model]
        v['gap'].setdefault('paired_r8', {})[model] = {
            'source': f"paired:test.pairs.global.r8->local_tilted.r8.{model}.with_anchor (fixed rank eight, test split)",
            'n_windows': pair8['n_windows'], 'n_clusters': pair8['n_clusters'],
            'exact_exp': pair8['with_anchor']['mean_dE_diag'], 'p2': pair8['with_anchor']['mean_dE_P2']}
        v['gap']['kernels'][model] = {}
        for key in ('diag', 'p2', 'p2s2', 'p2s4', 'taylor4', 'taylor6', 'taylor8'):
            level = data['kernels']['levels'][key]
            v['gap']['kernels'][model][key] = {'source': f'kernels:levels.{key}.{model}',
                                              'features': level['features'], **level[model]}
        rows = data['numbers']['b0_direction']
        pick = lambda basis, d, kern: float(next(r for r in rows if r[0] == model and r[1] == basis and r[2] == d and r[3] == kern)[4])
        v['gap']['rsweep'][model] = {
            'source': 'numbers:b0_direction (development split, mean L2/Vmax)', 'r': [1, 2, 4, 8, 16],
            'local_exact': [pick('local', d, 'exactexp') for d in (1, 2, 4, 8, 16)],
            'global_exact': [pick('global', d, 'exactexp') for d in (1, 2, 4, 8, 16)],
            'local_p2': [pick('local', d, 'p2') for d in (1, 2, 4, 8, 16)]}
        v['gap']['sign'][model] = {}
        for key in ('p2', 'p2s2'):
            s = data['kernels']['sign_split'][key]['with_anchor_rows'][model]
            v['gap']['sign'][model][key] = {'source': f'kernels:sign_split.{key}.with_anchor_rows.{model}',
                                            'g_neg': s['g_neg'], 'g_neg_ci95': s['g_neg_ci95'],
                                            'g_pos': s['g_pos'], 'g_pos_ci95': s['g_pos_ci95']}
        base = f'test.{model}.1/128'
        control = data['geometry']['controls'][base]
        v['geometry'][model] = {
            'error': {k: {'source': f'geometry:controls.{base}.levels.{k}', **control['levels'][k]}
                      for k in ('local', 'restricted', 'global', 'unif', 'tail')},
            'capture': {k: {'source': f'geometry:controls.{base}.geometry_medians.{k}.cap',
                            'median': control['geometry_medians'][k]['cap']} for k in ('restricted', 'unif', 'tail')}}
        # 精算 top-N/128 后，同样的 P2 只用于其余 key：S21 levels；drop 来自 S75 levels。
        lv = data['kernels']['levels']
        drop = data['budget']['levels'][f'{model}|a1.f0.007812.drop']
        v['closure'][model] = {
            'p2_all': {'source': f'kernels:levels.p2.{model}', 'mean': lv['p2'][model]['mean'], 'ci95': lv['p2'][model]['ci95']},
            'drop': {'source': f'budget:levels.{model}|a1.f0.007812.drop', 'mean': drop['estimate'], 'ci95': drop['ci95']},
            'zero': {'source': f'kernels:levels.gate128_zero.{model}', 'mean': lv['gate128_zero'][model]['mean'], 'ci95': lv['gate128_zero'][model]['ci95']},
            'p2_rest': {'source': f'kernels:levels.gate128_p2.{model}', 'mean': lv['gate128_p2'][model]['mean'], 'ci95': lv['gate128_p2'][model]['ci95']},
            'exact_rest': {'source': f'kernels:levels.gate128_exactexp.{model}', 'mean': lv['gate128_exactexp'][model]['mean'], 'ci95': lv['gate128_exactexp'][model]['ci95']},
            # 第二轮对照（T6）：只在精算集上用 e^t 的投影版修正，以及只精算位置 0–3。
            'p2_rest_proj': {'source': f't6:levels.gate128_p2_projexact.{model}', 'mean': data['t6']['levels']['gate128_p2_projexact'][model]['mean'], 'ci95': data['t6']['levels']['gate128_p2_projexact'][model]['ci95']},
            'sink_only': {'source': f't6:levels.sink_only_p2.{model}', 'mean': data['t6']['levels']['sink_only_p2'][model]['mean'], 'ci95': data['t6']['levels']['sink_only_p2'][model]['ci95']},
            'closure_p2_rest_proj': {'source': f't6:gap.gate128_p2_projexact.{model}', 'g': data['t6']['gap']['gate128_p2_projexact'][model]['g'], 'lo': data['t6']['gap']['gate128_p2_projexact'][model]['lo'], 'hi': data['t6']['gap']['gate128_p2_projexact'][model]['hi']},
            'diag_all': {'source': f'kernels:levels.diag.{model}', 'mean': lv['diag'][model]['mean'], 'ci95': lv['diag'][model]['ci95']},
            'closure_p2_rest': {'source': f'kernels:gap.gate128_p2.{model}.g', **data['kernels']['gap']['gate128_p2'][model]}}
        cap = data['capture'][model]['capture_L32_quarter_late']
        v['capture'][model] = {'source': f'capture:{model}.capture_L32_quarter_late (test, m=N/128, rows of 32-query blocks at quarter and final positions)',
                               **{k: {'mean': cap[k]['mean'], 'lo': cap[k]['lo'], 'hi': cap[k]['hi']} for k in ('anchor', 'own', 'anchor_nosink', 'own_nosink')}}
        rec = data['frontier']['models'][model]['late']
        v['frontier'][model] = {'source': f'frontier:models.{model}.late (test split, final windows)',
                                'families': {name: [{'key': k, 'floats': rec['candidates'][k]['floats_per_block'], 'mean': rec['candidates'][k]['mean']} for k in keys]
                                             for name, keys in (('scaled', ['p2', 'p2s2', 'p2s4']), ('taylor', ['p2', 'taylor4', 'taylor6', 'taylor8']),
                                                                ('favor', ['favor_r8_M45', 'favor_r8_M495', 'favor_r8_M3003']))},
                                'gate': [{'m': g['m'], 'floats': g['floats_per_block_mean'], 'mean': g['mean']} for g in rec['gate']],
                                'diag': rec['reference']['diag']['mean'], 'dense_floats': rec['dense_floats_per_block_mean']}
        sc = data['scaling']['scaling']
        v['scaling'][model] = {}
        for sel in ('first', 'max4'):
            r = sc[f'{model}|all|{sel}.zero.rel|eps0.05']
            v['scaling'][model][sel] = {'source': f'scaling:scaling.{model}|all|{sel}.zero.rel|eps0.05',
                                        'N': [int(n) for n in r['N']], 'm_eps': {str(n): r['m_eps'][str(n)] for n in r['N']},
                                        'flag': {str(n): r['flag'][str(n)] for n in r['N']},
                                        'ci95': {str(n): r['m_eps_ci95'][str(n)] for n in r['N']},
                                        'alpha': r.get('alpha'), 'alpha_ci95': r.get('alpha_ci95')}
        q = data['scaling']['question'][model]
        grid = q['m_grid']
        keep = [i for i, m in enumerate(grid) if m in (16, 32, 64, 128, 256, 512, 1024, 2048, 4096)]
        v['question'][model] = {'source': f'scaling:question.{model} (final block of 24 synthetic sequences, N=16352, heads 0 and Hq/2, question rows)',
                                'N': q['N'], 'm_N4': q['m_N4'], 'm': [grid[i] for i in keep],
                                'first': {'mean': [q['a_curves']['first.zero.rel_q']['mean'][i] for i in keep],
                                          'ci95': [q['a_curves']['first.zero.rel_q']['ci95'][i] for i in keep]},
                                'max4': {'mean': [q['a_curves']['max4.zero.rel_q']['mean'][i] for i in keep],
                                         'ci95': [q['a_curves']['max4.zero.rel_q']['ci95'][i] for i in keep]},
                                'e2e_target': q['b_e2e_target']['fixed_mean_1/4@a4']['matched_mean'],
                                'm_to_target': {sel: q['d_m_to_target'][sel]['m'] for sel in ('first', 'max4')},
                                'filler_N128_rel': q['Z_filler_16320_N128']['first.zero.rel']['mean'],
                                'filler_N128_l2v': q['Z_filler_16320_N128']['first.zero.l2v']['mean']}
        run = data['e2e_llama'] if model == 'llama' else data['e2e_qwen']
        runname = 'fd_llama3b_16k' if model == 'llama' else 'fd_qwen8b_16k'
        pt = data['pertask'][runname]['arms']
        tasks = ['niah', 'fwe', 'lb_hotpotqa', 'lb_2wikimqa', 'vt']
        recs = {arm: next(r for r in run if r['arm'] == arm) for arm in ('exact', 'fixed_mean_1/4', 'fixed_mean_1/4@a4')}
        ex = recs['exact']['per_task']
        v['dev_tasks'][model] = {'source': f'e2e_{model}:per_task; pertask:{runname}.arms.*.per_task (paired 95% intervals vs exact)',
                                 'tasks': tasks, 'exact': [ex[t] for t in tasks],
                                 'one': [recs['fixed_mean_1/4']['per_task'][t] for t in tasks],
                                 'four': [recs['fixed_mean_1/4@a4']['per_task'][t] for t in tasks],
                                 'one_ci': [[ex[t] + pt['fixed_mean_1/4']['per_task'][t]['lo'], ex[t] + pt['fixed_mean_1/4']['per_task'][t]['hi']] for t in tasks],
                                 'four_ci': [[ex[t] + pt['fixed_mean_1/4@a4']['per_task'][t]['lo'], ex[t] + pt['fixed_mean_1/4@a4']['per_task'][t]['hi']] for t in tasks]}
    for model in ('llama', 'qwen', 'mistral'):
        f = data['fresh']['models'][model]['primary_main_vs_exact']
        v['fresh'][model] = {'source': f'fresh:models.{model}.primary_main_vs_exact.per_task (four anchors minus exact, points)',
                             'per_task': {t: {'diff': 100 * f['per_task'][t]['diff'], 'ci95': [100 * c for c in f['per_task'][t]['ci95']]} for t in f['per_task']},
                             'overall': {'diff': 100 * f['diff'], 'ci95': [100 * c for c in f['ci95']]}}
    return v


# ----------------------------------------------------------------------------- 画布与样式
def canvas(lefts=(.070, .320, .570, .820), width=.165, height_mm=None):
    h = 40 if height_mm is None else height_mm      # 正文四图 40 mm，图 1 见 draw_teaser；轴按比例缩放
    fig = plt.figure(figsize=(WIDTH_MM / 25.4, h / 25.4))
    axes = [fig.add_axes([x, .25, width, .49]) for x in lefts]
    return fig, axes


def headings(fig, axes, titles):
    for ax, letter, title in zip(axes, 'abcd', titles):
        x0 = ax.get_position().x0
        fig.text(x0 - .058, .975, letter, fontsize=8, fontweight='bold', ha='left', va='top')
        fig.text(x0 - .033, .972, title, fontsize=6, ha='left', va='top', linespacing=1.15)


def style_ax(ax):
    ax.tick_params(length=2, pad=1.5, labelsize=5.5)
    ax.spines['left'].set_color(GREY)
    ax.spines['bottom'].set_color(GREY)
    ax.set_axisbelow(True)


def models_handles(models=MODELS, line=False):
    return [Line2D([], [], color=PALETTE[m], marker=MARKERS[m], linestyle='-' if line else 'none', markersize=3,
                   label=NAMES[m]) for m in models]


def legend(ax, handles, loc='best', **kw):
    kw.setdefault('handlelength', 1.2); kw.setdefault('handletextpad', .4); kw.setdefault('borderpad', .15)
    kw.setdefault('labelspacing', .15); kw.setdefault('fontsize', 5.2)
    kw.setdefault('frameon', True); kw.setdefault('framealpha', .85); kw.setdefault('edgecolor', 'none')
    lg = ax.legend(handles=handles, loc=loc, **kw)
    lg.get_frame().set_linewidth(0)
    return lg


def fixed_ticks(ax, axis, ticks, labels):
    a = ax.xaxis if axis == 'x' else ax.yaxis
    a.set_major_locator(FixedLocator(ticks)); a.set_major_formatter(FixedFormatter(labels)); a.set_minor_locator(NullLocator())


# ----------------------------------------------------------------------------- 图 2：方向收益与实现鸿沟
def draw_gap(v):
    fig, axes = canvas()
    a, b, c, d = axes
    headings(fig, axes, ('Geometry gains\nexceed P₂ gains', 'Directions improve;\nP₂ barely does',
                         'Accuracy needs\nmany states', 'Both kernel\ntails matter'))
    for j, model in enumerate(MODELS):
        for i, metric in enumerate(('exact_exp', 'p2')):
            e = v['paired'][model][metric]
            val = -e['estimate']; lo, hi = -e['ci95'][1], -e['ci95'][0]   # 汇总文件定义改后减改前
            a.errorbar(i + (-.1 if j == 0 else .1), val, yerr=[[val - lo], [hi - val]], fmt=MARKERS[model],
                       color=PALETTE[model], markersize=3.5, capsize=1.5, elinewidth=.7)
    a.set_xticks([0, 1], ['Exact exp.', 'P₂']); a.set_xlim(-.45, 1.45)
    a.set_ylabel('Error reduction', labelpad=2); a.set_ylim(0, .06); a.set_yticks([0, .02, .04, .06], ['0', '.02', '.04', '.06'])
    legend(a, models_handles(), loc='upper right')

    for model in MODELS:
        s = v['rsweep'][model]
        b.plot(s['r'], s['local_exact'], '-', marker=MARKERS[model], color=PALETTE[model], ms=2.4, lw=1)
        b.plot(s['r'], s['local_p2'], '--', marker=MARKERS[model], color=PALETTE[model], ms=2.4, lw=1, markerfacecolor='white')
        b.plot(s['r'], s['global_exact'], ':', marker=MARKERS[model], color=PALETTE[model], ms=2.0, lw=.9, markerfacecolor='white')
    b.set_xscale('log', base=2); b.set_yscale('log')
    fixed_ticks(b, 'x', [1, 2, 4, 8, 16], ['1', '2', '4', '8', '16']); fixed_ticks(b, 'y', [.02, .04, .08], ['.02', '.04', '.08'])
    b.set_xlim(.8, 20); b.set_ylim(.011, .125)
    b.set_xlabel('Directions $r$', labelpad=2); b.set_ylabel('Output error', labelpad=2)
    legend(b, [Line2D([], [], color='#333', ls='-', label='local, exact exp.'),
               Line2D([], [], color='#333', ls='--', label='local, P₂'),
               Line2D([], [], color='#333', ls=':', label='global, exact exp.')], loc='upper right', bbox_to_anchor=(1.03, 1.04))

    for model in MODELS:
        for keys, line, fill in [(('p2', 'p2s2', 'p2s4'), '-', PALETTE[model]), (('p2', 'taylor4', 'taylor6', 'taylor8'), '--', 'white')]:
            ds = [v['kernels'][model][k] for k in keys]
            x = np.array([e['features'] for e in ds]); y = np.array([e['mean'] for e in ds])
            err = np.array([[e['mean'] - e['ci95'][0], e['ci95'][1] - e['mean']] for e in ds]).T
            c.errorbar(x, y, yerr=err, color=PALETTE[model], fmt=MARKERS[model], ls=line, markersize=2.6,
                       markerfacecolor=fill, elinewidth=.5, capsize=1, lw=1)
        c.axhline(v['kernels'][model]['diag']['mean'], color=PALETTE[model], ls=(0, (1, 2)), lw=.8, zorder=1)
    c.set_xscale('log'); c.set_xlim(30, 22000); c.set_ylim(.012, .078)
    fixed_ticks(c, 'x', [45, 495, 3003, 12870], ['45', '495', '3k', '12.9k']); c.set_yticks([.02, .04, .06], ['.02', '.04', '.06'])
    c.set_xlabel('Feature states', labelpad=2); c.set_ylabel('Output error', labelpad=2)
    legend(c, [Line2D([], [], color='#333', ls='-', label='scaled P₂'), Line2D([], [], color='#333', ls='--', label='Taylor'),
               Line2D([], [], color='#333', ls=(0, (1, 2)), label='exact exp.')], loc='lower left', bbox_to_anchor=(-.03, -.03))

    xs = {'p2': (0, 1.2), 'p2s2': (3.0, 4.2)}
    for j, model in enumerate(MODELS):
        for key, (x0, x1) in xs.items():
            s = v['sign'][model][key]
            for x, g, ci in ((x0, s['g_neg'], s['g_neg_ci95']), (x1, s['g_pos'], s['g_pos_ci95'])):
                d.errorbar(x + (-.16 if j == 0 else .16), g, yerr=[[g - ci[0]], [ci[1] - g]], fmt=MARKERS[model],
                           color=PALETTE[model], markersize=3.2, capsize=1.3, elinewidth=.6)
    d.set_xticks([0, 1.2, 3.0, 4.2], ['$t<0$', '$t\\geq0$', '$t<0$', '$t\\geq0$']); d.set_xlim(-.7, 4.9)
    d.tick_params(axis='x', labelsize=5)
    for x, lab in ((.6, 'P₂'), (3.6, 'P₂(t/2)²')):
        d.text(x, -.34, lab, transform=d.get_xaxis_transform(), ha='center', va='top', fontsize=5.6)
    d.set_ylim(0, 1); d.set_yticks([0, .5, 1], ['0', '.5', '1']); d.set_ylabel('Gap closed', labelpad=2)
    for ax in axes: style_ax(ax)
    return fig


# ----------------------------------------------------------------------------- 图 3：少数 key 的几何
def draw_geometry(v, cl, cap):
    fig, axes = canvas(lefts=(.092, .335, .553, .848), width=.150)
    a, b, c, d = axes
    headings(fig, axes, ('Few keys retain\naccuracy', 'Variance is not\nthe whole story',
                         'Sinks carry the\nshared mass', 'Exact few keys\nclose the gap'))
    cats = ('local', 'restricted', 'global', 'unif', 'tail')
    labels = ('Full history', 'Top-$m$ keys', 'Global', 'Uniform-$m$', 'Tail keys')
    for j, model in enumerate(MODELS):
        ys = np.arange(len(cats)) + (-.13 if j == 0 else .13)
        vals = [v[model]['error'][k] for k in cats]
        x = np.array([e['est'] for e in vals]); err = np.array([[e['est'] - e['ci'][0], e['ci'][1] - e['est']] for e in vals]).T
        a.errorbar(x, ys, xerr=err, fmt=MARKERS[model], color=PALETTE[model], markersize=3, capsize=1.3, elinewidth=.6)
    a.set_yticks(range(len(cats)), labels); a.tick_params(axis='y', length=0)
    a.set_ylim(4.6, -.6); a.set_xlim(.015, .06); a.set_xticks([.02, .04, .06], ['.02', '.04', '.06'])
    a.set_xlabel('Diagnostic output error', labelpad=2)
    legend(a, models_handles(), loc='upper right')

    cats2 = ('restricted', 'unif', 'tail'); labels2 = ('Top-$m$ keys', 'Uniform-$m$', 'Tail keys')
    for j, model in enumerate(MODELS):
        ys = np.arange(len(cats2)) + (-.11 if j == 0 else .11)
        b.plot([100 * v[model]['capture'][k]['median'] for k in cats2], ys, linestyle='none', marker=MARKERS[model], markersize=3.4, color=PALETTE[model])
    b.set_yticks(range(len(cats2)), labels2); b.tick_params(axis='y', length=0)
    b.set_ylim(2.6, -.6); b.set_xlim(72, 101); b.set_xticks([75, 85, 95, 100])
    b.set_xlabel('Variance capture (%)', labelpad=2)

    rows = np.arange(32)
    for model in MODELS:
        s = cap[model]
        for key, ls, al in (('anchor', '-', 1.0), ('own', ':', 1.0), ('anchor_nosink', '-', .4)):
            c.fill_between(rows, s[key]['lo'], s[key]['hi'], color=PALETTE[model], alpha=.12 * al, lw=0)
            c.plot(rows, s[key]['mean'], color=PALETTE[model], ls=ls, lw=1, alpha=al)
    c.set_xlim(0, 31); c.set_xticks([0, 10, 20, 31]); c.set_ylim(0, 1); c.set_yticks([0, .5, 1], ['0', '.5', '1'])
    c.set_xlabel('Row of the block', labelpad=2); c.set_ylabel('History mass captured', labelpad=2)
    legend(c, [Line2D([], [], color='#333', ls='-', label="anchor's set"), Line2D([], [], color='#333', ls=':', label='own top-$m$'),
               Line2D([], [], color='#333', ls='-', alpha=.4, label='no positions 0–3')], loc='center right', bbox_to_anchor=(1.03, .47))

    cats3 = ('p2_all', 'sink_only', 'drop', 'zero', 'p2_rest_proj', 'p2_rest', 'exact_rest', 'diag_all')
    labels3 = ('P₂, all keys', 'Positions 0–3 exact', 'Top $N/128$ + drop', '+ zero-order', '$e^t$ on set + P₂',
               '+ P₂ on rest', '+ $e^t$ on rest', '$e^t$, all keys')
    for j, model in enumerate(MODELS):
        ys = np.arange(len(cats3)) + (-.13 if j == 0 else .13)
        vals = [cl[model][k] for k in cats3]
        x = np.array([e['mean'] for e in vals]); err = np.array([[e['mean'] - e['ci95'][0], e['ci95'][1] - e['mean']] for e in vals]).T
        d.errorbar(x, ys, xerr=err, fmt=MARKERS[model], color=PALETTE[model], markersize=2.6, capsize=1.1, elinewidth=.55)
    d.set_yticks(range(len(cats3)), labels3); d.tick_params(axis='y', length=0, labelsize=4.5)
    d.set_ylim(7.6, -.6); d.set_xlim(.012, .078); d.set_xticks([.02, .04, .06], ['.02', '.04', '.06'])
    d.set_xlabel('Output error', labelpad=2)
    g = [cl[m]['closure_p2_rest']['g'] for m in MODELS]; gp = [cl[m]['closure_p2_rest_proj']['g'] for m in MODELS]
    d.text(.0765, 4.9, f'gap closed:\n{gp[0]:.2f}/{gp[1]:.2f} ($e^t$ on set)\n{g[0]:.2f}/{g[1]:.2f} (full logits)'.replace('0.', '.'),
           fontsize=4.5, color='#333', ha='right', va='center', linespacing=1.1)
    for ax in axes: style_ax(ax)
    return fig


# ----------------------------------------------------------------------------- 图 4：资源
def draw_budget(bud, fr, sc):
    import budget_panel
    fig, axes = canvas()
    a, b, c, d = axes
    budget_panel.draw([a, b], bud, PALETTE)
    for ax in (a, b):
        ax.set_title(''); ax.set_xlabel('Error diff. ($\\times10^{-3}$)', labelpad=2)
        for t in list(ax.texts):
            t.set_fontsize(5.2)
            if 'negative' in t.get_text(): t.set_visible(False)
        ax.set_yticks([0, .5, 1]); ax.set_yticklabels(['0', '.5', '1']); ax.tick_params(labelleft=True)
    a.set_ylabel('Fraction of settings', labelpad=2); b.set_ylabel('')
    headings(fig, axes, ('Low-rank tails\nsave storage', 'Exact keys win\nat matched MACs',
                         'Exact keys\ndominate summaries', 'Budget grows\nwith the history'))

    for model in MODELS:
        f = fr[model]
        for name, ls in (('scaled', '-'), ('taylor', '--'), ('favor', ':')):
            pts = f['families'][name]
            c.plot([p['floats'] for p in pts], [p['mean'] for p in pts], ls=ls, marker=MARKERS[model], ms=2.2, lw=.9, color=PALETTE[model],
                   markerfacecolor='white' if name != 'scaled' else PALETTE[model])
        c.plot([p['floats'] for p in f['gate']], [p['mean'] for p in f['gate']], ls='-', marker='x', ms=3.2, lw=1.1, color=PALETTE[model], markeredgewidth=.9)
        c.axhline(f['diag'], color=PALETTE[model], ls=(0, (1, 2)), lw=.7)
        c.axvline(f['dense_floats'], color='#AAAAAA', ls=(0, (1, 2)), lw=.7)
    c.set_xscale('log'); c.set_yscale('log'); c.set_xlim(4e3, 9e6); c.set_ylim(.004, .55)
    fixed_ticks(c, 'x', [1e4, 1e5, 1e6], ['$10^4$', '$10^5$', '$10^6$']); fixed_ticks(c, 'y', [.005, .01, .02, .05, .1, .2], ['.005', '.01', '.02', '.05', '.1', '.2'])
    c.set_xlabel('Floats per block', labelpad=2); c.set_ylabel('Output error', labelpad=2)
    legend(c, [Line2D([], [], color='#333', ls='-', marker='x', ms=3, label='gate, $N/128$–$N/4$'),
               Line2D([], [], color='#333', ls='-', label='scaled P₂'), Line2D([], [], color='#333', ls='--', label='Taylor'),
               Line2D([], [], color='#333', ls=':', label='random features')], loc='upper right', bbox_to_anchor=(1.05, 1.05), ncol=1, handlelength=1.0, fontsize=4.8)

    for model in MODELS:
        for sel, ls, fill in (('first', '-', PALETTE[model]), ('max4', '--', 'white')):
            r = sc[model][sel]
            off = 1.03 if sel == 'max4' else .97
            ok = [n for n in r['N'] if r['flag'][str(n)] == 'ok']
            d.plot([n * off for n in ok], [r['m_eps'][str(n)] for n in ok], ls=ls, marker=MARKERS[model], ms=2.4, lw=1,
                   color=PALETTE[model], markerfacecolor=fill)
            for n in r['N']:
                if r['flag'][str(n)] == 'right':
                    d.plot([n * off], [min(4096, n / 2) * (1 if model == 'llama' else 1.25)], marker='^', markerfacecolor='none', color=PALETTE[model], ms=3.2, ls='none')
    d.plot([1024, 16320], [1024 / 5, 16320 / 5], ':', color='#999999', lw=.8)
    d.text(2300, 2300 / 5 * .55, '$m\\propto N$', color='#777', fontsize=5, ha='left', va='top')
    d.set_xscale('log'); d.set_yscale('log')
    fixed_ticks(d, 'x', [1024, 4096, 16384], ['1K', '4K', '16K']); fixed_ticks(d, 'y', [300, 1000, 3000], ['300', '1k', '3k'])
    d.set_xlim(850, 20000); d.set_ylim(150, 7000)
    d.set_xlabel('History length $N$', labelpad=2); d.set_ylabel('Keys for rel. error .05', labelpad=2)
    legend(d, [Line2D([], [], color='#333', ls='-', marker='o', ms=2.4, label='1 anchor row'),
               Line2D([], [], color='#333', ls='--', marker='o', ms=2.4, markerfacecolor='white', label='4 anchor rows')], loc='upper left', bbox_to_anchor=(-.03, 1.04))
    for ax in axes: style_ax(ax)
    return fig


# ----------------------------------------------------------------------------- 图 5：完整模型
def draw_model(q, dev, fresh):
    fig, axes = canvas()
    a, b, c, d = axes
    headings(fig, axes, ('Answer rows\nneed more keys', 'Llama:\ndevelopment tasks', 'Qwen:\ndevelopment tasks', 'Fresh inputs:\nwhere the loss is'))
    for model in MODELS:
        s = q[model]
        for sel, ls, fill in (('first', '-', PALETTE[model]), ('max4', '--', 'white')):
            y = np.array(s[sel]['mean']); ci = np.array(s[sel]['ci95'])
            a.errorbar(s['m'], y, yerr=[y - ci[:, 0], ci[:, 1] - y], ls=ls, marker=MARKERS[model], ms=2.3, lw=1, color=PALETTE[model],
                       markerfacecolor=fill, elinewidth=.5, capsize=0)
        a.axhline(s['e2e_target'], color=PALETTE[model], ls=(0, (1, 2)), lw=.7)
    a.axvline(q['llama']['m_N4'], color='#AAAAAA', ls=(0, (1, 2)), lw=.7)
    a.axvline(128, color='#AAAAAA', ls=(0, (1, 2)), lw=.7)
    a.text(128 * 1.15, .66, '$N/128$', fontsize=5, color='#777', ha='left', va='top')
    a.text(q['llama']['m_N4'] * .88, .66, '$N/4$', fontsize=5, color='#777', ha='right', va='top')
    a.set_xscale('log'); a.set_yscale('log'); a.set_xlim(12, 6000); a.set_ylim(.04, .7)
    fixed_ticks(a, 'x', [16, 128, 1024, 4096], ['16', '128', '1k', '4k']); fixed_ticks(a, 'y', [.05, .1, .2, .4], ['.05', '.1', '.2', '.4'])
    a.set_xlabel('Exact keys $m$ ($N\\approx16$K)', labelpad=2); a.set_ylabel('Rel. error, question rows', labelpad=2)
    legend(a, [Line2D([], [], color='#333', ls='-', marker='o', ms=2.3, label='1 anchor row'),
               Line2D([], [], color='#333', ls='--', marker='o', ms=2.3, markerfacecolor='white', label='4 anchor rows'),
               Line2D([], [], color='#333', ls=(0, (1, 2)), label='full-model level')], loc='lower left', bbox_to_anchor=(-.03, -.03))

    tl = ['NIAH', 'FWE', 'Hotpot', '2Wiki', 'VT']
    for ax, model in ((b, 'llama'), (c, 'qwen')):
        s = dev[model]; xs = np.arange(5); w = .27
        ax.bar(xs - w, s['exact'], width=w, color='#9A9A9A', lw=0)
        for arm, dx, col in (('one', 0, LIGHT[model]), ('four', w, PALETTE[model])):
            y = np.array(s[arm]); ci = np.array(s[arm + '_ci'])
            ax.bar(xs + dx, y, width=w, color=col, lw=0, yerr=[np.maximum(0, y - ci[:, 0]), np.maximum(0, ci[:, 1] - y)],
                   error_kw={'ecolor': '#333', 'elinewidth': .5, 'capsize': 1})
        ax.set_xticks(xs, tl); ax.tick_params(axis='x', labelsize=5, rotation=40)
        for t in ax.get_xticklabels(): t.set_ha('right'); t.set_rotation_mode('anchor')
        ax.set_ylim(0, 1.05); ax.set_yticks([0, .5, 1], ['0', '.5', '1']); ax.set_xlim(-.6, 4.6)
        legend(ax, [Patch(color='#9A9A9A', label='exact'), Patch(color=LIGHT[model], label='1 row'), Patch(color=PALETTE[model], label='4 rows')],
               loc='upper right', bbox_to_anchor=(1.04, 1.06), handlelength=.9)
    b.set_ylabel('Task score', labelpad=2)

    tasks = ['fwe', 'lb_2wikimqa', 'lb_hotpotqa', 'niah', 'trec']; tl2 = ['FWE', '2Wiki', 'Hotpot', 'NIAH', 'TREC']
    for j, model in enumerate(('llama', 'qwen', 'mistral')):
        pt = fresh[model]['per_task']
        for i, t in enumerate(tasks):
            if t not in pt: continue
            e = pt[t]; x = i + (j - 1) * .24
            d.errorbar(x, e['diff'], yerr=[[e['diff'] - e['ci95'][0]], [e['ci95'][1] - e['diff']]], fmt=MARKERS[model],
                       color=PALETTE[model], markersize=3, capsize=1.2, elinewidth=.6)
    d.axhline(0, color=GREY, lw=.6); d.axhline(-5, color=GREY, lw=.6, ls=(0, (2, 2)))
    d.text(-.5, -5, 'margin', fontsize=4.6, color=GREY, ha='left', va='top')
    d.set_xticks(range(5), tl2); d.tick_params(axis='x', labelsize=5, rotation=40)
    for t in d.get_xticklabels(): t.set_ha('right'); t.set_rotation_mode('anchor')
    d.set_xlim(-.6, 4.6); d.set_ylim(-58, 12)
    d.set_yticks([0, -20, -40], ['0', '$-$20', '$-$40']); d.set_ylabel('4 rows $-$ exact (points)', labelpad=2)
    legend(d, models_handles(('llama', 'qwen', 'mistral')), loc='lower left', bbox_to_anchor=(-.03, -.03), ncol=1)
    for ax in axes: style_ax(ax)
    return fig


# ----------------------------------------------------------------------------- 图 1：全文一图
def draw_teaser(g8, geo, cl, bud, fresh):
    fig, axes = canvas(lefts=(.075, .330, .620, .850), width=.138, height_mm=38)
    a, b, c, d = axes
    headings(fig, axes, ('Better directions,\nlittle of it realized', '1/128 of the keys\nrebuild the basis',
                         'Making them exact\ncloses the gap', 'Boundaries: resource\nand fresh-input task'))
    w = .32
    for j, model in enumerate(MODELS):
        for k, (key, col) in enumerate((('exact_exp', PALETTE[model]), ('p2', LIGHT[model]))):
            e = g8[model][key]; y = -e['estimate']; lo, hi = -e['ci95'][1], -e['ci95'][0]
            a.bar(j + (k - .5) * w, y, width=w * .95, color=col, lw=0, yerr=[[max(0, y - lo)], [max(0, hi - y)]],
                  error_kw={'ecolor': '#333', 'elinewidth': .5, 'capsize': 1})
    a.set_xticks([0, 1], ['Llama', 'Qwen']); a.set_xlim(-.6, 1.6); a.set_ylim(0, .03)
    a.set_yticks([0, .01, .02, .03], ['0', '.01', '.02', '.03'])
    a.set_ylabel('Error reduction,\nglobal$\\to$local, $r=8$', labelpad=2, linespacing=1.0)
    legend(a, [Patch(color='#555', label='exact $e^t$'), Patch(color='#C4C4C4', label='$P_2$ summary')],
           loc='upper right', bbox_to_anchor=(1.05, 1.07), handlelength=.9)

    cats = ('local', 'restricted', 'global'); labels = ('Full history', 'Top $N/128$', 'Global')
    for j, model in enumerate(MODELS):
        ys = np.arange(3) + (-.13 if j == 0 else .13)
        vals = [geo[model]['error'][k] for k in cats]
        x = np.array([e['est'] for e in vals]); err = np.array([[e['est'] - e['ci'][0], e['ci'][1] - e['est']] for e in vals]).T
        b.errorbar(x, ys, xerr=err, fmt=MARKERS[model], color=PALETTE[model], markersize=3, capsize=1.3, elinewidth=.6)
    b.set_yticks(range(3), labels); b.tick_params(axis='y', length=0)
    b.set_ylim(2.6, -.6); b.set_xlim(.015, .056); b.set_xticks([.02, .035, .05], ['.02', '.035', '.05'])
    b.set_xlabel('Diagnostic output error', labelpad=2)
    capt = [100 * geo[m]['capture']['restricted']['median'] for m in MODELS]
    b.text(.0158, 1.55, f'{capt[0]:.1f}% / {capt[1]:.1f}% of\nrank-8 variance', fontsize=4.6, ha='left', va='center',
           color='#333', linespacing=1.1)
    legend(b, models_handles(), loc='upper right', bbox_to_anchor=(1.05, 1.06))

    cats3 = ('p2_all', 'p2_rest', 'diag_all'); labels3 = ('$P_2$, all keys', 'Top $N/128$ exact\n+ $P_2$ on rest', '$e^t$, all keys')
    for j, model in enumerate(MODELS):
        ys = np.arange(3) + (-.13 if j == 0 else .13)
        vals = [cl[model][k] for k in cats3]
        x = np.array([e['mean'] for e in vals]); err = np.array([[e['mean'] - e['ci95'][0], e['ci95'][1] - e['mean']] for e in vals]).T
        c.errorbar(x, ys, xerr=err, fmt=MARKERS[model], color=PALETTE[model], markersize=3, capsize=1.3, elinewidth=.6)
    c.set_yticks(range(3), labels3); c.tick_params(axis='y', length=0)
    for t in c.get_yticklabels(): t.set_linespacing(1.0)
    c.set_ylim(2.6, -.6); c.set_xlim(.012, .078); c.set_xticks([.02, .04, .06], ['.02', '.04', '.06'])
    c.set_xlabel('Output error', labelpad=2)
    g = [cl[m]['closure_p2_rest']['g'] for m in MODELS]
    c.text(.0765, 1.0, f'{g[0]:.2f} / {g[1]:.2f} of\ngap closed'.replace('0.', '.'), fontsize=4.8, color='#333', ha='right', va='center', linespacing=1.1)

    for j, model in enumerate(('llama', 'qwen', 'mistral')):
        o = fresh[model]['overall']
        d.errorbar(j, o['diff'], yerr=[[o['diff'] - o['ci95'][0]], [o['ci95'][1] - o['diff']]], fmt=MARKERS[model],
                   color=PALETTE[model], markersize=3.2, capsize=1.3, elinewidth=.6)
    d.axhline(0, color=GREY, lw=.6); d.axhline(-5, color=GREY, lw=.6, ls=(0, (2, 2)))
    d.text(2.5, -5.3, 'margin', fontsize=4.6, color=GREY, ha='right', va='top')
    d.set_xticks(range(3), ['Llama', 'Qwen', 'Mistral']); d.tick_params(axis='x', labelsize=4.6)
    d.set_xlim(-.6, 2.6); d.set_ylim(-27, 13)
    d.set_yticks([0, -10, -20], ['0', '$-$10', '$-$20'])
    d.set_ylabel('4 rows $-$ exact (points)', labelpad=2)
    nb, nm = bud['axes']['B']['n_winners_both_models'], bud['axes']['MAC']['n_winners_both_models']
    d.text(-.52, 12.6, f'Tail wins at equal\nstorage: {nb}/112;\nat equal MACs: {nm}/112', fontsize=4.4, color='#333',
           ha='left', va='top', linespacing=1.1)
    for ax in axes: style_ax(ax)
    return fig


# ----------------------------------------------------------------------------- QA 与保存
def qa_and_save(fig, name):
    fig.canvas.draw(); renderer = fig.canvas.get_renderer()
    texts = []
    for t in fig.findobj(matplotlib.text.Text):
        if t.get_visible() and t.get_text().strip():
            bb = t.get_window_extent(renderer)
            if bb.width > 0 and bb.height > 0: texts.append((t, bb))
    overlaps = [[a.get_text(), b.get_text()] for i, (a, ba) in enumerate(texts) for b, bb in texts[i + 1:] if ba.overlaps(bb)]
    outside = [t.get_text() for t, bb in texts if bb.x0 < -.2 or bb.y0 < -.2 or bb.x1 > fig.bbox.width + .2 or bb.y1 > fig.bbox.height + .2]
    spine_overlaps = []
    for ax in fig.axes:
        ticks = set(ax.get_xticklabels(which='both') + ax.get_yticklabels(which='both'))
        for s in ax.spines.values():
            if not s.get_visible(): continue
            sb = s.get_window_extent(renderer)
            for t, bb in texts:
                if t not in ticks and bb.overlaps(sb): spine_overlaps.append([t.get_text(), s.spine_type])
    for ext in ('pdf', 'png'):
        fig.savefig(OUT / f'{name}.{ext}', dpi=300, bbox_inches=None, facecolor='white')
    return {'name': name, 'width_mm': WIDTH_MM, 'height_mm': round(fig.get_figheight() * 25.4, 1), 'text_overlaps': overlaps,
            'spine_overlaps': spine_overlaps, 'outside_canvas': outside,
            'fonts': sorted({t.get_fontsize() for t, _ in texts}), 'visual_status': '作者视觉终审待确认'}


def main():
    apply_figure_style(frame='open', sizes=(7, 6, 5.5), font='DejaVu Sans')
    plt.rcParams.update({'savefig.bbox': None, 'mathtext.fontset': 'dejavusans'})
    OUT.mkdir(exist_ok=True)
    raw, sources = load_sources(); values = extract(raw)
    import budget_panel
    values['budget'] = budget_panel.extract(ROOT)
    qa = [qa_and_save(draw_teaser(values['gap']['paired_r8'], values['geometry'], values['closure'], values['budget'], values['fresh']), 'shadow_teaser'),
          qa_and_save(draw_gap(values['gap']), 'shadow_gap'),
          qa_and_save(draw_geometry(values['geometry'], values['closure'], values['capture']), 'shadow_geometry'),
          qa_and_save(draw_budget(values['budget'], values['frontier'], values['scaling']), 'shadow_budget'),
          qa_and_save(draw_model(values['question'], values['dev_tasks'], values['fresh']), 'shadow_model')]
    payload = {'status': '作者审阅草稿（四栏版）', 'sources': sources, 'values': values, 'qa': qa}
    (ROOT / 'scripts/plots/plot_values.json').write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n')
    for q in qa:
        print(q['name'], '| overlaps:', q['text_overlaps'], '| outside:', q['outside_canvas'], '| spine:', q['spine_overlaps'])


if __name__ == '__main__':
    main()
