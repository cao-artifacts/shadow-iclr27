#!/usr/bin/env python3
"""修订稿 Fig. 2（shadow_gap）：panel (a) 改成固定秩 r=8 的 global -> local 配对比较，其余三栏不变。

绘图代码逐行取自 scripts/plots/make_shadow_figures.py（draw_gap 及其辅助函数），数据读取与原脚本相同：
  paired  = results/round1/S69/A2_paired.json   (panel a：test.pairs.global.r8->local_tilted.r8；原图用 global.r1->local_tilted.r8)
  kernels = results/round1/S21/e3_kernels/aggregate.json (panel c, d)
  numbers = results/paper_numbers.json (panel b, b0_direction)
只写 revision/figures/shadow_gap.{pdf,png}；上一级 figures/ 只读。

  python3 make_gap_fixedrank.py --check   # 先用原 r=1 数据重画，与投稿版 figures/shadow_gap.png 逐像素比较
  python3 make_gap_fixedrank.py           # 写修订版
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
import numpy as np

from style_kernel import apply_figure_style

ROOT = Path(__file__).resolve().parents[3]
REV_FIG = ROOT / 'revision' / 'figures'
MODELS = ('llama', 'qwen')
PALETTE = {'llama': '#0072B2', 'qwen': '#D55E00', 'mistral': '#009E73'}
MARKERS = {'llama': 'o', 'qwen': 's', 'mistral': '^'}
NAMES = {'llama': 'Llama', 'qwen': 'Qwen', 'mistral': 'Mistral'}
GREY = '#6B6B6B'
SOURCES = {'paired': 'results/round1/S69/A2_paired.json',
           'kernels': 'results/round1/S21/e3_kernels/aggregate.json',
           'numbers': 'results/paper_numbers.json'}
WIDTH_MM = 140


def load_sources():
    data, prov = {}, {}
    for key, rel in SOURCES.items():
        raw = (ROOT / rel).read_bytes()
        data[key] = json.loads(raw)
        prov[key] = {'path': rel, 'sha256': hashlib.sha256(raw).hexdigest()}
    return data, prov


def extract_gap(data, pair_key):
    v = {'paired': {}, 'kernels': {}, 'rsweep': {}, 'sign': {}}
    for model in MODELS:
        pair = data['paired']['test']['pairs'][pair_key][model]
        v['paired'][model] = {'source': f'paired:test.pairs.{pair_key}.{model}.with_anchor',
                              'n_windows': pair['n_windows'], 'n_clusters': pair['n_clusters'],
                              'exact_exp': pair['with_anchor']['mean_dE_diag'], 'p2': pair['with_anchor']['mean_dE_P2']}
        v['kernels'][model] = {}
        for key in ('diag', 'p2', 'p2s2', 'p2s4', 'taylor4', 'taylor6', 'taylor8'):
            level = data['kernels']['levels'][key]
            v['kernels'][model][key] = {'features': level['features'], **level[model]}
        rows = data['numbers']['b0_direction']
        pick = lambda basis, d, kern: float(next(r for r in rows if r[0] == model and r[1] == basis and r[2] == d and r[3] == kern)[4])
        v['rsweep'][model] = {'r': [1, 2, 4, 8, 16],
                              'local_exact': [pick('local', d, 'exactexp') for d in (1, 2, 4, 8, 16)],
                              'global_exact': [pick('global', d, 'exactexp') for d in (1, 2, 4, 8, 16)],
                              'local_p2': [pick('local', d, 'p2') for d in (1, 2, 4, 8, 16)]}
        v['sign'][model] = {}
        for key in ('p2', 'p2s2'):
            s = data['kernels']['sign_split'][key]['with_anchor_rows'][model]
            v['sign'][model][key] = {'g_neg': s['g_neg'], 'g_neg_ci95': s['g_neg_ci95'], 'g_pos': s['g_pos'], 'g_pos_ci95': s['g_pos_ci95']}
    return v


# ---- helpers copied from make_shadow_figures.py ----
def canvas(lefts=(.070, .320, .570, .820), width=.165, height_mm=None):
    h = 40 if height_mm is None else height_mm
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


def draw_gap(v, fixed_rank):
    fig, axes = canvas()
    a, b, c, d = axes
    headings(fig, axes, ('Geometry gains\nexceed P₂ gains', 'Directions improve;\nP₂ barely does',
                         'Accuracy needs\nmany states', 'Both kernel\ntails matter'))
    for j, model in enumerate(MODELS):
        for i, metric in enumerate(('exact_exp', 'p2')):
            e = v['paired'][model][metric]
            val = -e['estimate']; lo, hi = -e['ci95'][1], -e['ci95'][0]
            a.errorbar(i + (-.1 if j == 0 else .1), val, yerr=[[val - lo], [hi - val]], fmt=MARKERS[model],
                       color=PALETTE[model], markersize=3.5, capsize=1.5, elinewidth=.7)
    a.set_xticks([0, 1], ['Exact exp.', 'P₂']); a.set_xlim(-.45, 1.45)
    if fixed_rank:
        # 修订：固定秩 r=8，global -> local（与 Fig. 1(a) 同一配对）
        a.set_ylabel('Error reduction', labelpad=2)
        a.set_ylim(0, .03); a.set_yticks([0, .01, .02, .03], ['0', '.01', '.02', '.03'])
        a.text(1.0, .0165, 'global$\\to$local,\nfixed $r=8$', fontsize=5.2, color='#333', ha='center', va='center', linespacing=1.1)
    else:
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true', help='redraw the submitted panel (a) and compare with the submitted PNG')
    args = ap.parse_args()
    apply_figure_style(frame='open', sizes=(7, 6, 5.5), font='DejaVu Sans')
    plt.rcParams.update({'savefig.bbox': None, 'mathtext.fontset': 'dejavusans'})
    data, prov = load_sources()
    if args.check:
        import tempfile
        from PIL import Image
        v = extract_gap(data, 'global.r1->local_tilted.r8')
        fig = draw_gap(v, fixed_rank=False)
        tmp = Path(tempfile.mkdtemp()) / 'check.png'
        fig.savefig(tmp, dpi=300, bbox_inches=None, facecolor='white')
        a = np.asarray(Image.open(tmp).convert('RGB')).astype(int)
        b = np.asarray(Image.open(ROOT / 'figures' / 'shadow_gap.png').convert('RGB')).astype(int)
        print('shape', a.shape, b.shape, 'identical pixels:', a.shape == b.shape and bool((a == b).all()),
              'max abs diff:', int(np.abs(a - b).max()) if a.shape == b.shape else 'n/a')
        return
    v = extract_gap(data, 'global.r8->local_tilted.r8')
    fig = draw_gap(v, fixed_rank=True)
    REV_FIG.mkdir(exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(REV_FIG / f'shadow_gap.{ext}', dpi=300, bbox_inches=None, facecolor='white')
    vals = {m: {k: {'estimate': v['paired'][m][k]['estimate'], 'ci95': v['paired'][m][k]['ci95']} for k in ('exact_exp', 'p2')}
            for m in MODELS}
    (Path(__file__).with_name('shadow_gap_panel_a_values.json')).write_text(
        json.dumps({'sources': prov, 'pair': 'global.r8->local_tilted.r8 (test, with anchor rows)', 'panel_a': vals}, indent=1) + '\n')
    print(json.dumps(vals, indent=1))


if __name__ == '__main__':
    main()
