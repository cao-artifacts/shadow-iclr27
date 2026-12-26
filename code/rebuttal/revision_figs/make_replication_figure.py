#!/usr/bin/env python3
"""修订稿正文新图 shadow_replication：少数 key 的影子在新输入、未见 filler 的输入和第三个模型上的复现。

样式与 scripts/plots/make_shadow_figures.py 的正文四栏图相同（140 mm 宽，颜色 = 模型）。
数据（只读）：
  results/rebuttal/agg/fresh_v2/response_tables.json  T1 行 c.g.gate128_p2（closure）、capture（中位数与 IQR）、
                                                      b.restricted_minus_local（restricted - full，配对）
  results/rebuttal/allhead/aggregate/aggregate.json   全部 head：models.<m>.subsets.<all5|filler_indep>.criteria.{n_X,pairs,X_ci}
  results/round1/S36/aggregate.json                   投稿版全部 head（存档 test 输入）：models.<m>.{n_X,pairs}
输出：revision/figures/shadow_replication.{pdf,png} 与本目录 shadow_replication_values.json（逐点数值与来源）。
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from style_kernel import apply_figure_style

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'revision' / 'figures'
MODELS = ('llama', 'qwen', 'mistral')
PALETTE = {'llama': '#0072B2', 'qwen': '#D55E00', 'mistral': '#009E73'}
NAMES = {'llama': 'Llama', 'qwen': 'Qwen', 'mistral': 'Mistral'}
GREY = '#6B6B6B'
WIDTH_MM, HEIGHT_MM = 140, 38
COLLS = ('paper', 'setA', 'setA_fi', 'setB')
CMARK = {'paper': 'D', 'setA': 'o', 'setA_fi': 'o', 'setB': '^'}
CFILL = {'paper': 'full', 'setA': 'full', 'setA_fi': 'none', 'setB': 'full'}
CLAB = {'paper': 'submission inputs', 'setA': 'fresh inputs', 'setA_fi': 'fresh, filler-independent tasks', 'setB': 'unseen-filler inputs'}
SOURCES = {'t1': 'results/rebuttal/agg/fresh_v2/response_tables.json',
           'ah': 'results/rebuttal/allhead/aggregate/aggregate.json',
           'ah_arch': 'results/round1/S36/aggregate.json'}


def load():
    data, prov = {}, {}
    for k, rel in SOURCES.items():
        raw = (ROOT / rel).read_bytes()
        data[k] = json.loads(raw)
        prov[k] = {'path': rel, 'sha256': hashlib.sha256(raw).hexdigest()}
    return data, prov


def row(t1, model, key):
    return next(r for r in t1['T1'][model]['rows'] if r['key'] == key)['values']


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


def point(ax, x, y, lo, hi, model, coll):
    ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], fmt=CMARK[coll], color=PALETTE[model], markersize=2.8,
                markerfacecolor=PALETTE[model] if CFILL[coll] == 'full' else 'white', markeredgewidth=.7,
                capsize=1.1, elinewidth=.55)


def per_model_panel(ax, vals):
    """vals[model][coll] = (y, lo, hi) or None; four collections side by side within each model."""
    offs = np.linspace(-.27, .27, 4)
    for j, model in enumerate(MODELS):
        for k, coll in enumerate(COLLS):
            e = vals[model].get(coll)
            if e is None:
                continue
            point(ax, j + offs[k], *e, model, coll)
    ax.set_xticks(range(3), [NAMES[m] for m in MODELS]); ax.set_xlim(-.5, 2.5)
    ax.tick_params(axis='x', length=0)


def main():
    apply_figure_style(frame='open', sizes=(7, 6, 5.5), font='DejaVu Sans')
    plt.rcParams.update({'savefig.bbox': None, 'mathtext.fontset': 'dejavusans'})
    data, prov = load()
    t1 = data['t1']
    values = {'sources': prov, 'closure': {}, 'capture': {}, 'restricted_minus_full': {}, 'allhead_both': {}}
    for model in MODELS:
        cl = row(t1, model, 'c.g.gate128_p2'); cp = row(t1, model, 'capture'); rf = row(t1, model, 'b.restricted_minus_local')
        values['closure'][model] = {c: (cl[c]['value'], *cl[c]['ci95']) for c in COLLS if cl.get(c) and 'value' in cl[c]}
        values['capture'][model] = {c: (cp[c]['median'], cp[c]['q25'], cp[c]['q75']) for c in COLLS if cp.get(c) and 'median' in cp[c]}
        values['restricted_minus_full'][model] = {c: (rf[c]['value'], *rf[c]['ci95']) for c in COLLS if rf.get(c) and 'value' in rf[c]}
        ah = data['ah']['models'][model]['subsets']
        d = {}
        for sk, coll in (('all5', 'setA'), ('filler_indep', 'setA_fi')):
            c = ah[sk]['criteria']
            d[coll] = (c['n_X'] / c['pairs'], *c['X_ci'])
        if model in data['ah_arch']['models']:
            a = data['ah_arch']['models'][model]
            d['paper'] = (a['n_X'] / a['pairs'], None, None)
        values['allhead_both'][model] = d

    # 断言：与 response_tables.md 印出的数一致
    assert f"{values['closure']['llama']['paper'][0]:.3f}" == '0.954'
    assert f"{values['closure']['mistral']['setB'][0]:.3f}" == '0.968'
    assert f"{values['capture']['qwen']['setA'][0]:.3f}" == '0.983'
    assert f"{values['restricted_minus_full']['qwen']['setA_fi'][0]:.4f}" == '0.0028'

    fig = plt.figure(figsize=(WIDTH_MM / 25.4, HEIGHT_MM / 25.4))
    lefts, width = (.070, .320, .570, .820), .165
    axes = [fig.add_axes([x, .27, width, .45]) for x in lefts]
    a, b, c, d = axes
    headings(fig, axes, ('Exact few keys still\nclose the gap', 'Few keys still\nrebuild the basis',
                         'Restricted basis stays\nnear full history', 'All query heads:\nboth criteria met'))

    per_model_panel(a, values['closure'])
    a.set_ylim(.88, 1.0); a.set_yticks([.9, .95, 1.0], ['.90', '.95', '1']); a.set_ylabel('Gap closed', labelpad=2)

    per_model_panel(b, values['capture'])
    b.set_ylim(.95, 1.0); b.set_yticks([.95, .975, 1.0], ['.95', '.975', '1']); b.set_ylabel('Variance capture', labelpad=2)

    per_model_panel(c, values['restricted_minus_full'])
    c.axhline(.003, color=GREY, lw=.6, ls=(0, (2, 2)))
    c.text(2.45, .00308, '.003', fontsize=4.6, color=GREY, ha='right', va='bottom')
    c.set_ylim(0, .0036); c.set_yticks([0, .001, .002, .003], ['0', '.001', '.002', '.003'])
    c.set_ylabel('Restricted $-$ full', labelpad=2)

    offs = np.linspace(-.27, .27, 4)
    for j, model in enumerate(MODELS):
        for k, coll in enumerate(COLLS):
            e = values['allhead_both'][model].get(coll)
            if e is None:
                continue
            y, lo, hi = e
            if lo is None:
                d.plot(j + offs[k], y, marker=CMARK[coll], color=PALETTE[model], markersize=2.8, ls='none')
            else:
                point(d, j + offs[k], y, lo, hi, model, coll)
    d.set_xticks(range(3), [NAMES[m] for m in MODELS]); d.set_xlim(-.5, 2.5); d.tick_params(axis='x', length=0)
    d.set_ylim(.5, .9); d.set_yticks([.5, .6, .7, .8, .9], ['.5', '.6', '.7', '.8', '.9'])
    d.set_ylabel('Share of pairs', labelpad=2)

    handles = [Line2D([], [], color='#444', marker=CMARK[cc], markersize=3, ls='none',
                      markerfacecolor='#444' if CFILL[cc] == 'full' else 'white', label=CLAB[cc]) for cc in COLLS]
    fig.legend(handles=handles, loc='lower center', ncol=4, bbox_to_anchor=(.5, -.025), fontsize=5.4, frameon=False,
               handlelength=1.0, handletextpad=.3, columnspacing=1.6)
    for ax in axes:
        style_ax(ax)
    OUT.mkdir(exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(OUT / f'shadow_replication.{ext}', dpi=300, bbox_inches=None, facecolor='white')
    Path(__file__).with_name('shadow_replication_values.json').write_text(json.dumps(values, indent=1) + '\n')
    print(json.dumps({k: values[k] for k in ('closure', 'capture', 'restricted_minus_full', 'allhead_both')}, indent=0)[:3000])


if __name__ == '__main__':
    main()
