#!/usr/bin/env python3
"""S69: build the proposed manuscript text from results/round1/S69/A2_paired.json.

S69 itself does not edit tex/ (the workflow gives the manuscript to the writing steps; paradox.tex
Sec. 4 paragraph 2 is S69 -> S40, App B is S69 -> S40 -> S50). This script
  * writes <out>/proposed_text.json with the exact old/new strings and every number's JSON path, and
  * with --apply DIR applies the three edits to DIR/paradox.tex and DIR/appendix.tex (a COPY of the
    manuscript, e.g. a scratch build tree), asserting that every old string occurs exactly once.
It refuses to --apply to the repository's own tex/ unless --allow-repo-tex is given (for the step that
owns the paragraph).

Usage: python3 code/round1/S69/proposed_text.py --json results/round1/S69/A2_paired.json \
           --out results/round1/S69 [--apply /path/to/copy/of/tex]
"""
import argparse
import json
import os
import sys


def f4(x):
    return f'{x:.4f}'.replace('0.', '.', 1)


def pct(x):
    return f'{100 * x:.1f}'


def dec(stat):
    """magnitude of a negative change and its CI as (value, lo, hi) strings"""
    return f4(-stat['estimate']), f4(-stat['ci95'][1]), f4(-stat['ci95'][0])


def build(res):
    br = res['branch']['branch']
    T, D = res['test']['pairs'], res['dev']['pairs']
    main = T['global.r1->local_tilted.r8']
    L, Q = main['llama'], main['qwen']
    src = {}

    def w(st, key):
        return st['with_anchor'][key]

    def fr(st, key):
        return st['row_fractions_rows_1_31'][key]['estimate']

    edits = []
    # (1) DIRECT change fixed by the spec (independent of the branch)
    edits.append(dict(
        file='paradox.tex', kind='replace',
        old='they do not show that better directions make the operator\nworse on a given row.',
        new='they do not show that better directions make the operator\nworse on average.'))
    # (2) branch sentence after 'Both numbers rise ...'
    if br == 'A':
        x, xl, xh = dec(w(L, 'mean_dE_P2'))
        y, yl, yh = dec(w(Q, 'mean_dE_P2'))
        z, _, _ = dec(w(L, 'mean_dE_diag'))
        ww, _, _ = dec(w(Q, 'mean_dE_diag'))
        r1 = f"{L['spearman_rows_1_31']['pooled']:.2f}".replace('0.', '.', 1)
        r2 = f"{Q['spearman_rows_1_31']['pooled']:.2f}".replace('0.', '.', 1)
        p, q = pct(fr(L, 'p_diag_falls_P2_rises')), pct(fr(Q, 'p_diag_falls_P2_rises'))
        pp = pct(fr(L, "p_prime_diag_falls_gt_.01_P2_rises_gt_.01"))
        qq = pct(fr(Q, "p_prime_diag_falls_gt_.01_P2_rises_gt_.01"))
        sent = (f'On the same rows, moving from global $r=1$ to local $r=8$ lowers the error of $P_2$ by ${x}$ '
                f'[${xl}$, ${xh}$] on Llama and ${y}$ [${yl}$, ${yh}$] on Qwen, against ${z}$ and ${ww}$ for the '
                f'diagnostic, and the two changes are positively rank-correlated across rows ($\\rho = {r1}$ and '
                f'${r2}$). The operator still gets worse on some rows: on ${p}\\%$ and ${q}\\%$ of the rows after the '
                f'first of each block the diagnostic error falls while the error of $P_2$ rises, and on ${pp}\\%$ '
                f'and ${qq}\\%$ both change by more than $.01$ in these directions.')
        src.update({
            'X,[a,b]': 'test.pairs["global.r1->local_tilted.r8"].llama.with_anchor.mean_dE_P2 (sign flipped)',
            'Y,[c,d]': 'test.pairs["global.r1->local_tilted.r8"].qwen.with_anchor.mean_dE_P2 (sign flipped)',
            'Z,W': 'test.pairs["global.r1->local_tilted.r8"].{llama,qwen}.with_anchor.mean_dE_diag (sign flipped)',
            'rho': 'test.pairs["global.r1->local_tilted.r8"].{llama,qwen}.spearman_rows_1_31.pooled',
            'p,q': 'test.pairs[...].{llama,qwen}.row_fractions_rows_1_31.p_diag_falls_P2_rises',
            "p',q'": "test.pairs[...].{llama,qwen}.row_fractions_rows_1_31['p_prime_diag_falls_gt_.01_P2_rises_gt_.01']"})
    elif br == 'B':
        a = w(L, 'mean_dE_P2'); b = w(Q, 'mean_dE_P2')
        sent = (f'On the same rows, better directions make $P_2$ worse on average (${f4(a["estimate"])}$ '
                f'[${f4(a["ci95"][0])}$, ${f4(a["ci95"][1])}$] and ${f4(b["estimate"])}$ [${f4(b["ci95"][0])}$, '
                f'${f4(b["ci95"][1])}$]) while the diagnostic improves.')
    else:
        a = w(L, 'mean_dE_P2'); b = w(Q, 'mean_dE_P2')
        z, _, _ = dec(w(L, 'mean_dE_diag'))
        ww, _, _ = dec(w(Q, 'mean_dE_diag'))
        sent = (f'On the same rows, the mean error of $P_2$ does not change detectably (${f4(a["estimate"])}$ '
                f'[${f4(a["ci95"][0])}$, ${f4(a["ci95"][1])}$] and ${f4(b["estimate"])}$ [${f4(b["ci95"][0])}$, '
                f'${f4(b["ci95"][1])}$]) while the diagnostic falls by ${z}$ and ${ww}$.')
    edits.append(dict(file='paradox.tex', kind='insert_after',
                      anchor='make the operator\nworse on average.', new=' ' + sent,
                      note='inserted after the (already changed) sentence "Both numbers rise ... on average."'))
    # (3) App B paragraph: descriptive pairs (test) and the dev supplement (b0, local r1 -> r16)
    desc = [('local_tilted.r1->local_tilted.r8', 'from local $r=1$ to $r=8$'),
            ('global.r8->local_tilted.r8', 'from global to local directions at $r=8$'),
            ('local_tilted.r4->local_tilted.r8', 'from local $r=4$ to $r=8$')]
    parts = []
    ps, rhos = [], []
    for key, label in desc:
        l, qn = T[key]['llama'], T[key]['qwen']
        a, al, ah = dec(w(l, 'mean_dE_P2'))
        b, bl, bh = dec(w(qn, 'mean_dE_P2'))
        c, _, _ = dec(w(l, 'mean_dE_diag'))
        d, _, _ = dec(w(qn, 'mean_dE_diag'))
        parts.append(f'by ${a}$ [${al}$, ${ah}$] and ${b}$ [${bl}$, ${bh}$] {label} (diagnostic: ${c}$ and ${d}$)')
        ps += [fr(l, 'p_diag_falls_P2_rises'), fr(qn, 'p_diag_falls_P2_rises')]
        rhos += [l['spearman_rows_1_31']['pooled'], qn['spearman_rows_1_31']['pooled']]
    dl2, dq2 = D['local.r1->local.r16 [p2]']['llama'], D['local.r1->local.r16 [p2]']['qwen']
    dl4, dq4 = D['local.r1->local.r16 [p4]']['llama'], D['local.r1->local.r16 [p4]']['qwen']
    e2l, e2ll, e2lh = dec(w(dl2, 'mean_dE_P2'))
    e2q, e2ql, e2qh = dec(w(dq2, 'mean_dE_P2'))
    e4l, _, _ = dec(w(dl4, 'mean_dE_P2'))
    e4q, _, _ = dec(w(dq4, 'mean_dE_P2'))
    gl, _, _ = dec(w(dl2, 'mean_dE_diag'))
    gq, _, _ = dec(w(dq2, 'mean_dE_diag'))
    lo_p, hi_p = min(ps), max(ps)
    lo_r, hi_r = min(rhos), max(rhos)
    para = ('\\paragraph{Paired changes on the same rows.} '
            'The smaller steps on the test split behave like the step from global $r=1$ to local $r=8$ in '
            '\\cref{sec:paradox}. On Llama and Qwen respectively, the mean error of $P_2$ falls '
            + parts[0] + ', ' + parts[1] + ', and ' + parts[2] + '. '
            f'For each of these steps the diagnostic error falls while the error of $P_2$ rises '
            f'on ${100 * lo_p:.0f}$--${100 * hi_p:.0f}\\%$ of the rows after the first of each block, and the two '
            f'changes have rank correlation ${lo_r:.2f}$--${hi_r:.2f}$ across rows. '
            f'On the development split, from local $r=1$ to $r=16$ (\\cref{{tab:app_r_sweep}}), the error of $P_2$ '
            f'falls by ${e2l}$ [${e2ll}$, ${e2lh}$] on Llama and ${e2q}$ [${e2ql}$, ${e2qh}$] on Qwen and that of '
            f'$P_2(t/2)^2$ by ${e4l}$ and ${e4q}$, against ${gl}$ and ${gq}$ for the diagnostic; the diagnostic '
            f'error falls while the error of $P_2$ rises on ${pct(fr(dl2, "p_diag_falls_P2_rises"))}\\%$ and '
            f'${pct(fr(dq2, "p_diag_falls_P2_rises"))}\\%$ of the rows after the first of each block, and while that of $P_2(t/2)^2$ rises on '
            f'${pct(fr(dl4, "p_diag_falls_P2_rises"))}\\%$ and ${pct(fr(dq4, "p_diag_falls_P2_rises"))}\\%$.')
    para = para.replace('$0.', '$.')  # rank-correlation range in paper style (.37, not 0.37)
    edits.append(dict(file='appendix.tex', kind='insert_before',
                      anchor='\\paragraph{A polynomial of higher degree.}', new=para + '\n\n',
                      note='App B (app:r_sweep): new paragraph before "A polynomial of higher degree."'))
    src['App B paragraph'] = ('test.pairs[<descriptive pair>].{llama,qwen}.with_anchor.mean_dE_{P2,diag}, '
                              'row_fractions_rows_1_31.p_diag_falls_P2_rises, spearman_rows_1_31.pooled; '
                              'dev.pairs["local.r1->local.r16 [p2|p4]"]...')
    return dict(branch=br, edits=edits, number_sources=src,
                rounding_note=('X (Qwen) = .0158 is the unrounded difference .065263-.081017; the difference of the '
                               'printed means .0810-.0653 is .0157 (one unit in the last place). Likewise the dev '
                               'Qwen P2 change .0074 vs .0733-.0660 = .0073 in tab:app_r_sweep.'))


def apply(edits, tex_dir):
    for e in edits:
        p = os.path.join(tex_dir, e['file'])
        s = open(p, encoding='utf-8').read()
        key = e['old'] if e['kind'] == 'replace' else e['anchor']
        n = s.count(key)
        if n != 1:
            sys.exit(f'{e["file"]}: expected exactly one occurrence of {key!r}, found {n}')
        if e['kind'] == 'replace':
            s = s.replace(key, e['new'])
        elif e['kind'] == 'insert_after':
            s = s.replace(key, key + e['new'])
        else:
            s = s.replace(key, e['new'] + key)
        open(p, 'w', encoding='utf-8').write(s)
        print('applied', e['kind'], 'to', p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--json', required=True)
    ap.add_argument('--out')
    ap.add_argument('--apply')
    ap.add_argument('--allow-repo-tex', action='store_true')
    a = ap.parse_args()
    res = json.load(open(a.json))
    prop = build(res)
    if a.out:
        with open(os.path.join(a.out, 'proposed_text.json'), 'w', encoding='utf-8') as fh:
            json.dump(prop, fh, ensure_ascii=False, indent=1)
        print('wrote', os.path.join(a.out, 'proposed_text.json'))
    if a.apply:
        repo_tex = os.path.realpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../../tex'))
        if os.path.realpath(a.apply) == repo_tex and not a.allow_repo_tex:
            sys.exit('refusing to edit the repository tex/ (S69 does not own the manuscript); '
                     'pass --allow-repo-tex from the step that owns paradox.tex Sec. 4 / App B')
        apply(prop['edits'], a.apply)


if __name__ == '__main__':
    main()
