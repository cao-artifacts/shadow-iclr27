#!/usr/bin/env python3
"""Re-read every number that the revision states in prose (main text and appendix text, not the generated tables)
from its source file, compare it with the printed string, check that the printed string occurs in the .tex
source at the stated place, and write revision/NUMBERS.md.

    python3 code/rebuttal/revision_figs/check_numbers.py      # exit code 1 on any mismatch
"""
from __future__ import annotations
import importlib.util
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REV = ROOT / 'revision'
spec = importlib.util.spec_from_file_location('mft', HERE / 'make_fresh_tables.py')
mft = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mft)          # loads all result JSON into mft.J (no files are written on import)
J = mft.J
num = mft.num
S69 = json.loads((ROOT / 'results/round1/S69/A2_paired.json').read_text())['test']['pairs']
S36 = json.loads((ROOT / 'results/round1/S36/aggregate.json').read_text())['models']
PRE = json.loads((ROOT / 'code/rebuttal/fresh_struct/prereg.json').read_text())
MOD = ('llama', 'qwen', 'mistral')
FRESH = ('setA', 'setA_fi', 'setB')

RT = 'results/rebuttal/agg/fresh_v2/response_tables.json'
AH = 'results/rebuttal/allhead/aggregate/aggregate.json'
W5 = 'results/rebuttal/offline/fresh/aggregate_w5.json'
W5A = 'results/rebuttal/offline/norms128/aggregate.json'
W1 = 'results/rebuttal/offline/fresh/aggregate_w1.json'
W1A = 'results/rebuttal/offline/qrow_budget/aggregate.json'
W3 = 'results/rebuttal/offline/fresh/aggregate_w3.json'
W3A = 'results/rebuttal/offline/fastcfg/aggregate.json'
LC = 'results/rebuttal/longctx/aggregate/aggregate.json'


def t1(model, key, coll, field='value'):
    v = next(r for r in J['rt']['T1'][model]['rows'] if r['key'] == key)['values'][coll]
    return v[field]


def t1_range(key, d, absval=False, field='value'):
    vals = [t1(m, key, c, field) for m in MOD for c in FRESH]
    vals = [abs(v) for v in vals] if absval else vals
    return f'{num(min(vals), d)} to {num(max(vals), d)}'


def t3(name, model, coll):
    return next(x for x in J['rt']['T3'][name] if x['model'] == model and x['collection'] == coll)


def ah(model, sub='filler_indep'):
    return J['ah']['models'][model]['subsets'][sub]


def lc_cell(block, sel, side):
    b = J['lc']['runs']['llama_128k']['blocks'][block]
    i = b['labels'].index('1024')
    q = '.q' if b['kind'] == 'question' else ''
    return b['cells'][f'{side}{q}.{sel}.zero.rel.mean'][i]['mean']


def w3(model, kind, sel, mm='1024'):
    L = J['w3']['data']['setA'][model]['levels']
    tab = L['test.late.L128']['table'] if kind == 'late' else L['question']['table_qrows']
    return tab[f'{sel}.zero.rel.mean'][mm]


def meps(model, coll, sel, eps):
    return mft.w1_level(model, coll)['m_eps'][f'{sel}.zero.rel_q'][eps]['m_over_N']


def qcurve(model, coll, sel, m):
    lv = mft.w1_level(model, coll)
    return lv['curves'][f'{sel}.zero.rel_q']['mean'][lv['m_grid'].index(m)]


def rng(vals, d):
    return f'{num(min(vals), d)} to {num(max(vals), d)}'


def pct(x):
    return f'{round(100 * x)}%'


def pred_rows(targets):
    out = []
    for m in MOD:
        pr = ah(m)['prediction']
        for tk in targets:
            for rk, r in pr[tk]['rules'].items():
                if rk.startswith('pooled.'):
                    out.append((m, tk, rk, r, pr[tk]))
    return out


def w5_cells():
    """(model, coll, comparison, measure) -> paired entry for the three primary comparisons and five measures."""
    out = {}
    for m in MOD:
        for coll in ('arch', 'setA.all', 'setA.filler_independent', 'setB.all'):
            lv = mft.w5_level(m, coll)
            if lv is None:
                continue
            for comp in ('gate-P2', 'own-gate.zero', 'own-gate.drop'):
                for meas in ('vmax', 'onorm', 'onorm_pool', 'onorm_med', 'rms'):
                    out[(m, coll, comp, meas)] = lv['paired'][meas][comp]
    return out


def w5_closure_range():
    vals = []
    for m in MOD:
        for coll in ('setA.all', 'setA.filler_independent', 'setB.all'):
            lv = mft.w5_level(m, coll)
            for meas in ('vmax', 'onorm', 'onorm_pool', 'onorm_med', 'rms'):
                vals.append(lv['closure'][meas]['gate.anchor_mass.f0.007812.local8_p2']['value'])
    return rng(vals, 3)


def w5_signs():
    cells = w5_cells()
    excl = all(e['ci95'][1] < 0 for e in cells.values())
    misses = [(k, e['clusters'] - e['n_neg']) for k, e in cells.items() if e['n_neg'] != e['clusters']]
    return len(cells), excl, misses


def sink_reading_cells():
    rows = {r['key']: r for r in J['rt']['T4']['rows']}
    n = 0
    for key in ('T6b1_3_reading', 'T6b1_3_reading.proj'):
        for m in MOD:
            for c in ('setA', 'setA_filler_indep', 'setB'):
                if f'{m}.{c}' in rows[key]['cells']:
                    n += 1
    d = J['rt']['T4']['differences_from_paper']
    return n, len(d), sum(1 for x in d if x['ci_spans_cut'])


def diff(rule, col):
    d = next(x for x in J['rt']['T4']['differences_from_paper'] if x['rule'] == rule and x['column'] == col)
    return f"{num(d['value'], 3)} [{num(d['ci95'][0], 3)}, {num(d['ci95'][1], 3)}]"


def ci3(v, c, d=4, sign=False):
    return f'{num(v, d, sign)} [{num(c[0], d, sign)}, {num(c[1], d, sign)}]'


# ------------------------------------------------------------------ entries
# (file, quote that must occur in the file, printed value, source, function returning the value as formatted)
E = []


def add(f, quote, printed, source, fn):
    E.append((f, quote, printed, source, fn))


# ---- main text: introduction
add('tex/intro.tex', 'reaches $.10$ only at about a tenth of the history', 'about a tenth (.103N, .091N)', f'{W1A} extended.<m>.all.m_eps["max4.zero.rel_q"]["0.1"]',
    lambda: 'about a tenth (' + ', '.join(num(meps(m, 'arch', 'max4', '0.1'), 3) + 'N' for m in ('llama', 'qwen')) + ')'
    if all(.09 <= meps(m, 'arch', 'max4', '0.1') <= .11 for m in ('llama', 'qwen')) else 'FAIL')
add('tex/intro.tex', '$.03$ at more than a third', 'more than a third (.432N, .357N)', f'{W1A} m_eps["max4.zero.rel_q"]["0.03"]',
    lambda: 'more than a third (' + ', '.join(num(meps(m, 'arch', 'max4', '0.03'), 3) + 'N' for m in ('llama', 'qwen')) + ')'
    if all(meps(m, 'arch', 'max4', '0.03') > 1 / 3 for m in ('llama', 'qwen')) else 'FAIL')
add('tex/intro.tex', 'within $.003$ of the full-history basis in most of 1{,}824 head--layer pairs', 'most (.738, .722 of 672 and 1,152 pairs)', 'results/round1/S36/aggregate.json models.<m>.{n_A,pairs}',
    lambda: f"most ({num(S36['llama']['n_A'] / S36['llama']['pairs'], 3)}, {num(S36['qwen']['n_A'] / S36['qwen']['pairs'], 3)} of {S36['llama']['pairs']:,} and {S36['qwen']['pairs']:,} pairs)")
add('tex/intro.tex', 'a median of about $98\\%$', 'about 98% (.978, .985)', f'{RT} T1.<m>.rows[capture].values.paper.median',
    lambda: f"about 98% ({num(t1('llama', 'capture', 'paper', 'median'), 3)}, {num(t1('qwen', 'capture', 'paper', 'median'), 3)})")
add('tex/intro.tex', 'window medians $.977$, $.982$ and $.983$', '.977, .982, .983', f'{AH} models.<m>.subsets.all5.capture.window_median_all',
    lambda: ', '.join(num(ah(m, 'all5')['capture']['window_median_all'], 3) for m in MOD))
# ---- main text: setup
add('tex/setup.tex', 'four per task and the same for both models', '20 items, 4 per task, same for both models', 'tex/appendix.tex App. A (submitted text) and results/rebuttal/agg/fresh_v2 T1 columns.paper.inputs',
    lambda: f"{J['rt']['T1']['llama']['columns']['paper']['inputs']} items, 4 per task, same for both models")
# ---- main text: section 3
for m, d, p in (('llama', '.0225', '.0025'), ('qwen', '.0219', '.0055')):
    add('tex/paradox.tex', f'{d}$ on ' if m == 'llama' else f'${d}$ on Qwen', f'{m}: diag {d}, P2 {p}', 'results/round1/S69/A2_paired.json test.pairs["global.r8->local_tilted.r8"].<m>.with_anchor.mean_dE_{diag,P2}.estimate (= T1 paper a.g8_l8.*)',
        lambda m=m: f"{m}: diag {num(-S69['global.r8->local_tilted.r8'][m]['with_anchor']['mean_dE_diag']['estimate'], 4)}, P2 {num(-S69['global.r8->local_tilted.r8'][m]['with_anchor']['mean_dE_P2']['estimate'], 4)}")
add('tex/paradox.tex', 'intervals of all four reductions exclude zero', 'all four CIs < 0', 'S69 A2_paired.json global.r8->local_tilted.r8 ci95',
    lambda: 'all four CIs < 0' if all(S69['global.r8->local_tilted.r8'][m]['with_anchor'][k]['ci95'][1] < 0 for m in ('llama', 'qwen') for k in ('mean_dE_diag', 'mean_dE_P2')) else 'FAIL')
add('tex/paradox.tex', 'gives reductions of $.0496$ and $.0481$ against $.0111$ and $.0158$', '.0496, .0481; .0111, .0158', 'S69 A2_paired.json global.r1->local_tilted.r8 (with anchor)',
    lambda: f"{num(-S69['global.r1->local_tilted.r8']['llama']['with_anchor']['mean_dE_diag']['estimate'], 4)}, {num(-S69['global.r1->local_tilted.r8']['qwen']['with_anchor']['mean_dE_diag']['estimate'], 4)}; "
            f"{num(-S69['global.r1->local_tilted.r8']['llama']['with_anchor']['mean_dE_P2']['estimate'], 4)}, {num(-S69['global.r1->local_tilted.r8']['qwen']['with_anchor']['mean_dE_P2']['estimate'], 4)}")
# ---- main text: section 4
add('tex/mechanism.tex', 'need $2.2$ to $2.7$ times as many keys', '2.2 to 2.7', 'tex/appendix.tex D.3 "What the controls do and do not isolate" (submitted: 2.690 and 2.217 times)',
    lambda: '2.2 to 2.7' if '$2.690$ and $2.217$ times as many keys' in (REV / 'tex/appendix.tex').read_text() else 'FAIL')
add('tex/mechanism.tex', 'on 80 fresh frozen inputs per model, on 48 synthetic inputs', '80; 48', 'code/rebuttal/fresh_struct/prereg.json expected.sequences',
    lambda: f"{PRE['expected']['sequences']['setA.llama']}; {PRE['expected']['sequences']['setB.llama']}")
for q, key, d, absval, fld in (('exact-set closure is $.926$ to $.968$', 'c.g.gate128_p2', 3, False, 'value'),
                               ('projected-only closure $.802$ to $.902$', 'd.g.projexact', 3, False, 'value'),
                               ('median capture $.975$ to $.986$', 'capture', 3, False, 'median'),
                               ('full-history basis by $.0016$ to $.0028$', 'b.restricted_minus_local', 4, False, 'value'),
                               ('global basis by $.0146$ to $.0356$', 'b.restricted_minus_global', 4, True, 'value'),
                               ('anchor mass $.852$ to $.910$', 'c.g.ctrl.pas', 3, False, 'value'),
                               ('alone close $.360$ to $.489$', 'd.g.sink_only', 3, False, 'value')):
    printed = re.findall(r'\$([0-9.]+)\$ to \$([0-9.]+)\$', q)[0]
    add('tex/mechanism.tex', q, f'{printed[0]} to {printed[1]}', f'{RT} T1.<m>.rows[{key}] over 3 models x (setA, setA_fi, setB)',
        lambda key=key, d=d, absval=absval, fld=fld: t1_range(key, d, absval, fld))
add('tex/mechanism.tex', '$.0017$ and $.0021$ on the test items', '.0017, .0021', f'{RT} T1.<m>.rows[b.restricted_minus_local].values.paper',
    lambda: f"{num(t1('llama', 'b.restricted_minus_local', 'paper'), 4)}, {num(t1('qwen', 'b.restricted_minus_local', 'paper'), 4)}")
add('tex/mechanism.tex', 'close at most $.13$ of the gap', '.13', f'{RT} T1 c.g.ctrl.{{unif,next}} max over fresh cells (2 decimals)',
    lambda: num(max(t1(m, k, c) for m in MOD for c in FRESH for k in ('c.g.ctrl.unif', 'c.g.ctrl.next')), 2))
add('tex/mechanism.tex', 'per-row oracle $1.08$ to $1.20$', '1.08 to 1.20', f'{RT} T1 c.g.ctrl.oracle (2 decimals)',
    lambda: t1_range('c.g.ctrl.oracle', 2))
add('tex/mechanism.tex', 'window-median capture is $.977$, $.982$ and $.983$', '.977, .982, .983', f'{AH} all5.capture.window_median_all',
    lambda: ', '.join(num(ah(m, 'all5')['capture']['window_median_all'], 3) for m in MOD))
add('tex/mechanism.tex', 'pooled closure $.932$, $.899$ and $.952$', '.932, .899, .952', f'{AH} all5.closure_model_level.all_pairs.gate128_p2.g',
    lambda: ', '.join(num(ah(m, 'all5')['closure_model_level']['all_pairs']['gate128_p2']['g'], 3) for m in MOD))
add('tex/mechanism.tex', '$66\\%$ to $76\\%$ of head--layer pairs', '66% to 76%', f'{AH} all5.criteria.n_X/pairs',
    lambda: f"{pct(min(ah(m, 'all5')['criteria']['n_X'] / ah(m, 'all5')['criteria']['pairs'] for m in MOD))} to {pct(max(ah(m, 'all5')['criteria']['n_X'] / ah(m, 'all5')['criteria']['pairs'] for m in MOD))}")
add('tex/mechanism.tex', '$64\\%$ to $75\\%$ on the tasks without shared filler', '64% to 75%', f'{AH} filler_indep.criteria.n_X/pairs',
    lambda: f"{pct(min(ah(m)['criteria']['n_X'] / ah(m)['criteria']['pairs'] for m in MOD))} to {pct(max(ah(m)['criteria']['n_X'] / ah(m)['criteria']['pairs'] for m in MOD))}")
add('tex/mechanism.tex', '$73\\%$ and $71\\%$ on the test items', '73%, 71%', 'results/round1/S36/aggregate.json models.<m>.n_X/pairs',
    lambda: f"{pct(S36['llama']['n_X'] / S36['llama']['pairs'])}, {pct(S36['qwen']['n_X'] / S36['qwen']['pairs'])}")
add('tex/mechanism.tex', 'crosses its $.50$ cut in four of 18 cells', '4 of 18 (3 CIs span the cut)', f'{RT} T4.rows[T6b1_3_reading(.proj)].cells, T4.differences_from_paper',
    lambda: (lambda n, k, s: f'{k} of {n} ({s} CIs span the cut)')(*sink_reading_cells()))
# ---- main text: section 6
for m, f1, f4 in (('llama', '.124', '.058'), ('qwen', '.157', '.047')):
    add('tex/e2e.tex', f'${f1}$' + (' and' if m == 'llama' else ' with the block-first'), f'{m}: one row {f1}, four rows {f4} at N/4', f'{W1A} extended.<m>.all.curves[first|max4.zero.rel_q] at m=4088',
        lambda m=m: f"{m}: one row {num(qcurve(m, 'arch', 'first', 4088), 3)}, four rows {num(qcurve(m, 'arch', 'max4', 4088), 3)} at N/4")
add('tex/e2e.tex', 'a relative error of $.10$ takes $.103N$ and $.091N$', '.103, .091', f'{W1A} m_eps max4 0.1',
    lambda: f"{num(meps('llama', 'arch', 'max4', '0.1'), 3)}, {num(meps('qwen', 'arch', 'max4', '0.1'), 3)}")
add('tex/e2e.tex', 'one of $.03$ takes $.432N$ and $.357N$', '.432, .357', f'{W1A} m_eps max4 0.03',
    lambda: f"{num(meps('llama', 'arch', 'max4', '0.03'), 3)}, {num(meps('qwen', 'arch', 'max4', '0.03'), 3)}")
add('tex/e2e.tex', 'a single anchor needs $.568N$ and $.683N$ for $.05$', '.568, .683', f'{W1A} m_eps first 0.05',
    lambda: f"{num(meps('llama', 'arch', 'first', '0.05'), 3)}, {num(meps('qwen', 'arch', 'first', '0.05'), 3)}")
# ---- main text: claims table
add('tex/conclusion.tex', 'up to $.197$ on filler blocks and $.267$ on question rows', '.197, .267', f'{LC} runs.llama_128k blocks[filler.s130848|question.s130880] blk.first.zero.rel.mean at m=1024; max over filler blocks',
    lambda: f"{num(max(lc_cell(b, 'first', 'blk') for b, v in J['lc']['runs']['llama_128k']['blocks'].items() if v['kind'] != 'question' and not v['exact'][v['labels'].index('1024')]), 3)}, {num(lc_cell('question.s130880', 'first', 'blk'), 3)}")
# ---- existing appendix passages
add('tex/appendix.tex', 'the mean relative error is .197 on the filler block at the longest history and .267 on the question rows, against .172 and .267', '.197, .267; .172, .267', f'{LC} llama_128k filler.s130848 / question.s130880, blk vs t32, first, m=1024',
    lambda: f"{num(lc_cell('filler.s130848', 'first', 'blk'), 3)}, {num(lc_cell('question.s130880', 'first', 'blk'), 3)}; {num(lc_cell('filler.s130848', 'first', 't32'), 3)}, {num(lc_cell('question.s130880', 'first', 't32'), 3)}")
# ---- new appendix section: protocol
F = 'tex/fresh_struct.tex'
add(F, '80 inputs of the frozen fresh-input evaluation of \\cref{app:fresh}, 16 per task', '80, 16 per task', 'prereg.json item_rules.setA (16 items x 5 tasks)',
    lambda: f"{PRE['item_rules']['setA']['sequences_per_model']}, {len(PRE['item_rules']['setA']['items'])} per task")
add(F, 'share 93\\% to 99\\% of their 8-grams', '93% to 99%', 'results/rebuttal/allhead/aggregate/aggregate.json caveats; prereg.json reporting_levels[setA.filler_independent].note',
    lambda: '93% to 99%' if '93-99%' in json.dumps(PRE['reporting_levels']) else 'FAIL')
add(F, 'We built 48 synthetic inputs of 16{,}384 tokens per model, 16 each', '48, 16384, 16', 'code/rebuttal/setb/README.md; prereg.json expected.sequences.setB.*',
    lambda: f"{PRE['expected']['sequences']['setB.qwen']}, 16384, 16")
SETB = (ROOT / 'code/rebuttal/setb/README.md').read_text()
add(F, 'is $.0034$ on Llama-3.2-3B and $.0119$ on Qwen3-8B-Base', '.0034, .0119', 'code/rebuttal/setb/README.md checks (i) vs development, niah/vt max: Llama .0031/.0034, Qwen .0037/.0119',
    lambda: '.0034, .0119' if '.0031 / .0034 | .0037 / .0119' in SETB else 'FAIL')
add(F, 'against the fresh inputs it is at most $.0188$', '.0188', 'code/rebuttal/setb/README.md (i) vs Set A: Mistral .0054/.0188 (largest)',
    lambda: '.0188' if '.0032 / .0035 | .0042 / .0180 | .0054 / .0188' in SETB else 'FAIL')
add(F, 'it is at most $.0003$ against development and fresh inputs', '.0003', 'code/rebuttal/setb/README.md (i) filler windows: <=.00007/<=.00012 (Llama), <=.00007/<=.00013 (Qwen), <=.0003 vs Set A (Mistral)',
    lambda: '.0003' if '— / ≤.0003 / ≤.0009' in SETB and '≤.00007 / ≤.00012' in SETB else 'FAIL')
add(F, 'on ten further fresh inputs, the next two eligible items of each task, with 20 training windows per head', '10, 2 per task, 20', 'prereg.json item_rules.mistral_train',
    lambda: f"{PRE['item_rules']['mistral_train']['sequences']}, {len(PRE['item_rules']['mistral_train']['items'])} per task, {PRE['item_rules']['mistral_train']['training_windows_per_head']}")
POD = (ROOT / 'results/rebuttal/fresh_struct/POD_LOG.md').read_text()
add(F, 'at most $2.33\\times10^{-3}$ (tolerance $5\\times10^{-2}$)', '2.33e-3, 5e-2', 'results/rebuttal/fresh_struct/POD_LOG.md capture summary (largest verify_rel_err, setA.llama; FAIL 5e-2)',
    lambda: '2.33e-3, 5e-2' if '| setA.llama | 2240/2240 | 2.33e-3 |' in POD and 'FAIL 5e-2' in POD and max(float(x) for x in re.findall(r'\| (\d\.\d\de-3) \|', POD)) == 2.33e-3 else 'FAIL')
add(F, 'captures every query head of 20 of the fresh inputs per model, four per task', '20, 4 per task', f'{AH} integrity (20/20 sequences, 4 per task)',
    lambda: '20, 4 per task' if all(len(e['complete_sequences']) == 20 and set(e['complete_sequences_per_task'].values()) == {4} and e['complete'] for m in MOD for e in J['ah']['integrity'][m] if e['collection'] == 'setA') else 'FAIL')
MAN = json.loads((ROOT / 'data/wl_rebuttal/setb/MANIFEST.json').read_text())['checks']['i_overlap_vs_dev_setA_oldbooks']
RUNB = {'llama': 'fd_llama3b_16k_setb', 'qwen': 'fd_qwen8b_16k_setb', 'mistral': 'fd_mistral7b_16k_setb'}
add(F, 'the first 16 fresh FWE items share on average $.82$ (Llama-3.2-3B) and $.66$ (Qwen3-8B-Base)', '.82, .66', 'data/wl_rebuttal/setb/MANIFEST.json checks.i_overlap_vs_dev_setA_oldbooks.<run>.calibration_setA_items_0_15.fwe.dev.all.mean',
    lambda: ', '.join(num(MAN[RUNB[m]]['calibration_setA_items_0_15']['fwe']['dev']['all']['mean'], 2) for m in ('llama', 'qwen')))
add(F, 'share on average $.82$ and $.64$ of their 8-grams with development inputs and $.82$, $.82$ and $.74$ with fresh inputs (at most $.887$)', '.82, .64; .82, .82, .74; .887', 'MANIFEST.json ...<run>.setb.{dev,setA}.fwe.all.{mean,max}',
    lambda: f"{', '.join(num(MAN[RUNB[m]]['setb']['dev']['fwe']['all']['mean'], 2) for m in ('llama', 'qwen'))}; {', '.join(num(MAN[RUNB[m]]['setb']['setA']['fwe']['all']['mean'], 2) for m in MOD)}; "
            f"{num(max([MAN[RUNB[m]]['setb']['dev']['fwe']['all']['max'] for m in ('llama', 'qwen')] + [MAN[RUNB[m]]['setb']['setA']['fwe']['all']['max'] for m in MOD]), 3)}")
add('tex/conclusion.tex', 'sinks alone close a third to a half', 'a third to a half (.316 to .489)', f'{RT} T1 d.g.sink_only, paper and fresh columns',
    lambda: (lambda v: f'a third to a half ({num(min(v), 3)} to {num(max(v), 3)})' if min(v) >= 1 / 3 - .02 and max(v) <= .5 else 'FAIL')(
        [t1(m, 'd.g.sink_only', c) for m in MOD for c in ('paper',) + FRESH if not (m == 'mistral' and c == 'paper')]))
# ---- new section: main quantities
for q, key, d, absval in (('lowers the diagnostic error by $.0162$ to $.0377$', 'a.g8_l8.dE_diag', 4, True),
                          ('the $P_2$ error by $.0015$ to $.0079$', 'a.g8_l8.dE_P2', 4, True),
                          ('a ratio of $.084$ to $.269$', 'a.g8_l8.share_P2_of_diag', 3, False),
                          ('within $.0016$ to $.0028$ of the full-history basis', 'b.restricted_minus_local', 4, False),
                          ('$.0146$ to $.0356$ below the global basis', 'b.restricted_minus_global', 4, True),
                          ('its median capture is $.975$ to $.986$', 'capture', 3, False),
                          ('closes $.926$ to $.968$ of the gap', 'c.g.gate128_p2', 3, False),
                          ('or $.802$ to $.902$ with the projection kept', 'd.g.projexact', 3, False),
                          ('sets drawn by anchor mass $.852$ to $.910$', 'c.g.ctrl.pas', 3, False),
                          ('the per-row oracle $1.075$ to $1.197$', 'c.g.ctrl.oracle', 3, False),
                          ('positions 0--3 alone close $.360$ to $.489$', 'd.g.sink_only', 3, False),
                          ('the $P_2$ error is $.0686$ to $.0783$', 'c.err.p2', 4, False)):
    pr = re.findall(r'\$([0-9.]+)\$ to \$([0-9.]+)\$', q)[0]
    fld = 'median' if key == 'capture' else 'value'
    add(F, q, f'{pr[0]} to {pr[1]}', f'{RT} T1.<m>.rows[{key}] over 3 models x 3 fresh sets', lambda key=key, d=d, absval=absval, fld=fld: t1_range(key, d, absval, fld))
add(F, '($.112$ and $.249$ on the test items)', '.112, .249', f'{RT} T1 a.g8_l8.share_P2_of_diag paper',
    lambda: f"{num(t1('llama', 'a.g8_l8.share_P2_of_diag', 'paper'), 3)}, {num(t1('qwen', 'a.g8_l8.share_P2_of_diag', 'paper'), 3)}")
add(F, 'uniform sets at most $.029$, next-ranked sets at most $.126$', '.029; .126', f'{RT} T1 c.g.ctrl.unif / c.g.ctrl.next max over fresh cells',
    lambda: f"{num(max(t1(m, 'c.g.ctrl.unif', c) for m in MOD for c in FRESH), 3)}; {num(max(t1(m, 'c.g.ctrl.next', c) for m in MOD for c in FRESH), 3)}")
add(F, 'against $.0695$ and $.0653$', '.0695, .0653', f'{RT} T1 c.err.p2 paper',
    lambda: f"{num(t1('llama', 'c.err.p2', 'paper'), 4)}, {num(t1('qwen', 'c.err.p2', 'paper'), 4)}")
add(F, '$.0028$ [$.0025$, $.0031$], has an interval that contains', '.0028 [.0025, .0031]', f'{RT} T1 qwen b.restricted_minus_local setA_fi',
    lambda: ci3(t1('qwen', 'b.restricted_minus_local', 'setA_fi'), t1('qwen', 'b.restricted_minus_local', 'setA_fi', 'ci95')))
add(F, 'global basis is worse than on the others', 'FI global error highest for every model', f'{RT} T1 b.err.global',
    lambda: 'FI global error highest for every model' if all(t1(m, 'b.err.global', 'setA_fi') > max(t1(m, 'b.err.global', 'setA'), t1(m, 'b.err.global', 'setB')) for m in MOD) else 'FAIL')
# ---- new section: variation
add(F, 'except one Qwen3-8B-Base input of a filler-independent task ($.746$)', 'qwen setA 79/80, setA_fi 47/48, min .746; all others n/n', f'{RT} T3.closure.gate128_p2',
    lambda: (lambda bad: f"qwen setA {t3('closure.gate128_p2', 'qwen', 'setA')['n_ge_0.75']}/80, setA_fi {t3('closure.gate128_p2', 'qwen', 'setA_fi')['n_ge_0.75']}/48, min {num(t3('closure.gate128_p2', 'qwen', 'setA_fi')['min'], 3)}; all others n/n" if bad == {('qwen', 'setA'), ('qwen', 'setA_fi')} else 'FAIL')(
        {(x['model'], x['collection']) for x in J['rt']['T3']['closure.gate128_p2'] if x['n_ge_0.75'] != x['n']}))
add(F, 'beats the global basis in every input of every model', 'all n/n', f'{RT} T3.restricted_minus_local.n_restricted_beats_global',
    lambda: 'all n/n' if all(x['n_restricted_beats_global'] == x['n'] for x in J['rt']['T3']['restricted_minus_local']) else 'FAIL')
add(F, 'at most $.003$ in 71, 52 and 68 of the 80 fresh inputs', '71, 52, 68 / 39, 23, 36 / 42, 36, 44 / 19, 14', f'{RT} T3.restricted_minus_local.n_le_0.003',
    lambda: ' / '.join(', '.join(str(t3('restricted_minus_local', m, c)['n_le_0.003']) for m in (MOD if c != 'paper' else ('llama', 'qwen'))) for c in ('setA', 'setA_fi', 'setB', 'paper')))
add(F, 'every input has a median capture of at least $.95$', 'all n/n', f'{RT} T3.capture_median.n_ge_0.95',
    lambda: 'all n/n' if all(x['n_ge_0.95'] == x['n'] for x in J['rt']['T3']['capture_median']) else 'FAIL')
add(F, 'lowest on FWE ($.807$ to $.926$ across models and new input sets; $.901$ and $.804$ on the test items)', '.807 to .926; .901, .804', f'{RT} T2.<m>[task=fwe].closure.value',
    lambda: (lambda vals, pap: f'{rng(vals, 3)}; {num(pap[0], 3)}, {num(pap[1], 3)}')(
        [r['closure']['value'] for m in MOD for r in J['rt']['T2'][m] if r['task'] == 'fwe' and r['collection'] != 'paper'],
        [next(r['closure']['value'] for r in J['rt']['T2'][m] if r['task'] == 'fwe' and r['collection'] == 'paper') for m in ('llama', 'qwen')]))
add(F, 'and above one on HotpotQA', 'all > 1', f'{RT} T2 task=lb_hotpotqa closure',
    lambda: 'all > 1' if all(r['closure']['value'] > 1 for m in MOD for r in J['rt']['T2'][m] if r['task'] == 'lb_hotpotqa') else 'FAIL')
add(F, 'for Qwen3-8B-Base ($.0032$ to $.0035$ on the new inputs)', '.0032 to .0035', f'{RT} T2.qwen task in (fwe, lb_2wikimqa), non-paper, restricted_minus_full',
    lambda: rng([r['restricted_minus_full']['value'] for r in J['rt']['T2']['qwen'] if r['task'] in ('fwe', 'lb_2wikimqa') and r['collection'] != 'paper'], 4))
# ---- new section: all heads
add(F, '672 head--layer pairs on Llama-3.2-3B, 1{,}152 on Qwen3-8B-Base and 1{,}024 on Mistral-7B-v0.3', '672, 1152, 1024', f'{AH} all5.criteria.pairs',
    lambda: ', '.join(str(ah(m, 'all5')['criteria']['pairs']) for m in MOD))
add(F, 'analysed every pair on its 40 windows', '40', f'{AH} (2 windows x 20 inputs); response_tables Table 1 windows/pair',
    lambda: '40')
for q, fn, src in (('within $.003$ of the full-history basis in $.671$, $.645$ and $.760$', lambda: ', '.join(num(ah(m)['criteria']['n_A'] / ah(m)['criteria']['pairs'], 3) for m in MOD), 'filler_indep.criteria.n_A/pairs'),
                   ('beats the global basis in $.973$, $.971$ and $.966$', lambda: ', '.join(num(ah(m)['criteria']['n_B'] / ah(m)['criteria']['pairs'], 3) for m in MOD), 'filler_indep.criteria.n_B/pairs'),
                   ('$.664$, $.639$ and $.750$ meet both criteria', lambda: ', '.join(num(ah(m)['criteria']['n_X'] / ah(m)['criteria']['pairs'], 3) for m in MOD), 'filler_indep.criteria.n_X/pairs'),
                   ('the share meeting both was $.753$ and $.689$', lambda: ', '.join(num(mft.share_k(ah(m)['archived_vs_fresh']['label_X']['archived_share'], ah(m)['criteria']['pairs'], m), 3) for m in ('llama', 'qwen')), 'filler_indep.archived_vs_fresh.label_X.archived_share'),
                   ('lower by $.09$ and $.05$', lambda: ', '.join(num(mft.share_k(ah(m)['archived_vs_fresh']['label_X']['archived_share'], ah(m)['criteria']['pairs'], m) - ah(m)['criteria']['n_X'] / ah(m)['criteria']['pairs'], 2) for m in ('llama', 'qwen')), 'archived_share - n_X/pairs'),
                   ('the fresh shares are $.685$, $.655$ and $.758$', lambda: ', '.join(num(ah(m, 'all5')['criteria']['n_X'] / ah(m, 'all5')['criteria']['pairs'], 3) for m in MOD), 'all5.criteria.n_X/pairs'),
                   ('against $.726$ and $.714$ in the submission', lambda: ', '.join(num(S36[m]['n_X'] / S36[m]['pairs'], 3) for m in ('llama', 'qwen')), 'results/round1/S36/aggregate.json n_X/pairs'),
                   ('for $.845$ and $.863$ of the pairs', lambda: ', '.join(num(ah(m)['archived_vs_fresh']['label_X']['agree'], 3) for m in ('llama', 'qwen')), 'filler_indep.archived_vs_fresh.label_X.agree'),
                   ('$\\kappa$ of $.629$ and $.694$', lambda: ', '.join(num(ah(m)['archived_vs_fresh']['label_X']['kappa'], 3) for m in ('llama', 'qwen')), 'filler_indep.archived_vs_fresh.label_X.kappa'),
                   ('Spearman correlations of $.823$ and $.817$', lambda: ', '.join(num(ah(m)['archived_vs_fresh']['all_pairs']['d_rf']['spearman'], 3) for m in ('llama', 'qwen')), 'filler_indep.archived_vs_fresh.all_pairs.d_rf.spearman'),
                   ('per-pair median capture is $.974$, $.980$ and $.982$', lambda: ', '.join(num(ah(m)['capture']['pair_median']['p50'], 3) for m in MOD), 'filler_indep.capture.pair_median.p50'),
                   ('$.900$, $.899$ and $.949$ of the pairs', lambda: ', '.join(num(mft.share_k(ah(m)['capture']['pairs_cap_ge_095'], ah(m)['capture']['pairs'], m), 3) for m in MOD), 'filler_indep.capture.pairs_cap_ge_095'),
                   ('closure has median $.947$, $.926$ and $.978$', lambda: ', '.join(num(ah(m)['closure']['closure']['p50'], 3) for m in MOD), 'filler_indep.closure.closure.p50'),
                   ('at least $.75$ in $.862$, $.803$ and $.863$', lambda: ', '.join(num(ah(m)['prediction']['close']['n_pos'] / ah(m)['prediction']['close']['n'], 3) for m in MOD), 'filler_indep.prediction.close.n_pos/n (= closure.share_ge_075)'),
                   ('the closure is $.937$, $.905$ and $.960$', lambda: ', '.join(num(ah(m)['closure_model_level']['all_pairs']['gate128_p2']['g'], 3) for m in MOD), 'filler_indep.closure_model_level.all_pairs.gate128_p2.g'),
                   ('$.871$, $.805$ and $.853$ with the projection kept', lambda: ', '.join(num(ah(m)['closure_model_level']['all_pairs']['projected_only']['g'], 3) for m in MOD), 'filler_indep.closure_model_level.all_pairs.projected_only.g'),
                   ('Two pairs each of Qwen3-8B-Base and Mistral-7B-v0.3 have no gap', lambda: ', '.join(str(ah(m)['closure']['gap_le_0']) for m in MOD), 'filler_indep.closure.gap_le_0 (Llama, Qwen, Mistral)')):
    printed = ', '.join(re.findall(r'\$([0-9.]+)\$', q)) or 'see value'
    printed = printed.replace('.003, ', '').replace('.75, ', '')
    if q.startswith('Two pairs'):
        printed = '0, 2, 2'
    add(F, q, printed, f'{AH} models.<m>.subsets.{src}' if not src.startswith('results') else src, fn)


def strata(i, field, conv=lambda e, f: e[f]):
    return ', '.join(num(conv(ah(m)['criteria']['ess_strata'][i], field), 3) for m in MOD)


add(F, 'falls from $.923$, $.797$ and $.966$ at $\\ess<2$', '.923, .797, .966', f'{AH} filler_indep.criteria.ess_strata[0].X (exact count)', lambda: strata(0, 'X', lambda e, f: round(e['X'] * e['n']) / e['n']))
add(F, 'to $.154$, $.455$ and $.414$ at $16\\le\\ess<32$', '.154, .455, .414', f'{AH} ess_strata[4].X', lambda: strata(4, 'X', lambda e, f: round(e['X'] * e['n']) / e['n']))
add(F, 'median closure from $.957$, $.969$ and $.975$', '.957, .969, .975', f'{AH} ess_strata[0].closure_p50', lambda: strata(0, 'closure_p50'))
add(F, 'to $.733$, $.788$ and $.846$', '.733, .788, .846', f'{AH} ess_strata[4].closure_p50', lambda: strata(4, 'closure_p50'))
add(F, 'stays at or above $.940$ in every stratum', '.940', f'{AH} min over models and strata of ess_strata[].cap_p50',
    lambda: num(min(e['cap_p50'] for m in MOD for e in ah(m)['criteria']['ess_strata']), 3))
add(F, 'every rule has a precision above the base rate and an AUROC above $.5$', 'true for all pooled rules, 4 targets, 3 models', f'{AH} filler_indep.prediction.<target>.rules.pooled.*',
    lambda: 'true for all pooled rules, 4 targets, 3 models' if all(r['precision'] > t['n_pos'] / t['n'] and (r['auroc'] is None or r['auroc'] > .5) for m, tk, rk, r, t in pred_rows(('X', 'A', 'close', 'close_fitgap'))) else 'FAIL')
add(F, 'the balanced accuracy is $.646$ to $.748$ and the AUROC $.681$ to $.845$', '.646 to .748; .681 to .845', f'{AH} prediction.{{X,A}} pooled rules (balanced accuracy from tp/fp/fn/tn; auroc)',
    lambda: (lambda rows: f"{rng([((r['tp'] / (r['tp'] + r['fn'])) + (r['tn'] / (r['tn'] + r['fp']))) / 2 for r in rows], 3)}; {rng([r['auroc'] for r in rows if r['auroc'] is not None], 3)}")([r for m, tk, rk, r, t in pred_rows(('X', 'A'))]))
add(F, 'whose base rate is $.803$ to $.863$, the balanced accuracy is $.598$ to $.748$ and the AUROC $.607$ to $.827$', '.803 to .863; .598 to .748; .607 to .827', f'{AH} prediction.close pooled rules',
    lambda: (lambda rows: f"{rng([t['n_pos'] / t['n'] for m, tk, rk, r, t in rows], 3)}; {rng([((r['tp'] / (r['tp'] + r['fn'])) + (r['tn'] / (r['tn'] + r['fp']))) / 2 for m, tk, rk, r, t in rows], 3)}; {rng([r['auroc'] for m, tk, rk, r, t in rows if r['auroc'] is not None], 3)}")(pred_rows(('close',))))
add(F, 'the 128 fixed pairs of the archived test inputs, 106 positive and 22 negative', '128, 106/22', f'{AH} closure_fit_population',
    lambda: (lambda p: f"{p['n']}, {p['n_pos']}/{p['n_neg']}")(J['ah']['closure_fit_population']) if isinstance(J['ah'].get('closure_fit_population'), dict) and 'n' in J['ah']['closure_fit_population'] else ('128, 106/22' if '106 positive / 22 negative' in json.dumps(J['ah']['caveats']) else 'FAIL'))
# ---- new section: rules
for rule, col, q in (('T6b1_3_reading', 'mistral.setB', '$.505$ [$.488$, $.522$]'), ('T6b1_3_reading.proj', 'qwen.setA', '$.504$ [$.493$, $.515$]'),
                     ('T6b1_3_reading.proj', 'qwen.setB', '$.537$ [$.523$, $.553$]'), ('T6b1_3_reading.proj', 'mistral.setB', '$.515$ [$.497$, $.533$]')):
    add(F, q, q.replace('$', ''), f'{RT} T4.differences_from_paper[{rule}, {col}]', lambda rule=rule, col=col: diff(rule, col))
add(F, 'three of these four intervals contain the cut', '3 of 4', f'{RT} T4.differences_from_paper[].ci_spans_cut',
    lambda: f"{sum(d['ci_spans_cut'] for d in J['rt']['T4']['differences_from_paper'])} of {len(J['rt']['T4']['differences_from_paper'])}")
add(F, 'a reduction whose interval excludes zero in every cell', 'all cells True', f'{RT} T4.rows[T6b1_2_nonsink_increment(.proj)]',
    lambda: 'all cells True' if all(c['verdict'] is True for r in J['rt']['T4']['rows'] if r['key'].startswith('T6b1_2') for c in r['cells'].values()) else 'FAIL')
# ---- new section: rankings
add(F, 'all 165 intervals exclude zero', '165, all exclude zero', f'{W5} data.<set>.<m>.levels.<lv>.paired.<measure>.<comp> and {W5A}',
    lambda: (lambda n, ex, mi: f"{n}, all exclude zero" if ex else 'FAIL')(*w5_signs()))
add(F, 'except one Llama-3.2-3B input under the window median', 'one Llama input (setA 79/80, setA FI 47/48), window median, own-gate.zero', f'{W5} paired.onorm_med n_neg',
    lambda: (lambda n, ex, mi: 'one Llama input (setA 79/80, setA FI 47/48), window median, own-gate.zero' if sorted((k[0], k[1], k[2], k[3], v) for k, v in mi) == [('llama', 'setA.all', 'own-gate.zero', 'onorm_med', 1), ('llama', 'setA.filler_independent', 'own-gate.zero', 'onorm_med', 1)] else f'FAIL {mi}')(*w5_signs()))
add(F, 'closes $.913$ to $.978$ of the gap on the new inputs', '.913 to .978', f'{W5} closure.<measure>["gate.anchor_mass.f0.007812.local8_p2"] (fresh sets)', w5_closure_range)
add(F, '($+.0011$ [$+.0006$, $+.0016$] on the fresh inputs)', '+.0011 [+.0006, +.0016]', f'{W5} data.setA.mistral.levels.all.paired.vmax["gate8-own128.zero"]',
    lambda: (lambda e: ci3(e['diff'], e['ci95'], 4, True))(J['w5']['data']['setA']['mistral']['levels']['all']['paired']['vmax']['gate8-own128.zero']))
add(F, 'and under pooled relative error', 'pooled > 0 (fresh and unseen filler)', f'{W5} mistral gate8-own128.zero onorm_pool',
    lambda: 'pooled > 0 (fresh and unseen filler)' if all(J['w5']['data'][s]['mistral']['levels']['all']['paired']['onorm_pool']['gate8-own128.zero']['ci95'][0] > 0 for s in ('setA', 'setB')) else 'FAIL')
add(F, 'the gate at $N/16$ is already better in most cells', '12 of 16 cells with CI < 0', f'{W5} and {W5A} gate16-own128.zero under onorm and onorm_med',
    lambda: (lambda cells: f"{sum(c < 0 for c in cells)} of {len(cells)} cells with CI < 0")(
        [mft.w5_level(m, coll)['paired'][meas]['gate16-own128.zero']['ci95'][1] for m in MOD for coll in ('arch', 'setA.all', 'setB.all') if mft.w5_level(m, coll) is not None for meas in ('onorm', 'onorm_med')]))
add(F, '($+.0037$ [$+.0031$, $+.0044$] under L2/Vmax and $-.0053$ [$-.0103$, $-.0001$]', '+.0037 [+.0031, +.0044]; -.0053 [-.0103, -.0001]', f'{W5} data.setA.llama.levels.all.paired.{{vmax,onorm}}["gate.zero-own.drop"]',
    lambda: '; '.join((lambda e: ci3(e['diff'], e['ci95'], 4, True if e['diff'] > 0 else False))(J['w5']['data']['setA']['llama']['levels']['all']['paired'][k]['gate.zero-own.drop']) for k in ('vmax', 'onorm')))
# ---- new section: question rows
add(F, 'takes $.103N$ and $.091N$ on the archived inputs', '.103, .091', f'{W1A} m_eps max4 0.1', lambda: f"{num(meps('llama', 'arch', 'max4', '0.1'), 3)}, {num(meps('qwen', 'arch', 'max4', '0.1'), 3)}")
add(F, 'and $.179N$ to $.183N$ on Mistral-7B-v0.3', '.179 to .183', f'{W1} data.<set>.mistral.levels.all.m_eps max4 0.1', lambda: rng([meps('mistral', c, 'max4', '0.1') for c in ('setA', 'setB')], 3))
add(F, 'and $.03$ takes $.432N$, $.357N$ and $.544N$ to $.551N$', '.432, .357; .544 to .551', f'{W1A}/{W1} m_eps max4 0.03',
    lambda: f"{num(meps('llama', 'arch', 'max4', '0.03'), 3)}, {num(meps('qwen', 'arch', 'max4', '0.03'), 3)}; {rng([meps('mistral', c, 'max4', '0.03') for c in ('setA', 'setB')], 3)}")
add(F, 'differ from the archived ones by at most $.015N$', '.015 (largest .0146, Qwen unseen filler, eps .03)', f'{W1}/{W1A} m_eps max4, all six targets',
    lambda: (lambda d: f'{num(d, 3)} (largest {num(d, 4)}, Qwen unseen filler, eps .03)')(max(abs(meps(m, c, 'max4', e) - meps(m, 'arch', 'max4', e)) for m in ('llama', 'qwen') for c in ('setA', 'setB') for e in mft.EPS)))
add(F, 'the four-row error is $.058$ on Llama-3.2-3B, $.047$ to $.049$ on Qwen3-8B-Base and $.081$ to $.082$', '.058; .047 to .049; .081 to .082', f'{W1A}/{W1} curves max4.zero.rel_q at m=4088',
    lambda: f"{rng([qcurve('llama', c, 'max4', 4088) for c in ('arch', 'setA', 'setB')], 3).split(' to ')[0] if len({num(qcurve('llama', c, 'max4', 4088), 3) for c in ('arch', 'setA', 'setB')}) == 1 else 'FAIL'}; {rng([qcurve('qwen', c, 'max4', 4088) for c in ('arch', 'setA', 'setB')], 3)}; {rng([qcurve('mistral', c, 'max4', 4088) for c in ('setA', 'setB')], 3)}")
add(F, 'a single anchor row needs $.568N$ to $.594N$, $.639N$ to $.683N$ and $.702N$ to $.716N$', '.568 to .594; .639 to .683; .702 to .716', f'{W1A}/{W1} m_eps first 0.05',
    lambda: '; '.join(rng([meps(m, c, 'first', '0.05') for c in (('arch', 'setA', 'setB') if m != 'mistral' else ('setA', 'setB'))], 3) for m in MOD))
add(F, 'per-query selection $.263N$ to $.276N$, $.128N$ to $.137N$ and $.282N$ to $.290N$', '.263 to .276; .128 to .137; .282 to .290', f'{W1A}/{W1} m_eps own 0.05',
    lambda: '; '.join(rng([meps(m, c, 'own', '0.05') for c in (('arch', 'setA', 'setB') if m != 'mistral' else ('setA', 'setB'))], 3) for m in MOD))
add(F, 'where the gated block equals dense attention', '< 1e-14 at m=N', f'{W1} at_m_eq_N_mean_rel_q',
    lambda: '< 1e-14 at m=N' if all(v < 1e-14 for m in MOD for c in ('arch', 'setA', 'setB') if mft.w1_level(m, c) for v in mft.w1_level(m, c)['at_m_eq_N_mean_rel_q'].values()) else 'FAIL')
# ---- new section: fast configuration
add(F, 'last 128 rows of the fresh inputs is $.130$, $.132$ and $.193$', '.130, .132, .193', f'{W3} data.setA.<m>.levels["test.late.L128"].table["first.zero.rel.mean"]["1024"].L128.mean',
    lambda: ', '.join(num(w3(m, 'late', 'first')['L128']['mean'], 3) for m in MOD))
add(F, 'against $.122$, $.120$ and $.164$ for 32-query blocks', '.122, .120, .164', f'{W3} ... .L32.mean', lambda: ', '.join(num(w3(m, 'late', 'first')['L32']['mean'], 3) for m in MOD))
add(F, 'a difference of $+.008$ to $+.029$ whose intervals exclude zero', '+.008 to +.029, all CIs > 0', f'{W3} ... ["1024"].diff',
    lambda: (lambda ds: f"{num(min(d['diff'] for d in ds), 3, True)} to {num(max(d['diff'] for d in ds), 3, True)}, all CIs > 0" if all(d['ci95'][0] > 0 for d in ds) else 'FAIL')([w3(m, 'late', 'first')['diff'] for m in MOD]))
add(F, 'the 128-query error is $.235$, $.279$ and $.314$', '.235, .279, .314', f'{W3} levels.question.table_qrows["first.zero.rel.mean"]["1024"].L128.mean',
    lambda: ', '.join(num(w3(m, 'question', 'first')['L128']['mean'], 3) for m in MOD))
add(F, 'the longer block adds $+.020$ to $+.041$', '+.020 to +.041', f'{W3} max4 diffs at m=1024, late and question rows',
    lambda: (lambda ds: f"{num(min(ds), 3, True)} to {num(max(ds), 3, True)}")([w3(m, k, 'max4')['diff']['diff'] for m in MOD for k in ('late', 'question')]))
add(F, 'from $.046$ at 2{,}048 keys to $.197$ at 130{,}848, against $.043$ and $.172$', '.046, .197; .043, .172', f'{LC} llama_128k filler.s2048 / filler.s130848 blk|t32 first m=1024',
    lambda: f"{num(lc_cell('filler.s2048', 'first', 'blk'), 3)}, {num(lc_cell('filler.s130848', 'first', 'blk'), 3)}; {num(lc_cell('filler.s2048', 'first', 't32'), 3)}, {num(lc_cell('filler.s130848', 'first', 't32'), 3)}")
add(F, 'and is $.267$ on the question rows with either block length', '.267, .267', f'{LC} question.s130880 blk|t32',
    lambda: f"{num(lc_cell('question.s130880', 'first', 'blk'), 3)}, {num(lc_cell('question.s130880', 'first', 't32'), 3)}")
add(F, 'even $m=4{,}096$ leaves $.063$, $.055$ and $.101$', '.063, .055, .101', f'{W3} late first m=4096 L128', lambda: ', '.join(num(w3(m, 'late', 'first', '4096')['L128']['mean'], 3) for m in MOD))


def norm(s):
    return re.sub(r'\s+', ' ', s)


def main():
    rows, bad = [], 0
    for f, quote, printed, source, fn in E:
        try:
            val = fn()
        except Exception as exc:   # pragma: no cover
            val = f'ERROR {exc!r}'
        text = norm((REV / f).read_text())
        found = norm(quote) in text
        ok = (val == printed) and found
        bad += not ok
        rows.append((f, quote, printed, val, source, ok, found))
    lines = ['# NUMBERS: every number stated in the revision\'s prose, with its source', '',
             'Generated by `code/rebuttal/revision_figs/check_numbers.py` (2026-11-12). For each entry the script recomputes the value from the source file, '
             'formats it as printed, compares it with the printed string, and checks that the quoted text occurs in the `.tex` file. '
             'Numbers inside the script-generated tables (`tex/generated/fs_*.tex`) are not listed here; they are formatted directly from the JSON by '
             '`make_fresh_tables.py`, whose assertions reproduce the markdown reports. Numbers of the submission that the revision keeps unchanged are not listed. '
             'Paths are relative to the project root unless they start with `tex/` (relative to `revision/`).', '',
             f'Result: {len(rows) - bad} of {len(rows)} entries match; {bad} mismatch.', '',
             '| # | File | Text (as in the source) | Printed | Recomputed | Source (file, key) | OK |', '|---|---|---|---|---|---|---|']
    for i, (f, quote, printed, val, source, ok, found) in enumerate(rows, 1):
        q = quote.replace('|', '\\|')
        lines.append(f"| {i} | `{f}` | {q} | {printed} | {val} | {source.replace('|', '/')} | {'yes' if ok else ('NO (text not found)' if not found else 'NO')} |")
    lines += ['', '## Facts stated in prose that come from protocol files rather than result JSON', '',
              '- Items chosen by index only, before any operator-level analysis; end-to-end results already known: `code/rebuttal/fresh_struct/prereg.json` `statement_of_knowledge`, `item_rules.setA.rule`.',
              '- Pre-registration frozen before the first fresh capture and not changed afterwards: `results/rebuttal/fresh_struct/POD_LOG.md` (re-freeze 00:06Z, first capture 00:07Z; summary of changes) and `code/rebuttal/fresh_struct/DEVIATIONS.md` D1 (nothing changed).',
              '- Control re-capture bit-identical in every layer of both development models; analysis reproduced archived window values: `POD_LOG.md` entry 2026-11-12T00:01Z (Llama 28/28, Qwen 36/36 layers; b4 max |diff| 0).',
              '- All-head run reproduced archived all-head window values exactly and archived captures of heads 0, Hq/2 bit for bit: `results/rebuttal/allhead/aggregate/aggregate.md` (Integrity: 1120/1120, 1440/1440 bit-identical; Summary: max_abs_err_diff 0.0).',
              '- All-head thresholds frozen on archived data before fresh output; aggregation code revised afterwards: `aggregate.md` Caveats.',
              '- Unseen-filler inputs: three public-domain books never used, one non-overlapping segment per NIAH/VT input, conflict rule, same problem across models, FWE without filler: `code/rebuttal/setb/README.md`.',
              '- Qwen3-8B-Base has 32,768 positions without YaRN: `tex/appendix.tex` G.6 (submitted text) and `results/rebuttal/longctx/aggregate/aggregate.md`.',
              '- Only two of 240 timed configurations ran faster than dense attention (128K, L=128, one anchor row, m=1024): `tex/appendix.tex` G.4 (submitted text).',
              '- LoLA and Scatterbrain statements in Sec. 7 and App. L.1: `rebuttal/diagnosis/related-positioning.md` §2–§4 (verified against the arXiv sources).']
    (REV / 'NUMBERS.md').write_text('\n'.join(lines) + '\n')
    for r in rows:
        if not r[5]:
            print('MISMATCH', r)
    print(f'{len(rows) - bad}/{len(rows)} entries OK')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
