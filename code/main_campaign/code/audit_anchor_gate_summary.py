"""独立核验anchor门控P0的紧凑摘要公式；不导入或改写claude.private。"""

import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('MKL_NUM_THREADS', '2')

import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/claude_study_review_20260910'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def compact_gate(q, kh, vh, kc, vc, scale, m):
    """只打一次anchor全历史分数；其余query只访问精算H和当前合法块。"""
    b, dim = q.shape
    n, dv = len(kh), vh.shape[1]
    if not 0 <= m <= n or len(kc) != b or len(vc) != b:
        raise ValueError('门控数量或当前块不合法')
    sa = kh @ q[0] * scale
    order = np.lexsort((np.arange(n), -sa))
    selected = order[:m]
    mask = np.ones(n, dtype=bool)
    mask[selected] = False
    shift = float(sa.max())
    w0 = np.exp(sa - shift)
    kbar = (w0 @ kh) / w0.sum()
    s0 = float(w0[mask].sum())
    s1 = w0[mask] @ vh[mask]
    lh = (q @ kh[selected].T) * scale
    # 仅计算合法当前块，不先计算未来再用mask隐去。
    answers, drop, scales = [], [], []
    offset = ((q - q[0]) @ kbar) * scale
    for i in range(b):
        lc = kc[:i+1] @ q[i] * scale
        common = max(float(lc.max()), float(lh[i].max()) if m else -np.inf,
                     shift + float(offset[i]) if s0 else -np.inf)
        wh, wc = np.exp(lh[i]-common), np.exp(lc-common)
        exact_n = wh @ vh[selected] + wc @ vc[:i+1]
        exact_z = float(wh.sum()+wc.sum())
        factor = float(np.exp(shift+offset[i]-common)) if s0 else 0.
        answers.append((exact_n + factor*s1)/(exact_z + factor*s0))
        # 丢弃参照另选稳定公共尺度，避免其在大尾质量下数值下溢。
        dshift = max(float(lc.max()), float(lh[i].max()) if m else -np.inf)
        dh, dc = np.exp(lh[i]-dshift), np.exp(lc-dshift)
        drop.append((dh @ vh[selected] + dc @ vc[:i+1])/(dh.sum()+dc.sum()))
        scales.append(common)
    current_pairs = b*(b+1)//2
    ledger = {'history': n, 'queries': b, 'exact_keys': m, 'dim': dim, 'value_dim': dv,
              'anchor_qk_mac': n*dim, 'key_mean_mac': n*dim,
              'tail_value_summary_mac': (n-m)*dv,
              'selected_qk_and_value_mac': b*m*(dim+dv),
              'row_offset_mac': b*dim, 'tail_summary_apply_mac': b*dv,
              'current_qk_and_value_mac': current_pairs*(dim+dv),
              'dense_reference_mac': (b*n+current_pairs)*(dim+dv),
              'anchor_exp_count': n, 'query_selected_exp_count': b*m,
              'query_current_exp_count': current_pairs, 'query_tail_scale_exp_count': b,
              'selection': '本CPU核验使用稳定完整排序；非MAC开销单列，未称GPU优化实现',
              'full_query_history_scores_in_compact_path': False,
              'whitening_covariance_or_eigh_in_compact_path': False}
    return np.stack(answers), np.stack(drop), selected, ledger


def dense_and_expanded_gate(q, kh, vh, kc, vc, scale, selected):
    """独立逐键展开，仅作核验参考；不混入紧凑执行路径成本。"""
    sa = scale*np.einsum('d,jd->j', q[0], kh)
    wa = np.exp(sa-sa.max()); wa /= wa.sum()
    kbar = np.sum(wa[:, None]*kh, axis=0)
    full, expanded = [], []
    for i in range(len(q)):
        h = scale*np.einsum('d,jd->j', q[i], kh)
        c = scale*np.einsum('d,jd->j', q[i], kc[:i+1])
        approximate = sa + scale*np.dot(q[i]-q[0], kbar)
        approximate[selected] = h[selected]
        values = np.concatenate([vh, vc[:i+1]], axis=0)
        for logits, output in [(np.concatenate([h,c]), full), (np.concatenate([approximate,c]), expanded)]:
            w = np.exp(logits-logits.max()); w /= w.sum()
            output.append(np.sum(w[:, None]*values, axis=0))
    return np.stack(full), np.stack(expanded)


def self_test():
    rng = np.random.default_rng(202609110)
    count = 0
    for n in [7,31]:
        for m in [0,1,n]:
            for amplitude in [.1,1.,8.]:
                q = rng.normal(size=(5,8))*amplitude
                kh, vh = rng.normal(size=(n,8)), rng.normal(size=(n,6))
                kc, vc = rng.normal(size=(5,8)), rng.normal(size=(5,6))
                answer, _, ids, _ = compact_gate(q,kh,vh,kc,vc,.35,m)
                exact, expanded = dense_and_expanded_gate(q,kh,vh,kc,vc,.35,ids)
                assert np.allclose(answer,expanded,atol=3e-12,rtol=3e-12)
                assert np.allclose(answer[0],exact[0],atol=3e-12,rtol=3e-12)
                if m==n: assert np.allclose(answer,exact,atol=3e-12,rtol=3e-12)
                q2=q.copy(); q2[-1]+=100
                changed=compact_gate(q2,kh,vh,kc,vc,.35,m)[0]
                assert np.array_equal(answer[:-1],changed[:-1])
                count += 1
    return count


def main():
    started=time.time()
    torch.set_num_threads(2)
    tests=self_test()
    specs=json.loads((OUT/'sentinels.json').read_text())
    manifest_path=ROOT/'results/structure_campaign_20260910/manifest.json'
    manifest={u['unit_id']:u for u in json.loads(manifest_path.read_text())['units']}
    rows=[]
    for spec in specs:
        u=manifest[spec['unit']]
        assert Path(spec['capture'])==Path(u['capture_path'])
        assert sha(spec['capture'])==u['capture_sha256']
        assert sha(spec['raw'])==spec['raw_sha256']
        obj=torch.load(spec['capture'],map_location='cpu',weights_only=False)
        hi=spec['head_index']
        assert obj['original_head_ids'][hi]==u['original_head_id']
        assert obj['original_kv_ids'][hi]==u['original_kv_id']
        q,k,v=[obj[name][hi].to(dtype=torch.float64).numpy() for name in ['Q','K','V']]
        start,b=spec['q_start'],spec['length']; stop=start+b
        args=(q[start:stop],k[:start],v[:start],k[start:stop],v[start:stop],float(obj['scale']))
        answer,drop,ids,cost=compact_gate(*args,spec['m'])
        ref,expanded=dense_and_expanded_gate(*args,ids)
        vmax=np.maximum.accumulate(np.linalg.norm(v[:stop],axis=1))[start:stop]
        error=np.linalg.norm(answer-ref,axis=1)/vmax
        drop_error=np.linalg.norm(drop-ref,axis=1)/vmax
        equivalence=float(np.max(np.linalg.norm(answer-expanded,axis=1)/vmax))
        assert equivalence < 3e-12, '紧凑摘要与独立逐键展开不一致'
        with np.load(spec['raw'],allow_pickle=False) as raw:
            tag=f"f{spec['frac']:.6f}"
            expected=raw[f'err.gate.anchor_mass.{tag}.anchor_only']
            expected_drop=raw[f'err.gate.anchor_mass.{tag}.drop']
            drift=float(np.max(np.abs(error-expected)))
            drop_drift=float(np.max(np.abs(drop_error-expected_drop)))
        # 测试前明确的FP32回放对FP64核验容差；实际偏差另外完整报告。
        assert max(drift,drop_drift) < 2e-5, '与GPU误差序列不一致，需要诊断'
        rows.append({'unit':spec['unit'],'window':spec['window'],'stage':spec['stage'],
                     'capture_sha256':u['capture_sha256'],'raw_sha256':spec['raw_sha256'],
                     'compact_vs_expanded_max_vmax':equivalence,
                     'vs_gpu_error_max_difference':drift,'drop_vs_gpu_max_difference':drop_drift,
                     'cpu_mean_error':float(error.mean()),'gpu_mean_error':float(expected.mean()),
                     'selected_indices_sha256':hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest(),
                     'cost':cost,'error_each':error.tolist(),'gpu_error_each':expected.tolist()})
        print(json.dumps({k:rows[-1][k] for k in ['unit','window','compact_vs_expanded_max_vmax','vs_gpu_error_max_difference']},ensure_ascii=False),flush=True)
    report={'status':'passed','scope':'6个审计哨兵的紧凑P0等价与GPU误差序列复核；非全数据独立重跑或新泛化确认',
            'synthetic_cases':tests,'sentinel_windows':len(rows),'queries':sum(s['length'] for s in specs),
            'new_gpu_hours':0,'private_sources_modified':False,
            'code_sha256':sha(__file__),'manifest_sha256':sha(manifest_path),
            'sentinels_sha256':sha(OUT/'sentinels.json'),'seconds':time.time()-started,'rows':rows}
    (OUT/'COMPACT_GATE_VALIDATION.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'status':'passed','synthetic_cases':tests,'sentinel_queries':report['queries'],'seconds':report['seconds']},ensure_ascii=False))


if __name__=='__main__':
    main()
