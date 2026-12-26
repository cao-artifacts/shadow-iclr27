"""可复现的理论反例；只用合成数组，不修改被审查研究。"""

import json
from pathlib import Path
import numpy as np

from audit_anchor_gate_summary import compact_gate, dense_and_expanded_gate


def main():
    # 同一tail只有一个value和一个logit残差：D=σ=0，但tail总质量仍会失配。
    q=np.array([[0.],[np.log(3.)]])
    kh=np.array([[-1.],[1.]])
    vh=np.array([[0.],[1.]])
    kc=np.array([[-1.],[-1.]])
    vc=np.zeros((2,1))
    approximate,_,ids,_=compact_gate(q,kh,vh,kc,vc,1.,1)
    exact,expanded=dense_and_expanded_gate(q,kh,vh,kc,vc,1.,ids)
    assert ids.tolist()==[0]
    assert np.allclose(approximate,expanded)
    assert np.allclose([exact[-1,0],approximate[-1,0]],[.75,.5])

    # 未归一化tail二阶矩必须除以tail质量，才能约束条件方差。
    weights=np.array([.9,.05,.05]); z=np.array([0.,-1.,1.]); tail=np.array([False,True,True])
    t=weights[tail].sum(); co=np.sum(weights[tail]*z[tail]**2)
    conditional_variance=np.sum(weights[tail]*z[tail]**2)/t
    assert np.isclose(co,.1) and np.isclose(conditional_variance,1.)

    # ESS的小值不给覆盖固定高质量的充分稀疏预算。
    n=1000; p=np.r_[.5,np.full(n-1,.5/(n-1))]
    ess=1/np.sum(p*p); needed=int(np.searchsorted(np.cumsum(p),.95)+1)
    assert ess<4.01 and needed>850

    pi,pi_hat,mu,mu_hat,nu=.5,.6,1.,3.,0.
    total=(1-pi_hat)*nu+pi_hat*mu_hat-((1-pi)*nu+pi*mu)
    mean_cf=pi*(mu_hat-mu); mass_cf=(pi_hat-pi)*(mu-nu); interaction=(pi_hat-pi)*(mu_hat-mu)
    assert np.isclose(mean_cf+mass_cf,total-interaction)
    report={'status':'passed','scope':'合成反例，不是自然模型实验',
            'constant_tail':{'value_dispersion':0.,'logit_residual_variance':0.,
                             'true_output':float(exact[-1,0]),'approximate_output':float(approximate[-1,0]),
                             'error':float(abs(exact[-1,0]-approximate[-1,0]))},
            'missing_tail_normalization':{'tail_mass':float(t),'unnormalized_second_moment':float(co),
                                          'conditional_variance':float(conditional_variance)},
            'ess_not_sufficient':{'keys':n,'ess':float(ess),'keys_for_95percent_mass':needed},
            'cross_sign':{'total_vector_error':total,'sum_two_counterfactual_errors':mean_cf+mass_cf,
                          'interaction':interaction,'correct_relation':'反事实之和=总误差−交互项'}}
    out=Path(__file__).resolve().parents[1]/'results/claude_study_review_20260910/THEORY_COUNTEREXAMPLES.json'
    out.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
