from copy import deepcopy
import numpy as np
import pytest
from behavioral.research.wang_bo_search import context_history,noisy_improvement,_regression,propose,CONSTRAINTS

def history():
    from behavioral.research.wang_bo_plan import UNIT_POINTS
    rows=[]
    for i,p in enumerate(((2/3,1,.4,.5),*UNIT_POINTS)):
        rows.append(dict(task='3class',context='source_0',id='reference' if i==0 else f'bo-init-{i-1:02d}',
            proposal_origin='fixed_reference' if i==0 else 'common_outcome_independent_initial',unit_point=list(p),eligible=True,
            joint=1.+np.linalg.norm(np.array(p)-.4),variance=.01,constraints={n:0. if i==0 else -.01 for n in CONSTRAINTS},constraint_variance={n:.0001 for n in CONSTRAINTS}))
    return rows

def test_other_context_losses_and_proposal_origins_cannot_enter():
    rows=history();other=[dict(r,context='source_1',joint=1e10) for r in rows]
    assert context_history(rows+other,'3class','source_0')==rows
    wrong=deepcopy(rows);wrong[1]['proposal_origin']='source_1'
    with pytest.raises(ValueError):context_history(wrong,'3class','source_0')

def test_noisy_improvement_is_finite_and_zero_at_exact_incumbent():
    x=np.array([[0.,0.],[1.,1.],[0.,1.]]);gp,_,_,_=_regression(x,np.array([1.,2.,3.]),np.full(3,.01),0)
    values=noisy_improvement(gp,x[:1],x[:1],seed=0)
    assert np.isfinite(values).all() and values[0]<1e-5

def test_proposal_has_no_reported_fit_or_new_neural_repetitions():
    r=propose(history(),'3class','source_0',seed=0,pool_power=6)
    assert r['status']=='one_ownTRAIN_proposal_requires_native_measurement'
    assert r['neural_repetitions_added']==0 and r['other_context_outcomes_used'] is False
    assert r['new_proposals'][0]['surrogate_values_are_not_results'] is True
    assert all(0<=v<=1 for v in r['new_proposals'][0]['unit_point'])


def test_choice_constraints_include_bias_and_missing_choices():
    from tools.propose_wang_bo_contexts import metrics,jackknife
    rows=[];human=[]
    for noise in (.68,.74,.8,.86,.92):
        for c in range(3):
            h=np.zeros(5);h[c]=1.;human.append(h)
            for repeat in (0,1,2):rows.append(dict(source_id=f'c{c}',label=c,choice=c if repeat<2 else -1,
                noise_level=noise,L_s=.4 if repeat<2 else None,gap_hz=10. if repeat<2 else None,tie=False,timeout=repeat==2,repeat=repeat))
    r=metrics(rows,3,human)
    assert r['accuracy_mae']==pytest.approx(1/3) and r['timeout_fraction']==pytest.approx(1/3)
    assert r['max_response_bias']==pytest.approx(1/9)
    assert jackknife([1.,2.,3.])==pytest.approx(4/3)
