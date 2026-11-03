import numpy as np
from behavioral.research.wang_bo_search_v2 import factorized_eligibility,propose
from behavioral.research.wang_bo_search import CONSTRAINTS
from behavioral.research.wang_bo_plan import UNIT_POINTS

def history():
    rows=[]
    for i,p in enumerate(((2/3,1,.4,.5),*UNIT_POINTS)):
        yes=i not in (3,4,6,8)
        rows.append(dict(task='3class',context='source_0',id='reference' if i==0 else f'bo-init-{i-1:02d}',
            proposal_origin='fixed_reference' if i==0 else 'common_outcome_independent_initial',unit_point=list(p),eligible=yes,
            native_control_eligible=yes,observer_fit_eligible=yes,joint=1.+np.linalg.norm(np.array(p)-.4) if yes else None,variance=.01 if yes else None,
            constraints={n:0. if i==0 else -.01 for n in CONSTRAINTS} if yes else None,constraint_variance={n:.0001 for n in CONSTRAINTS} if yes else None))
    return rows

def test_native_control_probability_is_invariant_to_sensory_coordinates():
    pool=np.array([[0.,0.,.4,.5],[1.,1.,.4,.5],[.2,.8,.4,.5]])
    values,meta=factorized_eligibility(history(),pool)
    np.testing.assert_array_equal(values,np.full(3,values[0]))
    assert meta['control_feature_indices']==[2,3] and meta['conditional_observer_support']['status']=='constant_observed_eligibility'

def test_factored_proposal_is_still_only_an_own_context_suggestion():
    r=propose(history(),'3class','source_0',pool_power=6)
    assert r['status']=='one_ownTRAIN_proposal_requires_native_measurement' and r['eligibility_model_revision']==2
    assert not r['other_context_outcomes_used'] and not r['held_evaluation_performed']
    assert r['new_proposals'][0]['surrogate_values_are_not_results']
