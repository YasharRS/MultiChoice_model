from copy import deepcopy
import numpy as np
import pytest
from behavioral.research.counter_context_gp import canonical,decode,propose,validate_history
from behavioral.research.wang_bo_search import CONSTRAINTS
from scipy.stats import qmc

def history():
    points=canonical(qmc.Sobol(3,scramble=True,seed=0).random_base2(3),16.)
    return [dict(task='3class',context='source_0',id=f'race-init-{i:02d}',model_family='independent_Bernoulli_race_control',full_native_Wang=False,proposal_origin='common_outcome_independent_initial',
        unit_point=p.tolist(),eligible=True,joint=1.+float(np.sum(p)),variance=.01,
        constraints={n:.01+.01*p[0] for n in CONSTRAINTS},constraint_variance={n:1e-4 for n in CONSTRAINTS}) for i,p in enumerate(points)]

def test_no_feasible_counter_uses_feasibility_not_a_fabricated_EI_incumbent():
    r=propose(history(),'3class','source_0',gain0=16.,pool_power=6)
    assert r['acquisition_mode']=='feasibility_restoration' and not r['feasible_measured_counter_ids']
    assert r['new_proposals'][0]['expected_improvement'] is None and r['objective_model'] is None
    assert r['new_proposals'][0]['surrogate_values_are_not_results']
    assert r['no_Wang_observation_in_counter_parameter_space']

def test_mixed_integer_points_are_canonical_and_repeat_safe():
    unit=np.array([[.2,.4,.3],[.2,.4,.301]])
    physical=decode(unit,16.);x=canonical(unit,16.)
    assert physical[0,2]==physical[1,2]
    np.testing.assert_allclose(x[0],x[1],atol=1e-15,rtol=0)
    np.testing.assert_allclose(canonical(x,16.),x,atol=1e-15,rtol=0)
    r=propose(history(),'3class','source_0',gain0=16.,pool_power=6,domain=lambda pool:np.zeros(len(pool),bool))
    assert not r['new_proposals']

def test_reference_Wang_and_foreign_or_unmeasured_proposals_cannot_be_counter_data():
    rows=history();bad=deepcopy(rows);bad[0]['full_native_Wang']=True
    with pytest.raises(ValueError):validate_history(bad,'3class','source_0')
    extra=deepcopy(rows[0]);extra.update(id='reference',proposal_origin='fixed_reference')
    with pytest.raises(ValueError):validate_history(rows+[extra],'3class','source_0')
    extra.update(id='race-v29-3class-subject_0-f1',proposal_origin='subject_0',native_counter_replay_verified=True)
    with pytest.raises(ValueError):validate_history(rows+[extra],'3class','source_0')
