"""Native provenance, immutable ownership, noise assumptions and search behavior."""
from copy import deepcopy
import numpy as np
import pytest

from behavioral.research import goal32_gp_search as search
from behavioral.research.joint_intrinsic_domain import REFERENCE, ORDER, key


def identity(assumed=False):
    value=dict(task='3class',context='source_0',head_sha256='a'*64,
               objective_sha256='b'*64,support_sha256='c'*64)
    if assumed:value.update(noise_assumption='unresolved_R1_prior',assumed_R1_observation_variance=.01)
    return value


def record(history, point, name, status='valid', objective=1., variance=.001):
    row=dict(id=name,unit_point=list(point),parameter_key=key('3class','source_0',point),
             identity_sha256=history['identity_sha256'],status=status,held_outcomes_used=False)
    if status in ('valid','infeasible','invalid_objective'):row.update(native_measurement_verified=True,measurement_sha256='d'*64)
    row['objective']=objective if status=='valid' else None
    if status=='valid':row.update(noise_variance=variance,constraints={k:0. for k in search.CONSTRAINTS})
    if status in ('infeasible','technical_failure'):row['reason']='native feasibility or demonstrated technical gate failed'
    if status=='invalid_objective':row['reason']='matched observer numerical nonconvergence; native bank itself verified'
    return row


def seeded_history(assumed=False):
    h=search.new_history(identity(assumed))
    for i,p in enumerate(search.initial_points()):
        row=record(h,p,str(i),objective=float(np.sum((np.array(p)-.45)**2)+1),variance=None if assumed else .001)
        if assumed:row['noise_status']='unresolved_R1'
        h=search.append_record(h,row)
    return h


def test_center_and_antithetic_local_points_preserve_six_physical_parameters():
    points=search.initial_points(seed=7)
    np.testing.assert_array_equal(points[0],[.5]*6)
    np.testing.assert_allclose(np.array(points[1])+points[2],1.,atol=0,rtol=1e-15)
    np.testing.assert_array_equal([getattr(search.circuit(points[0]),k) for k in ORDER],REFERENCE)
    assert len({key('3class','source_0',p) for p in points})==3
    assert np.max(np.abs(np.array(points)-.5))<=.08
    assert points==search.initial_points(seed=7)


def test_pending_reservations_do_not_duplicate_and_resolution_preserves_snapshot():
    h=search.new_history(identity()); first=search.propose(h,'3class','source_0')
    h1=search.append_record(h,record(h,first['unit_point'],'r0','pending'))
    assert h['records']==[]
    next_point=search.propose(h1,'3class','source_0')
    assert next_point['parameter_key']!=first['parameter_key']
    done=record(h1,first['unit_point'],'r0')
    h2=search.resolve_record(h1,'r0',done)
    assert h1['records'][0]['status']=='pending'
    assert h2['records'][0]['status']=='valid'
    assert h2['parent_snapshot_sha256']==search.fingerprint(h1)
    assert h2['transitions'][0]['pending_record']==h1['records'][0]


@pytest.mark.parametrize('field',['head_sha256','objective_sha256','support_sha256'])
def test_history_cannot_mix_head_objective_or_support(field):
    h=seeded_history(); h['identity'][field]='e'*64
    with pytest.raises(ValueError,match='identity changed'):search.propose(h,'3class','source_0')


def test_unverified_surrogate_and_held_results_never_enter_history():
    h=search.new_history(identity()); row=record(h,[.5]*6,'r')
    row['native_measurement_verified']=False
    with pytest.raises(ValueError,match='Surrogate'):search.append_record(h,row)
    row=record(h,[.5]*6,'r');row['held_outcomes_used']=True
    with pytest.raises(ValueError,match='ownTRAIN'):search.append_record(h,row)
    with pytest.raises(ValueError,match='Another task'):search.propose(h,'4class','source_0')


def test_invalid_measurement_cannot_fabricate_a_penalty_objective():
    h=search.new_history(identity());row=record(h,[.5]*6,'r','infeasible');row['objective']=100.
    with pytest.raises(ValueError,match='fabricate'):search.append_record(h,row)
    row=record(h,[.5]*6,'r','technical_failure')
    h=search.append_record(h,row)
    assert search.propose(h,'3class','source_0')['parameter_key']!=row['parameter_key']


def test_null_noise_requires_declared_R1_prior_and_cannot_change_history():
    h=search.new_history(identity());row=record(h,[.5]*6,'r',variance=None);row['noise_status']='unresolved_R1'
    with pytest.raises(ValueError,match='preregistered'):search.append_record(h,row)
    h=seeded_history(assumed=True)
    proposal=search.propose(h,'3class','source_0',pool_power=6)
    assert proposal['objective_noise']['assumed_R1_points']==3
    assert proposal['objective_noise']['measured_points']==0
    assert proposal['objective_noise']['assumed_R1_variance']==.01
    changed=deepcopy(h);changed['identity']['assumed_R1_observation_variance']=.02
    with pytest.raises(ValueError,match='identity changed'):search.propose(changed,'3class','source_0')


def test_adaptive_proposal_uses_six_dimensions_and_measured_noise_receipt():
    h=seeded_history();result=search.propose(h,'3class','source_0',seed=4,pool_power=7)
    assert result['kind']=='noise_aware_constrained_native_GP'
    assert len(result['unit_point'])==6 and np.isfinite(result['unit_point']).all()
    assert np.all((np.array(result['unit_point'])>=0)&(np.array(result['unit_point'])<=1))
    assert result['parameter_key'] not in {r['parameter_key'] for r in h['records']}
    assert result['acquisition']>0 and result['expected_improvement']>0
    assert result['objective_noise']['measured_points']==3
    assert result['observation_variances_used']==[.001]*3
    assert result['surrogate_values_are_not_results'] and result['new_native_paths']==0
    assert result==search.propose(h,'3class','source_0',seed=4,pool_power=7)


def test_infeasible_native_points_steer_feasibility_without_fake_J():
    h=search.new_history(identity())
    for i,p in enumerate(search.initial_points()):
        h=search.append_record(h,record(h,p,str(i),'valid' if i==0 else 'infeasible'))
    result=search.propose(h,'3class','source_0',pool_power=6)
    assert result['kind']=='local_native_feasibility_exploration'
    assert result['feasibility_model']['kind']=='native_feasibility_GP_classifier'
    assert 'surrogate_mean' not in result and result['new_native_paths']==0


def test_operational_round_limit_is_not_project_completion_or_budget_reset():
    result=search.propose(seeded_history(),'3class','source_0',max_points=3)
    assert result['status']=='operational_round_point_limit' and result['unit_point'] is None
    assert not result['goal_complete'] and not result['project_budget_reset']


def test_invalid_observer_objective_is_preserved_without_native_infeasibility_label():
    h=search.new_history(identity())
    points=search.initial_points()
    h=search.append_record(h,record(h,points[0],'center'))
    h=search.append_record(h,record(h,points[1],'observer-failed','invalid_objective'))
    h=search.append_record(h,record(h,points[2],'pending','pending'))
    proposal=search.propose(h,'3class','source_0',pool_power=6)
    assert proposal['kind']=='local_native_feasibility_exploration'
    assert proposal['feasibility_model']['kind']=='Beta_smoothed_constant'
    assert proposal['feasibility_model']['observations']==1
    assert proposal['parameter_key'] not in {r['parameter_key'] for r in h['records']}
    bad=record(h,[.4]*6,'bad','invalid_objective');bad['objective']=2.
    with pytest.raises(ValueError,match='fabricate'):search.append_record(h,bad)
    bad['objective']=None;bad['feasibility_label']=False
    with pytest.raises(ValueError,match='not native infeasibility'):search.append_record(h,bad)
