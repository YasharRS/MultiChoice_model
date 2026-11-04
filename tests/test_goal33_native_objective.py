"""Goal33 policy controls: fake calibrations only, no human files/native runs."""
from pathlib import Path
import pytest
from tools import score_goal33_native_point as scorer
from behavioral.research.goal32_native_objective import make_target,choice_gate


def prepared(tmp_path,*,worse=False,controls=True):
    humans=[]
    for noise in (.68,.74,.8,.86,.92):
        for label in range(3):
            for subject in range(20):
                humans.append(dict(task='3class',subject_id=str(subject),source_id=f's{label}',
                    trial_id=f'{noise}-{label}-{subject}',noise_level=noise,true_label_vision=label,
                    choice_vision=label,decision_time_s=.5,reaction_time_s=1.5,confidence_0_100=70.,
                    valid_choice=True,valid_DT=True,valid_RT=True,valid_C=True))
    metrics=dict(choice_jsd=.1,accuracy_mae=.1,max_response_bias=.02,tie_fraction=0.,timeout_fraction=.01)
    candidate=dict(metrics,accuracy_mae=.11) if worse else dict(metrics)
    source=tmp_path/'input.json';scorer.write_json(source,{})
    ref=tmp_path/'reference.json';scorer.write_json(ref,{})
    margins=dict(choice_jsd=.1,accuracy=.1,DT=.1,RT=.1,C=10.)
    fold=dict(train_signature='test-ownTRAIN-only',norms=dict(choice_jsd=.1,DT=.1,RT=.1,C=10.),human_human_margins=margins)
    target=make_target(humans,3,norms=fold['norms'])
    return source,dict(reg=dict(source_sha256={},nonworse_tolerance=1e-12,confidence_families={'3class':'M1'}),
        fold=fold,train=humans,rows=[{}]*15,reference=[{}]*15,
        entry=dict(kinetic_point=dict(unit_point=[.5]*6),candidate=dict(mapping_sha256='1'*64)),
        endpoint=scorer.bind(source),reference_endpoint=scorer.bind(ref),
        models=dict(candidate=candidate,reference=metrics),gate=choice_gate(candidate,metrics,controls),target=target)


def fake_calibrator(calls):
    def calibrate(train,rows,task,fold,folder,reg,progress):
        calls.append(str(folder));folder.mkdir(parents=True)
        scorer.write_json(folder/'TRAIN_result.json',dict(status='synthetic_no_fit'))
        record=dict(status='independently_replayed_TRAIN_calibration',result=scorer.bind(folder/'TRAIN_result.json'),
            objective=dict(status='valid_complete_means',total=.5,choice_component=.5,time_component=.5,confidence_component=.5))
        scorer.write_json(folder/'independent_replay.json',record);return record
    return calibrate


def test_worse_choice_point_gets_actual_J_but_cannot_become_feasible(tmp_path,monkeypatch):
    source,data=prepared(tmp_path,worse=True);calls=[]
    monkeypatch.setattr(scorer,'prepare',lambda *args:data)
    monkeypatch.setattr(scorer,'calibrate_and_verify',fake_calibrator(calls))
    result=scorer.score(source,source,source,'3class','point',tmp_path/'attempt')
    assert result['status']=='measured_infeasible' and result['objective']==.5
    assert not result['choice_feasible'] and result['choice_guard_deltas']['accuracy_mae']>0
    assert not result['choice_guards']['accuracy_mae'] and not result['human_fit_accepted']
    assert len(calls)==2 and result['independent_observer_replay_passed']


def test_native_control_failure_has_no_objective_or_observer_rescue(tmp_path,monkeypatch):
    source,data=prepared(tmp_path,controls=False)
    monkeypatch.setattr(scorer,'prepare',lambda *args:data)
    def forbidden(*args,**kwargs):raise AssertionError('Failed native controls started observer optimization')
    monkeypatch.setattr(scorer,'calibrate_and_verify',forbidden)
    result=scorer.score(source,source,source,'3class','point',tmp_path/'attempt')
    assert result['objective'] is None and not result['observer_fits_started']
    assert result['status']=='native_control_infeasible'
    assert not result['native_controls_eligible'] and not result['choice_feasible']
    assert not (tmp_path/'attempt/observers').exists()


def test_observer_failure_retains_continuous_constraints_but_no_fabricated_J(tmp_path,monkeypatch):
    source,data=prepared(tmp_path,worse=True)
    monkeypatch.setattr(scorer,'prepare',lambda *args:data)
    def fail(*args,**kwargs):raise ValueError('synthetic nonconvergence')
    monkeypatch.setattr(scorer,'calibrate_and_verify',fail)
    result=scorer.score(source,source,source,'3class','point',tmp_path/'attempt')
    assert result['status']=='invalid' and result['objective'] is None
    assert result['choice_guard_deltas']['accuracy_mae']>0 and result['failure_is_not_a_valid_J']


def test_constraint_direction_and_explicit_tolerance():
    ref=dict(choice_jsd=.1,accuracy_mae=.1,max_response_bias=.02,tie_fraction=0.,timeout_fraction=.01)
    candidate=dict(ref,choice_jsd=.09,timeout_fraction=.02)
    actual=scorer.choice_constraint_deltas(dict(candidate=candidate,reference=ref))
    assert actual['choice_jsd']<0 and actual['timeout_fraction']>0
    assert actual['max_response_bias']==-1e-12
    with pytest.raises(ValueError):scorer.choice_constraint_deltas(dict(candidate={},reference=ref))
