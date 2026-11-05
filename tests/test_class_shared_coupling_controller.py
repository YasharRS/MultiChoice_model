from copy import deepcopy
from pathlib import Path
import pytest
from tools.monitor_class_shared_coupling import actual_measurement,read
from tools.class_shared_coupling_controller_source import verify
from behavioral.research.population_gain_fit import GUARDS


def fixture():
    p=dict(mix=.4,gain=.8,temporal_tilt=.1)
    job=dict(tasks=['4class'],class_shared_coupling_design=dict(parameter_key='p',parameters=p),
        Ax_trial_index=1,Ax_evaluation_key='e',Ax_identity_sha256='i')
    a=dict(path='analysis',sha256='a');bank=dict(path='bank',sha256='b');ref=dict(path='reference',sha256='c')
    result=dict(schema='goal33_class_shared_actual_native_ownTRAIN_objective_v33',task='4class',context='source_0',
        parameter_key='p',parameters=p,registration=a,native_bank=bank,reference_bank=ref,actual_native_objective=True,
        score_is_surrogate_prediction=False,held_human_outcomes_read=False,status='valid',objective=.7,
        choice_guard_deltas={n:-1e-12 for n in GUARDS},independent_observer_replay_passed=True,
        all_required_mean_groups_predicted=True,native_controls_eligible=True,noise_variance=None,
        constraint_noise_variances=None,choice_feasible=True,noise_variance_status='unknown_R1_not_zero')
    return job,result,a,bank,ref


def test_three_parameter_actual_receipt_is_not_a_six_intrinsic_or_surrogate_result():
    j,r,a,b,ref=fixture();v=actual_measurement(j,r,{},a,b,ref)
    assert v['parameters']==j['class_shared_coupling_design']['parameters'] and v['objective']==.7
    assert v['final_model_accepted'] is False and v['objective_noise_variance'] is None
    for edit in (lambda x:x.update(score_is_surrogate_prediction=True),lambda x:x.update(held_human_outcomes_read=True),
        lambda x:x.update(all_required_mean_groups_predicted=False),lambda x:x.update(schema='goal33_actual_native_ownTRAIN_point_objective_v1')):
        wrong=deepcopy(r);edit(wrong)
        with pytest.raises(ValueError):actual_measurement(j,wrong,{},a,b,ref)


def test_control_failure_cannot_have_J_or_trigger_technical_retry():
    j,r,a,b,ref=fixture();r.update(status='native_control_infeasible',objective=None)
    v=actual_measurement(j,r,{},a,b,ref)
    assert v['action']=='mark_native_control_infeasible' and v['technical_retry_allowed'] is False
    r['objective']=100.
    with pytest.raises(ValueError):actual_measurement(j,r,{},a,b,ref)


def test_local_atomic_read_retry_does_not_duplicate_execution(tmp_path,monkeypatch):
    p=tmp_path/'record.json';p.write_text('{"terminal":true}');old=Path.read_text;calls=[]
    def transient(self,*args,**kw):
        calls.append(self)
        if len(calls)==1:raise PermissionError('synthetic atomic replace sharing violation')
        return old(self,*args,**kw)
    monkeypatch.setattr(Path,'read_text',transient)
    assert read(p)=={'terminal':True} and len(calls)==2


def test_finite_controller_has_only_declared_new_family_hooks():
    p=verify(Path(__file__).resolve().parents[1])
    assert not p['native_submissions'] and not p['acquisition'] and p['local_fitters']==2
