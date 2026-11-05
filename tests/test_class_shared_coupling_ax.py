from copy import deepcopy
import json
import numpy as np
import pytest
from behavioral.research import class_shared_coupling_ax as engine
from behavioral.research.population_gain_fit import GUARDS
from test_class_shared_coupling_capsule import setup


class Client:
    def attach_trial(self,parameters):return None,0
    def complete_trial(self,**kwargs):self.data=kwargs
    def to_json_snapshot(self):return {'synthetic_unit_test_only':True}


def state(tmp_path,monkeypatch):
    _,template,_,_=setup(tmp_path,monkeypatch)
    monkeypatch.setattr(engine,'environment',lambda:{'unit_test_not_actual_native':True})
    monkeypatch.setattr(engine,'_client',lambda cfg:Client())
    b=dict(status='valid',task='3class',context='source_0',actual_native_objective=True,
        held_human_outcomes_read=False,native_controls_eligible=True,independent_observer_replay_passed=True,
        all_required_mean_groups_predicted=True,actual_output_head_sha256=template['parent']['mapping_sha256'],
        noise_variance=None,constraint_noise_variances=None,objective=.7,choice_guard_deltas={n:-1e-12 for n in GUARDS})
    path=tmp_path/'synthetic_parent.json';path.write_text(json.dumps(b))
    reg=dict(path='synthetic_reg',sha256='a'*64)
    c=dict(status='independently_verified_equivalent_identity_baseline',template_sha256=engine.fingerprint(template),
        registration=reg,task='3class',original_TRAIN_signature=template['TRAIN_signature'],parent_measurement=engine.bind(path))
    return engine.bootstrap('3class',template,reg,c,b),b,c,template


def test_serialized_baseline_is_one_cached_actual_value_unknown_noise_and_fresh_3D(tmp_path,monkeypatch):
    s,_,_,_=state(tmp_path,monkeypatch)
    assert len(s['records'])==1 and s['records'][0]['kind']=='equivalent_cached_native_identity_not_a_new_simulation'
    assert set(s['records'][0]['parameters'])=={'mix','gain','temporal_tilt'}
    assert all(v is None for v in s['records'][0]['data_SEM'].values())
    assert s['new_native_jobs']==0 and not s['goal_complete']
    assert engine.rank(s['records'])==0
    engine.validate(s)


def test_template_or_snapshot_or_request_tampering_cannot_enter_history(tmp_path,monkeypatch):
    s,_,_,_=state(tmp_path,monkeypatch)
    for mutate in (
        lambda x:x['template']['parent'].update(positive_scale95=2.),
        lambda x:x['ax_snapshot'].update(unregistered=True),
        lambda x:x['records'][0].update(parameter_key='other'),
        lambda x:x['records'][0].update(effective_mapping_sha256='oldhead'),
    ):
        bad=deepcopy(s);mutate(bad)
        with pytest.raises(ValueError):engine.validate(bad)


def test_effective_mapping_changes_with_parameters_without_changing_parent(tmp_path,monkeypatch):
    _,_,_,m=state(tmp_path,monkeypatch);old=deepcopy(m)
    a=engine.point(m,engine.IDENTITY);b=engine.point(m,dict(mix=.3,gain=.8,temporal_tilt=.1))
    assert a!=b and m==old
    rows=[dict(parameters=engine.IDENTITY,unit_point=engine.unit(engine.IDENTITY),status='valid')]
    for value in (dict(mix=.1,gain=1.,temporal_tilt=0.),dict(mix=0.,gain=.9,temporal_tilt=0.),dict(mix=0.,gain=1.,temporal_tilt=.1)):
        rows.append(dict(unit_point=engine.unit(value),status='pending'))
    assert engine.rank(rows)==3


def test_false_zero_R1_variance_or_changed_cached_measurement_is_rejected(tmp_path,monkeypatch):
    _,baseline,cert,m=state(tmp_path,monkeypatch)
    bad=deepcopy(baseline);bad['noise_variance']=0.
    with pytest.raises(ValueError):engine.bootstrap('3class',m,cert['registration'],cert,bad)
    bad=deepcopy(baseline);bad['objective']=.1
    with pytest.raises(ValueError):engine.bootstrap('3class',m,cert['registration'],cert,bad)
