"""Joint proposals preserve actual circuit dimensions and reject invalid rates."""
import numpy as np
import pytest
from types import SimpleNamespace
from behavioral.research.joint_search import initial,decode,features,rate_constraint,cached_rate_constraint,control_features,PARAMETER_ORDER


def capsule():
    return SimpleNamespace(cases={'a':{},'b':{}},arrays={name:{split:np.ones((4,30,3)) for split in ('test_clean','test_noisy')} for name in ('a','b')},gain_hz=lambda name,gain:40*gain)


def test_all_six_intrinsic_parameters_and_sensory_settings_vary_without_outcomes():
    data=capsule();points,rejected=initial(data)
    assert not rejected and len(points)==8
    assert {p['evidence_case'] for p in points}=={'a','b'}
    values=np.array([[p['circuit'][k] for k in PARAMETER_ORDER] for p in points])
    assert np.all(np.ptp(values,axis=0)>0)
    assert len({p['window_ms'] for p in points})>1 and len({p['contrast'] for p in points})>1
    assert len({p['gain'] for p in points})==8
    assert all(len(features(p,sorted(data.cases)))==11 for p in points)
    again,_=initial(data);assert points==again


def test_invalid_rate_candidates_are_rejected_without_clipping_or_normalization():
    data=capsule();p=decode(np.full(10,.5),sorted(data.cases),0);before=data.arrays['a']['test_noisy'].copy()
    data.arrays[p['evidence_case']]['test_noisy']*=1000
    constraint=rate_constraint(data,p)
    assert not constraint['valid'] and not constraint['clipping'] and not constraint['labels_used']
    assert np.array_equal(data.arrays['a']['test_clean'],before)
    with pytest.raises(ValueError,match='Finite'):decode(np.full(10,np.nan),['a'],0)


def test_joint_acquisition_uses_one_measured_configuration_per_readout_group(tmp_path):
    from behavioral.pilot.common import write,read
    from behavioral.research.joint_search import observations,propose
    data=capsule();points,_=initial(data);cases=[]
    for p in points:
        value=float(np.mean((features(p,sorted(data.cases))-.4)**2)+.1)
        setting=dict(p,physical_candidate_id=p['id'],readout_gate_fraction=0.,mapping_sha256='fixed-'+p['evidence_case'])
        cases.append(dict(setting=setting,threshold_hz=25.,confidence='parametric',status='coarse_only',
            aggregate=dict(total=value),folds=[dict(status='moment_coarse_only',validation=dict(total=value)) for _ in range(10)]))
    binding={k:'fixed' for k in ('cohort_sha256','trials_sha256','folds','observation_sha256','calibration_sha256')}
    binding['threshold_eligibility']={r['setting']['id']:{'25.0':True} for r in cases}
    path=tmp_path/'measured.json';write(path,dict(binding=binding,cases=cases))
    history,_=observations([path],sorted(data.cases));assert len(history)==8
    result=propose([path],data,count=2,start=8)
    assert result['full_native_validation_required'] and result['invalid_configurations_have_no_fabricated_loss']
    assert [p['id'] for p in result['candidates']]==['joint-08','joint-09']
    assert all(rate_constraint(data,p)['valid'] for p in result['candidates'])
    assert np.linalg.norm(features(result['candidates'][0],sorted(data.cases))-features(result['candidates'][1],sorted(data.cases)))>1e-3
    v=read(path);v['cases'][0]['aggregate']['total']=0.;write(path,v)
    with pytest.raises(ValueError,match='aggregate differs'):observations([path],sorted(data.cases))


def test_cached_rate_checks_match_full_evidence_scans_without_clipping():
    data=capsule();rng=np.random.default_rng(0)
    for name in data.arrays:
        for split in data.arrays[name]:data.arrays[name][split]=rng.random((4,30,3))*100
    snapshots={name:{split:a.copy() for split,a in arrays.items()} for name,arrays in data.arrays.items()}
    check=cached_rate_constraint(data)
    for point in rng.random((24,10)):
        candidate=decode(point,sorted(data.cases),0)
        assert check(candidate)==rate_constraint(data,candidate)
    for name,arrays in data.arrays.items():
        for split,a in arrays.items():np.testing.assert_array_equal(a,snapshots[name][split])


def test_nominal_control_features_cannot_depend_on_connector_gain_or_contrast():
    data=capsule();candidate=decode(np.full(10,.4),sorted(data.cases),0)
    altered=dict(candidate,gain=24.,contrast=3.,evidence_case='b' if candidate['evidence_case']=='a' else 'a')
    np.testing.assert_array_equal(control_features(features(candidate,sorted(data.cases))),control_features(features(altered,sorted(data.cases))))
    altered['window_ms']=1500
    assert not np.array_equal(control_features(features(candidate,sorted(data.cases))),control_features(features(altered,sorted(data.cases))))


def test_rejected_controls_and_missing_calibration_never_receive_fake_losses(tmp_path):
    from behavioral.pilot.common import write
    from behavioral.research.joint_search import observations,propose
    data=capsule();points,_=initial(data);rows=[];eligible={}
    for i,p in enumerate(points):
        row=dict(setting=dict(p,physical_candidate_id=p['id'],mapping_sha256='fixed-'+p['evidence_case'],readout_gate_fraction=0.),threshold_hz=25.,confidence='parametric')
        eligible[p['id']]={'25.0':i!=0}
        if i<2:row.update(status='ineligible_preferred_control' if i==0 else 'incomplete_or_invalid',folds=[])
        else:row.update(status='coarse_only',aggregate=dict(total=.1+i/100),folds=[dict(status='moment_coarse_only',validation=dict(total=.1+i/100)) for _ in range(10)])
        rows.append(row)
    binding={k:'fixed' for k in ('cohort_sha256','trials_sha256','folds','observation_sha256','calibration_sha256')};binding['threshold_eligibility']=eligible
    path=tmp_path/'actual.json';write(path,dict(binding=binding,cases=rows))
    records,_=observations([path],sorted(data.cases))
    assert not records[0]['controls_eligible'] and records[1]['controls_eligible']
    assert all(r['measured_coarse_cv_loss'] is None and not r['feasible'] for r in records[:2])
    result=propose([path],data,count=1,start=8)
    assert result['nominal_control_model_excludes_gain_contrast_connector']
    assert result['exact_rate_domain_maxima_cached'] and result['conditional_and_single_parameter_pools_are_unrun_proposals']
    chosen=result['candidates'][0]
    assert 0<=chosen['feasibility_probability']<=1
    assert chosen['feasibility_probability']==pytest.approx(chosen['nominal_control_probability']*chosen['conditional_calibration_probability'])
    eligible[points[2]['id']]['25.0']=False;write(path,dict(binding=binding,cases=rows))
    with pytest.raises(ValueError,match='control-rejected'):observations([path],sorted(data.cases))
