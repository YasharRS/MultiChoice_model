"""Prospective observer tests; no real-data fitting or numerical optimization."""
import copy
import numpy as np
import pytest
from behavioral.pilot import observation as legacy
from behavioral.research import fast_observation
from behavioral.research import offset_observation as offset


def fixture(k=3):
    native=[];human=[]
    for c in range(k):
        for image in range(3):
            for noise in (.68,.74,.8,.86,.92):
                index=len(native);choice=c if index%3 else (c+1)%k
                native.append(dict(source_id=f'{c}/{image}',noise_level=noise,label=c,choice=choice,
                    tie=False,timeout=False,L_s=.12+.017*index,gap_hz=2.+index%17))
                for subject in range(2):
                    hchoice=c if (index+subject)%4 else (c+1)%k
                    human.append(dict(source_id=f'{c}/{image}',noise_level=noise,true_label_vision=c,
                        subject_id=str(subject),choice_vision=hchoice,correct=hchoice==c,
                        decision_time_s=.4+.009*index+.03*subject,
                        reaction_time_s=1.+.012*index+.04*subject,confidence_0_100=35.+index%40))
    native[0].update(choice=-1,tie=True,L_s=None,gap_hz=None)
    native[1].update(choice=-1,timeout=True,L_s=None,gap_hz=None)
    return legacy.make_target(human,k),legacy.make_native(native,k)


def theta(t0=0.,scale=1.3,stochastic=True):
    return np.array([np.log(scale),.4 if stochastic else 0.,np.log(.45),.25 if stochastic else 0.,
        -.7,.8,.6 if stochastic else 0.,t0])


def assert_nested_equal(a,b):
    assert a.keys()==b.keys()
    for key in a:
        if isinstance(a[key],dict):assert_nested_equal(a[key],b[key])
        elif isinstance(a[key],np.ndarray):assert np.array_equal(a[key],b[key])
        else:assert a[key]==b[key]


@pytest.mark.parametrize('k',(3,4))
def test_zero_offsets_preserve_old_predictions_quantiles_and_losses_exactly(k):
    target,native=fixture(k);t=theta();old=t[:7]
    before=copy.deepcopy(native)
    for seed in (0,13):
        assert_nested_equal(offset.predict(t,native,seed=seed),legacy.predict(old,native,seed=seed))
    assert_nested_equal(offset.native_quantiles(native,t),legacy.native_quantiles(native,old))
    assert offset.loss(target,native,t)==legacy.loss(target,native,old)
    assert_nested_equal(offset.loss(target,native,t,details=True),legacy.loss(target,native,old,details=True))
    for confidence in (dict(kind='parametric'),dict(kind='histogram',x=[0.,30.],y=[20.,90.])):
        assert_nested_equal(offset.predicted_quantiles(native,t,confidence),
            fast_observation.predicted_quantiles(native,old,confidence))
        assert_nested_equal(offset.score(target,native,dict(theta=t,confidence=confidence)),
            fast_observation.score(target,native,dict(theta=old,confidence=confidence)))
    assert native.rows==before.rows
    for key in ('valid_indices','weights','log_latency','log_gap'):
        assert np.array_equal(getattr(native,key),getattr(before,key))


def test_exact_legacy_mode_retains_tiny_times_below_new_clock_floor():
    _,native=fixture();native.log_latency[:]=np.log(.0001)
    t=theta(scale=.01,stochastic=False)
    old=legacy.predict(t[:7],native)
    assert np.exp(old['DT']).max()<offset.EPSILON_S
    assert_nested_equal(offset.predict(t,native,cue_delay_s=np.zeros(len(native.valid_indices))),old)
    assert np.array_equal(offset.from_legacy(t[:7]),t)


def test_cue_clock_is_subtracted_after_rescaling_and_offset_is_not_physiological():
    _,native=fixture();native.log_latency[:]=np.log(.2)
    t=theta(.08,scale=2.,stochastic=False);delay=.10675
    prediction=offset.predict(t,native,cue_delay_s=delay)
    expected=.08+2.*.2-delay
    assert np.allclose(np.exp(prediction['DT']),expected,rtol=0,atol=1e-14)
    assert not np.isclose(expected,.08+2.*(.2-delay))
    assert np.allclose(np.exp(prediction['RT']),expected+.45,rtol=0,atol=1e-14)
    assert np.array_equal(prediction['C'],legacy.predict(t[:7],native)['C'])
    report=offset.parameter_report(t,cue_delay_s=delay,cue_delay_source='synthetic audited timer')
    assert report['t0_s']==.08 and report['cue_delay_s']==delay
    assert report['family']['physiological_nondecision_time_claim'] is False


@pytest.mark.parametrize('t0,delay',[(0.,.10675),(.2,0.),(2.,1.5)])
def test_positive_clock_and_RT_order_completion_draws_confidence_and_same64_points(t0,delay):
    _,native=fixture();t=theta(t0);old=legacy.predict(t[:7],native)
    new=offset.predict(t,native,cue_delay_s=delay)
    dt,rt=(np.exp(new[name]) for name in ('DT','RT'))
    assert dt.shape==(len(native.valid_indices),64)
    assert np.all(dt>=t0+offset.EPSILON_S-1e-14) and np.all(rt>=dt)
    assert np.all(np.isfinite(dt)) and np.all(np.isfinite(rt))
    assert np.array_equal(new['C'],old['C']) and np.all((new['C']>=0)&(new['C']<=100))
    z=legacy.quadrature()
    expected=t0+np.maximum(np.exp(old['DT'])-delay,offset.EPSILON_S)
    completion=np.exp(t[2]+t[3]*z[:,1])
    assert np.allclose(dt,expected,rtol=1e-14,atol=1e-14)
    assert np.allclose(rt-dt,completion[None,:],rtol=1e-13,atol=1e-14)
    assert legacy.quadrature() is z


def test_path_specific_clock_vector_has_explicit_valid_path_alignment():
    _,native=fixture();t=theta(.1,stochastic=False)
    delay=np.linspace(0.,1.,len(native.valid_indices));p=offset.predict(t,native,cue_delay_s=delay)
    old=legacy.predict(t[:7],native)
    assert np.allclose(np.exp(p['DT']),.1+np.maximum(np.exp(old['DT'])-delay[:,None],offset.EPSILON_S))
    with pytest.raises(ValueError,match='valid native path'):
        offset.predict(t,native,cue_delay_s=np.zeros(len(native.rows)))


@pytest.mark.parametrize('delay',[-.01,np.nan,np.inf,True,1j,'0',np.zeros((1,64))])
def test_invalid_cue_units_shapes_and_nonfinite_values_are_rejected(delay):
    _,native=fixture()
    with pytest.raises(ValueError):offset.predict(theta(),native,cue_delay_s=delay)


@pytest.mark.parametrize('value',[-1e-15,2.00001,np.nan,np.inf])
def test_offset_is_strictly_nonnegative_and_prospectively_bounded(value):
    _,native=fixture();t=theta();t[-1]=value
    with pytest.raises(ValueError):offset.predict(t,native)


def test_wrong_parameter_count_nonreal_and_modified_legacy_bounds_rejected():
    _,native=fixture()
    for bad in (theta()[:7],np.r_[theta(),0.],theta().astype(complex),np.ones(8,dtype=bool)):
        with pytest.raises(ValueError):offset.predict(bad,native)
    bad=theta();bad[1]=2.1
    with pytest.raises(ValueError):offset.predict(bad,native)
    with pytest.raises(ValueError):offset.from_legacy(theta())


def test_loss_keeps_choice_and_confidence_components_unchanged_without_fabricated_responses():
    target,native=fixture();t=theta(.3)
    old=legacy.loss(target,native,t[:7],details=True)
    new=offset.loss(target,native,t,details=True,cue_delay_s=.10675)
    assert new['choice_jsd']==old['choice_jsd']
    assert new['confidence_quantile']==old['confidence_quantile']
    assert new['unique_native_responses']==old['unique_native_responses']==len(native.rows)-2
    assert new['observation_integration_points']==64
    assert new['integration_points_are_not_native_repetitions'] is True
    for r in native.rows:r.update(choice=-1,tie=False,timeout=True,L_s=None,gap_hz=None)
    empty=legacy.make_native(native.rows,3)
    assert all(a.shape==(0,64) for a in offset.predict(t,empty,cue_delay_s=.1).values())
    assert offset.native_quantiles(empty,t,cue_delay_s=.1)=={}
    assert offset.loss(target,empty,t,details=True,cue_delay_s=.1)['unique_native_responses']==0


def test_nonzero_fast_score_keeps_both_confidence_families_and_balanced_quantiles():
    target,native=fixture();t=theta(.12);delay=.10675
    values=offset.predict(t,native,cue_delay_s=delay)
    summaries=offset.native_quantiles(native,t,cue_delay_s=delay)
    for group,ids in native.group_indices.items():
        if not len(ids):continue
        weights=np.repeat(native.weights[native.valid_indices[ids]]/64,64)
        for name in values:
            assert np.array_equal(summaries[group][name],legacy.weighted_quantile(values[name][ids].ravel(),weights))
    for confidence in (dict(kind='parametric'),dict(kind='histogram',x=[0.,30.],y=[20.,90.])):
        old=fast_observation.score(target,native,dict(theta=t[:7],confidence=confidence))
        new=offset.score(target,native,dict(theta=t,confidence=confidence),cue_delay_s=delay)
        assert new['choice_jsd']==old['choice_jsd']
        assert new['confidence_quantile']==old['confidence_quantile']
        assert new['native_paths']==old['native_paths']
        assert new['unique_neural_responses']==old['unique_neural_responses']
        assert new['time_quantile']==(new['DT_quantile']+new['RT_quantile'])/2
        assert np.isfinite(new['total'])
    with pytest.raises(ValueError,match='confidence'):
        offset.predicted_quantiles(native,t,dict(kind='unregistered'),cue_delay_s=delay)


def test_noiseless_synthetic_time_scale_and_offset_can_be_recovered_with_varied_known_L():
    _,native=fixture();L=np.linspace(.15,1.2,len(native.valid_indices));native.log_latency[:]=np.log(L)
    true_scale,true_offset,known_delay=1.6,.12,.10675
    t=theta(true_offset,scale=true_scale,stochastic=False)
    predicted=np.exp(offset.predict(t,native,cue_delay_s=known_delay)['DT'][:,0])
    # Algebraic fixture recovery only,no optimizer or fitted human observations.
    slope,intercept=np.linalg.lstsq(np.column_stack((L,np.ones(len(L)))),predicted,rcond=None)[0]
    assert np.allclose([slope,intercept+known_delay],[true_scale,true_offset],rtol=0,atol=1e-13)
    assert 'does not establish' in offset.IDENTIFIABILITY_WARNING


def test_constant_native_latency_has_offset_scale_degeneracy():
    _,native=fixture();native.log_latency[:]=np.log(.4)
    a=offset.predict(theta(.1,scale=1.,stochastic=False),native)
    b=offset.predict(theta(.2,scale=.75,stochastic=False),native)
    assert np.allclose(a['DT'],b['DT'],rtol=0,atol=1e-14)
    assert np.allclose(a['RT'],b['RT'],rtol=0,atol=1e-14)
    assert np.array_equal(a['C'],b['C'])


def test_assumed_latency_embedding_scale_and_report_scale_cannot_be_separately_inferred():
    _,native=fixture();doubled=copy.deepcopy(native);doubled.log_latency+=np.log(2.)
    a=offset.predict(theta(.1,scale=1.6),native,cue_delay_s=.1)
    b=offset.predict(theta(.1,scale=.8),doubled,cue_delay_s=.1)
    for name in a:assert np.allclose(a[name],b[name],rtol=0,atol=1e-13)


def test_prospective_metadata_does_not_impose_unknown_three_class_cue_timing():
    spec=offset.family_spec()
    assert len(spec['parameter_order'])==8 and spec['bounds'][-1]==[0.,2.]
    assert spec['bounds'][:7]==legacy.BOUNDS.tolist()
    assert spec['status']=='prospective_not_adopted' and spec['registration_required_before_fit']
    assert spec['cue_delay_default_s']==0. and spec['cue_delay_is_fitted'] is False
    assert spec['three_class_cue_delay_known'] is False
    assert spec['automatic_cross_task_timing_assignment'] is False
    assert spec['observation_integration_points']==64 and spec['integration_points_are_not_native_repetitions']
    report=offset.parameter_report(theta())
    assert report['cue_delay_s']==0. and report['cue_delay_source'] is None
    assert report['cue_delay_provenance_status']=='unspecified_no_timing_inference'
