"""Independent numerical and causal checks; no neural GPU run is claimed."""
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import norm
from behavioral.research import sensory_variability as variance


def run(evidence,condition='bounded_normal_per_bin',**overrides):
    kwargs=dict(task='3class',source_id='cow/image1',noise_level=.8,repeat=0,gain_hz=40.,relative_sigma=1.,seed=0)
    kwargs.update(overrides);return variance.transform(evidence,condition,**kwargs)


@pytest.mark.parametrize('condition',variance.CONDITIONS)
def test_zero_evidence_adds_no_sensory_input_or_artificial_events(condition):
    output,audit=run(np.zeros((30,3)),condition)
    assert np.array_equal(output,np.zeros((30,3)))
    assert audit['max_rate_hz']==0 and audit['zero_evidence_remains_zero']
    assert not audit['image_total_normalization'] and not audit['native_neuronal_equations_modified']


@pytest.mark.parametrize('condition',variance.CONDITIONS)
def test_zero_bins_and_causal_prefix_are_preserved(condition):
    e=np.random.default_rng(0).uniform(0,2,(30,3));e[7]=0
    changed=e.copy();changed[18:]=30.
    a,_=run(e,condition);b,_=run(changed,condition)
    np.testing.assert_array_equal(a[:18],b[:18])
    np.testing.assert_array_equal(a[7],np.zeros(3))


def test_no_noise_baseline_is_an_exact_independent_copy():
    e=np.arange(90,dtype=float).reshape(30,3)/100
    out,audit=run(e,'unchanged')
    np.testing.assert_array_equal(out,e)
    assert not np.shares_memory(out,e) and audit['relative_sigma']==0
    out[:]=0;assert e.max()>0


def test_same_identity_uses_common_random_streams_for_all_competing_conditions():
    e=np.full((30,3),2.);records={c:run(e,c)[1] for c in variance.CONDITIONS}
    assert len({a['base_innovations_sha256'] for a in records.values()})==1
    assert len({a['trial_key_sha256'] for a in records.values()})==1
    a,_=run(e);b,_=run(e);np.testing.assert_array_equal(a,b)
    c,other=run(e,repeat=1)
    assert not np.array_equal(a,c)
    assert other['trial_key_sha256']!=records['unchanged']['trial_key_sha256']


def test_slow_and_fast_innovations_have_explicit_time_correlation():
    e=np.ones((30,3))*2
    fast,fa=run(e);slow,sa=run(e,'bounded_normal_per_trial')
    np.testing.assert_array_equal(fast[0],slow[0])
    np.testing.assert_array_equal(slow,np.broadcast_to(slow[:1],slow.shape))
    assert not np.array_equal(fast,np.broadcast_to(fast[:1],fast.shape))
    assert fa['temporal_sharing']=='per_bin' and sa['temporal_sharing']=='per_trial'


@pytest.mark.parametrize('mu,sigma',[(0.,0.),(2.,0.),(0.,2.),(.1,1.),(1.,1.),(2.9,1.),(3.,1.),(10.,.1)])
def test_rectified_mean_equals_independent_density_quadrature(mu,sigma):
    support=variance.TRUNCATION_LIMIT;mass=norm.cdf(support)-norm.cdf(-support)
    expected=quad(lambda z:max(mu+sigma*z,0)*norm.pdf(z)/mass,-support,support,
                  points=[-mu/sigma] if sigma and -support < -mu/sigma < support else None,
                  epsabs=1e-12,epsrel=1e-12)[0]
    actual=float(variance.mean_rectified(mu,sigma))
    assert actual==pytest.approx(expected,rel=1e-11,abs=1e-12)


def test_draw_density_and_variance_use_conditioned_not_clipped_or_restandardized_normal():
    values=[]
    for repeat in range(1500):
        z,_=variance.trial_draws(task='3class',source_id='image',noise_level=.8,repeat=repeat)
        values.append(z)
    z=np.concatenate(values)
    assert np.abs(z).max()<3 and not np.any(np.abs(z)==3)
    assert abs(float(z.mean()))<.008
    assert float(z.var())==pytest.approx(variance.INNOVATION_VARIANCE,abs=.008)
    empirical=np.maximum(.4+1.7*z,0).mean()
    assert empirical==pytest.approx(float(variance.mean_rectified(.4,1.7)),abs=.012)


def test_mean_control_really_matches_both_random_conditions_without_total_normalization():
    e=np.tile([0.,.4,2.],(30,1));expected,audit=run(e,'mean_matched')
    samples={'bounded_normal_per_bin':[],'bounded_normal_per_trial':[]}
    for condition in samples:
        for repeat in range(1200):samples[condition].append(run(e,condition,repeat=repeat)[0])
        np.testing.assert_allclose(np.mean(samples[condition],axis=0),expected,rtol=.07,atol=.045)
    assert expected[:,0].min()>0
    assert audit['conditional_expected_mean_total_evidence']>audit['original_mean_total_evidence']
    scaled,_=run(2*e,'mean_matched');np.testing.assert_allclose(scaled,2*expected,rtol=1e-14)


@pytest.mark.parametrize('condition',variance.CONDITIONS)
def test_class_column_renumbering_changes_no_class_preference(condition):
    e=np.random.default_rng(1).uniform(.1,2,(30,3));order=[2,0,1]
    a,_=run(e,condition)
    b,_=run(e[:,order],condition,class_order=tuple(variance.TASK_CLASSES['3class'][i] for i in order))
    np.testing.assert_allclose(b,a[:,order],rtol=1e-14,atol=1e-14)


def test_rate_limit_is_an_explicit_failure_and_never_an_upper_clip():
    assert variance.validate_rates(np.array([250.]),40.,.1)['max_probability_per_step']==1
    with pytest.raises(ValueError,match='exceeds'):variance.validate_rates(np.array([250.00001]),40.,.1)
    with pytest.raises(ValueError,match='exceeds'):run(np.full((30,3),251.),'unchanged')
    with pytest.raises(ValueError,match='overflow'):variance.validate_rates(np.array([1e308]),1e308)


@pytest.mark.parametrize('fault',['shape','negative','nan','amplitude','condition','task','source','noise','repeat','seed','classes','gain','dt'])
def test_invalid_inputs_are_rejected(fault):
    e=np.ones((30,3));kwargs={}
    if fault=='shape':e=e[:29]
    elif fault=='negative':e[2,0]=-1
    elif fault=='nan':e[1,2]=np.nan
    elif fault=='amplitude':kwargs['relative_sigma']=-1
    elif fault=='condition':kwargs['condition']='hidden-capped-noise'
    elif fault=='task':kwargs['task']='4class'
    elif fault=='source':kwargs['source_id']=''
    elif fault=='noise':kwargs['noise_level']=1.01
    elif fault=='repeat':kwargs['repeat']=True
    elif fault=='seed':kwargs['seed']=-1
    elif fault=='classes':kwargs['class_order']=('cow','dog','dog')
    elif fault=='gain':kwargs['gain_hz']=0
    else:kwargs['dt_ms']=np.nan
    with pytest.raises(ValueError):run(e,**kwargs)


def test_four_class_shape_and_paper_nonreplication_are_explicit():
    out,audit=run(np.ones((30,4)),task='4class',source_id='car/image')
    assert out.shape==(30,4) and audit['class_order']==list(variance.TASK_CLASSES['4class'])
    assert not audit['paper_replication'] and 'sigma4' in audit['paper_distinction']
    specs=variance.specifications()
    assert [s['condition'] for s in specs]==list(variance.CONDITIONS)
    assert all(not s['innovation_restandardized'] for s in specs)
