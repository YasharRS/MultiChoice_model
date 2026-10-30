"""The accelerated kernel must retain reference interpolation, ties and weights."""
import numpy as np
import pytest
from behavioral.pilot.observation import weighted_quantile as reference
from behavioral.research.fast_observation import weighted_quantile as fast


@pytest.mark.parametrize('size',[1,2,3,7,64,1003,32768])
@pytest.mark.parametrize('weight',[1.,1/123456.,1e-100])
def test_equal_weight_quantiles_keep_the_exact_reference_floating_cdf(size,weight):
    rng=np.random.default_rng(0)
    values=np.round(rng.normal(size=size),1)
    weights=np.full(size,weight)
    q=np.r_[0,.1,.25,.5,.75,.9,1.,1.5,-1.]
    np.testing.assert_array_equal(fast(values,weights,q),reference(values,weights,q))


def test_nonuniform_and_zero_weights_preserve_the_original_definition():
    rng=np.random.default_rng(17);values=rng.normal(size=1000)
    for weights in (rng.random(1000),np.r_[np.zeros(100),np.ones(900)]):
        np.testing.assert_array_equal(fast(values,weights),reference(values,weights))
    with pytest.raises(ValueError):fast(values,np.zeros(1000))
    with pytest.raises(ValueError):fast(values,np.ones(999))
    with pytest.raises(ValueError):fast([np.nan],[1.])
    np.testing.assert_array_equal(fast([1.,2.],[1.,1.],[]),reference([1.,2.],[1.,1.],[]))


@pytest.mark.parametrize('kind',['parametric','histogram'])
@pytest.mark.parametrize('unequal',[False,True])
def test_full_choice_time_confidence_score_is_exactly_the_same(kind,unequal):
    from tests.test_pooled_research import observations
    from behavioral.pilot.observation import make_target,make_native,moments,BOUNDS
    from behavioral.research import calibration,fast_observation
    rows,human=observations();target=make_target(human,3)
    if unequal:
        rows=[dict(row,_resample_weight=1.+(i%3)) for i,row in enumerate(rows)]
    native=make_native(rows,3)
    confidence=calibration.fit_histogram(target,native) if kind=='histogram' else dict(kind=kind)
    rng=np.random.default_rng(8)
    for theta in [moments(target,native),*[rng.uniform(BOUNDS[:,0],BOUNDS[:,1]) for _ in range(3)]]:
        spec=dict(theta=theta,confidence=confidence)
        assert fast_observation.score(target,native,spec)==calibration.score(target,native,spec)


def test_same_powell_protocol_and_starts_produce_the_same_converged_parameters():
    from tests.test_pooled_research import observations
    from behavioral.pilot.observation import make_target,make_native
    from behavioral.research import calibration,fast_observation
    rows,human=observations();target=make_target(human,3);native=make_native(rows,3)
    expected=calibration.fit(target,native,'parametric',refine=True)
    actual=fast_observation.fit(target,native,'parametric',refine=True)
    assert actual['status']==expected['status']=='converged'
    assert actual['theta']==expected['theta']
    assert actual['attempts']==expected['attempts']
    assert actual['training']==expected['training']


@pytest.mark.parametrize('kind',['histogram','parametric'])
def test_cache_invalidates_only_the_changed_block_without_changing_any_score(kind):
    from tests.test_pooled_research import observations
    from behavioral.pilot.observation import make_target,make_native,moments,BOUNDS
    from behavioral.research import calibration,fast_observation
    rows,human=observations();target=make_target(human,3);native=make_native(rows,3)
    confidence=calibration.fit_histogram(target,native) if kind=='histogram' else dict(kind=kind)
    engine=fast_observation.ScoringCache(target,native,confidence)
    theta=moments(target,native)
    for index in (0,1,2,3,4,5,6,0,4,4,2):
        theta=theta.copy();theta[index]=np.clip(theta[index]+.01,BOUNDS[index,0],BOUNDS[index,1])
        assert engine.score(theta)==calibration.score(target,native,dict(theta=theta,confidence=confidence))
    with pytest.raises(ValueError):engine.score([*theta,0.])
