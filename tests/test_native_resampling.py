"""Shared RNG streams and image-level weight balance survive resampling."""
from copy import deepcopy
import numpy as np
import pytest
from behavioral.research.native_resampling import NativeResamplingLayout,stratified_counts
from behavioral.pilot.observation import make_native


def rows():
    result=[]
    for label in range(3):
        for source in range(3):
            for ni,noise in enumerate((.68,.74,.8,.86,.92)):
                for repeat in range(10):
                    slot=(label*7+source*3+ni+repeat)%20;batch=len(result)
                    result.append(dict(source_id=f'{label}/{source}',label=label,noise_level=noise,
                        phase='full_repeated_evaluation',candidate='one',setting=dict(id='one'),
                        threshold_hz=25.,readout_gate_fraction=.75,repeat=repeat,slot=slot,expected_slot=slot,
                        batch=batch,native_seed=20261031,physical_native_path=dict(ref='test/exact-v1',
                            version=1,batch=batch,slot=slot,seed=20261031),choice=(label+(slot%3==0))%3,
                        tie=False,timeout=False,L_s=.3+.02*slot,gap_hz=5+.5*slot))
    return result


def test_crossed_stream_draws_retain_source_mass_in_each_noise_condition():
    layout=NativeResamplingLayout(rows(),3);rng=np.random.default_rng(0)
    sources=layout.source_counts(rng);streams,_=layout.stream_counts(rng);weights=layout.weights(sources,streams)
    for image,ids in layout.images.items():
        assert weights[ids].sum()==pytest.approx(sources[image[0]]*10)
    native=make_native(layout.weighted_rows(weights),3)
    for noise,label in native.groups:
        idx=[i for i,r in enumerate(native.rows) if r['noise_level']==noise and r['label']==label]
        assert native.weights[idx].sum()==pytest.approx(1/15)


def test_same_streams_are_resampled_together_and_draws_ignore_observed_outcomes():
    original=rows();a=NativeResamplingLayout(original,3);changed=deepcopy(original)
    for row in changed:row['choice']=0;row['L_s']=2.;row['gap_hz']=100.
    b=NativeResamplingLayout(changed,3);assert a.paired_with(b)
    rng1=np.random.default_rng(7);rng2=np.random.default_rng(7)
    s1=a.source_counts(rng1);t1,_=a.stream_counts(rng1)
    s2=b.source_counts(rng2);t2,_=b.stream_counts(rng2)
    assert s1==s2 and t1==t2
    np.testing.assert_array_equal(a.weights(s1,t1),b.weights(s2,t2))


def test_no_resampling_keeps_the_original_weights_exactly():
    data=rows();layout=NativeResamplingLayout(data,3)
    weights=layout.weights(dict.fromkeys(layout.source_labels,1),dict.fromkeys(layout.streams,1))
    np.testing.assert_array_equal(weights,np.ones(len(data)))
    assert all('_resample_weight' not in r for r in layout.weighted_rows(weights))
    assert all('_resample_weight' not in r for r in data)


@pytest.mark.parametrize('damage',['readout_view','missing_repeat','reused_stream','old_seed','mixed_model'])
def test_sobol_views_or_reused_native_paths_cannot_create_neural_uncertainty(damage):
    data=rows()
    if damage=='readout_view':data.append(deepcopy(data[0]))
    elif damage=='missing_repeat':data.pop()
    elif damage=='reused_stream':
        data[1]['slot']=data[1]['expected_slot']=data[0]['slot'];data[1]['physical_native_path']['slot']=data[0]['slot']
    elif damage=='old_seed':data[0]['native_seed']=data[0]['physical_native_path']['seed']=1729
    else:data[0]['candidate']='other-model'
    with pytest.raises(ValueError):NativeResamplingLayout(data,3)


def test_resampling_within_fixed_folds_does_not_empty_a_held_out_population():
    rng=np.random.default_rng(0);items=[str(i) for i in range(20)];strata={item:int(item)%5 for item in items}
    counts=stratified_counts(items,strata,rng)
    assert all(sum(counts[item] for item in items if strata[item]==fold)==4 for fold in range(5))
