from copy import deepcopy
import numpy as np
import pytest
from behavioral.pilot.observation import make_target,make_native,moments
from behavioral.research.native_resampling import NativeResamplingLayout
from tools.compare_frozen_subset_sampling import resampled_scores


def fixture(paired):
    human=[];rows=[];k=3
    for label in range(k):
        for image in range(2):
            source=f'{label}/{image}'
            for noise in (.68,.74,.8,.86,.92):
                for subject in range(4):
                    choice=(label+(subject==3))%k;dt=.7+.1*image+.04*subject+noise*.1
                    human.append(dict(source_id=source,subject_id=str(subject),noise_level=noise,true_label_vision=label,
                        choice_vision=choice,correct=choice==label,decision_time_s=dt,reaction_time_s=dt+.5+.01*subject,
                        confidence_0_100=70.-20*(choice!=label)+image))
                for repeat in range(10):
                    rows.append(dict(source_id=source,noise_level=noise,label=label,repeat=repeat,
                        choice=(label+(repeat>=8))%k,tie=False,timeout=False,L_s=.4+.005*repeat,gap_hz=5.+repeat,
                        phase='subset_repeated_evaluation',candidate='a',setting={'id':'a'},threshold_hz=20.,readout_gate_fraction=.75,
                        native_seed=20261031,slot=repeat,expected_slot=repeat,batch=len(rows),
                        physical_native_path=dict(ref='a/run',version=1,batch=len(rows),slot=repeat,seed=20261031)))
    target=make_target(human,k);cal=dict(theta=moments(target,make_native(rows,k)).tolist(),confidence={'kind':'parametric'})
    other=deepcopy(rows)
    for r in other:
        r['physical_native_path']['ref']='b/run'
        if not paired:r['native_seed']=r['physical_native_path']['seed']=20261101
    models={name:dict(rows=rs,calibration=cal,layout=NativeResamplingLayout(rs,k)) for name,rs in [('reference',rows),('candidate',other)]}
    return human,models,k,target.norms


def test_same_streams_share_draws_and_identical_models_have_zero_difference():
    h,m,k,norms=fixture(True)
    result=resampled_scores(h,m,k,'joint_subject_source_stream',0,0,norms)
    assert result['paired_native_streams'] and result['new_neural_trials']==0
    np.testing.assert_allclose(list(result['candidate_minus_reference'].values()),0,atol=1e-12)


def test_different_seed_reference_is_not_reported_as_a_paired_native_experiment():
    h,m,k,norms=fixture(False)
    result=resampled_scores(h,m,k,'native_streams',0,0,norms)
    assert not result['paired_native_streams']
    assert any(abs(v)>1e-9 for v in result['candidate_minus_reference'].values())
    assert result==resampled_scores(h,m,k,'native_streams',0,0,norms)


def test_partly_shared_seed_slots_are_not_treated_as_independent():
    h,m,k,norms=fixture(True)
    rows=deepcopy(m['candidate']['rows'])
    for r in rows:
        r['slot']=r['expected_slot']=r['physical_native_path']['slot']=(r['slot']+1)%20
    m['candidate'].update(rows=rows,layout=NativeResamplingLayout(rows,k))
    with pytest.raises(ValueError,match='Partially shared'):
        resampled_scores(h,m,k,'native_streams',0,0,norms)
