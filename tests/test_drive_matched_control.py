"""One common gain, TRAIN-only calibration, frozen weights/q95 and zero input."""
from copy import deepcopy
import numpy as np
import pytest
from tools.prepare_drive_matched_control import matched_gain


def data():
    samples=[dict(source_id=f'{c}/s{s}',label=c,noise_level=n)
             for c in range(3) for s in range(2) for n in (.68,.74,.8,.86,.92)]
    ref=np.arange(1,len(samples)+1,dtype=float)[:,None,None]*np.ones((len(samples),30,3))
    head=ref*np.linspace(2.,10.,len(samples))[:,None,None]
    ids=[i for i,s in enumerate(samples) if s['source_id'].endswith('s0')]
    widths=np.diff(np.rint(np.linspace(0,10000,31)))*.0001
    return ref,head,samples,ids,widths


def test_task_scalar_matches_training_mean_but_never_normalizes_each_image():
    ref,head,samples,ids,widths=data()
    result=matched_gain(ref,head,samples,ids,widths,16.,.81)
    assert result['matched_task_gain']<16.
    assert result['matched_human_head_mean_physical_Hz']==pytest.approx(result['original_reference_mean_physical_Hz'])
    assert result['original_visual_q95']==.81 and not result['q95_replaced']
    rate=40*result['matched_task_gain']/.81*head
    original=40*16/.81*head
    np.testing.assert_allclose(rate/original,result['matched_task_gain']/16.)
    totals=np.sum(rate*np.array(widths)[None,:,None],axis=(1,2))
    assert np.unique(totals).size==len(samples)
    assert not result['image_specific_normalization'] and not result['noise_specific_gain']


def test_held_features_and_human_choice_labels_cannot_change_training_gain():
    ref,head,samples,ids,widths=data()
    expected=matched_gain(ref,head,samples,ids,widths,16.,.81)
    other=[i for i in range(len(samples)) if i not in ids]
    ref[other]*=123;head[other]*=777
    extra=deepcopy(samples)
    for s in extra:
        s['hypothetical_held_human_choice']=2
        s['hypothetical_held_human_RT']=999.
    actual=matched_gain(ref,head,extra,ids,widths,16.,.81)
    assert actual==expected


def test_zero_inputs_stay_zero_and_missing_train_conditions_are_rejected():
    ref,head,samples,ids,widths=data()
    gain=matched_gain(ref,head,samples,ids,widths,16.,.81)['matched_task_gain']
    assert not (np.zeros((30,3))*40*gain/.81).any()
    with pytest.raises(ValueError,match='five original noises'):
        matched_gain(ref,head,samples,ids[1:],widths,16.,.81)
    with pytest.raises(ValueError,match='excess-drive'):
        matched_gain(ref,.5*ref,samples,ids,widths,16.,.81)
