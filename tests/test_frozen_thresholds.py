"""Threshold changes preserve first events, spatial partitions and temporal causality."""
import numpy as np
import pytest
import torch
from vision.threshold_sweep import threshold_summaries,sample_identity


def test_thresholds_retime_first_events_without_modifying_raw_potentials_or_making_spikes():
    raw=torch.zeros(30,400,15,15)
    raw[3:,0,0,0]=1.;raw[8:,0,0,0]=2.5;raw[6:,1,14,14]=5.
    before=raw.clone();r=threshold_summaries(raw)
    assert torch.equal(raw,before)
    assert r['0.5']['global_sum'][3,0]==1 and r['2']['global_sum'][8,0]==1
    assert r['4']['global_sum'][:,0].sum()==0
    for item in r.values():
        np.testing.assert_array_equal(item['regional_sum'].sum(axis=(-2,-1)),item['global_sum'])
        assert item['regional_sum'][6,1,2,2]==1 and item['global_sum'][:,1].sum()==1
    changed=raw.clone();changed[20:]=10
    later=threshold_summaries(changed)
    for key in r:np.testing.assert_array_equal(r[key]['regional_sum'][:20],later[key]['regional_sum'][:20])
    empty=threshold_summaries(torch.zeros_like(raw));assert not any(v['global_sum'].any() for v in empty.values())


def test_thresholds_and_image_noise_alignment_are_explicit():
    with pytest.raises(ValueError):threshold_summaries(torch.zeros(30,400,15,15),thresholds=[0])
    rows=[dict(relative_path='a/1.png',label=0,source_id='a/1',noise_level=.68),dict(relative_path='b/2.png',label=1,source_id='b/2',noise_level=.74)]
    assert sample_identity(rows)!=sample_identity(rows[::-1])
