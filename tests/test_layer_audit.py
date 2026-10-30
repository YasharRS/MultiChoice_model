"""Layer summaries preserve first events and partition unequal spatial dimensions."""
import numpy as np
import pytest
import torch
from vision.layer_audit import summarize_wave,region_edges


def test_layer_regions_cover_every_pixel_without_counting_repeated_flags():
    wave=torch.zeros((5,2,5,7));wave[1:,0,4,6]=1;wave[3:,1,0,0]=1;wave[2,0,4,6]=0
    arrays,meta=summarize_wave(wave)
    assert arrays['regional_sum'].shape==(5,2,3,3) and meta['total_events']==2
    assert arrays['global_sum'][:,0].tolist()==[0,1,0,0,0]
    np.testing.assert_array_equal(arrays['regional_sum'].sum(axis=(-2,-1)),arrays['global_sum'])
    assert region_edges(5)==[0,1,3,5] and region_edges(7)==[0,2,4,7]
    blank,info=summarize_wave(torch.zeros_like(wave));assert not blank['regional_sum'].any() and info['total_events']==0
    with pytest.raises(ValueError):region_edges(2)
