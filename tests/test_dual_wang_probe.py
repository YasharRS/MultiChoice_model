"""Concurrent native execution must preserve counts and every sampled spike."""
import numpy as np
from behavioral.research.dual_gpu import native_equal,validate_native_geometry
import pytest


def arrays(order=(0,1,2)):
    value=dict(pool_counts=np.arange(12).reshape(2,2,3),time_ms=np.arange(3)*.1)
    for prefix in ('raster','raster_i'):
        for key,data in dict(indices=[0,1,2],times_ms=[.1,.1,.2],trial_ids=[0,0,0],pool_ids=[0,0,1]).items():value[prefix+'_'+key]=np.array(data)[list(order)]
    return value


def test_native_replay_ignores_only_spike_order_within_a_time_bin():
    left=arrays();right=arrays((1,0,2));assert native_equal(left,right)['passed']
    right['raster_times_ms'][0]+=.1;assert not native_equal(left,right)['passed']
    right=arrays();right['pool_counts'][0,0,0]+=1;assert not native_equal(left,right)['passed']


def test_physical_clock_accepts_unit_conversion_roundoff_but_not_a_time_step_error():
    raw=dict(pool_counts=np.ones((20,3,30000),dtype=np.uint8),time_ms=np.arange(30000)*.0001*1000)
    validate_native_geometry(raw,3)
    raw['time_ms'][100]+=.01
    with pytest.raises(ValueError,match='physical clock'):validate_native_geometry(raw,3)
