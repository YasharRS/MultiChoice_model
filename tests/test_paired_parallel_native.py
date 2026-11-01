import ast,inspect
from copy import deepcopy
import numpy as np
import pytest
from tools.verify_paired_parallel_native import replay_equal,concurrent_interval,canonical_coverage,BACKEND
from tools import collect_paired_learning_wang as collector
from tools import collect_frozen_case_wang as parent
from tests.test_paired_learning_wang import plan,workers
from tests.test_case_parallel_gpu import fixture


def raw_pair():
    _,raw,_,_=fixture()
    raw.update(input_evidence=np.zeros((20,30,3)),gain_hz=np.asarray(40.))
    return raw,{k:v.copy() for k,v in raw.items()}


def test_real_count_and_raster_replay_is_exact_but_atomic_raster_order_can_change():
    a,b=raw_pair()
    for key in ('raster_indices','raster_times_ms','raster_trial_ids','raster_pool_ids'):
        b[key]=b[key][::-1]
    assert replay_equal(a,b,3)['passed']
    b['input_evidence'][0,3,1]=np.nextafter(0.,1.)
    with pytest.raises(ValueError,match='input/count equality'):replay_equal(a,b,3)


@pytest.mark.parametrize('fault',['counts','clock','gain','spike'])
def test_counterfeit_replay_data_are_rejected(fault):
    a,b=raw_pair()
    if fault=='counts':b['pool_counts'][4,0,100]=241
    elif fault=='clock':b['time_ms'][12]+=.1
    elif fault=='gain':b['gain_hz']=np.asarray(41.)
    else:b['raster_indices'][0]=0
    with pytest.raises(ValueError):replay_equal(a,b,3)


def test_serial_or_invalid_intervals_do_not_establish_two_device_execution():
    a=dict(native_start=10.,native_end=20.,native_seconds=10.)
    b=dict(native_start=15.,native_end=25.,native_seconds=10.)
    assert concurrent_interval([a,b])==5
    b.update(native_start=20.,native_end=30.)
    with pytest.raises(ValueError,match='No measured'):concurrent_interval([a,b])
    b['native_seconds']=float('nan')
    with pytest.raises(ValueError,match='Invalid'):concurrent_interval([a,b])


def test_device_provenance_and_extra_replays_cannot_inflate_canonical_coverage():
    p=plan();w=workers(p)
    for g,v in enumerate(w):v['physical_pci']='PCI-'+str(g)
    rows=sorted([dict(r,gpu=g) for g,v in enumerate(w) for r in v['batches']],key=lambda r:r['index'])
    execution=dict(schema=BACKEND,status='complete',actual_extra_replay_paths_used_as_data=0,workers=w)
    result=dict(batches=rows,trial_count=570)
    assert canonical_coverage(p,execution,result)['canonical_trials']==570
    w[1]['physical_pci']=w[0]['physical_pci']
    with pytest.raises(ValueError,match='distinct'):canonical_coverage(p,execution,result)
    w[1]['physical_pci']='PCI-1';execution['actual_extra_replay_paths_used_as_data']=20
    with pytest.raises(ValueError,match='re-counted'):canonical_coverage(p,execution,result)


def test_source_reconstruction_math_remains_the_independent_parent_math():
    for name in ('dense_kernel_transform','sensory_reconstruction','reconstruct_plan'):
        old=ast.dump(ast.parse(inspect.getsource(getattr(parent,name))),include_attributes=False)
        new=ast.dump(ast.parse(inspect.getsource(getattr(collector,name))),include_attributes=False)
        assert new==old,name
