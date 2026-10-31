from copy import deepcopy
import numpy as np
import pytest
from tools.audit_native_control_repeatability import array_comparison,control_key,canonical_events,image_key
from decision.extended import ExtendedCircuit


def test_equal_aggregate_spike_counts_do_not_prove_native_replay():
    a={'counts':np.array([0,1,2,0],dtype=np.int32),'raster':np.array([1.,2.])}
    b={k:v.copy() for k,v in a.items()}
    assert array_comparison(a,b)['exact']
    b['counts']=np.array([0,2,1,0],dtype=np.int32)
    assert b['counts'].sum()==a['counts'].sum()
    result=array_comparison(a,b)
    assert not result['exact'] and result['arrays']['counts']['different_elements']==2


def test_matching_circuit_name_cannot_hide_different_parameters_or_replica_inputs():
    row=dict(phase='rotating_control',setting=dict(id='same-name',circuit=ExtendedCircuit().to_dict(),
        window_ms=1000.,gain=8.,contrast=1.),items=[dict(control='preferred',preferred=s%3,repeat=s//3) for s in range(20)])
    other=deepcopy(row);other['index']=100
    assert control_key(row)==control_key(other)
    other['items'][0]['preferred']=1
    assert control_key(row)!=control_key(other)
    other=deepcopy(row);other['setting']['circuit']['tau_nmda_ms']=125.
    assert control_key(row)!=control_key(other)
    other=deepcopy(row);other['items'][0]=None
    with pytest.raises(ValueError,match='twenty actual'):control_key(other)


def test_simultaneous_spike_tuple_buffer_order_is_not_a_different_neural_trajectory():
    a={prefix+key:np.asarray(value) for prefix in ('raster_','raster_i_') for key,value in dict(
        times_ms=[1.,1.,2.],indices=[1,2,3],trial_ids=[0,0,0],pool_ids=[0,1,2]).items()}
    b={key:value[[1,0,2]] for key,value in a.items()}
    assert not array_comparison(a,b)['exact']
    assert array_comparison(canonical_events(a),canonical_events(b))['exact']
    # Same marginal event times/indices are insufficient if their pairing changed.
    b['raster_indices']=b['raster_indices'][[0,2,1]]
    assert not array_comparison(canonical_events(a),canonical_events(b))['exact']


def test_sensory_reuse_requires_same_source_time_and_physical_slot():
    row=dict(phase='intrinsic_r3_search',setting=dict(circuit=ExtendedCircuit().to_dict(),evidence_case='frozen',
        mapping_sha256='fixed',gain=8.,contrast=1.,window_ms=1000.),items=[None]*20)
    row['items'][0]=dict(source_id='cow/1',label=0,split='test_noisy',index=2,noise_level=.68,repeat=0,expected_slot=0)
    a=image_key(row);other=deepcopy(row);other['index']=100
    assert image_key(other)==a
    other['items'][0]['noise_level']=.92
    assert image_key(other)!=a
    other=deepcopy(row);other['items'][1]=other['items'][0];other['items'][0]=None
    with pytest.raises(ValueError,match='alignment'):image_key(other)
    other['items'][1]['expected_slot']=1
    assert image_key(other)!=a
