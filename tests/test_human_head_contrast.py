from copy import deepcopy
import numpy as np
import pytest
from bridge.human_head_contrast_capsule import batch_input
from bridge.human_bridge_capsule import batch_input as reference_input
from tests.test_shared_variability_capsule import inputs


def fixture():
    cap,b,cfg=inputs('unchanged');b['setting'].pop('sensory_variability');cap.human_contexts={'source_0':{}}
    cap.cases={'source_0':dict(mapping_sha256='human-head')};b['setting']['evidence_case']='source_0'
    b['setting']['input_compression']=dict(gain_fraction=1.,contrast_fraction=.5)
    return cap,b,cfg


def test_new_human_head_compression_preserves_total_and_original_class_order():
    cap,b,cfg=fixture();e0,g,valid,p,s0,_=reference_input(cap,b,cfg);e,g1,valid1,p1,s,audit=batch_input(cap,b,cfg)
    np.testing.assert_allclose(e,.5*e0+.5*e0.mean(2,keepdims=True),rtol=0,atol=1e-12)
    np.testing.assert_allclose(e.sum(2),e0.sum(2),rtol=0,atol=1e-12)
    np.testing.assert_allclose(s.sum(2),s0.sum(2),rtol=1e-12,atol=1e-9)
    assert g==g1 and valid==valid1 and p==p1 and not e[:,5].any() and not e[18:].any()
    assert not audit['image_normalization'] and audit['human_supervision_used']
    b['setting']['input_compression']['contrast_fraction']=1.
    identity=batch_input(cap,b,cfg);np.testing.assert_array_equal(identity[0],e0);np.testing.assert_array_equal(identity[4],s0)


def test_invalid_scope_zero_future_and_direct_controls_are_explicit():
    cap,b,cfg=fixture();first=batch_input(cap,b,cfg)
    cap.raw[15:]*=2;future=batch_input(cap,b,cfg)
    np.testing.assert_array_equal(first[0][:,:15],future[0][:,:15]);np.testing.assert_array_equal(first[4][:5500],future[4][:5500])
    cap.raw[:]=0;zero=batch_input(cap,b,cfg);assert not zero[0].any() and not zero[4].any()
    control=deepcopy(b);control['items']=[dict(control='equal') for _ in range(20)]
    e,g,_,_,_,audit=batch_input(cap,control,cfg);np.testing.assert_array_equal(e*g,np.full((20,30,3),40.))
    assert all(not r['input_compression_applied'] for r in audit['trials'])
    b['setting']['input_compression']['contrast_fraction']=.0625
    with pytest.raises(ValueError):batch_input(cap,b,cfg)
