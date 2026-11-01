from copy import deepcopy
import numpy as np
import pytest
from bridge.shared_variability_capsule import batch_input,checked_spec
from behavioral.research.connector_gpu import batch_input as original_input
from decision.config import WangConfig
from decision.extended import ExtendedCircuit


class Capsule:
    task='3class';classes=('cow','dog','horse')
    cases={'causal-kernel':{'mapping_sha256':'a'*64}}
    def __init__(self):self.raw=np.tile([.2,.5,1.],(30,1));self.raw[5]=0
    def gain_hz(self,name,multiplier):return 40.*multiplier
    def evidence(self,name,item):return self.raw.copy()


def inputs(condition='bounded_normal_per_trial'):
    setting=dict(evidence_case='causal-kernel',window_ms=1000.,contrast=1.,gain=16.,circuit=ExtendedCircuit(3).to_dict(),
        sensory_variability=dict(condition=condition,relative_sigma=0. if condition=='unchanged' else 1.,seed=20261102))
    items=[dict(source_id='source'+str(i),label=i%3,noise_level=.8,repeat=0,split='test_noisy',index=i) for i in range(18)]+[None,None]
    return Capsule(),dict(setting=setting,items=items),WangConfig(3,batch_size=20,stim_off_ms=1050.)


def test_unchanged_wrapper_reproduces_old_input_exactly_including_padding_and_window():
    cap,batch,cfg=inputs('unchanged');before=cap.raw.copy()
    old=original_input(cap,batch,cfg);new=batch_input(cap,batch,cfg)
    for i in (0,4):np.testing.assert_array_equal(old[i],new[i])
    assert old[1]==new[1] and old[2]==new[2] and old[3]==new[3]
    assert not np.any(new[4][:500]) and not np.any(new[4][10500:])
    np.testing.assert_array_equal(cap.raw,before)
    assert len(new[-1]['trials'])==18 and not new[-1]['neural_equations_changed']


def test_common_image_draws_are_replayable_and_circuit_controls_are_explicit():
    cap,batch,cfg=inputs();first=batch_input(cap,batch,cfg);second=batch_input(cap,batch,cfg)
    np.testing.assert_array_equal(first[0],second[0]);np.testing.assert_array_equal(first[4],second[4])
    assert not np.array_equal(first[0][0],first[0][1]) and not np.any(first[0][:,5])
    control=deepcopy(batch);control['items']=[dict(control='equal') for _ in range(20)]
    e,g,valid,p,s,audit=batch_input(cap,control,cfg)
    np.testing.assert_array_equal(e*g,np.full((20,30,3),40.))
    assert all(not r['sensory_variability_applied'] for r in audit['trials'])
    assert not audit['image_normalization'] and not audit['background_changed']
    changed=deepcopy(batch);changed['setting']['gain']=8.
    with pytest.raises(ValueError,match='drive fixed'):batch_input(cap,changed,cfg)
    with pytest.raises(ValueError):checked_spec(dict(condition='unchanged',relative_sigma=1.,seed=0))
    cap.classes=('car','cow','cup','pear')
    with pytest.raises(ValueError,match='task/class'):batch_input(cap,batch,cfg)
