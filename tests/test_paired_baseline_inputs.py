import numpy as np
import pytest
from decision.extended import ExtendedCircuit
from tools.verify_paired_baseline_inputs import exact,compare_plan_inputs,input_function_identity


class Capsule:
    def __init__(self,value=1.):self.value=value
    def gain_hz(self,name,gain):return 40*gain
    def evidence(self,name,item):return np.full((30,3),self.value)


def job():
    setting=dict(id='fixed',gain=1.,contrast=1.,window_ms=500.,evidence_case='causal-kernel',circuit=ExtendedCircuit().to_dict())
    return dict(n_choices=3,stimulus_envelope_ms=550.,native_plan=dict(batches=[dict(index=0,setting=setting,
        items=[dict(split='test_noisy',index=0,source_id='cow/image',label=0,noise_level=.8)]+[None]*19)]))


def test_original_slot_and_time_schedule_equality_is_exact_and_covers_padding():
    result=compare_plan_inputs(Capsule(),Capsule(),job())
    assert result[0]['valid_slots']==[0] and len(result[0]['schedule_sha256'])==64
    with pytest.raises(ValueError,match='Byte-identical'):
        compare_plan_inputs(Capsule(),Capsule(np.nextafter(1.,2.)),job())


def test_numeric_equality_with_different_dtype_is_not_byte_equality():
    with pytest.raises(ValueError,match='Byte-identical'):
        exact(np.zeros(3,np.float32),np.zeros(3,np.float64),'dtype')


def test_input_function_cannot_change_but_unexecuted_serializer_is_outside_scope():
    import inspect
    from behavioral.research.connector_gpu import batch_input
    source=inspect.getsource(batch_input)+'\ndef child_evaluate(payload):\n    return "old R10 serializer"\n'
    assert input_function_identity(source.encode())['exact_input_function_equal']
    with pytest.raises(ValueError,match='numeric interpretation'):
        input_function_identity(source.replace('gain<=0','gain<0').encode())
