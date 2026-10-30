"""No partial coverage or reused neural stream can certify repeated fitting."""
import copy
from types import SimpleNamespace
import pytest
from behavioral.research.repeated_validation import validate_rows


def fixture():
    capsule=SimpleNamespace(samples={
        'test_clean':[dict(source_id='a',label=0,noise_level=0.)],
        'test_noisy':[dict(source_id='a',label=0,noise_level=.92)]})
    candidate=dict(id='locked');readout=dict(threshold_hz=25.,gate_fraction=.75);rows=[]
    for split,items in capsule.samples.items():
        for repeat in range(10):
            batch=(0 if split=='test_clean' else 20)+repeat
            rows.append(dict(phase='full_repeated_evaluation',split=split,index=0,repeat=repeat,**items[0],
                setting=candidate,candidate='locked',threshold_hz=25.,readout_gate_fraction=.75,
                native_seed=20261031,slot=repeat,expected_slot=repeat,batch=batch,
                physical_native_path=dict(ref='owner/actual-v1',version=1,batch=batch,slot=repeat,seed=20261031)))
    return capsule,candidate,readout,rows


def verify(rows,capsule,candidate,readout):return validate_rows(rows,capsule,candidate,readout,repeats=10,neural_seed=20261031)


def test_complete_counts_require_ten_distinct_native_streams_per_actual_image():
    capsule,candidate,readout,rows=fixture();value,data=verify(rows,capsule,candidate,readout)
    assert value['native_data_paths']==20 and value['repetitions_per_image']==10
    assert not value['readout_views_counted_as_repetitions'] and data==rows


@pytest.mark.parametrize('corruption',['missing','duplicate','same_stream','old_seed','label','readout','circuit'])
def test_partial_or_reused_paths_and_changed_models_are_rejected(corruption):
    capsule,candidate,readout,rows=fixture();rows=copy.deepcopy(rows)
    if corruption=='missing':rows.pop()
    elif corruption=='duplicate':rows.append(copy.deepcopy(rows[0]))
    elif corruption=='same_stream':rows[9].update(slot=0,expected_slot=0);rows[9]['physical_native_path']['slot']=0
    elif corruption=='old_seed':rows[0]['native_seed']=1729
    elif corruption=='label':rows[0]['label']=1
    elif corruption=='readout':rows[0]['threshold_hz']=30.
    else:rows[0]['setting']['id']='changed'
    with pytest.raises(ValueError):verify(rows,capsule,candidate,readout)
