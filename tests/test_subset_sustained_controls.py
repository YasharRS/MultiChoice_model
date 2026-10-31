import numpy as np
import pytest
from tools.build_subset_sustained_bank import Controls


def fixture():
    row=dict(phase='background_control',control='background',native_seed=123,slot=0,repeat=0,label=-1)
    values=dict(choice=np.array([-1,-1]),timeout=np.array([True,True]),neural_latency_ms=np.array([np.nan,np.nan]))
    return row,values,np.zeros((3,50),np.uint16)


def test_same_seed_controls_are_not_added_as_independent_replicates():
    row,values,trace=fixture();controls=Controls()
    assert controls.keep(row,values,trace)
    assert not controls.keep(dict(row),values,trace.copy())
    assert len(controls.values)==1


def test_control_deduplication_checks_raw_spikes_even_when_choices_match():
    row,values,trace=fixture();controls=Controls();controls.keep(row,values,trace)
    trace[0,10]=1
    with pytest.raises(ValueError,match='different native spike'):controls.keep(row,values,trace)


def test_noisy_paths_cannot_be_hidden_as_repeated_controls():
    row,values,trace=fixture();controls=Controls();row.update(phase='subset_repeated_evaluation',control=None)
    with pytest.raises(ValueError,match='Only registered'):controls.keep(row,values,trace)
