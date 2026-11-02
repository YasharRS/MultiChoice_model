from copy import deepcopy
import numpy as np
import pytest
from behavioral.research.native_precision_choice import empirical_R3,paired_R3,score_R3


POLICY=dict(threshold_hz=20.,gate_fraction=.25,rule='gated_sustained_same_winner',dwell_ms=50.,margin_hz=0.)


def rows():
    values=[]
    for i in range(3):
        for r in range(3):
            values.append(dict(index=i,repeat=r,source_id=str(i),label=i,noise_level=.5,split='test_noisy',
                native_seed=2026110201,slot=r,batch=i,choice=(i+r)%3,tie=False,timeout=False,candidate='x',
                setting=dict(id='x',gain=16.,window_ms=1000.),threshold_hz=20.,readout_gate_fraction=.25,
                readout_rule='gated_sustained_same_winner',readout_dwell_ms=50.,readout_margin_hz=0.,
                physical_native_path=dict(ref='owner/actual',version=1,batch=i,slot=r,seed=2026110201)))
    return values


SAMPLES=[dict(source_id=str(i),label=i,noise_level=.5) for i in range(3)]


def test_three_actual_outcomes_include_ties_timeouts_without_fabrication():
    x=rows();x[0].update(choice=-1,tie=True);x[1].update(choice=-1,timeout=True)
    p,_=empirical_R3(x,SAMPLES,[0,1,2],3,POLICY)
    np.testing.assert_allclose(p[0],[0,0,1/3,1/3,1/3]);np.testing.assert_allclose(p.sum(axis=1),1.)


def test_pairing_requires_exact_actual_reference_repeats_not_R10_average():
    x=rows();p,q=paired_R3(x,deepcopy(x),SAMPLES,[0,1,2],3,POLICY);np.testing.assert_array_equal(p,q)
    with pytest.raises(ValueError,match='Exactly three'):paired_R3(x,x+x,SAMPLES,[0,1,2],3,POLICY)


@pytest.mark.parametrize('change',['duplicate','same_stream','gain','label','slot'])
def test_fake_repetitions_model_changes_and_unpaired_streams_are_rejected(change):
    x=rows();y=deepcopy(x)
    if change=='duplicate':y[1]=deepcopy(y[0])
    elif change=='same_stream':
        y[1]['slot']=0;y[1]['batch']=99;y[1]['physical_native_path'].update(slot=0,batch=99)
    elif change=='gain':y[1]['setting']['gain']=8.
    elif change=='label':y[1]['label']=2
    else:
        y[0]['slot']=9;y[0]['physical_native_path']['slot']=9
    with pytest.raises(ValueError):paired_R3(y,x,SAMPLES,[0,1,2],3,POLICY)


def test_repeat_accuracy_is_reported_separately_from_legacy_argmax_vote():
    p,_=empirical_R3(rows(),SAMPLES,[0,1,2],3,POLICY)
    result=score_R3(np.eye(3)*20,p,SAMPLES)
    assert result['native_expected_recall']==pytest.approx([1/3]*3)
    assert result['native_expected_balanced_accuracy']==pytest.approx(1/3)
    assert result['legacy_argmax_recall_is_diagnostic'] is True
