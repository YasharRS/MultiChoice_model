from copy import deepcopy
import numpy as np
import pytest
from tools.check_native_precision_metrics import frequencies,native_metrics


POLICY=dict(threshold_hz=20.,gate_fraction=.25,rule='gated_sustained_same_winner',dwell_ms=50.,margin_hz=0.)
SAMPLES=[dict(source_id=str(i),label=i,noise_level=.5) for i in range(3)]


def rows():
    return [dict(index=i,repeat=r,source_id=str(i),label=i,noise_level=.5,split='test_noisy',native_seed=2026110201,
        slot=r,batch=i,choice=(i+r)%3,tie=False,timeout=False,candidate='x',setting=dict(id='x',gain=16.),
        threshold_hz=20.,readout_gate_fraction=.25,readout_rule='gated_sustained_same_winner',readout_dwell_ms=50.,readout_margin_hz=0.,
        physical_native_path=dict(ref='owner/synthetic_fixture',version=1,batch=i,slot=r,seed=2026110201)) for i in range(3) for r in range(3)]


def test_integer_counts_match_analytic_onehot_vs_uniform_JSD_and_repeat_recall():
    p,_,paths=frequencies(rows(),[0,1,2],SAMPLES,3,POLICY)
    np.testing.assert_allclose(p[:,:3],np.full((3,3),1/3));assert len(paths)==9
    m=native_metrics(np.eye(3)*20,p,SAMPLES,[0,1,2]);k=3
    expected=.5*(np.log2(2*k/(k+1))+np.log2(2/(k+1))/k+(k-1)/k)
    assert m['choice_jsd']==pytest.approx(expected) and m['accuracy_mae']==pytest.approx(2/3)
    assert m['native_expected_recall']==pytest.approx([1/3]*3) and m['recall']==[1.,0.,0.]


def test_tie_and_timeout_are_retained_as_observed_probability_mass():
    x=rows();x[0].update(choice=-1,tie=True);x[1].update(choice=-1,timeout=True)
    p,_,_=frequencies(x,[0,1,2],SAMPLES,3,POLICY)
    np.testing.assert_allclose(p[0],[0,0,1/3,1/3,1/3]);np.testing.assert_allclose(p.sum(axis=1),1)


@pytest.mark.parametrize('variant',['missing','duplicate','same_stream','new_gain','changed_policy'])
def test_incomplete_duplicated_or_changed_model_cannot_be_called_R3(variant):
    x=deepcopy(rows())
    if variant=='missing':x.pop()
    elif variant=='duplicate':x[1]=deepcopy(x[0])
    elif variant=='same_stream':
        x[1].update(slot=0,batch=99);x[1]['physical_native_path'].update(slot=0,batch=99)
    elif variant=='new_gain':x[1]['setting']['gain']=8.
    else:x[1]['threshold_hz']=25.
    with pytest.raises(ValueError):frequencies(x,[0,1,2],SAMPLES,3,POLICY)
