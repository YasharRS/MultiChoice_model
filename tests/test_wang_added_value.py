import copy
import numpy as np
import pytest
from behavioral.research.wang_added_value import direct_controls, choice_metrics, native_frequencies


def test_zero_and_ties_are_explicit():
    e=np.zeros((3,30,3));e[1,:,0]=1;e[2,:,:2]=1
    q=direct_controls(e)
    np.testing.assert_array_equal(q['winner'],[[0,0,0,0,1],[1,0,0,0,0],[0,0,0,1,0]])
    np.testing.assert_array_equal(q['fraction'][2],[.5,.5,0,0,0])


def test_widths_preserve_actual_clock():
    e=np.zeros((1,30,3));e[0,0,0]=1;e[0,-1,1]=1
    q=direct_controls(e)['fraction'][0]
    widths=np.diff(np.rint(np.linspace(50,1050,31)/.1)*.1)
    np.testing.assert_allclose(q[:2],widths[[0,-1]]/sum(widths[[0,-1]]))


def test_no_label_argument_or_image_normalization_affects_winner():
    e=np.arange(2*30*3,dtype=float).reshape(2,30,3)
    a=direct_controls(e);b=direct_controls(e*np.array([2.,.1])[:,None,None])
    for key in a:np.testing.assert_allclose(a[key],b[key])
    assert direct_controls(np.zeros_like(e))['fraction'][:,-1].tolist()==[1,1]


def test_metrics_keep_missing_decisions_and_reject_missing_conditions():
    samples=[dict(noise_level=n,label=c) for n in (.68,.74,.8,.86,.92) for c in range(3)]
    counts=np.tile(np.eye(3),(5,1));p=np.c_[counts,np.zeros((15,2))]
    score=choice_metrics(counts,p,samples);assert score['choice_jsd']==0 and score['model_accuracy']==1
    p[:]=0;p[:,-1]=1;score=choice_metrics(counts,p,samples)
    assert score['choice_jsd']==1 and score['model_accuracy']==0 and score['timeout_fraction']==1
    with pytest.raises(ValueError):choice_metrics(counts[:-1],p[:-1],samples[:-1])


def rows_fixture():
    candidate={'id':'fixed'};policy=dict(threshold_hz=20.,gate_fraction=.25,rule='fixed',dwell_ms=50.,margin_hz=0.)
    samples=[dict(source_id='source0',noise_level=.68,label=0)]
    rows=[dict(index=0,repeat=r,setting=candidate,candidate='fixed',split='test_noisy',native_seed=2026110201,
        **samples[0],threshold_hz=20.,readout_gate_fraction=.25,readout_rule='fixed',readout_dwell_ms=50.,readout_margin_hz=0.,
        choice=0,tie=False,timeout=False,slot=r,batch=0,
        physical_native_path=dict(ref='private/ref',version=1,batch=0,slot=r,seed=2026110201)) for r in range(10)]
    return rows,samples,policy,candidate


def test_actual_r10_and_physical_streams_are_required():
    rows,samples,policy,candidate=rows_fixture()
    p,proof=native_frequencies(rows,samples,3,policy,candidate)
    assert p[0,0]==1 and proof['actual_paths']==10
    with pytest.raises(ValueError):native_frequencies(rows[:-1],samples,3,policy,candidate)
    bad=copy.deepcopy(rows);bad[-1]['physical_native_path']=bad[0]['physical_native_path']
    with pytest.raises(ValueError):native_frequencies(bad,samples,3,policy,candidate)


def test_native_ties_remain_ties():
    rows,samples,policy,candidate=rows_fixture();rows[0].update(choice=-1,tie=True)
    p,_=native_frequencies(rows,samples,3,policy,candidate)
    assert p[0,3]==.1 and p[0,0]==.9


def test_frozen_readout_cannot_change_silently():
    rows,samples,policy,candidate=rows_fixture();rows[-1]['readout_dwell_ms']=25.
    with pytest.raises(ValueError):native_frequencies(rows,samples,3,policy,candidate)
