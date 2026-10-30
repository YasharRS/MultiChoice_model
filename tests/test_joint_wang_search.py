"""Joint proposals preserve actual circuit dimensions and reject invalid rates."""
import numpy as np
import pytest
from types import SimpleNamespace
from behavioral.research.joint_search import initial,decode,features,rate_constraint,PARAMETER_ORDER


def capsule():
    return SimpleNamespace(cases={'a':{},'b':{}},arrays={name:{split:np.ones((4,30,3)) for split in ('test_clean','test_noisy')} for name in ('a','b')},gain_hz=lambda name,gain:40*gain)


def test_all_six_intrinsic_parameters_and_sensory_settings_vary_without_outcomes():
    data=capsule();points,rejected=initial(data)
    assert not rejected and len(points)==8
    assert {p['evidence_case'] for p in points}=={'a','b'}
    values=np.array([[p['circuit'][k] for k in PARAMETER_ORDER] for p in points])
    assert np.all(np.ptp(values,axis=0)>0)
    assert len({p['window_ms'] for p in points})>1 and len({p['contrast'] for p in points})>1
    assert len({p['gain'] for p in points})==8
    assert all(len(features(p,sorted(data.cases)))==11 for p in points)
    again,_=initial(data);assert points==again


def test_invalid_rate_candidates_are_rejected_without_clipping_or_normalization():
    data=capsule();p=decode(np.full(10,.5),sorted(data.cases),0);before=data.arrays['a']['test_noisy'].copy()
    data.arrays[p['evidence_case']]['test_noisy']*=1000
    constraint=rate_constraint(data,p)
    assert not constraint['valid'] and not constraint['clipping'] and not constraint['labels_used']
    assert np.array_equal(data.arrays['a']['test_clean'],before)
    with pytest.raises(ValueError,match='Finite'):decode(np.full(10,np.nan),['a'],0)
