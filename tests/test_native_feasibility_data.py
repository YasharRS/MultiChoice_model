import pytest
from tools.prepare_native_feasibility_data import native_margin


@pytest.mark.parametrize('k',[3,4])
def test_original_gate_boundaries_are_not_relaxed(k):
    good=dict(unique_fraction=.5,preferred_accuracy=.5,recall=[.2]*k)
    assert native_margin(1,good,k)<=0
    assert native_margin(2,good,k)>0
    assert native_margin(1,dict(good,unique_fraction=.49),k)>0
    assert native_margin(1,dict(good,preferred_accuracy=1/k),k)>0
    assert native_margin(1,dict(good,recall=[0]+[.2]*(k-1)),k)>0


def test_missing_or_nonfinite_controls_cannot_be_feasible():
    with pytest.raises(ValueError):
        native_margin(0,dict(unique_fraction=float('nan'),preferred_accuracy=.8,recall=[1,1,1]),3)
    with pytest.raises(ValueError):
        native_margin(0,dict(unique_fraction=.8,preferred_accuracy=.8,recall=[1,1]),3)
