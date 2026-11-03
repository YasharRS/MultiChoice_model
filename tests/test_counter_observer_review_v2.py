import pytest
from tools.counter_observer_review_v2 import select_verified_start

def test_exact_producer_tie_and_independent_reduction_roundoff_are_separate():
    attempts=[dict(start=i,status='converged',objective=.5) for i in range(3)]
    choice,proof=select_verified_start(attempts,[(.5+1e-16,0),(.5,1),(.5,2)],0)
    assert choice[1]==0 and proof['independent_minimum_start']==1
    assert 0<proof['selected_minus_independent_best']<1e-9
    with pytest.raises(ValueError):select_verified_start(attempts,[(.5,0),(.5,1),(.5,2)],1)

def test_existing_replay_tolerance_cannot_hide_a_worse_selected_start():
    attempts=[dict(start=0,status='converged',objective=.5),dict(start=1,status='converged',objective=.50000001)]
    with pytest.raises(ValueError):select_verified_start(attempts,[(.50000001,0),(.5,1)],0)
