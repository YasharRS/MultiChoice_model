"""An early stop needs a proven completion bound, not a bad partial point score."""
import numpy as np
import pytest
from scipy.special import rel_entr
from tests.test_choice_grid import compositions
from behavioral.research.partial_choice import best_completion
from behavioral.research.choice_grid import closest_count_distribution


@pytest.mark.parametrize('p,observed,n',[([.6,.3,.1],[0,0,0],4),([.6,.3,.1],[0,1,1],5),
    ([.7,.3,0,0],[0,0,2,0],6),([1,0,0],[0,1,1],4),([0,.5,.5],[2,0,0],4),([.2,.3,.5],[1,1,1],3)])
def test_exact_integer_completion_matches_every_possible_future_allocation(p,observed,n):
    p=np.array(p);observed=np.array(observed);actual=best_completion(p,observed,n);values=[]
    for future in compositions(n-int(observed.sum()),len(p)):
        q=(observed+future)/n;mid=(p+q)/2
        values.append(float(np.sum(.5*(rel_entr(p,mid)+rel_entr(q,mid)))/np.log(2)))
    assert actual['optimistic_choice_lower_bound']==pytest.approx(min(values),abs=1e-14)
    assert sum(actual['hypothetical_best_final_counts'])==n
    assert all(a>=b for a,b in zip(actual['hypothetical_best_final_counts'],observed))
    assert actual['actual_neural_paths_added']==0 and actual['hypothetical_counts_are_not_model_predictions']


def test_no_observations_reduce_to_the_unconditional_count_grid_oracle():
    p=[.6,.2,.2,0,0]
    assert best_completion(p,[0]*5,7)['optimistic_choice_lower_bound']==pytest.approx(closest_count_distribution(p,7)['choice_jsd'])


def test_bad_partial_fit_is_not_a_valid_reason_to_stop_if_future_can_fix_it():
    result=best_completion([.6,.2,.2,0,0],[2,0,0,0,0],10)
    assert result['optimistic_choice_lower_bound']==pytest.approx(0.,abs=1e-14)


def test_irrevocable_nonresponses_can_certify_futility_for_only_the_stated_horizon():
    assert best_completion([.6,.4,0],[0,0,4],10)['optimistic_choice_lower_bound']>.02
    # An unlimited resampling claim would be wrong: fixed old counts can be
    # diluted by a different, much larger future sampling protocol.
    assert best_completion([.6,.4,0],[0,0,4],1000)['optimistic_choice_lower_bound']<.02


@pytest.mark.parametrize('p,observed,n',[([.2,.2],[0,0],2),([1,0],[1.,0.],2),([1,0],[True,False],2),
    ([1,0],[-1,0],2),([1,0],[2,1],2),([1,0],[0,0],True),([1,float('nan')],[0,0],2)])
def test_fake_counts_or_invalid_horizons_cannot_create_an_early_stop(p,observed,n):
    with pytest.raises(ValueError):best_completion(p,observed,n)
