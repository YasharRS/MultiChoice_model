"""The count-grid oracle must match exhaustive enumeration, including zero p."""
import numpy as np
import pytest
from scipy.special import rel_entr
from behavioral.research.choice_grid import closest_count_distribution


def compositions(total,size):
    if size==1:yield (total,);return
    for first in range(total+1):
        for rest in compositions(total-first,size-1):yield (first,*rest)


@pytest.mark.parametrize('samples',[1,2,3,6])
@pytest.mark.parametrize('probabilities',[[.6,.2,.2,0,0],[.84,.06,.05,.05,0,0],[.1,.2,.3,.4],[1,0,0]])
def test_convex_count_allocation_is_the_exact_bruteforce_minimum(samples,probabilities):
    p=np.array(probabilities);actual=closest_count_distribution(p,samples);scores=[]
    for counts in compositions(samples,len(p)):
        q=np.array(counts)/samples;mid=(p+q)/2
        scores.append(float(np.sum(.5*rel_entr(p,mid)+.5*rel_entr(q,mid))/np.log(2)))
    assert actual['choice_jsd']==pytest.approx(min(scores),abs=1e-14)
    assert sum(actual['counts'])==samples
    assert actual==closest_count_distribution(p,samples)


def test_representable_human_probabilities_have_zero_grid_error():
    assert closest_count_distribution([.6,.2,.2,0,0],10)['choice_jsd']==pytest.approx(0,abs=1e-14)
    assert closest_count_distribution([.6,.2,.2,0,0],2)['choice_jsd']>.05


@pytest.mark.parametrize('p,n',[([.2,.2],2),([1.,float('nan')],2),([1.1,-.1],2),([1,0],0),([1,0],True)])
def test_invalid_probability_or_fake_trial_count_is_rejected(p,n):
    with pytest.raises(ValueError):closest_count_distribution(p,n)
