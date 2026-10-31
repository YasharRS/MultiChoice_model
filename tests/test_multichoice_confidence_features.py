import numpy as np
from behavioral.research.confidence_features import at_choice


def example(third=0):
    counts=np.ones((3,1000),dtype=np.uint8);counts[0]=2;counts[2]=third
    row=dict(choice=0,L_s=.01,gap_hz=500/12)
    return counts,np.arange(1000)*.1,row


def test_third_competitor_changes_concentration_even_when_top_two_gap_is_identical():
    a=at_choice(*example(0));b=at_choice(*example(1))
    assert a['gap_hz']==b['gap_hz'] and a['relative_gap']==b['relative_gap']
    assert a['rate_concentration']>b['rate_concentration']


def test_confidence_measurements_never_read_future_spikes_and_preserve_units():
    counts,clock,row=example();a=at_choice(counts,clock,row)
    counts[:,601:]=50
    assert at_choice(counts,clock,row)==a
    b=at_choice(counts*2,clock,dict(row,gap_hz=row['gap_hz']*2))
    assert b['gap_hz']==a['gap_hz']*2 and b['relative_gap']==a['relative_gap']
    assert abs(b['rate_concentration']-a['rate_concentration'])<1e-12


def test_tie_or_timeout_cannot_acquire_artificial_confidence():
    counts,clock,row=example()
    assert all(v is None for v in at_choice(counts,clock,dict(row,choice=-1)).values())
