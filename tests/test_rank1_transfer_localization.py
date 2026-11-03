import numpy as np
import pytest
from tools.diagnose_rank1_native_transfer import counter_probabilities,cosine


def test_actual_counter_repeats_keep_timeout_separate_and_template_identity():
    samples=[dict(source_id='a',label=0,noise_level=.8)]
    rows=[dict(index=0,repeat=r,source_id='a',label=0,noise_level=.8,slot=r,
        choice=c,tie=False,timeout=c<0,CPU_stream_template_sha256='streams',full_native_Wang=False)
        for r,c in enumerate((0,1,-1))]
    p=counter_probabilities(rows,[0],samples,3,[[0,1,2]],'streams')
    np.testing.assert_array_equal(p[0],[1/3.,1/3.,0.,0.,1/3.])
    with pytest.raises(ValueError):counter_probabilities(rows,[0],samples,3,[[0,1,2]],'foreign')
    with pytest.raises(ValueError):counter_probabilities(rows[:2],[0],samples,3,[[0,1,2]],'streams')


def test_paired_change_alignment_distinguishes_opposite_from_zero_change():
    a=np.array([[1.,-1.],[2.,-2.]])
    weights=np.array([.25,.75])
    assert cosine(a,a,weights)==pytest.approx(1.)
    assert cosine(a,-a,weights)==pytest.approx(-1.)
    assert cosine(a,np.zeros_like(a),weights) is None
