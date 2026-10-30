"""An early decision cannot consume future evidence or fabricate a zero-input vote."""
import numpy as np
from tools.audit_wang_evidence_timing import integral_choice


def test_physical_input_integral_is_causal_and_keeps_zero_and_ties_unresolved():
    boundaries=np.arange(31)*10+50;e=np.zeros((30,3));e[0,0]=1.;e[20,1]=4.
    before=integral_choice(e,boundaries,100);after=integral_choice(e,boundaries,350)
    assert before['choice']==0 and after['choice']==1 and before['window_fraction']==1/6
    altered=e.copy();altered[20,1]=1000
    assert integral_choice(altered,boundaries,100)==before
    assert integral_choice(e,boundaries,50)['choice']==-1
    tied=np.ones((30,3));assert integral_choice(tied,boundaries,100)['choice']==-1


def test_planned_contrast_values_preserve_zero_and_time_order():
    from behavioral.pilot.protocol import contrast
    e=np.zeros((2,30,3));e[:,20]=[1.,.5,0.]
    for multiplier in (1.,1.5,2.,3.):
        out=contrast(e,multiplier);expected=np.maximum(0,e.mean(axis=-1,keepdims=True)+multiplier*(e-e.mean(axis=-1,keepdims=True)))
        np.testing.assert_allclose(out,expected);assert not out[:,:20].any()
