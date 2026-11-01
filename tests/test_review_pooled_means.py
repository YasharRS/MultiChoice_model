import numpy as np
from tools.review_locked_pooled_means import path_means


def test_independent_observer_replay_has_positive_times_and_omits_timeouts():
    rows=[dict(choice=0,L_s=1.,gap_hz=5.),dict(choice=-1,L_s=None,gap_hz=None)]
    valid,predicted=path_means(rows,dict(theta=[0.,0.,0.,0.,0.,0.,0.],confidence={'kind':'parametric'}))
    assert valid.tolist()==[0]
    np.testing.assert_allclose(predicted['DT'],[1.])
    np.testing.assert_allclose(predicted['RT'],[2.])
    np.testing.assert_allclose(predicted['C'],[50.])
