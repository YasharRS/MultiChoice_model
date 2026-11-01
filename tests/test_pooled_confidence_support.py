import time
from copy import deepcopy
import numpy as np
import pytest
from behavioral.pilot.observation import make_native
from behavioral.research.pooled_observation import predict_means,make_target,fit_staged
from behavioral.research.pooled_confidence_support import ConfidenceSupport,fit_parametric
from tests.test_staged_human_fit import setup


def test_exact_support_matches_original_weighted_repeated_path_predictions():
    rows,context,points=setup();data=points['staged-wp155'];data=[dict(r,gap_hz=float(round(r['gap_hz']))) for r in data]
    repeated=[dict(r,repeat=n) for r in data for n in range(10)]
    native=make_native(repeated,3);support=ConfidenceSupport(native)
    assert support.native_points==len(repeated)==1500 and len(support.gaps)<support.native_points/100
    for c in ([0.,0.,0.],[-4.,2.,1.],[5.,.2,2.9]):
        theta=np.array([0.,.2,0.,.4,*c])
        np.testing.assert_allclose(support.predict(c),predict_means(native,theta,{'kind':'parametric'})['C'],rtol=0,atol=1e-10)


def test_fast_calibration_replays_original_objective_and_keeps_time_parameters():
    rows,context,points=setup();train=[r for r in rows if r['source_id'] in context['train_ids']]
    nr=[r for r in points['staged-wp155'] if r['source_id'] in context['train_ids']]
    target=make_target(train,3,norms=context['norms']);native=make_native(nr,3)
    hist=fit_staged(target,native,'histogram',deadline=time.monotonic()+10)
    fit=fit_parametric(target,native,hist,deadline=time.monotonic()+10)
    assert fit['status']=='converged' and fit['confidence']['kind']=='parametric'
    np.testing.assert_array_equal(fit['theta'][:4],hist['theta'][:4])
    wrong=deepcopy(hist);wrong['training']['human_trials']+=1
    with pytest.raises(ValueError):fit_parametric(target,native,wrong,deadline=time.monotonic()+10)
