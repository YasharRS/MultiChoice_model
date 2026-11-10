import numpy as np

from tools.review_goal37_confidence_held import balanced_mean, predictions, rank_correlation


def test_balancing_is_by_person_source_condition_not_observation_count():
    first=dict(noise_level=.68,true_label_vision=0,subject_id="A",source_id="image1")
    second=dict(first,subject_id="B")
    third=dict(first,noise_level=.92,source_id="image2")
    rows=[first]*10+[second,third]
    assert balanced_mean(rows,[0.]*10+[100.,100.],True) == 75.


def test_independent_quadrature_zero_logit_and_omission_support():
    rows=[dict(choice=0,gap_hz=1.,L_s=.3),dict(choice=-1,gap_hz=0.,L_s=0.)]
    model=dict(status="converged",family="M2_past_strength",theta=[0.,0.,0.,0.,0.],
               scales=dict(mean=[0.,0.,0.],rms=[1.,1.,1.]))
    value=predictions(rows,np.array([2.,np.nan]),model)
    np.testing.assert_array_equal(value[0],50.)
    assert np.isnan(value[1]).all()


def test_rank_association_reports_missing_constant_support():
    assert rank_correlation([1,1,1],[2,3,4]) == dict(n=3,rho=None)
    assert rank_correlation([1,2,np.nan],[4,5,6]) == dict(n=2,rho=None)
