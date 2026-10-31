from copy import deepcopy
import time
import pytest
from test_timed_confidence import example
from behavioral.research import timed_confidence
from tools.review_timed_confidence_humans import check_calibration


def test_confidence_review_reconstructs_real_fit_and_rejects_changed_time_or_score():
    target,native,theta=example()
    calibration=timed_confidence.fit(target,native,'gap_time',theta[:7],deadline=time.monotonic()+30)
    check_calibration(target,native,calibration,'gap_time',theta[:7])
    wrong=deepcopy(calibration);wrong['theta'][0]+=.01
    with pytest.raises(ValueError,match='report-time parameters'):
        check_calibration(target,native,wrong,'gap_time',theta[:7])
    wrong=deepcopy(calibration);wrong['training']['confidence_quantile']+=.01
    with pytest.raises(ValueError,match='do not reproduce'):
        check_calibration(target,native,wrong,'gap_time',theta[:7])


def test_histogram_is_checked_against_training_data_without_claiming_optimizer_convergence():
    target,native,theta=example()
    calibration=timed_confidence.fit(target,native,'histogram',theta[:7])
    assert calibration['status']=='valid_deterministic_mapping' and calibration['attempts']==[]
    check_calibration(target,native,calibration,'histogram',theta[:7])
    calibration['confidence']['y'][0]+=.01
    with pytest.raises(ValueError,match='TRAIN only'):
        check_calibration(target,native,calibration,'histogram',theta[:7])
