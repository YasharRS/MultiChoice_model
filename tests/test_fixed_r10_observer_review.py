from copy import deepcopy
import pytest
from behavioral.pilot.observation import make_target,make_native,moments
from behavioral.research import fast_observation
from tools.review_fixed_r10_observers import checked_calibration
from test_fixed_r10_observer_validation import fixture


def calibration():
    human,models=fixture();native=models['reference']['rows'];target=make_target(human,3)
    theta=moments(target,make_native(native,3)).tolist()
    cal=dict(status='converged',theta=theta,confidence={'kind':'parametric'})
    cal['training']=fast_observation.score(target,make_native(native,3),cal)
    cal['attempts']=[dict(status='converged',accepted=True,theta=theta,
        diagnostic_objective=cal['training']['total'],start_objective=cal['training']['total']+.1)]
    return target,native,cal


def test_reviewer_reconstructs_training_score_and_rejects_tampered_outputs():
    target,native,cal=calibration();checked_calibration(cal,target,native)
    changed=deepcopy(cal);changed['training']['confidence_quantile']+=.01
    with pytest.raises(ValueError,match='no longer reconstruct'):checked_calibration(changed,target,native)
    changed=deepcopy(cal);changed['attempts'][0]['diagnostic_objective']-=.01
    with pytest.raises(ValueError,match='objective no longer reconstruct'):checked_calibration(changed,target,native)


def test_reviewer_rejects_regressing_or_nonconverged_optimizers():
    target,native,cal=calibration();cal['attempts'][0]['start_objective']=cal['training']['total']-.1
    with pytest.raises(ValueError,match='nonregressing'):checked_calibration(cal,target,native)
    cal['status']='no_converged_fit'
    with pytest.raises(ValueError,match='nonconverged'):checked_calibration(cal,target,native)
