import time
import numpy as np
import pytest
from behavioral.research.evidence_choice_diagnostic import probabilities, objective, targets, fit, score


def data():
    samples = [dict(source_id=str(i), noise_level=.8, label=i%3) for i in range(6)]
    rows = [dict(trial_id=str(i), subject_id='s', source_id=str(i), noise_level=.8,
        true_label_vision=i%3, choice_vision=i%3, decision_time_s=.5, reaction_time_s=1.,
        confidence_0_100=70., valid_choice=True, valid_DT=True, valid_RT=True, valid_C=True) for i in range(6)]
    early = np.eye(3)[np.arange(6)%3]; full = early*.8+.1
    return samples, rows, early, full


def test_shared_decoder_is_class_equivariant_and_zero_is_uniform_not_a_neural_choice():
    e = np.random.default_rng(0).random((7, 4)); f = e**2; order = [2, 0, 3, 1]
    np.testing.assert_allclose(probabilities([2., 3.], e[:, order], f[:, order]), probabilities([2., 3.], e, f)[:, order], atol=1e-15)
    np.testing.assert_allclose(probabilities([100., 100.], np.zeros((1, 3)), np.zeros((1, 3))), 1/3)


def test_analytic_gradient_and_held_source_exclusion():
    samples, rows, e, f = data(); ids, counts = targets(rows[:3], samples, 3)
    np.testing.assert_equal(ids, [0, 1, 2]); theta = np.array([.7, 1.3])
    _, gradient = objective(theta, e[ids], f[ids], counts)
    for j in range(2):
        step = np.eye(2)[j]*1e-6
        numeric = (objective(theta+step, e[ids], f[ids], counts)[0]-objective(theta-step, e[ids], f[ids], counts)[0])/2e-6
        assert abs(numeric-gradient[j]) < 1e-8
    changed = [dict(r, choice_vision=2) for r in rows[3:]]
    a = fit(rows[:3], samples, e, f, 3, deadline=time.monotonic()+3)
    b = fit((rows[:3]+changed)[:3], samples, e, f, 3, deadline=time.monotonic()+3)
    assert a['status'] == b['status'] == 'converged' and a['weights'] == b['weights']


def test_score_preserves_native_omissions_and_never_scores_invalid_predictions():
    samples, rows, e, f = data(); norms = dict(choice_jsd=.1, DT=.1, RT=.2, C=5.)
    missing = np.zeros((6, 5)); missing[:, -1] = 1
    result = score(rows, samples, missing, norms, 3)
    assert result['choice_jsd'] == result['accuracy_mae'] == 1.
    assert result['one_hot_brier'] == 2.
    with pytest.raises(ValueError, match='valid declared'):
        score(rows, samples, missing*np.nan, norms, 3)
