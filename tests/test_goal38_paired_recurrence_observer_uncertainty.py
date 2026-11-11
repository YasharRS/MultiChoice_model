"""Regression coverage for continuous uncertainty pooling and undefined draws."""

import numpy as np
import pytest

from tools.uncertainty_goal38_paired_recurrence_observers import (
    errors, interval, means_by_class, observation_samples,
)


@pytest.mark.parametrize("boolean_source,boolean_person", [(True, False), (False, True)])
def test_fold_masks_are_counts_in_continuous_mean_denominators(boolean_source, boolean_person):
    human = np.array([10., 20., 30., 40.]).reshape(2, 2, 1, 1)
    neural = np.full((2, 2, 1, 3, 1), 25.)
    source = np.ones((1, 2), dtype=bool if boolean_source else float)
    person = np.ones((1, 2), dtype=bool if boolean_person else float)
    repeat = np.full((1, 2, 1, 3), 1/3)
    h, n = means_by_class(human, neural, np.array([0, 0]), source, person, repeat)
    np.testing.assert_allclose(h, 25.)
    np.testing.assert_allclose(n, 25.)
    np.testing.assert_allclose(errors(h, n), 0., atol=1e-13)


def test_cluster_masses_are_applied_at_their_own_level():
    human = np.array([10., 20., 30., np.nan]).reshape(2, 2, 1, 1)
    on = np.array([1., 3., np.nan, 2., np.nan, 4.]).reshape(2, 1, 3, 1)
    neural = np.stack((on, on + 1.))
    source = np.array([[1., 3.]])
    person = np.array([[2., 1.]])
    repeat = np.array([[[[.1, .4, .5]], [[.5, .2, .3]]]])
    h, n = means_by_class(human, neural, np.array([0, 0]), source, person, repeat)
    # Average each valid subject before resampling people. Keep native
    # repetition mass conditional on valid unique decisions.
    np.testing.assert_allclose(h, 65. / 3.)
    np.testing.assert_allclose(n.ravel(), [7.9 / 2.9, 7.9 / 2.9 + 1.])


def test_missing_mode_keeps_only_its_continuous_result_undefined():
    truth = np.array([4., 5.]).reshape(1, 2, 1, 1)
    model = np.array([5., 6., 5., np.nan]).reshape(1, 2, 2, 1, 1)
    np.testing.assert_allclose(errors(truth, model).ravel(), [1., np.nan], equal_nan=True)
    truth[:, 1] = np.nan
    np.testing.assert_allclose(errors(truth, model).ravel(), [1., 1.])
    assert interval(np.array([1., np.nan]), 1.) == dict(estimate=1., lower=None, upper=None, finite_draws=1)
    assert interval(np.array([1., 2.]), np.nan) == dict(estimate=None, lower=None, upper=None, finite_draws=2)
    assert np.isnan(observation_samples(np.array([[0., 0., 0., .3, .5]]), {"status": "invalid"})).all()

