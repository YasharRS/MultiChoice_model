"""The hypothetical sampling audit must retain the registered JS definition."""
import numpy as np
import pytest
from tools.audit_choice_sampling_coupling import sampling_errors


def test_deterministic_per_image_choices_have_zero_sampling_discrepancy():
    p = np.asarray([[1., 0., 0.], [0., 1., 0.]])
    for coupling in ('independent_images', 'shared_quantiles'):
        values = sampling_errors(p, [0, 0], [[.5, .5, 0.]], 10, 5,
                                 np.random.default_rng(0), coupling=coupling)
        assert np.array_equal(values, np.zeros(5))


def test_hypothetical_repetition_reduces_sampling_error_without_creating_neural_data():
    p = np.tile([.5, .5, 0., 0.], (2, 1))
    def draw(repeats):
        return sampling_errors(p, [0, 0], [[.5, .5, 0., 0.]], repeats, 200,
                               np.random.default_rng(0), coupling='independent_images')
    assert draw(1).mean() > 5 * draw(20).mean()


def test_missing_condition_or_invalid_probability_is_rejected():
    with pytest.raises(ValueError):
        sampling_errors([[.2, .2]], [0], [[.5, .5]], 1, 5,
                        np.random.default_rng(0), coupling='independent_images')
    with pytest.raises(ValueError):
        sampling_errors([[.5, .5]], [1], [[.5, .5]], 1, 5,
                        np.random.default_rng(0), coupling='independent_images')
