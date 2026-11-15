"""Tests for theoretical rate bounds and paired Gaussian draws."""

import numpy as np
import pytest

from behavioral.research.selective_conv3_pools import MAX_RATE_HZ, apply_pool_calibration
from behavioral.research.selective_wang_calibration import (
    MAX_GAIN,
    fit_bounded_calibration,
    schedule_with_gaussian,
)


def test_full_gain_is_safe_at_theoretical_pool_peak_and_both_arms_match():
    counts = np.zeros((4, 30, 3), dtype=np.uint16)
    sizes = [8, 64, 128]
    counts[:3, 0] = [8, 64, 1]
    counts[3, 0] = sizes
    reference = np.full(counts.shape, 100.)
    labels, noise, train = [0, 1, 2, -1], [.68, .68, .68, np.nan], [0, 1, 2]
    fit = fit_bounded_calibration(counts, reference, labels, noise, train, sizes)
    assert fit.reference_total_hz == pytest.approx(300.)
    assert fit.target_total_hz == fit.raw_capacity_hz < fit.reference_total_hz
    raw = apply_pool_calibration(counts, fit, normalized=False)
    normalized = apply_pool_calibration(counts, fit, normalized=True)
    raw_hz, normalized_hz = raw[train].mean(axis=(0, 1)), normalized[train].mean(axis=(0, 1))
    assert raw_hz.sum() == pytest.approx(fit.target_total_hz)
    assert normalized_hz.sum() == pytest.approx(fit.target_total_hz)
    assert normalized_hz[0] == pytest.approx(normalized_hz[1])
    assert normalized_hz[2] == pytest.approx(fit.normalization_capacities_hz[2])
    assert normalized_hz[2] < normalized_hz[0]
    for rates in (raw, normalized):
        scaled = schedule_with_gaussian(rates, MAX_GAIN, 0, 1)
        assert 0 <= scaled.max() <= MAX_RATE_HZ
        assert not scaled[:, 1:].any()
    counts[3, 0] = 0
    reference[3] = np.nan
    assert fit_bounded_calibration(counts, reference, labels, noise, train, sizes) == fit


def test_equalization_reaches_reference_when_all_pools_have_capacity():
    counts = np.tile(np.array([2, 4, 8, 16], dtype=np.uint16), (4, 30, 1))
    reference = np.full(counts.shape, 50.)
    fit = fit_bounded_calibration(counts, reference, np.arange(4), [.92] * 4, np.arange(4), [64] * 4)
    rates = apply_pool_calibration(counts, fit, normalized=True)
    assert fit.target_total_hz == pytest.approx(fit.reference_total_hz)
    np.testing.assert_allclose(rates.mean(axis=(0, 1)), [50.] * 4)


def test_truncation_and_seed_pairing_are_independent_of_silence_and_sigma():
    rates = np.full((3, 30, 4), 50.)
    rates[:, 0] = [0., .002, MAX_RATE_HZ - .002, MAX_RATE_HZ]
    four = schedule_with_gaussian(rates, 1., 4., 345)
    eight = schedule_with_gaussian(rates, 1., 8., 345)
    assert four.dtype == np.float64
    np.testing.assert_array_equal(four, schedule_with_gaussian(rates, 1., 4., 345))
    np.testing.assert_allclose(eight[:, 1:] - rates[:, 1:], 2 * (four[:, 1:] - rates[:, 1:]), atol=1e-12)
    np.testing.assert_array_equal(four[:, 0, [0, 3]], rates[:, 0, [0, 3]])
    assert four.min() >= 0 and four.max() <= MAX_RATE_HZ
    assert np.abs(four[:, 0, 1:3] - rates[:, 0, 1:3]).max() <= .002
    assert not np.array_equal(four, schedule_with_gaussian(rates, 1., 4., 346))
    changed = rates.copy()
    changed[:, 0] = 0.
    np.testing.assert_array_equal(schedule_with_gaussian(changed, 1., 4., 345)[:, 1:], four[:, 1:])
    np.testing.assert_array_equal(schedule_with_gaussian(rates, .8, 0., 17), rates * .8)


def test_gaussian_has_zero_center_after_symmetric_truncation():
    rates = np.tile([.1, 100., MAX_RATE_HZ - .1], (1000, 30, 1))
    noise = schedule_with_gaussian(rates, 1., 4., 8) - rates
    np.testing.assert_allclose(noise.mean(axis=(0, 1)), [0.] * 3, atol=.04, rtol=0.)
    assert 3.8 < noise[:, :, 1].std() < 4.1
    assert np.abs(noise[:, :, 1]).max() < 12.
    assert (noise[:, :, [0, 2]] != 0).all()


def test_invalid_train_count_or_physical_gain_is_rejected():
    rates = np.full((3, 30, 3), 9000.)
    with pytest.raises(ValueError, match="native input ceiling"):
        schedule_with_gaussian(rates, 1.2, 4., 345)
    counts = np.full(rates.shape, 12, dtype=np.uint16)
    with pytest.raises(ValueError, match="physical domain"):
        fit_bounded_calibration(counts, rates, [0, 1, 2], [.68] * 3, [0, 1, 2], [11] * 3)
