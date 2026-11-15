"""Fold-local rate calibration and bounded pre-Poisson Gaussian noise."""

from dataclasses import dataclass

import numpy as np
from scipy.special import erf, erfinv

from .selective_conv3_pools import MAX_RATE_HZ, PoolCalibration, _training_cells, _validated_counts
from .selective_wang_search import BOUNDS
from .sensory_variability import TRUNCATION_LIMIT


MAX_GAIN = float(BOUNDS[0, 1])
GAUSSIAN_STREAM = 0x47415553


@dataclass(frozen=True)
class BoundedCalibration(PoolCalibration):
    """The original reference mean and the common achievable mean, in Hz."""

    target_total_hz: float
    normalization_capacities_hz: tuple[float, ...]
    raw_capacity_hz: float
    pool_sizes: tuple[int, ...]
    max_gain: float


def _nearest_equal(capacities, total):
    """Allocate the total as equally as the pool capacities allow."""
    ordered = np.sort(capacities)
    remaining = total
    for index, capacity in enumerate(ordered):
        level = remaining / (len(ordered) - index)
        if level <= capacity:
            return np.minimum(capacities, level)
        remaining -= capacity
    return capacities.copy()


def fit_bounded_calibration(counts, baseline, labels, noise, train, sizes):
    """Match both arms on TRAIN within the theoretical per-bin rate ceiling."""
    counts = _validated_counts(counts)
    baseline = np.asarray(baseline, dtype=np.float64)
    sizes = np.asarray(sizes)
    k = counts.shape[2]
    if (baseline.shape != counts.shape or sizes.shape != (k,)
            or not np.issubdtype(sizes.dtype, np.integer) or (sizes <= 0).any()):
        raise ValueError("Expected aligned baseline rates and one positive integer size per pool")
    train, _, weights = _training_cells(labels, noise, train, len(counts), k)
    reference = baseline[train]
    train_counts = counts[train]
    if (not np.isfinite(reference).all() or (reference < 0).any()
            or (reference > MAX_RATE_HZ).any() or (train_counts > sizes).any()):
        raise ValueError("Train baseline Hz or train counts exceed their physical domain")
    means = weights @ train_counts.mean(axis=1)
    reference_total = float(np.sum(weights @ reference.mean(axis=1)))
    if reference_total <= 0 or (means <= 0).any():
        raise ValueError("Reference total and every selected pool's TRAIN mean count must be positive")

    # One first spike per neuron means no bin can contain more than the
    # entire pool. Round the cap down to preserve the native strict ceiling.
    gain_reserved_limit = np.nextafter(MAX_RATE_HZ / MAX_GAIN, 0.)
    factor_limits = np.nextafter(gain_reserved_limit / sizes, 0.)
    capacities = means * factor_limits
    common_limit = float(factor_limits.min())
    raw_capacity = common_limit * float(means.sum())
    target = min(reference_total, raw_capacity, float(capacities.sum()))
    normalized = np.minimum(_nearest_equal(capacities, target) / means, factor_limits)
    raw = min(target / float(means.sum()), common_limit)
    return BoundedCalibration(
        mean_counts=tuple(means.tolist()),
        reference_total_hz=reference_total,
        normalized_factors=tuple(normalized.tolist()),
        raw_factor=raw,
        target_total_hz=target,
        normalization_capacities_hz=tuple(capacities.tolist()),
        raw_capacity_hz=raw_capacity,
        pool_sizes=tuple(map(int, sizes)),
        max_gain=MAX_GAIN,
    )


def schedule_with_gaussian(rates, gain, sigma_hz, seed):
    """Scale rates, then sample symmetric truncated Gaussian noise in Hz.

    Calling this with the same seed and shape pairs all uniform draws across
    arms, regardless of their silent cells or noise amplitude. The conditional
    mean of each perturbed rate is its gain-scaled input rate.
    """
    rates = np.asarray(rates, dtype=np.float64)
    if (rates.ndim != 3 or not len(rates) or rates.shape[1] != 30 or rates.shape[2] not in (3, 4)
            or not np.isfinite(rates).all() or (rates < 0).any()
            or not np.isfinite(gain) or gain <= 0 or not np.isfinite(sigma_hz) or sigma_hz < 0
            or isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or seed < 0):
        raise ValueError("Expected finite physical rates, positive gain, nonnegative sigma and integer seed")
    output = rates * gain
    if not np.isfinite(output).all() or (output > MAX_RATE_HZ).any():
        raise ValueError("Gain-scaled rates exceed the native input ceiling")
    if sigma_hz == 0:
        return np.ascontiguousarray(output)

    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(seed), GAUSSIAN_STREAM])))
    uniform = 2. * rng.random(output.shape) - 1. + 2. ** -53
    headroom = np.minimum(output, MAX_RATE_HZ - output)
    limit = np.minimum(headroom / sigma_hz, TRUNCATION_LIMIT)
    root_two = np.sqrt(2.)
    # Symmetric erf-space avoids CDF cancellation near an almost silent bin.
    offset = (root_two * erfinv(uniform * erf(limit / root_two))) * sigma_hz
    result = output + offset
    if not np.isfinite(result).all() or ((result < 0) | (result > MAX_RATE_HZ)).any():
        raise ValueError("Truncated Gaussian produced rates outside the native input domain")
    return np.ascontiguousarray(result)
