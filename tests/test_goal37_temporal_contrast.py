import numpy as np
import pytest

from behavioral.research.temporal_contrast import transform, parameters
from bridge.schedule import construct_schedule


def test_identity_zero_causality_and_temporal_total():
    rng = np.random.default_rng(17)
    evidence = rng.uniform(0, 4, (20, 30, 3))
    np.testing.assert_array_equal(transform(evidence, 1.0), evidence)
    np.testing.assert_array_equal(transform(np.zeros_like(evidence), 0.5), 0)
    result = transform(evidence, 0.5)
    np.testing.assert_allclose(result.sum(axis=-1), evidence.sum(axis=-1), rtol=1e-13, atol=1e-13)
    np.testing.assert_array_equal(result[:, 9:], evidence[:, 9:])
    future = evidence.copy()
    future[:, 10:] *= 20
    np.testing.assert_array_equal(transform(future, 0.5)[:, :10], result[:, :10])
    for slot in range(20):
        mixed = evidence.copy()
        mixed[slot] *= 3
        indices = [i for i in range(20) if i != slot]
        np.testing.assert_array_equal(transform(mixed, 0.5)[indices], result[indices])


def test_elapsed_300ms_is_exactly_first_nine_bins():
    e = np.ones((20, 30, 3))
    e[:, :, 0] = 4
    before = construct_schedule(e, 25, offset_ms=1050)
    after = construct_schedule(transform(e, 0.5), 25, offset_ms=1050)
    np.testing.assert_array_equal(after[:500], before[:500])
    assert np.all(after[500:3500, :, 0] < before[500:3500, :, 0])
    np.testing.assert_array_equal(after[3500:], before[3500:])
    np.testing.assert_allclose(after.sum(axis=-1), before.sum(axis=-1), atol=1e-12)


@pytest.mark.parametrize("value", [True, 0.0, 0.3, 2.0, float("nan")])
def test_only_two_preregistered_arms(value):
    with pytest.raises(ValueError):
        parameters(dict(early_multiplier=value))


def test_executor_and_collector_change_only_declared_hooks():
    from pathlib import Path
    from tools.goal37_temporal_source import verify
    assert verify(Path(__file__).resolve().parents[1])


def test_registration_rejects_stale_builder_before_staging():
    from pathlib import Path
    from tools.build_goal37_temporal_contrast import checked_registration
    path = Path(__file__).resolve().parents[1] / "research/GOAL37_TEMPORAL_CONTRAST_20261111.json"
    with pytest.raises(ValueError, match="Registered Goal37 source bytes changed"):
        checked_registration(path)
