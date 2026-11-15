"""Check batched pool-selection scores against independent scalar fits."""

import numpy as np
import pytest

from behavioral.research.selective_conv3_pools import (
    MAX_SENSITIVITY,
    _BatchedProxy,
    _improve,
    _proxy,
    scoring_device,
)


def _batch_inputs():
    random = np.random.default_rng(123)
    weights = random.random(23)
    weights /= weights.sum()
    labels = np.arange(23) % 4
    target = np.eye(4)[labels] * .7 + .3 / 4
    totals = random.integers(1, 6, size=(10, 23, 4))
    totals[:5, np.arange(23), labels] += random.integers(4, 12, size=(5, 23))
    totals[5, np.arange(23), labels] = 1
    return totals, weights, target


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_batched_proxy_matches_scalar_solver_for_both_boundaries_and_interior(device):
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    totals, weights, target = _batch_inputs()
    perfect = np.eye(4)[np.arange(len(weights)) % 4]
    expected = np.array([_proxy(proposal, weights, target) for proposal in totals])
    perfect_totals = 10 * perfect
    exact_max = _proxy(perfect_totals, weights, perfect)
    assert exact_max[1] == MAX_SENSITIVITY
    assert (expected[:, 1] == 0).any()
    assert ((expected[:, 1] > 0) & (expected[:, 1] < MAX_SENSITIVITY)).any()
    fitted = _BatchedProxy(weights, target, device)(totals)
    np.testing.assert_allclose(fitted[:, 0], expected[:, 0], atol=1e-12, rtol=0.)
    np.testing.assert_allclose(fitted[:, 1], expected[:, 1], atol=1e-7, rtol=0.)
    np.testing.assert_allclose(_BatchedProxy(weights, perfect, device)(perfect_totals[None])[0],
                               exact_max, atol=1e-12, rtol=0.)


def test_batched_and_scalar_choose_the_same_physical_moves():
    pytest.importorskip("torch")
    _, weights, target = _batch_inputs()
    random = np.random.default_rng(234)
    shortlist = [list(range(25 * c, 25 * (c + 1))) for c in range(4)]
    labels = np.arange(len(weights)) % 4
    fire = {neuron: (random.random(len(weights)) < np.where(labels == c, .75, .3)).astype(np.int16)
            for c, pool in enumerate(shortlist) for neuron in pool}
    # Equal activity introduces exact ties at the shortlist boundary.
    for pool in shortlist:
        for neuron in pool[13:]:
            fire[neuron] = fire[pool[12]].copy()
    start = tuple(tuple(pool[:12]) for pool in shortlist)
    expected = _improve(start, shortlist, fire, weights, target)
    assert _improve(start, shortlist, fire, weights, target,
                    _BatchedProxy(weights, target, "cpu")) == expected


def test_auto_falls_back_to_cpu_where_cuda_is_unavailable(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert scoring_device("auto") == scoring_device("cpu") == "cpu"
    with pytest.raises(RuntimeError, match="CUDA was requested"):
        scoring_device("cuda")
