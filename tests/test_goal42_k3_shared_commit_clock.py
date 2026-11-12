"""Regression checks for the exact gated-dwell clock and mixture certificates."""

import numpy as np

from tools.audit_goal37_k3_readout_bounds import first_crossings
from tools.audit_goal42_k3_shared_commit_clock import G, GROUPS, gate_decisions, solve_capacity


def test_all_clock_gates_match_independent_dwell_scanner():
    rng = np.random.default_rng(27)
    counts = rng.integers(239, 244, size=(3, 90), dtype=np.int64)
    counts[1, 30:39] = 248
    counts[0, 55:64] = 247
    gates = np.arange(counts.shape[1])
    decision, ticks = gate_decisions(counts, gates, dwell=4)
    for gate in gates:
        crosses = first_crossings(counts, gate, 4)
        tick, label = min(((t, c) for c, t in enumerate(crosses) if t >= 0), default=(-1, 4))
        assert (ticks[gate], decision[gate]) == (tick, label)


def test_clock_mixture_respects_original_timeout_cap():
    target = np.repeat(np.array([[.55, .30, .15, 0., 0.]]), G, axis=0)
    baseline = target.copy()
    alternate = target.copy()
    cell = GROUPS.index((.92, 0))
    alternate[cell] = [.40, .35, .15, 0., .10]
    bank = np.stack([baseline, alternate])
    limits = {"max_response_bias": .1, "timeout_fraction": 0.}
    weights, result = solve_capacity(bank, target, limits, focal_only=True)
    np.testing.assert_allclose(weights, [1., 0.], atol=1e-9)
    np.testing.assert_allclose(result["optimum"], .30, atol=1e-9)
    assert result["primal_violation"] < 1e-9

