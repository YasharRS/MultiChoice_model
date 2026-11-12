"""Check that shared feasibility separates relaxed ties from strict winners."""

import numpy as np

from tools import audit_goal42_shared_temporal_weights as audit


def test_shared_weights_conflicting_directions_cannot_use_relaxed_ties_as_wins():
    rates = np.array([
        [[2., 0., 0.], [2., 0., 0.]],
        [[0., 2., 0.], [2., 0., 0.]],
        [[2., 0., 0.], [0., 2., 0.]],
    ])
    targets = {(0, 1): np.array([1]), (2, 1): np.array([2])}
    data = dict(rates=rates, baseline=np.array([.5, .5]), labels=np.array([0, 0, 2]),
                noise=np.array([.68, .92, .92]), top=np.array([0, 1, 1]),
                easy_total=1, protected=np.array([0]), all_easy_unique=np.array([0]),
                duration_ms=np.array([50., 50.]), easy_differences=np.array([[2., 2.], [2., 2.]]),
                easy_margin=np.array([1e-5, 1e-5]), targets=targets, eligible=targets, classes=3)
    baseline = audit.replay(data, data["baseline"])
    assert baseline["effective_duration_ms"] == 100.
    assert baseline["total_focal_wins"] == 0 and baseline["all_protected_easy_unique_leaders_preserved"]
    result = audit.capacity(data, {key: 1 for key in targets})
    assert result["total_upper"] == 2 and result["best_independently_verified"]["total_focal_wins"] == 1
    assert result["simultaneous_verdict"] == "optimistic_upper_only_unresolved"
    assert result["simultaneous_witness"] is None
