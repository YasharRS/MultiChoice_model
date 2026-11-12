from types import SimpleNamespace

import numpy as np
import pytest

from tools import audit_goal42_k3_symmetric_pair_capacity as capacity


def empty_guards():
    return np.empty((0, 2, 3)), np.empty((0, 2))


def test_same_pair_mixer_cannot_create_dog_and_keep_easy_cow_in_fixture():
    focal = capacity.rank_constraints([[1., 0., 0.]], [1])
    easy = capacity.rank_constraints([[1., 0., .9]], [0])
    unguarded = capacity.solve(focal, empty_guards(), .5)
    guarded = capacity.solve(focal, easy, .5)
    assert unguarded["maximum_dog_among_maximizers"] == 1
    assert guarded["maximum_dog_among_maximizers"] == 0
    proof = capacity.guarded_pair_certificate(focal, easy, .5)
    assert proof["guarded_capacity_upper"] == 0
    assert proof["lp_status_counts"] == {"feasible": 0, "infeasible": 1}


def test_rank_coefficients_equal_direct_symmetric_dose_differences():
    dose = np.array([[.5, 1., .7], [.5, .4, .3]])
    a, b = capacity.rank_constraints(dose, [1, 2])
    x = np.array([.03, .07, .1])
    matrix = np.array([[.9, .03, .07], [.03, .87, .1], [.07, .1, .83]])
    transformed = (dose/dose.max(1, keepdims=True)) @ matrix
    np.testing.assert_allclose(a@x+b, np.stack((
        transformed[0, 1] - transformed[0, [0, 2]],
        transformed[1, 2] - transformed[1, [0, 1]],
    )), atol=1.e-12, rtol=0.)


def test_rejects_incomplete_or_unclosed_integer_search(monkeypatch):
    focus = capacity.rank_constraints([[1., 0., 0.]], [1])
    monkeypatch.setattr(capacity, "milp", lambda *args, **kwargs: SimpleNamespace(status=1))
    with pytest.raises(ValueError, match="closed integer"):
        capacity.solve(focus, empty_guards(), .5)
    monkeypatch.setattr(capacity, "milp", lambda *args, **kwargs:
                        SimpleNamespace(status=0, success=True, mip_gap=.1))
    with pytest.raises(ValueError, match="closed integer"):
        capacity.solve(focus, empty_guards(), .5)
