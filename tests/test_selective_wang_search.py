"""Tests for the bounded three-dimensional native search contract."""

from copy import deepcopy
import json

import numpy as np
import pytest

from behavioral.research import selective_wang_search as search


def _rows(seed):
    rows = []
    for unit in search.sobol(seed):
        objective = sum((point - .3) ** 2 for point in unit)
        guards = dict.fromkeys(search.GUARDS, -.1)
        guards["dEasyMAE"] = .03 if unit[0] > .5 else -.1
        measurement = dict(objective=objective, guards=guards)
        rows.append(dict(key=search.digest(unit), unit=unit, status="measured",
                         method="Sobol", measurement=measurement))
    return rows


def test_native_search_has_ten_reproducible_three_dimensional_points():
    design = search.sobol(518)
    assert np.asarray(design).shape == (10, 3)
    assert len({tuple(unit) for unit in design}) == 10
    assert design == search.sobol(518)
    assert design != search.sobol(519)
    assert search.parameters([0, 0, 0]) == dict(gain=.8, recurrence=.99, inhibition=.98)
    assert search.parameters([1, 1, 1]) == dict(gain=1.2, recurrence=1.01, inhibition=1.02)
    with pytest.raises(ValueError, match="three coordinates"):
        search.parameters([.5] * 4)


def test_ax_requires_eight_distinct_native_scores_with_three_dimensional_coverage():
    rows = _rows(518)
    assert search.identifiable(rows[:8])
    assert search.ask(rows[:7], 518, 6) == ([], None)
    pending = [dict(row, status="pending") for row in rows[:8]]
    assert not search.identifiable(pending)
    assert not search.identifiable(rows[:7] + [rows[0]])
    assert not search.identifiable([dict(row, unit=[*row["unit"][:2], .5]) for row in rows])


def test_winner_must_pass_every_guard_and_have_a_complete_score():
    feasible = dict(objective=.8, guards=dict.fromkeys(search.GUARDS, -.01))
    violates = deepcopy(feasible)
    violates["objective"] = .1
    violates["guards"]["dFocal"] = .01
    missing = dict(objective=.01, guards={"dJSD": 0})
    assert search.objective_key(feasible) == (False, .8)
    assert min((missing, violates, feasible), key=search.objective_key) == feasible
    assert search.objective_key(None) == (True, float("inf"))


def test_real_ax_preserves_native_observations_and_resumes_at_most_six_proposals():
    pytest.importorskip("ax")
    pytest.importorskip("torch")
    rows = _rows(518)
    original = deepcopy(rows)
    first, state = search.ask(rows, 518, 1)
    assert rows == original
    assert len(first) == 1
    assert first[0]["key"] not in {row["key"] for row in rows}
    assert first[0]["method"] == search.BAYES_METHOD
    assert len(state["terminal"]) == 10
    state = json.loads(json.dumps(state, allow_nan=False))
    rows.extend(first)

    remaining, resumed = search.ask(rows, 518, 1, state)
    assert len(remaining) == 1
    assert remaining[0]["key"] != first[0]["key"]
    assert set(resumed["proposed"]) == {first[0]["key"], remaining[0]["key"]}
    assert len(state["proposed"]) == 1
    assert len(resumed["terminal"]) == 10
    rows.extend(remaining)
    # The cap includes proposals already persisted in the caller's ledger.
    quota_rows = [dict(key=search.digest(unit), unit=unit, method=search.BAYES_METHOD)
                  for unit in search.sobol(44)[:4]]
    assert search.ask(rows + quota_rows, 518, 6, resumed) == ([], resumed)
