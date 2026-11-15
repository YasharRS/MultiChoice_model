"""Absolute Wang circuit contracts and native-only eight-dimensional search."""

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from behavioral.research import selective_wang_intrinsic as intrinsic


def test_absolute_circuit_matches_protocol_and_requires_all_fields():
    registration = Path(__file__).resolve().parents[1] / "research/JOINT_WANG_10D_FITTING_SCOPE_20261104_v30.json"
    definition = json.loads(registration.read_text(encoding="utf8"))["parameter_definition"]
    np.testing.assert_array_equal(intrinsic.BOUNDS, [definition[name]["bounds"] for name in intrinsic.NAMES])
    for edge in (0., .5, 1.):
        values = intrinsic.circuit([edge] * 8)
        assert intrinsic.validate_circuit(values).to_dict() == values
        assert len(values) == 14
        assert values["selective_recurrence_scale"] == values["sensory_event_scale"] == 1.
        assert values["ampa_decay_ms"] == 2.
    values = intrinsic.circuit([.4] * 8)
    for removed in ("w_plus", "ampa_decay_ms", "w_minus"):
        with pytest.raises(ValueError, match="complete"):
            intrinsic.validate_circuit({k: v for k, v in values.items() if k != removed})
    with pytest.raises(ValueError, match="derived"):
        intrinsic.validate_circuit(dict(values, w_minus=.99))
    with pytest.raises(ValueError, match="absolute envelope"):
        intrinsic.validate_circuit(dict(values, tau_nmda_ms=79.))


@pytest.mark.parametrize("task,k", [("3class", 3), ("4class", 4)])
def test_synthetic_schedule_is_replayable_and_keeps_row_order(task, k):
    rates, circuit = intrinsic.qualification_schedule(task)
    assert rates.shape == (180 * k, 30, k)
    assert rates.dtype == np.float64
    assert np.all(rates > 0)
    np.testing.assert_array_equal(rates[:, 0].argmax(axis=1), np.arange(180 * k) % k)
    np.testing.assert_array_equal(rates[:k + 1], intrinsic.qualification_schedule(task, k + 1)[0])
    assert circuit == intrinsic.circuit([.5] * 8)


def _controls(k):
    controls = [dict(control="background", choice=-1, tie=False, timeout=True) for _ in range(2)]
    controls.extend(dict(control="equal", choice=-1, tie=True, timeout=False) for _ in range(18 - 4 * k))
    controls.extend(dict(control="preferred", preferred=label, choice=label, tie=False, timeout=False)
                    for label in range(k) for _ in range(4))
    return {"controls": [dict(arm="candidate", outcomes=controls)]}


@pytest.mark.parametrize("k", [3, 4])
def test_nominal_control_guard_has_no_historical_comparator(k):
    passing = _controls(k)
    assert intrinsic.control_eligibility(passing, "candidate", k)
    assert not intrinsic.control_eligibility(passing, "reference", k)
    missing = deepcopy(passing)
    missing["controls"][0]["outcomes"].pop()
    assert not intrinsic.control_eligibility(missing, "candidate", k)
    false_choice = deepcopy(passing)
    false_choice["controls"][0]["outcomes"][0].update(choice=0, timeout=False)
    assert not intrinsic.control_eligibility(false_choice, "candidate", k)
    weak_class = deepcopy(passing)
    for outcome in weak_class["controls"][0]["outcomes"][-4:]:
        outcome["choice"] = 0
    assert not intrinsic.control_eligibility(weak_class, "candidate", k)


def _observations(seed):
    return [
        dict(key=intrinsic.digest(unit), unit=unit, status="measured", method="Sobol", measurement={
            "objective": sum((x - .45) ** 2 for x in unit),
            "guards": {name: unit[i] - .9 for i, name in enumerate(intrinsic.GUARDS)},
        })
        for unit in intrinsic.sobol(seed)
    ]


def test_32_initial_points_and_full_rank_threshold():
    design = intrinsic.sobol(2026)
    assert np.asarray(design).shape == (32, 8)
    assert len({tuple(unit) for unit in design}) == 32
    assert all(unit != [.5] * 8 for unit in design)
    assert design == intrinsic.sobol(2026)
    rows = _observations(2026)
    assert not intrinsic.identifiable(rows[:intrinsic.MIN_OBSERVATIONS - 1])
    assert intrinsic.identifiable(rows)
    assert not intrinsic.identifiable([dict(row, unit=[*row["unit"][:7], .5]) for row in rows])
    assert not intrinsic.identifiable([dict(row, status="native_control_infeasible") for row in rows])
    assert intrinsic.ask(rows[:7], 2026, 24) == ([], None)


def test_real_ax_accepts_absolute_guards_and_persists_8d_proposals():
    pytest.importorskip("ax")
    pytest.importorskip("torch")
    seed = 2026
    rows = _observations(seed)
    proposed, state = intrinsic.ask(rows, seed, 1)
    assert len(proposed) == 1
    assert len(proposed[0]["unit"]) == 8
    assert len(state["terminal"]) == 32
    state = json.loads(json.dumps(state, allow_nan=False))
    rows.extend(proposed)
    used = [dict(key=intrinsic.digest(unit), unit=unit, method=intrinsic.BAYES_METHOD)
            for unit in intrinsic.sobol(3245)[:23]]
    assert intrinsic.ask(rows + used, seed, 24, state) == ([], state)
