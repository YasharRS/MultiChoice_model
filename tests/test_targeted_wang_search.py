"""Numerical planner fixtures; none of these arrays are native outcomes."""
from copy import deepcopy
import json

import numpy as np
import pytest

from behavioral.research import targeted_wang_search as search


def metadata(task="3class", **changes):
    row = dict(schema=search.MEASUREMENT_SCHEMA, actual_native_measurement=True,
        native_validated=True, native_controls_eligible=True, synthetic=False, fantasy=False,
        task=task, scope=search.SCOPE, target_sha256="a"*64, protocol_sha256="b"*64,
        geometry_sha256="c"*64, bridge_sha256="d"*64, native_validation_sha256="e"*64,
        neurons=1000*int(task[0]), stimulus_duration_ms=500., threshold_hz=25.,
        repeat_ids=[0], residual_normalization="registered_margins")
    return dict(row, **changes)


def fitted(registry, X, accuracy, dt, **kwargs):
    return search.fit_linear_response(X, dict(accuracy=accuracy, DT=dt),
        [metadata(registry["task"]) for _ in X], registry=registry, **kwargs)


@pytest.mark.parametrize("k,v", [(3, [.1, -.05]), (4, [.1, -.05, .02])])
def test_class_log_gain_preserves_geometric_mean_and_exact_zeros_without_sum_normalization(k, v):
    u = search.class_log_gains(v)
    assert len(u) == k and u.sum() == pytest.approx(0.)
    assert np.exp(u).prod() == pytest.approx(1.)
    W0 = np.arange(3*k, dtype=float).reshape(3, k)
    actual = search.apply_class_log_gains(W0, v)
    np.testing.assert_array_equal(actual, W0@np.diag(np.exp(u)))
    np.testing.assert_array_equal(search.apply_class_log_gains(np.zeros((4, k)), v), 0.)
    assert actual[0, 0] == 0.
    assert not np.allclose(actual.sum(axis=-1), W0.sum(axis=-1))
    # One multiplier per class is shared across image/noise/time axes.
    cube = np.ones((5, 7, k))
    np.testing.assert_allclose(search.apply_class_log_gains(cube, v), cube*np.exp(u))


def test_all_log_gains_including_dependent_class_have_the_declared_limit():
    with pytest.raises(ValueError, match="dependent class"):
        search.class_log_gains([.2, .2])
    with pytest.raises(ValueError):
        search.class_log_gains([.26, -.1, -.1])
    with pytest.raises(ValueError):
        search.class_log_gains([.1])
    with pytest.raises(ValueError):
        search.class_log_gains([.1, -.1], limit=.3)


def test_registry_is_json_safe_physical_and_fixes_global_gain_clean_calibration_and_all_intrinsics_first():
    registry = search.parameter_registry("3class")
    json.dumps(registry, allow_nan=False)
    assert [p["name"] for p in registry["parameters"]] == ["class_log_gain_v1", "class_log_gain_v2"]
    assert registry["fixed_parameters"]["global_gain"] == 1.
    assert all(name in registry["fixed_parameters"] for name in search.PRIMARY)
    assert registry["clean_train_q95_fixed"] and not registry["image_or_noise_normalization"]
    assert "w_minus" in registry["derived_parameters"]
    assert "w_minus" not in registry["fixed_parameters"]
    assert registry["protocol"] == dict(neurons=3000, stimulus_duration_ms=500., threshold_hz=25., scope=search.SCOPE)
    selected = search.physical_parameters(registry, [.3, -.6])
    np.testing.assert_allclose(search.normalized_coordinates(selected, registry), [.3, -.6])
    intrinsic = search.parameter_registry("3class", "intrinsic", center=selected)
    assert [p["name"] for p in intrinsic["parameters"]] == list(search.PRIMARY)
    assert intrinsic["fixed_parameters"]["class_log_gain_v1"] == pytest.approx(.015)
    with pytest.raises(ValueError, match="Unknown, aliased or derived"):
        search.parameter_registry("4class", center={"tauE": 20.})
    with pytest.raises(ValueError, match="frozen"):
        search.normalized_coordinates(dict(selected, global_gain=2.), registry)
    with pytest.raises(ValueError, match="usefulness"):
        search.parameter_registry("3class", "intrinsic", extra_parameters=["tau_nmda_ms"])
    changed = deepcopy(registry)
    changed["parameters"][0]["step"] = .1
    with pytest.raises(ValueError, match="registry changed"):
        search.physical_parameters(changed, [0., 0.])


def test_initial_probes_start_with_neutral_reference_and_reserve_all_measured_or_pending_settings():
    registry = search.parameter_registry("4class")
    first = search.initial_axis_probes(registry)
    assert len(first) == 7
    assert first[0]["kind"] == "neutral_reference" and first[0]["coordinates"] == [0., 0., 0.]
    assert all(point["requires_actual_native_measurement"] for point in first)
    second = search.initial_axis_probes(registry, measured=[first[0]["parameters"]],
                                       pending=[first[1]["parameters"], first[2]["coordinates"]])
    assert len(second) == 4
    assert not {tuple(row["coordinates"]) for row in second} & {tuple(row["coordinates"]) for row in first[:3]}
    assert search.initial_axis_probes(registry, pending=[row["parameters"] for row in first]) == []


def test_signed_residuals_use_registered_margins_and_objective_keeps_endpoint_means_separate():
    result = search.signed_cell_residuals([.6, .8], [.7, .7], [.5, .7], [.6, .6],
                                        accuracy_margin=.1, dt_margin=.2)
    np.testing.assert_allclose(result["accuracy"], [-1., 1.])
    np.testing.assert_allclose(result["DT"], [-.5, .5])
    assert search.residual_objective(result) == pytest.approx(1.)
    assert search.residual_objective(dict(accuracy=[2.], DT=[0., 0., 0.])) == 2.
    with pytest.raises(ValueError):
        search.signed_cell_residuals([.6], [.7], [.5], [.6], accuracy_margin=0., dt_margin=.2)


@pytest.mark.parametrize("change", [dict(synthetic=True), dict(fantasy=True), dict(native_validated=False),
    dict(actual_native_measurement=False), dict(native_controls_eligible=False), dict(neurons=2000),
    dict(stimulus_duration_ms=1000.), dict(threshold_hz=20.), dict(scope="historical_TRAIN"),
    dict(residual_normalization="raw"), dict(native_validation_sha256="pending")])
def test_untrusted_synthetic_fantasy_and_old_2000_1000ms_20hz_measurements_are_rejected(change):
    registry = search.parameter_registry("3class")
    with pytest.raises(ValueError):
        search.fit_linear_response([[0., 0.]], dict(accuracy=[[1.]], DT=[[1.]]),
                                   [metadata(**change)], registry=registry)


@pytest.mark.parametrize("field", ["target_sha256", "protocol_sha256", "geometry_sha256", "bridge_sha256", "repeat_ids"])
def test_mixed_target_protocol_geometry_bridge_and_repeat_records_cannot_identify_a_jacobian(field):
    registry = search.parameter_registry("3class")
    rows = [metadata() for _ in range(3)]
    rows[2][field] = [0, 1, 2] if field == "repeat_ids" else "f"*64
    with pytest.raises(ValueError, match="Mixed target"):
        search.fit_linear_response([[0., 0.], [1., 0.], [0., 1.]],
            dict(accuracy=[[1.], [2.], [3.]], DT=[[1.], [2.], [3.]]), rows, registry=registry)


def test_confounded_archive_returns_rank_diagnostics_and_new_independent_probe_without_an_inverse():
    registry = search.parameter_registry("3class")
    X = np.array([[0., 0.], [1., 1.], [2., 2.]])
    result = fitted(registry, X, [[1.], [2.], [3.]], [[1.], [3.], [5.]])
    assert result["status"] == "needs_independent_probe" and result["rank"] == 1
    assert result["condition_number"] is None and result["coefficients"] is None
    probe = result["suggested_probe"]
    assert probe["requires_actual_native_measurement"]
    assert np.linalg.matrix_rank(np.vstack([X, probe["coordinates"]])) == 2
    guarded = fitted(registry, X, [[1.], [2.], [3.]], [[1.], [3.], [5.]], pending=[probe["parameters"]])
    assert guarded["suggested_probe"]["coordinates"] != probe["coordinates"]
    withheld = search.propose_local_step(registry, result)
    assert withheld["status"] == "needs_independent_probe" and withheld["proposal"] is None
    json.dumps(result, allow_nan=False)


def test_full_raw_rank_but_collinear_perturbations_remains_unidentified_after_anchor_centering():
    registry = search.parameter_registry("3class")
    # A nonzero affine origin can give X rank two while dX identifies only one direction.
    X = np.array([[1., 0.], [1., 1.], [1., 2.]])
    assert np.linalg.matrix_rank(X) == 2
    result = fitted(registry, X, [[1.], [2.], [3.]], [[1.], [3.], [5.]])
    assert result["rank"] == 1 and result["coefficients"] is None


def test_ill_conditioned_full_rank_design_requires_a_measured_weak_direction_probe():
    registry = search.parameter_registry("3class")
    X = [[0., 0.], [1., 0.], [1., 1e-7]]
    result = fitted(registry, X, [[1.], [2.], [2.]], [[1.], [2.], [2.]], condition_limit=1e5)
    assert result["rank"] == 2 and result["reason"] == "ill_conditioned"
    assert result["condition_number"] > 1e5 and result["coefficients"] is None
    assert abs(result["suggested_probe"]["coordinates"][1]) > .5


def test_known_linear_signed_residuals_produce_exact_optimum_with_separate_unchanged_J():
    registry = search.parameter_registry("3class")
    X = np.array([[0., 0.], [1., 0.], [0., 1.]])
    Y = X-np.array([.2, -.4])
    result = fitted(registry, X, Y, Y)
    assert result["rank"] == 2 and result["status"] == "identified_linear_response"
    np.testing.assert_allclose(result["coefficients"]["accuracy"], np.eye(2))
    proposed = search.propose_local_step(registry, result, l1_penalty=.01)
    np.testing.assert_allclose(proposed["proposal"]["coordinates"], [.2, -.4], atol=1e-9)
    assert proposed["predicted_J"] == pytest.approx(0., abs=1e-12)
    assert proposed["penalized_planning_objective"] == pytest.approx(.006)
    assert proposed["anchor_J"] == pytest.approx(.3)
    assert proposed["actual_objective_changed"] is False and proposed["predictions_are_not_results"]
    assert proposed["proposal"]["requires_actual_native_measurement"]
    json.dumps(proposed, allow_nan=False)


def test_lp_minimizes_max_of_endpoint_means_rather_than_pooled_absolute_residuals():
    registry = search.parameter_registry("3class")
    X = np.array([[0., 0.], [1., 0.], [0., 1.]])
    accuracy = (2.-X[:, 0])[:, None]
    dt = np.column_stack([3.+X[:, 0], X[:, 1], -X[:, 1]])
    result = fitted(registry, X, accuracy, dt)
    proposal = search.propose_local_step(registry, result, l1_penalty=.01)
    np.testing.assert_allclose(proposal["proposal"]["coordinates"], [.75, 0.], atol=1e-9)
    assert proposal["predicted_J"] == pytest.approx(1.25)
    assert proposal["penalized_planning_objective"] == pytest.approx(1.2575)


def test_trust_region_and_dependent_class_bounds_are_part_of_the_lp():
    registry = search.parameter_registry("3class", center=dict(class_log_gain_v1=.1, class_log_gain_v2=.1))
    X = np.array([[0., 0.], [-1., 0.], [0., -1.]])
    Y = 2.-X
    result = fitted(registry, X, Y, Y)
    proposed = search.propose_local_step(registry, result, trust_radius=3.)
    # Endpoint means admit multiple equally good allocations between classes.
    assert sum(proposed["proposal"]["coordinates"]) == pytest.approx(1.)
    assert min(proposed["proposal"]["coordinates"]) >= -1e-9
    assert proposed["predicted_J"] == pytest.approx(1.5)
    gains = search.class_log_gains([proposed["proposal"]["parameters"][name]
                                   for name in registry["relative_class_log_gain"]["names"]])
    assert gains[-1] == pytest.approx(-.25)
    limited = search.propose_local_step(registry, result, trust_radius=.2)
    np.testing.assert_allclose(limited["proposal"]["normalized_step"], [.2, .2], atol=1e-9)
    assert limited["predicted_J"] == pytest.approx(1.8)


def test_physical_bounds_cap_the_step_and_measured_or_pending_optima_are_withheld():
    registry = search.parameter_registry("3class", "intrinsic", center={"w_plus": 1.89})
    X = np.vstack([np.zeros(4), -np.eye(4)])
    Y = 4.-X
    result = fitted(registry, X, Y, Y)
    proposed = search.propose_local_step(registry, result, trust_radius=1.)
    assert proposed["proposal"]["parameters"]["w_plus"] == pytest.approx(1.9)
    assert max(np.abs(proposed["proposal"]["normalized_step"])) <= 1.+1e-9
    occupied = search.propose_local_step(registry, result, trust_radius=1.,
        pending=[proposed["proposal"]["parameters"]])
    assert occupied["proposal"] is None and occupied["status"] == "optimum_already_measured_or_pending"
    bridge = search.parameter_registry("3class")
    measured = fitted(bridge, [[0., 0.], [1., 0.], [0., 1.]], [[-1.], [0.], [-1.]], [[-1.], [0.], [-1.]])
    assert search.propose_local_step(bridge, measured)["proposal"] is None


def expansion_record():
    reg = search.parameter_registry("3class", "intrinsic")
    base = search.physical_parameters(reg, np.zeros(4))
    point = dict(base, tau_nmda_ms=110.)
    R3 = metadata(repeat_ids=[0, 1, 2])
    # All four measured primary response directions span the first four outputs.
    return dict(parameter="tau_nmda_ms", metadata=deepcopy(R3), baseline_metadata=deepcopy(R3),
        primary_probe_metadata=[deepcopy(R3) for _ in search.PRIMARY],
        reference_parameters=base, parameters=point, paired_J_improvement=[-.1, -.08, -.09],
        promising_native_R3=True, signed_residual_delta=dict(accuracy=[0., 0., 0.], DT=[0., 1., 1.]),
        primary_response_basis=np.eye(6)[:4].tolist(), primary_probe_parameters=list(search.PRIMARY))


def test_expanded_parameter_needs_actual_promising_R3_and_useful_independent_response():
    record = expansion_record()
    gate = search.expansion_usefulness_gate(record)
    assert gate["eligible"] and gate["independent_fraction"] == pytest.approx(1.)
    reg = search.parameter_registry("3class", "intrinsic", extra_parameters=["tau_nmda_ms"],
                                    expansion_evidence={"tau_nmda_ms": record})
    assert [p["name"] for p in reg["parameters"]] == [*search.PRIMARY, "tau_nmda_ms"]
    assert "w_minus" not in [p["name"] for p in reg["parameters"]]
    for change in ("synthetic", "fantasy", "R1", "not_promising", "mixed_target", "confounded", "negligible", "coupled"):
        bad = deepcopy(record)
        if change in ("synthetic", "fantasy"):
            bad["metadata"][change] = True
        elif change == "R1":
            bad["metadata"]["repeat_ids"] = [0]
        elif change == "not_promising":
            bad["paired_J_improvement"] = [-.1, .01, -.1]
        elif change == "mixed_target":
            bad["primary_probe_metadata"][0]["target_sha256"] = "f"*64
        elif change == "confounded":
            bad["signed_residual_delta"] = dict(accuracy=[1., 0., 0.], DT=[0., 0., 0.])
        elif change == "negligible":
            bad["signed_residual_delta"] = dict(accuracy=[0., 0., 0.], DT=[0., 1e-6, 1e-6])
        elif change == "coupled":
            bad["parameters"]["w_plus"] += .05
        assert not search.expansion_usefulness_gate(bad)["eligible"], change
        with pytest.raises(ValueError, match="independent, promising native R3"):
            search.parameter_registry("3class", "intrinsic", extra_parameters=["tau_nmda_ms"],
                                      expansion_evidence={"tau_nmda_ms": bad})
