"""Analytic/numerical GP tests. Every behavioral array here is a fabricated fixture."""
from copy import deepcopy
import json

import numpy as np
import pytest

from behavioral.research import filtered_wang_bayesian as bayes
from behavioral.research import targeted_wang_search as local
from test_targeted_wang_search import metadata


def observations(points=None):
    if points is None:
        points = [[0., 0.], [1., 0.], [0., 1.], [-1., 0.], [0., -1.]]
    result = []
    for point in points:
        reference = point == [0., 0.]
        cells = [15./14.*(point[0]-.6)]*7+[15./14.*(point[1]+.3)]*7+[0.]
        residuals = dict(accuracy=cells, DT=cells)
        result.append(dict(schema=bayes.OBSERVATION_SCHEMA, coordinates=point, metadata=metadata(),
            residuals=residuals, J=local.residual_objective(residuals),
            guard_deltas=dict.fromkeys(bayes.GUARDS, 0. if reference else -.02),
            is_reference=reference, class_response_bias=[-.2, .05, .15], cell_order="noise_then_class"))
    fix_accuracy(result)
    return result


def fix_accuracy(rows):
    for row in rows:
        row["accuracy_margin"] = .1
        row["accuracy_mae"] = .1*float(np.mean(np.abs(row["residuals"]["accuracy"])))
    reference = next(row["accuracy_mae"] for row in rows if row["is_reference"])
    for row in rows:
        row["reference_accuracy_mae"] = reference
        row["guard_deltas"]["accuracy_mae"] = row["accuracy_mae"]-reference


def pending(point, identity=None):
    identity = local.validate_measurement_metadata(metadata()) if identity is None else identity
    return dict(schema=bayes.PENDING_SCHEMA, status="pending_native_measurement", identity=identity, coordinates=point)


def r3_noise(row):
    per_repeat = []
    for repeat in range(3):
        value = row["J"]+repeat
        residuals = deepcopy(row["residuals"]) if repeat == 0 else {
            name: [value]*len(values) for name, values in row["residuals"].items()}
        actual_accuracy = row["accuracy_margin"]*float(np.mean(np.abs(residuals["accuracy"])))
        reference_accuracy = actual_accuracy if row["is_reference"] else row["reference_accuracy_mae"]
        guards = deepcopy(row["guard_deltas"])
        guards["accuracy_mae"] = actual_accuracy-reference_accuracy
        per_repeat.append(dict(repeat=repeat, residuals=residuals, J=value, guard_deltas=guards,
            accuracy_margin=row["accuracy_margin"], accuracy_mae=actual_accuracy,
            reference_accuracy_mae=reference_accuracy))
    return dict(schema=bayes.NOISE_SCHEMA, coordinates=row["coordinates"],
                metadata=metadata(repeat_ids=[0, 1, 2]), per_repeat=per_repeat)


def test_exact_gaussian_posterior_matches_an_analytic_independent_two_output_problem():
    X = np.array([[0.], [1.]])
    Y = np.array([[1., .1], [3., .3]])
    noise = np.array([[.04, .01], [.04, .01]])
    # Vanishing cross-kernel yields two independent scalar Gaussian updates.
    query = np.array([[0.], [1.], [.5]])
    mean, covariance, condition = bayes._posterior(X, Y, noise, query, length_scale=.001)
    np.testing.assert_allclose(mean[:2, 0], [(1.+2.*.02)/1.02, (3.+2.*.02)/1.02], atol=1e-10)
    np.testing.assert_allclose(np.diag(covariance[0])[:2], [.04/1.02]*2, atol=1e-10)
    assert mean[2, 0] == pytest.approx(2.) and covariance[0, 2, 2] == pytest.approx(2.)
    np.testing.assert_allclose(mean[:2, 1], [(.1+.2*.5)/1.5, (.3+.2*.5)/1.5], atol=1e-10)
    assert all(number >= 1. for number in condition)
    for matrix in covariance:
        assert np.linalg.eigvalsh(matrix).min() >= -1e-10
    changed = noise.copy()
    changed[:, 0] *= 10
    changed_mean, changed_cov, _ = bayes._posterior(X, Y, changed, query, length_scale=.001)
    np.testing.assert_allclose(changed_mean[:, 1], mean[:, 1])
    np.testing.assert_allclose(changed_cov[1], covariance[1])
    assert changed_cov[0, 0, 0] > covariance[0, 0, 0]


def test_posterior_is_invariant_to_training_order_and_has_valid_psd_covariance():
    X = np.array([[0., 0.], [1., 0.], [0., 1.]])
    Y = np.array([[2., -.1], [1., -.2], [3., .05]])
    noise = np.array([[.02, .001], [.04, .002], [.01, .003]])
    query = np.array([[.2, .3], [.4, -.1], [0., 0.]])
    original = bayes._posterior(X, Y, noise, query, 1.)
    order = [2, 0, 1]
    reordered = bayes._posterior(X[order], Y[order], noise[order], query, 1.)
    np.testing.assert_allclose(original[0], reordered[0], atol=1e-12)
    np.testing.assert_allclose(original[1], reordered[1], atol=1e-12)
    for matrix in original[1]:
        assert np.linalg.eigvalsh(matrix).min() >= -1e-10


def test_observed_d_plus_one_is_not_a_bayesian_phase_or_a_phantom_zero_observation(monkeypatch):
    registry = local.parameter_registry("3class")
    rows = observations([[0., 0.], [1., 0.], [0., 1.]])
    monkeypatch.setattr(bayes, "_posterior", lambda *args, **kwargs: pytest.fail("Insufficient history must not fit a GP"))
    result = bayes.propose(registry, rows)
    assert result["status"] == "insufficient_actual_measurements_for_Bayesian_step"
    assert result["actual_training_observations"] == 3 and result["required_unique_observations"] == 4
    assert result["actual_reference_J"] == pytest.approx(.45)
    assert 0. not in result["actual_observed_J"] and result["proposal"] is None
    assert result["noise"]["R3_rows_added_as_training_observations"] == 0
    assert all(source == "explicit_single_repeat_variance_prior" for source in result["noise"]["sources"])


def test_single_actual_reference_readiness_remains_json_safe_without_inventing_spread_or_observations():
    registry = local.parameter_registry("3class")
    result = bayes.propose(registry, observations([[0., 0.]]))
    assert result["actual_training_observations"] == 1 and result["proposal"] is None
    assert result["actual_reference_J"] == pytest.approx(.45)
    np.testing.assert_allclose(result["output_standardization"]["amplitude"],
                               np.sqrt([bayes.PRIOR_VARIANCE[name] for name in bayes.OUTPUTS]))
    json.dumps(result, allow_nan=False)


def test_bayesian_local_proposal_uses_actual_objective_and_stays_in_its_registered_trust_region():
    registry = local.parameter_registry("3class")
    result = bayes.propose(registry, observations(), seed=7, candidate_count=64, mc_samples=512)
    assert result["status"] == "Bayesian_local_proposal_requires_actual_native_measurement"
    assert result["actual_training_observations"] == 5 and result["scientific_objective_unchanged"]
    assert result["best_expected_improvement"] > 0
    point = np.array(result["proposal"]["coordinates"])
    trust = result["trust_region"]
    assert np.max(np.abs(point-np.array(trust["center"]))) <= trust["radius"]
    assert np.all(point >= trust["lower"]) and np.all(point <= trust["upper"])
    assert not any(np.max(np.abs(point-np.array(row["coordinates"]))) < 1e-6 for row in observations())
    local.physical_parameters(registry, point)
    assert result["proposal"]["requires_actual_native_measurement"] and not result["proposal"]["accepted"]
    assert not result["accepted"] and result["predictions_are_not_results"]
    assert result["kernel"]["length_scale_fitted"] is False
    assert result["kernel"]["marginal_likelihood_optimized"] is False
    assert result["output_standardization"]["center_rule"] == "empirical_training_output_mean"
    assert "sample_standard_deviation_ddof1" in result["output_standardization"]["amplitude_rule"]
    json.dumps(result, allow_nan=False)


def test_same_actual_archive_order_has_identical_seeded_acquisition_and_proposal():
    registry = local.parameter_registry("3class")
    rows = observations()
    first = bayes.propose(registry, rows, seed=11, candidate_count=16, mc_samples=64)
    second = bayes.propose(registry, rows[::-1], seed=11, candidate_count=16, mc_samples=64)
    assert first == second


def test_actual_r3_noise_is_single_repeat_sample_variance_not_variance_divided_by_three():
    registry = local.parameter_registry("3class")
    rows = observations()
    result = bayes.propose(registry, rows, r3_noise=[r3_noise(rows[0])], candidate_count=16, mc_samples=64)
    index = result["training_coordinates"].index([0., 0.])
    assert result["noise"]["likelihood_variance"][index][0] == pytest.approx(1.)
    assert result["noise"]["likelihood_variance"][index][0] != pytest.approx(1./3)
    assert result["noise"]["sources"][index] == "actual_matched_R3_single_repeat_sample_variance"
    assert result["actual_training_observations"] == 5
    assert result["noise"]["R3_rows_added_as_training_observations"] == 0
    assert result["actual_reference_J"] == pytest.approx(rows[0]["J"])


@pytest.mark.parametrize("change", ["mixed_target", "synthetic", "wrong_repeats", "repeat0_mismatch", "duplicate_noise"])
def test_r3_noise_needs_real_matched_target_protocol_coordinates_and_same_repeat_zero(change):
    registry = local.parameter_registry("3class")
    rows = observations()
    record = r3_noise(rows[0])
    noise = [record]
    if change == "mixed_target":
        record["metadata"]["target_sha256"] = "f"*64
    elif change == "synthetic":
        record["metadata"]["synthetic"] = True
    elif change == "wrong_repeats":
        record["metadata"]["repeat_ids"] = [0]
    elif change == "repeat0_mismatch":
        record["per_repeat"][0]["guard_deltas"]["choice_jsd"] += .1
    else:
        noise.append(deepcopy(record))
    with pytest.raises(ValueError):
        bayes.propose(registry, rows, r3_noise=noise)


def test_pending_latents_reduce_incremental_noisy_improvement_without_becoming_training_labels():
    # One already observed actual reference has J=1. The pending latent is near
    # the candidate's J=.1, so little additional improvement remains to acquire.
    mean_without = np.array([[1., 0., 0., 0., 0.], [.1, -.1, -.1, -.1, -.1]])
    covariance_without = np.repeat(np.eye(2)[None, :, :]*1e-8, 5, axis=0)
    without, _ = bayes._noisy_improvement(mean_without, covariance_without, 1, 0, 2048, 5)
    mean_with = np.vstack([mean_without[:1], [.1, -.1, -.1, -.1, -.1], mean_without[1:]])
    covariance_with = np.repeat(np.eye(3)[None, :, :]*1e-8, 5, axis=0)
    with_pending, _ = bayes._noisy_improvement(mean_with, covariance_with, 2, 0, 2048, 5)
    assert without[0] > .89 and with_pending[0] < .001
    registry = local.parameter_registry("3class")
    result = bayes.propose(registry, observations(), pending=[pending([.5, -.3])], candidate_count=16, mc_samples=64)
    assert result["pending_points"] == 1 and result["actual_training_observations"] == 5
    assert result["pending_points_added_as_observations"] == 0
    assert not np.allclose(result["proposal"]["coordinates"], [.5, -.3])


@pytest.mark.parametrize("change", ["target", "fake_value", "duplicate_measured", "duplicate_pending"])
def test_pending_scope_and_measurement_guards_do_not_allow_phantom_outcomes(change):
    registry = local.parameter_registry("3class")
    point = pending([.4, -.3])
    points = [point]
    if change == "target":
        point["identity"]["target_sha256"] = "f"*64
    elif change == "fake_value":
        point["J"] = 0.
    elif change == "duplicate_measured":
        point["coordinates"] = [1., 0.]
    else:
        points.append(deepcopy(point))
    with pytest.raises(ValueError):
        bayes.propose(registry, observations(), pending=points)


@pytest.mark.parametrize("change", ["no_reference", "fake_J", "duplicate", "mixed_protocol", "R3_training", "fantasy"])
def test_actual_r1_labels_reject_unobserved_reference_false_objective_and_foreign_evidence(change):
    registry = local.parameter_registry("3class")
    rows = observations()
    if change == "no_reference":
        rows[0]["is_reference"] = False
    elif change == "fake_J":
        rows[1]["J"] = 0.
    elif change == "duplicate":
        rows.append(deepcopy(rows[1]))
    elif change == "mixed_protocol":
        rows[1]["metadata"]["protocol_sha256"] = "f"*64
    elif change == "R3_training":
        rows[1]["metadata"]["repeat_ids"] = [0, 1, 2]
    else:
        rows[1]["metadata"]["fantasy"] = True
    with pytest.raises(ValueError):
        bayes.propose(registry, rows)


def test_rank_deficiency_and_operational_deadline_return_no_bayesian_proposal(monkeypatch):
    registry = local.parameter_registry("3class")
    rows = observations([[0., 0.], [1., 1.], [2., 2.], [-1., -1.]])
    result = bayes.propose(registry, rows)
    assert result["status"] == "needs_independent_native_sensitivity_probe"
    assert result["proposal"] is None and result["design_diagnostics"]["rank"] == 1
    times = iter([0., 10., 10.])
    monkeypatch.setattr(bayes.time, "monotonic", lambda: next(times))
    timed = bayes.propose(registry, observations(), max_seconds=.01)
    assert timed["status"] == "local_Bayesian_CPU_budget_expired" and timed["proposal"] is None


def test_one_flat_initial_round_requests_one_outcome_directed_native_probe_before_bayes():
    registry = local.parameter_registry("3class")
    rows = observations([[0., 0.], [1., 0.], [0., 1.]])
    for row in rows:
        row["residuals"] = dict(accuracy=[2.]*15, DT=[0.]*15)
        row["J"] = 2.
        row["class_response_bias"] = [-.2, .05, .15]
    fix_accuracy(rows)
    result = bayes.propose(registry, rows)
    assert result["status"] == "insufficient_actual_measurements_for_Bayesian_step"
    probe = result["initialization_probe"]
    assert probe["status"] == "one_actual_bias_directed_R1_probe_before_Bayesian_phase"
    np.testing.assert_array_equal(probe["proposal"]["coordinates"], [2., 0.])
    assert probe["actual_failed_rounds_inferred"] == 0 and probe["expected_improvement"] is None
    assert probe["proposal"]["predicted_J"] is None and probe["proposal"]["requires_actual_native_measurement"]
    point = probe["proposal"]["parameters"]
    logs = local.class_log_gains([point["class_log_gain_v1"], point["class_log_gain_v2"]])
    assert max(abs(logs)) <= .25
    second = bayes.initialization_probe(registry, rows, pending=[pending([2., 0.])])
    assert second["proposal"]["coordinates"] != [2., 0.]
    assert not any(np.allclose(second["proposal"]["coordinates"], row["coordinates"]) for row in rows)


def test_redundant_initialization_probe_is_not_issued_without_observed_class_bias_or_unresolved_cost():
    registry = local.parameter_registry("3class")
    rows = observations([[0., 0.], [1., 0.], [0., 1.]])
    ready = bayes.initialization_probe(registry, rows)
    assert ready["proposal"] is None and "confirmation" in ready["status"]
    for row in rows:
        row["residuals"] = dict(accuracy=[2.]*15, DT=[0.]*15)
        row["J"] = 2.
        row.pop("class_response_bias")
    fix_accuracy(rows)
    assert bayes.initialization_probe(registry, rows)["status"] == "actual_class_response_bias_diagnostic_required"


def test_accuracy_noninferiority_remains_separate_when_dt_dominates_the_unchanged_objective():
    registry = local.parameter_registry("3class")
    rows = observations()
    for row, (accuracy, dt) in zip(rows, [(0.2, 2.), (.3, 1.), (.1, 1.5), (.2, 2.2), (.1, 2.)], strict=True):
        row["residuals"] = dict(accuracy=[accuracy]*15, DT=[dt]*15)
        row["J"] = max(accuracy, dt)
    fix_accuracy(rows)
    assert rows[1]["J"] < rows[0]["J"] and rows[1]["guard_deltas"]["accuracy_mae"] > 0.
    result = bayes.propose(registry, rows, candidate_count=16, mc_samples=64)
    assert result["modeled_noninferiority_guards"] == list(bayes.GUARDS)
    assert "accuracy_mae" in result["modeled_noninferiority_guards"]
    assert result["trust_region"]["center"] == [0., 1.]
    assert result["actual_observed_J"] == [2.2, 2., 2., 1.5, 1.]
    assert result["scientific_objective_unchanged"] and not result["accepted"]
    assert len(result["output_standardization"]["center"]) == 6


def test_all_five_guard_likelihoods_include_actual_accuracy_repeat_variance_and_disclosed_scaling():
    registry = local.parameter_registry("3class")
    rows = observations()
    result = bayes.propose(registry, rows, r3_noise=[r3_noise(rows[1])], candidate_count=16, mc_samples=64)
    index = result["training_coordinates"].index([1., 0.])
    accuracy_index = bayes.OUTPUTS.index("accuracy_mae")
    assert result["noise"]["likelihood_variance"][index][accuracy_index] == pytest.approx(.01)
    assert len(result["noise"]["likelihood_variance"][index]) == 6
    assert set(result["noise"]["variance_prior"]) == set(bayes.OUTPUTS)
    assert set(result["noise"]["numerical_variance_floor"]) == set(bayes.OUTPUTS)
    order = sorted(range(len(rows)), key=lambda i: tuple(rows[i]["coordinates"]))
    Y = np.asarray([bayes._outputs(rows[i]) for i in order])
    noise = np.asarray(result["noise"]["likelihood_variance"])
    np.testing.assert_allclose(result["output_standardization"]["center"], Y.mean(axis=0))
    np.testing.assert_allclose(result["output_standardization"]["amplitude"],
                               np.maximum(Y.std(axis=0, ddof=1), np.sqrt(np.median(noise, axis=0))))


@pytest.mark.parametrize("change", ["missing_accuracy_guard", "incorrect_accuracy_delta", "wrong_margin", "wrong_cells", "wrong_order"])
def test_accuracy_provenance_and_original_endpoint_cell_shape_are_required(change):
    registry = local.parameter_registry("3class")
    rows = observations()
    if change == "missing_accuracy_guard":
        rows[1]["guard_deltas"].pop("accuracy_mae")
    elif change == "incorrect_accuracy_delta":
        rows[1]["guard_deltas"]["accuracy_mae"] = -1.
    elif change == "wrong_margin":
        rows[1]["accuracy_margin"] = .2
    elif change == "wrong_cells":
        rows[1]["residuals"]["accuracy"] = rows[1]["residuals"]["accuracy"][:2]
    else:
        rows[1]["cell_order"] = "unknown"
    with pytest.raises(ValueError):
        bayes.propose(registry, rows)


def test_pinned_score_adapter_derives_accuracy_guard_and_class_bias_from_matched_actual_scores():
    row = observations()[1]
    k = 3
    conditions = [dict(noise_level=noise, label=label, human_response=[.3, .3, .4, 0., 0.],
                       model_response=[.2, .3, .5, 0., 0.])
                  for noise in (.68, .74, .8, .86, .92) for label in range(k)]
    def score_for(observed):
        return dict(actual_native_objective=True, complete_coverage=True, repeats=[0],
            target_sha256=metadata()["target_sha256"], paired_reference_verified=True,
            native_paths=540, DT_offset_s=.4, conditions=deepcopy(conditions),
            metrics={"accuracy_mae": observed["accuracy_mae"], **dict.fromkeys(bayes.NATIVE_GUARDS, .1)},
            residuals=dict(normalized_accuracy=observed["residuals"]["accuracy"], normalized_DT=observed["residuals"]["DT"]),
            objective=dict(J=observed["J"]))
    ref = observations()[0]
    reference_score = score_for(ref)
    score = score_for(row)
    record = dict(metadata=row["metadata"], repeat_ids=[0], coordinates=row["coordinates"],
                  guard_deltas=dict.fromkeys(bayes.NATIVE_GUARDS, 0.))
    adapted = bayes.observation_from_score(record, score, reference_score=reference_score, accuracy_margin=.1)
    assert adapted["guard_deltas"]["accuracy_mae"] == pytest.approx(row["accuracy_mae"]-ref["accuracy_mae"])
    np.testing.assert_allclose(adapted["class_response_bias"], [-.1, 0., .1])
    assert adapted["cell_order"] == "noise_then_class"
    with pytest.raises(ValueError, match="explicit boolean"):
        bayes.observation_from_score(record, score, reference_score=reference_score, accuracy_margin=.1, is_reference="False")
