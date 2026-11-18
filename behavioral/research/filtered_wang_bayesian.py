"""Small, local Bayesian proposals from actual filtered native Wang history.

No optional packages, disk caches, neural simulation or remote action are used.
The exact Matérn-5/2 GP conditions on actual R1 J and five separate guard deltas.
Matched R3 estimates single-repeat likelihood variance; R3 is not a second R1
observation and does not replace a measured J with a predicted or pooled value.

One-point constrained noisy expected improvement integrates latent uncertainty
at observed and pending points. Pending values are sampled from the posterior,
never imputed as zero-valued training observations. Every output, including the
kernel-conditioned acquisition, remains a proposal requiring native measurement.
"""
from __future__ import annotations

import math
import time

import numpy as np
from scipy.linalg import cho_solve, solve_triangular
from scipy.stats import qmc

from behavioral.research import targeted_wang_search as local


SCHEMA = "filtered_wang_local_bayesian_proposal_v1"
OBSERVATION_SCHEMA = "filtered_wang_actual_R1_bayesian_observation_v1"
NOISE_SCHEMA = "filtered_wang_actual_R3_noise_v1"
PENDING_SCHEMA = "filtered_wang_pending_bayesian_point_v1"
NATIVE_GUARDS = ("choice_jsd", "max_response_bias", "tie_fraction", "timeout_fraction")
GUARDS = ("accuracy_mae", *NATIVE_GUARDS)
OUTPUTS = ("J", *GUARDS)
PRIOR_VARIANCE = dict(J=.04, accuracy_mae=.0001, choice_jsd=.0001, max_response_bias=.0001,
                      tie_fraction=.0001, timeout_fraction=.0001)
VARIANCE_FLOOR = dict(J=1e-6, accuracy_mae=1e-8, choice_jsd=1e-8, max_response_bias=1e-8,
                      tie_fraction=1e-8, timeout_fraction=1e-8)


class _BudgetExpired(Exception):
    pass


def _budget(deadline):
    if deadline is not None and time.monotonic() >= deadline:
        raise _BudgetExpired()


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _finite(value, description):
    _require(isinstance(value, (int, float)) and not isinstance(value, bool)
             and math.isfinite(value), "Finite "+description+" required")
    return float(value)


def _coordinate(value, registry):
    x = np.asarray(value, dtype=float)
    _require(x.shape == (len(registry["parameters"]),) and np.isfinite(x).all(),
             "Finite normalized parameter coordinates required")
    local.physical_parameters(registry, x)
    return x


def _same_point(left, right, tolerance=1e-8):
    return np.max(np.abs(np.asarray(left)-right)) <= tolerance


def _residual_J(record):
    _require(set(record["residuals"]) == {"accuracy", "DT"}, "Separate signed margin-normalized residuals required")
    for values in record["residuals"].values():
        array = np.asarray(values, dtype=float)
        _require(array.ndim == 1 and array.size > 0 and np.isfinite(array).all(), "Finite native cell residuals required")
    value = _finite(record["J"], "actual native J")
    _require(value >= 0 and math.isclose(value, local.residual_objective(record["residuals"]),
                                        rel_tol=0, abs_tol=1e-10),
             "J must equal the unchanged objective of actual normalized residuals")
    return value


def _outputs(record):
    _require(set(record["guard_deltas"]) == set(GUARDS), "All five separate native guard deltas, including accuracy noninferiority, required")
    margin = _finite(record["accuracy_margin"], "registered accuracy margin")
    actual = _finite(record["accuracy_mae"], "actual raw accuracy MAE")
    reference = _finite(record["reference_accuracy_mae"], "matched actual reference accuracy MAE")
    _require(margin > 0 and actual >= 0 and reference >= 0
             and math.isclose(actual, float(np.mean(np.abs(record["residuals"]["accuracy"])))*margin, abs_tol=1e-10, rel_tol=0)
             and math.isclose(record["guard_deltas"]["accuracy_mae"], actual-reference, abs_tol=1e-10, rel_tol=0),
             "Accuracy noninferiority must match the actual raw endpoint errors and pinned margin")
    return np.array([_residual_J(record), *[_finite(record["guard_deltas"][name], name) for name in GUARDS]])


def observation_from_score(record, score, *, reference_score, accuracy_margin, is_reference=False):
    """Adapt a verified advance-history row and its already pinned actual score.

    The caller must load/verify the score and validation pins before this pure
    adapter. Flags alone are not independent artifact authentication.
    """
    metadata = record["metadata"]
    identity = local.validate_measurement_metadata(metadata)
    _require(type(is_reference) is bool, "Actual reference identity must be an explicit boolean")
    k = int(metadata["task"][0])
    _require(identity["repeat_ids"] == [0] and record["repeat_ids"] == [0]
             and score.get("actual_native_objective") is True and score.get("complete_coverage") is True
             and score["repeats"] == [0] and score["target_sha256"] == metadata["target_sha256"]
             and score.get("paired_reference_verified") is True
             and reference_score.get("actual_native_objective") is True
             and reference_score.get("complete_coverage") is True
             and reference_score["repeats"] == [0]
             and reference_score["target_sha256"] == metadata["target_sha256"]
             and score["DT_offset_s"] == reference_score["DT_offset_s"]
             and score["native_paths"] == reference_score["native_paths"] == 180*k,
             "Only independently scored, complete paired actual R1 outcomes may train the GP")
    order = [(noise, label) for noise in (.68, .74, .8, .86, .92) for label in range(k)]
    _require(all([(c["noise_level"], c["label"]) for c in arm["conditions"]] == order
                 for arm in (score, reference_score)), "Pinned scores must retain the original noise/class cell order")
    guards = {name: score["metrics"][name]-reference_score["metrics"][name] for name in GUARDS}
    _require(all(math.isclose(record["guard_deltas"][name], guards[name], rel_tol=0, abs_tol=1e-10)
                 for name in NATIVE_GUARDS), "Actual frozen-controller guard deltas differ from matched scores")
    result = dict(schema=OBSERVATION_SCHEMA, coordinates=list(record["coordinates"]), metadata=dict(metadata),
        residuals=dict(accuracy=list(score["residuals"]["normalized_accuracy"]),
                       DT=list(score["residuals"]["normalized_DT"])),
        J=score["objective"]["J"], guard_deltas=guards, is_reference=is_reference,
        accuracy_margin=accuracy_margin, accuracy_mae=score["metrics"]["accuracy_mae"],
        reference_accuracy_mae=reference_score["metrics"]["accuracy_mae"], cell_order="noise_then_class")
    if score.get("conditions"):
        result["class_response_bias"] = [float(np.mean([
            cell["model_response"][c]-cell["human_response"][c] for cell in score["conditions"]])) for c in range(k)]
    _outputs(result)
    return result


def _history(registry, observations):
    _require(bool(observations), "Actual measurements, including an actual reference, are required")
    X, Y, identities, reference = [], [], [], []
    cell_shapes = None
    for i, row in enumerate(observations):
        _require(row.get("schema") == OBSERVATION_SCHEMA, "Explicit actual R1 observation schema required")
        identity = local.validate_measurement_metadata(row["metadata"], task=registry["task"])
        _require(identity["repeat_ids"] == [0], "R3/legacy objectives cannot be mixed into R1 GP training")
        identities.append(identity)
        x = _coordinate(row["coordinates"], registry)
        _require(not any(_same_point(x, previous) for previous in X), "Duplicate measured parameter points must not inflate GP evidence")
        X.append(x)
        Y.append(_outputs(row))
        shapes = tuple(len(row["residuals"][name]) for name in ("accuracy", "DT"))
        _require(shapes == (5*int(registry["task"][0]),)*2 and row.get("cell_order") == "noise_then_class"
                 and (cell_shapes is None or cell_shapes == shapes), "Actual cell residual identities/dimensions/order differ")
        cell_shapes = shapes
        if "class_response_bias" in row:
            bias = np.asarray(row["class_response_bias"], dtype=float)
            _require(bias.shape == (int(registry["task"][0]),) and np.isfinite(bias).all(),
                     "Actual signed response bias for every class required")
        _require(type(row.get("is_reference")) is bool, "Actual reference identity must be explicit")
        if row["is_reference"]:
            _require(np.max(np.abs(x)) < 1e-8 and np.max(np.abs(Y[-1][1:])) < 1e-12,
                     "Reference must be the actually measured registered center with exact self-guard deltas")
            reference.append(i)
    _require(all(value == identities[0] for value in identities), "Mixed target/protocol/bridge/geometry/R1 identity is forbidden")
    _require(len(reference) == 1, "Exactly one actually measured reference is required; never append a phantom zero observation")
    ref = observations[reference[0]]
    _require(all(math.isclose(row["accuracy_margin"], ref["accuracy_margin"], abs_tol=1e-12, rel_tol=0)
                 and math.isclose(row["reference_accuracy_mae"], ref["accuracy_mae"], abs_tol=1e-12, rel_tol=0)
                 for row in observations), "One pinned accuracy margin and actual matched reference error are required")
    return np.asarray(X), np.asarray(Y), identities[0], reference[0]


def _noise(registry, observations, X, identity, r3_noise, prior_variance):
    _require(set(prior_variance) == set(OUTPUTS), "Explicit likelihood variance priors for J and every guard required")
    prior = np.array([_finite(prior_variance[name], "likelihood variance prior") for name in OUTPUTS])
    _require(np.all(prior > 0), "Variance priors must be positive; unknown R1 noise is not zero")
    noise = np.tile(prior, (len(X), 1))
    sources = ["explicit_single_repeat_variance_prior"]*len(X)
    floor = np.array([VARIANCE_FLOOR[name] for name in OUTPUTS])
    evidence = []
    seen = []
    for row in r3_noise:
        _require(row.get("schema") == NOISE_SCHEMA, "Actual matched R3 noise schema required")
        current = local.validate_measurement_metadata(row["metadata"], task=registry["task"])
        _require(current["repeat_ids"] == [0, 1, 2]
                 and {k: v for k, v in current.items() if k != "repeat_ids"}
                 == {k: v for k, v in identity.items() if k != "repeat_ids"},
                 "Noise must come from the same actual native target/protocol/bridge at R3")
        point = _coordinate(row["coordinates"], registry)
        matched = [i for i, previous in enumerate(X) if _same_point(point, previous)]
        _require(len(matched) == 1 and not any(_same_point(point, previous) for previous in seen),
                 "R3 noise needs one distinct matching actual R1 parameter point")
        index = matched[0]
        repeats = row["per_repeat"]
        _require([record["repeat"] for record in repeats] == [0, 1, 2], "Three actual ordered repeat outcomes required")
        outcomes = np.asarray([_outputs(record) for record in repeats])
        _require(all(tuple(len(record["residuals"][name]) for name in ("accuracy", "DT"))
                     == tuple(len(observations[index]["residuals"][name]) for name in ("accuracy", "DT"))
                     for record in repeats), "R3 noise must retain the same actual endpoint cell identities")
        _require(all(record["accuracy_margin"] == observations[index]["accuracy_margin"] for record in repeats),
                 "R3 accuracy likelihood must preserve the same pinned margin")
        _require(np.allclose(outcomes[0], _outputs(observations[index]), rtol=0, atol=1e-10),
                 "R3 repeat-0 must reproduce the actual paired R1 outcome")
        _require(all(np.allclose(repeats[0]["residuals"][name], observations[index]["residuals"][name], rtol=0, atol=1e-10)
                     for name in ("accuracy", "DT")), "R3 repeat-0 signed cells differ from actual R1")
        # Training labels are single-repeat R1 outcomes, so do not divide by 3.
        variance = outcomes.var(axis=0, ddof=1)
        noise[index] = np.maximum(variance, floor)
        sources[index] = "actual_matched_R3_single_repeat_sample_variance"
        evidence.append(dict(coordinates=point.tolist(), raw_sample_variance=dict(zip(OUTPUTS, variance.tolist())),
                             native_validation_sha256=row["metadata"]["native_validation_sha256"]))
        seen.append(point)
    return noise, dict(likelihood_variance=noise.tolist(), sources=sources,
                      variance_prior=dict(prior_variance), numerical_variance_floor=dict(VARIANCE_FLOOR),
                      R3_noise_evidence=evidence, R3_rows_added_as_training_observations=0,
                      note="R3 variance estimates single-repeat variability; diagonal likelihood ignores paired cross-point noise correlation.")


def _pending(registry, pending, identity, X):
    points = []
    for record in pending:
        _require(record.get("schema") == PENDING_SCHEMA and record.get("status") == "pending_native_measurement"
                 and record.get("identity") == identity
                 and not any(name in record for name in ("J", "residuals", "guard_deltas", "observed_value")),
                 "Pending points need matching identity and must not carry fictional outcomes")
        x = _coordinate(record["coordinates"], registry)
        _require(not any(_same_point(x, previous) for previous in [*X, *points]),
                 "Pending parameters cannot duplicate measured or already pending points")
        points.append(x)
    return np.asarray(points).reshape(-1, X.shape[1])


def initialization_probe(registry, observations, *, pending=(), maximum_radius=2.):
    """One outcome-directed R1 probe after a flat d+1 bridge initialization.

    This is a readiness experiment, not a Bayesian acquisition or a promised
    improvement. A measured bias contrast selects its sign; only one distinct
    registered axis point is returned. Two failed actual rounds are not inferred
    from a single flat initial screen.
    """
    _require(math.isfinite(maximum_radius) and 1. <= maximum_radius <= 2., "At most two registered steps may initialize the local Bayesian phase")
    X, Y, identity, reference = _history(registry, observations)
    pending_X = _pending(registry, pending, identity, X)
    result = dict(status="no_justified_initialization_probe", proposal=None,
        actual_training_observations=len(X), required_unique_observations=X.shape[1]+2,
        accepted=False, expected_improvement=None, actual_failed_rounds_inferred=0)
    if registry["phase"] != "bridge" or len(X) != X.shape[1]+1 or np.linalg.matrix_rank(X-X[reference]) != X.shape[1]:
        result["status"] = "initial_sensitivity_design_not_complete_or_additional_probe_not_needed"
        return result
    feasible = np.all(Y[:, 1:] <= 1e-12, axis=1)
    if Y[feasible, 0].min() <= 1.:
        result["status"] = "actual_R1_within_margins_requires_confirmation_before_more_search"
        return result
    bias = observations[reference].get("class_response_bias")
    if bias is None:
        result["status"] = "actual_class_response_bias_diagnostic_required"
        return result
    bias = np.asarray(bias)
    contrast = bias[:-1]-bias[-1]
    if np.max(np.abs(contrast)) <= 1e-12:
        result["status"] = "no_resolved_class_bias_direction_requires_bottleneck_diagnostic"
        return result
    occupied = [*X, *pending_X]
    for axis in np.argsort(-np.abs(contrast), kind="stable"):
        if abs(contrast[axis]) <= 1e-12:
            continue
        sign = -float(np.sign(contrast[axis]))
        for amplitude, direction in ((1., sign), (maximum_radius, sign), (1., -sign), (maximum_radius, -sign)):
            point = X[reference].copy()
            point[axis] += amplitude*direction
            if any(_same_point(point, old) for old in occupied):
                continue
            try:
                parameters = local.physical_parameters(registry, point)
            except ValueError:
                continue
            result.update(status="one_actual_bias_directed_R1_probe_before_Bayesian_phase", proposal=dict(
                coordinates=point.tolist(), parameters=parameters, repeat_ids=[0],
                basis="actual_reference_class_response_bias_contrast", axis=registry["parameters"][axis]["name"],
                observed_bias_contrast=float(contrast[axis]), maximum_normalized_axis_radius=maximum_radius,
                predicted_J=None, expected_improvement=None, requires_actual_native_measurement=True, accepted=False))
            return result
    result["status"] = "all_justified_bounded_initialization_probes_already_measured_or_pending"
    return result


def _kernel(left, right, length_scale):
    r = np.linalg.norm((left[:, None, :]-right[None, :, :])/length_scale, axis=-1)
    root = np.sqrt(5.)*r
    return (1.+root+5.*r*r/3.)*np.exp(-root)


def _output_moments(Y, noise):
    spread = Y.std(axis=0, ddof=1) if len(Y) > 1 else np.zeros(Y.shape[1])
    return Y.mean(axis=0), np.maximum(spread, np.sqrt(np.median(noise, axis=0)))


def _cholesky(matrix):
    matrix = (matrix+matrix.T)*.5
    for jitter in (1e-12, 1e-10, 1e-8, 1e-6):
        try:
            return np.linalg.cholesky(matrix+np.eye(len(matrix))*jitter)
        except np.linalg.LinAlgError:
            continue
    raise ValueError("GP covariance is numerically singular; do not invent a posterior")


def _posterior(X, Y, noise, query, length_scale, deadline=None):
    """Exact independent-output Gaussian conditioning with known diagonal noise."""
    mean, scale = _output_moments(Y, noise)
    _require(np.all(scale > 0), "A nonzero prior outcome scale is required")
    K = _kernel(X, X, length_scale)
    cross = _kernel(X, query, length_scale)
    test = _kernel(query, query, length_scale)
    posterior_mean, posterior_cov, condition = [], [], []
    for output in range(Y.shape[1]):
        _budget(deadline)
        train = K+np.diag(noise[:, output]/scale[output]**2)
        chol = _cholesky(train)
        alpha = cho_solve((chol, True), (Y[:, output]-mean[output])/scale[output])
        predicted = mean[output]+scale[output]*(cross.T@alpha)
        solved = solve_triangular(chol, cross, lower=True)
        cov = scale[output]**2*(test-solved.T@solved)
        cov = (cov+cov.T)*.5
        _require(np.linalg.eigvalsh(cov).min() >= -1e-8*max(scale[output]**2, 1.),
                 "GP posterior covariance is not positive semidefinite")
        posterior_mean.append(predicted)
        posterior_cov.append(cov)
        condition.append(float(np.linalg.cond(train)))
    return np.asarray(posterior_mean).T, np.asarray(posterior_cov), condition


def _local_candidates(registry, center, radius, count, seed, occupied):
    rows = registry["parameters"]
    low = np.array([(p["lower"]-p["center"])/p["step"] for p in rows])
    high = np.array([(p["upper"]-p["center"])/p["step"] for p in rows])
    low, high = np.maximum(low, center-radius), np.minimum(high, center+radius)
    # These are evaluations of a local acquisition, not proposed neural grid jobs.
    power = int(math.ceil(math.log2(count)))
    unit = qmc.Sobol(len(center), scramble=True, seed=seed).random_base2(power)[:count]
    candidates = low+unit*(high-low)
    keep = []
    for point in candidates:
        try:
            local.physical_parameters(registry, point)
        except ValueError:
            continue
        if not any(_same_point(point, prior, tolerance=1e-6) for prior in occupied):
            keep.append(point)
    return np.asarray(keep).reshape(-1, len(center)), low, high


def _noisy_improvement(mean, cov, baseline_count, reference_index, samples, seed, deadline=None):
    """Marginalize pending latents and the noisy observed incumbent jointly."""
    output_count = mean.shape[1]
    candidate_count = len(mean)-baseline_count
    rng = np.random.default_rng(seed)
    zbase = rng.standard_normal((samples, baseline_count, output_count))
    znew = rng.standard_normal((samples, output_count))
    baseline_samples = np.empty_like(zbase)
    candidate_samples = np.empty((samples, candidate_count, output_count))
    for output in range(output_count):
        _budget(deadline)
        base_cov = cov[output, :baseline_count, :baseline_count]
        chol = _cholesky(base_cov)
        draws = zbase[:, :, output]@chol.T
        baseline_samples[:, :, output] = mean[:baseline_count, output]+draws
        cross = cov[output, :baseline_count, baseline_count:]
        solved = cho_solve((chol, True), cross)
        conditional_mean = mean[baseline_count:, output]+draws@solved
        conditional_var = np.diag(cov[output, baseline_count:, baseline_count:])-(cross*solved).sum(axis=0)
        _require(np.min(conditional_var) >= -1e-7, "Invalid posterior conditional variance")
        candidate_samples[:, :, output] = conditional_mean+znew[:, output, None]*np.sqrt(np.maximum(conditional_var, 0.))
    # The actual reference compared with itself has exact zero guard delta by
    # definition. This is not a fabricated zero J or a new training observation.
    baseline_samples[:, reference_index, 1:] = 0.
    feasible = np.all(baseline_samples[:, :, 1:] <= 0., axis=-1)
    best = np.where(feasible, baseline_samples[:, :, 0], np.inf).min(axis=1)
    candidate_feasible = np.all(candidate_samples[:, :, 1:] <= 0., axis=-1)
    gains = np.maximum(best[:, None]-candidate_samples[:, :, 0], 0.)*candidate_feasible
    _require(np.isfinite(gains).all(), "An actual feasible reference is required for noisy improvement")
    return gains.mean(axis=0), candidate_feasible.mean(axis=0)


def propose(registry, observations, *, pending=(), r3_noise=(), trust_radius=1., seed=0,
            candidate_count=64, mc_samples=256, length_scale=1., variance_prior=None,
            minimum_expected_improvement=1e-8, max_seconds=5.):
    """One bounded Bayesian proposal; suitable only after sensitivity initialization.

    At least d+2 unique matching actual R1 observations and full centered design
    rank are required. Kernel length and Gaussian likelihood priors are explicit
    fixed choices. Output mean and amplitude use declared empirical moments;
    there is no marginal-likelihood optimization or hyperparameter integration.
    """
    started = time.monotonic()
    _require(isinstance(seed, int) and 0 <= seed < 2**32 and isinstance(candidate_count, int)
             and 8 <= candidate_count <= 256 and isinstance(mc_samples, int) and 32 <= mc_samples <= 4096,
             "Small deterministic local acquisition budgets required")
    _require(len(observations) <= 32 and len(pending) <= 8 and math.isfinite(max_seconds)
             and 0 < max_seconds <= 30., "At most 32 measured/8 pending points and a bounded local CPU deadline required")
    deadline = started+max_seconds
    _require(math.isfinite(trust_radius) and 0 < trust_radius <= 2.
             and math.isfinite(length_scale) and length_scale > 0
             and math.isfinite(minimum_expected_improvement) and minimum_expected_improvement >= 0,
             "Bounded local trust radius, positive kernel scale and nonnegative improvement gate required")
    X, Y, identity, reference = _history(registry, observations)
    # Stable conditioning/sampling under reordering of the same actual archive.
    order = sorted(range(len(X)), key=lambda i: tuple(X[i]))
    reference = order.index(reference)
    X, Y = X[order], Y[order]
    observations = [observations[i] for i in order]
    pending = sorted(pending, key=lambda row: tuple(row["coordinates"]))
    r3_noise = sorted(r3_noise, key=lambda row: tuple(row["coordinates"]))
    pending_X = _pending(registry, pending, identity, X)
    noise, noise_diagnostics = _noise(registry, observations, X, identity, r3_noise,
                                     PRIOR_VARIANCE if variance_prior is None else variance_prior)
    output_center, output_amplitude = _output_moments(Y, noise)
    result = dict(schema=SCHEMA, scope=local.SCOPE, registry_sha256=registry["registry_sha256"], identity=identity,
        proposal=None, accepted=False, predictions_are_not_results=True,
        actual_training_observations=len(X), pending_points=len(pending_X),
        training_coordinates=X.tolist(),
        pending_points_added_as_observations=0, actual_observed_J=Y[:, 0].tolist(),
        actual_reference_J=float(Y[reference, 0]), noise=noise_diagnostics,
        method="exact_Matern52_GP_constrained_Monte_Carlo_noisy_expected_improvement",
        modeled_noninferiority_guards=list(GUARDS),
        promotion_requirement="All five guards need actual paired confirmation/uncertainty review; acquisition feasibility is not acceptance.",
        admission_note="Caller must authenticate artifact pins and coordinate-to-physical provenance; this pure numerical API validates supplied attestations, not files.",
        output_assumption="independent GP outputs; no claim of exact cross-guard or paired cross-point covariance",
        kernel=dict(name="Matern_5_2", length_scale_in_registered_parameter_steps=length_scale,
                    length_scale_fitted=False, marginal_likelihood_optimized=False),
        output_standardization=dict(center_rule="empirical_training_output_mean",
            amplitude_rule="max(sample_standard_deviation_ddof1_or_zero_for_one_observation,sqrt(median_likelihood_variance))",
            center=output_center.tolist(), amplitude=output_amplitude.tolist(),
            hyperparameter_uncertainty_integrated=False),
        scientific_objective_unchanged=True, remote_submissions=0,
        operational_budget=dict(max_seconds=max_seconds, deadline_type="checked_between_bounded_numerical_stages",
                                maximum_measured_points=32, maximum_pending_points=8))
    if len(X) < X.shape[1]+2:
        result.update(status="insufficient_actual_measurements_for_Bayesian_step", required_unique_observations=X.shape[1]+2,
                      initialization_probe=initialization_probe(registry, observations, pending=pending))
        return result
    diagnostics = local.fit_linear_response(X, dict(
        accuracy=[r["residuals"]["accuracy"] for r in observations],
        DT=[r["residuals"]["DT"] for r in observations]), [r["metadata"] for r in observations],
        registry=registry, anchor_index=reference, pending=pending_X)
    result["design_diagnostics"] = {name: diagnostics[name] for name in
        ("rank", "dimensions", "condition_number", "singular_values", "status", "suggested_probe")}
    if diagnostics["status"] != "identified_linear_response":
        result["status"] = "needs_independent_native_sensitivity_probe"
        return result
    feasible = np.all(Y[:, 1:] <= 1e-12, axis=1)
    anchor = int(np.flatnonzero(feasible)[np.argmin(Y[feasible, 0])])
    candidates, low, high = _local_candidates(registry, X[anchor], trust_radius, candidate_count, seed,
                                             [*X, *pending_X])
    result.update(trust_region=dict(center=X[anchor].tolist(), radius=trust_radius, lower=low.tolist(), upper=high.tolist()),
                  acquisition_candidates=len(candidates), acquisition_MC_samples=mc_samples)
    if not len(candidates):
        result["status"] = "no_distinct_point_inside_current_trust_region"
        return result
    query = np.vstack([X, pending_X, candidates])
    try:
        _budget(deadline)
        mean, covariance, conditioning = _posterior(X, Y, noise, query, length_scale, deadline=deadline)
        acquisition, probability = _noisy_improvement(mean, covariance, len(X)+len(pending_X), reference,
                                                      mc_samples, seed, deadline=deadline)
        _budget(deadline)
    except _BudgetExpired:
        result.update(status="local_Bayesian_CPU_budget_expired", elapsed_seconds=time.monotonic()-started)
        return result
    index = int(np.argmax(acquisition))
    result["GP_condition_numbers"] = conditioning
    result["best_expected_improvement"] = float(acquisition[index])
    if acquisition[index] <= minimum_expected_improvement:
        result["status"] = "no_positive_local_noisy_expected_improvement"
        return result
    offset = len(X)+len(pending_X)+index
    result.update(status="Bayesian_local_proposal_requires_actual_native_measurement", proposal=dict(
        coordinates=candidates[index].tolist(), parameters=local.physical_parameters(registry, candidates[index]),
        constrained_noisy_expected_improvement=float(acquisition[index]),
        posterior_native_guard_feasibility_probability=float(probability[index]),
        posterior_mean_J=float(mean[offset, 0]), posterior_sd_J=float(np.sqrt(max(covariance[0, offset, offset], 0.))),
        requires_actual_native_measurement=True, accepted=False))
    return result
