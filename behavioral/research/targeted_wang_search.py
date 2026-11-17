"""Pure descriptive full-cohort planning for the native filtered DT3+C1 target.

This module never simulates a circuit and never treats predictions as outcomes.
X is measured in registered parameter steps; Y contains *signed*, cellwise
model-minus-human residuals divided by the registered accuracy/DT margins.
The LP predicts the unchanged objective max(mean(abs(acc)), mean(abs(DT))).
"""
from __future__ import annotations

import hashlib
import json
import math

import numpy as np
from scipy.optimize import linprog


REGISTRY_SCHEMA = "targeted_wang_parameter_registry_v1"
MEASUREMENT_SCHEMA = "native_targeted_wang_measurement_v1"
FIT_SCHEMA = "targeted_wang_linear_response_v1"
SCOPE = "filtered_DT3_C1_full_cohort_fit"
PRIMARY = ("excitatory_tau_ms", "inhibitory_tau_ms", "w_plus", "inhibition_scale")
EXPANDED = ("tau_nmda_ms", "nmda_conductance_scale", "gaba_decay_ms",
            "background_scale", "ampa_decay_ms")
# Physical domain, neutral center, local finite-difference step, units.
INTRINSIC = {
    "excitatory_tau_ms": (16., 24., 20., 1., "ms"),
    "inhibitory_tau_ms": (8., 12., 10., .5, "ms"),
    "w_plus": (1.4, 1.9, 1.6, .05, "relative_weight"),
    "inhibition_scale": (.75, 1.25, 1., .05, "scale"),
    "tau_nmda_ms": (80., 120., 100., 10., "ms"),
    "nmda_conductance_scale": (.85, 1.15, 1., .05, "scale"),
    "gaba_decay_ms": (4., 6., 5., .25, "ms"),
    "background_scale": (.975, 1.025, 1., .005, "scale"),
    "ampa_decay_ms": (1.5, 2.5, 2., .1, "ms"),
}
IDENTITY_FIELDS = ("task", "scope", "target_sha256", "protocol_sha256", "geometry_sha256",
                   "bridge_sha256", "neurons", "stimulus_duration_ms", "threshold_hz",
                   "repeat_ids", "residual_normalization")


def _require(value, message):
    if not value:
        raise ValueError(message)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _array(value, ndim, name):
    result = np.asarray(value, dtype=float)
    _require(result.ndim == ndim and np.isfinite(result).all(), f"Finite {ndim}D {name} required")
    return result


def class_log_gains(v, *, limit=.25):
    """K-1 shared coordinates encode u=(v1,...,vK-1,-sum(v))."""
    v = _array(v, 1, "relative log-gain coordinates")
    _require(v.size in (2, 3) and math.isfinite(limit) and 0 < limit <= .25,
             "Only bounded K3/K4 relative class gains are registered")
    u = np.r_[v, -v.sum()]
    _require(np.max(np.abs(u)) <= limit + 1e-12, "Every class log gain, including the dependent class, must be bounded")
    return u


def apply_class_log_gains(weights, v, *, limit=.25):
    """Apply W'=W0 diag(exp(u)); no per-image, noise or sum normalization."""
    weights = np.asarray(weights, dtype=float)
    u = class_log_gains(v, limit=limit)
    _require(weights.ndim >= 1 and weights.shape[-1] == len(u) and np.isfinite(weights).all(),
             "Finite weights with the class column last are required")
    result = weights * np.exp(u)
    _require(np.isfinite(result).all(), "Relative class gains produced nonfinite weights")
    return result


def parameter_registry(task, phase="bridge", *, center=None, extra_parameters=(), expansion_evidence=None):
    """JSON-safe physical coordinates; aliases and derived w_minus are excluded.

    Bridge phase holds all intrinsic parameters and global gain fixed. Intrinsic
    phase holds the selected bridge fixed and first varies tauE/tauI/w+/inhibition.
    Expanded coordinates require independently useful, validated native R3 data.
    """
    _require(task in ("3class", "4class") and phase in ("bridge", "intrinsic"), "Registered task and phase required")
    k = int(task[0])
    log_names = tuple(f"class_log_gain_v{i+1}" for i in range(k-1))
    defaults = {key: row[2] for key, row in INTRINSIC.items()}
    defaults.update(selective_recurrence_scale=1., sensory_event_scale=1., global_gain=1.)
    defaults.update(dict.fromkeys(log_names, 0.))
    center = {} if center is None else dict(center)
    _require(set(center) <= set(defaults), "Unknown, aliased or derived parameter in center")
    defaults.update(center)
    _require(all(isinstance(value, (int, float)) and math.isfinite(value) for value in defaults.values()),
             "Finite physical parameter center required")
    for key, (low, high, _, _, _) in INTRINSIC.items():
        _require(low <= defaults[key] <= high, f"Center outside physical bounds: {key}")
    _require(defaults["global_gain"] > 0 and defaults["selective_recurrence_scale"] == 1.
             and defaults["sensory_event_scale"] == 1., "Retained recurrence and sensory-event constants are required")
    class_log_gains([defaults[name] for name in log_names])
    extras = tuple(extra_parameters)
    _require(len(set(extras)) == len(extras) and set(extras) <= set(EXPANDED)
             and (phase == "intrinsic" or not extras), "Only independent registered intrinsic extras may be admitted")
    evidence = {} if expansion_evidence is None else expansion_evidence
    gates = {}
    for name in extras:
        _require(name in evidence, f"Native usefulness evidence required for {name}")
        gate = expansion_usefulness_gate(evidence[name])
        _require(gate["eligible"] and gate["parameter"] == name and gate["task"] == task,
                 f"Expanded parameter lacks independent, promising native R3 response: {name}")
        gates[name] = gate
    names = log_names if phase == "bridge" else (*PRIMARY, *extras)
    parameters = []
    for name in names:
        low, high, step, units = (-.25, .25, .05, "log_gain") if name in log_names else (
            INTRINSIC[name][0], INTRINSIC[name][1], INTRINSIC[name][3], INTRINSIC[name][4])
        parameters.append(dict(name=name, lower=low, upper=high, center=float(defaults[name]),
                               step=step, units=units))
    registry = dict(schema=REGISTRY_SCHEMA, task=task, phase=phase, parameters=parameters,
        fixed_parameters={key: float(value) for key, value in defaults.items() if key not in names},
        derived_parameters={"w_minus": "1 - 0.15 * (w_plus - 1) / 0.85"},
        relative_class_log_gain=dict(names=list(log_names), dependent="-sum(v)", limit=.25,
                                    shared_across_all_images_and_noises=True,
                                    geometric_mean_gain=1., sum_input_preserved=False),
        clean_train_q95_fixed=True, image_or_noise_normalization=False,
        protocol=dict(neurons=1000*k, stimulus_duration_ms=500., threshold_hz=25., scope=SCOPE),
        expansion_gates=gates)
    registry["registry_sha256"] = _digest(registry)
    return registry


def _check_registry(registry):
    _require(registry.get("schema") == REGISTRY_SCHEMA, "Registered parameter schema required")
    body = {key: value for key, value in registry.items() if key != "registry_sha256"}
    _require(_digest(body) == registry.get("registry_sha256"), "Parameter registry changed")


def _bounds(registry):
    _check_registry(registry)
    rows = registry["parameters"]
    center = np.array([row["center"] for row in rows])
    step = np.array([row["step"] for row in rows])
    return (np.array([row["lower"] for row in rows])-center)/step, (np.array([row["upper"] for row in rows])-center)/step


def physical_parameters(registry, coordinates):
    """Map normalized step coordinates to every independent physical setting."""
    low, high = _bounds(registry)
    x = _array(coordinates, 1, "normalized parameter coordinates")
    _require(x.shape == low.shape and np.all(x >= low-1e-10) and np.all(x <= high+1e-10),
             "Normalized coordinates left physical parameter bounds")
    point = dict(registry["fixed_parameters"])
    point.update({row["name"]: float(row["center"] + row["step"]*value)
                  for row, value in zip(registry["parameters"], x, strict=True)})
    class_log_gains([point[name] for name in registry["relative_class_log_gain"]["names"]])
    return point


def normalized_coordinates(point, registry):
    """Reject changes to frozen settings, including any hidden global gain."""
    _check_registry(registry)
    expected = {*registry["fixed_parameters"], *(row["name"] for row in registry["parameters"])}
    _require(set(point) == expected and all(point[key] == value for key, value in registry["fixed_parameters"].items()),
             "Full independent parameter point must preserve every frozen setting")
    x = np.array([(point[row["name"]]-row["center"])/row["step"] for row in registry["parameters"]])
    physical_parameters(registry, x)
    return x


def validate_measurement_metadata(metadata, *, task=None):
    """Admit only explicitly attested, current-size real native measurements.

    These attestations must be supplied by the caller's native verifier. This
    pure module does not independently authenticate an artifact from a digest.
    """
    _require(isinstance(metadata, dict) and metadata.get("schema") == MEASUREMENT_SCHEMA,
             "Explicit trusted native measurement metadata required")
    _require(all(metadata.get(key) is True for key in
                 ("actual_native_measurement", "native_validated", "native_controls_eligible"))
             and all(metadata.get(key) is False for key in ("synthetic", "fantasy")),
             "Synthetic, fantasy, unverified or control-ineligible measurements are forbidden")
    task = metadata.get("task") if task is None else task
    _require(task in ("3class", "4class") and metadata.get("task") == task
             and metadata.get("scope") == SCOPE and metadata.get("neurons") == 1000*int(task[0])
             and metadata.get("stimulus_duration_ms") == 500. and metadata.get("threshold_hz") == 25.
             and metadata.get("residual_normalization") == "registered_margins",
             "Only current N3000/N4000, 500ms/25Hz filtered DT3+C1 full-cohort measurements are compatible")
    _require(all(_sha(metadata.get(key)) for key in
                 ("target_sha256", "protocol_sha256", "geometry_sha256", "bridge_sha256", "native_validation_sha256")),
             "Immutable target, protocol, geometry, bridge and native validation digests required")
    repeats = metadata.get("repeat_ids")
    _require(isinstance(repeats, list) and repeats and all(type(rep) is int and rep >= 0 for rep in repeats)
             and repeats == sorted(set(repeats)), "Distinct ordered native repeat IDs required")
    return {key: metadata[key] for key in IDENTITY_FIELDS}


def _metadata_identity(metadata, task):
    identities = [validate_measurement_metadata(row, task=task) for row in metadata]
    _require(bool(identities) and all(row == identities[0] for row in identities),
             "Mixed target, protocol, bridge, geometry or repeat measurements are forbidden")
    return identities[0]


def signed_cell_residuals(model_accuracy, target_accuracy, model_dt, target_dt, *, accuracy_margin, dt_margin):
    _require(math.isfinite(accuracy_margin) and accuracy_margin > 0 and math.isfinite(dt_margin) and dt_margin > 0,
             "Positive registered accuracy/DT margins required")
    result = {}
    for name, model, target, margin in (("accuracy", model_accuracy, target_accuracy, accuracy_margin),
                                        ("DT", model_dt, target_dt, dt_margin)):
        model, target = np.asarray(model, float), np.asarray(target, float)
        _require(model.shape == target.shape and model.size > 0 and np.isfinite(model).all()
                 and np.isfinite(target).all(), "Matched finite model and human cells required")
        result[name] = (model-target)/margin
    return result


def residual_objective(residuals):
    """The scientific J; step penalties never enter this value."""
    values = []
    for name in ("accuracy", "DT"):
        array = np.asarray(residuals[name], float)
        _require(array.size > 0 and np.isfinite(array).all(), "Finite nonempty signed residuals required")
        values.append(float(np.mean(np.abs(array))))
    return max(values)


def _pending_coordinates(registry, pending):
    rows = []
    for point in pending:
        rows.append(normalized_coordinates(point, registry) if isinstance(point, dict)
                    else _array(point, 1, "pending coordinates"))
    dim = len(registry["parameters"])
    _require(all(row.shape == (dim,) for row in rows), "Pending coordinate dimension differs")
    for row in rows:
        physical_parameters(registry, row)
    return rows


def _novel(point, occupied, tolerance):
    return all(np.max(np.abs(point-row)) > tolerance for row in occupied)


def initial_axis_probes(registry, *, measured=(), pending=(), radius=1., duplicate_tolerance=1e-8):
    """Neutral reference first, then independent, outcome-free positive/negative axes."""
    _require(math.isfinite(radius) and radius > 0 and duplicate_tolerance > 0, "Positive probe radius/tolerance required")
    dim = len(registry["parameters"])
    occupied = _pending_coordinates(registry, [*measured, *pending])
    low, high = _bounds(registry)
    candidates = [("neutral_reference", np.zeros(dim))]
    for i in range(dim):
        for sign in (1., -1.):
            x = np.zeros(dim)
            x[i] = min(radius, high[i]) if sign > 0 else max(-radius, low[i])
            candidates.append((f"axis_{registry['parameters'][i]['name']}_{'plus' if sign > 0 else 'minus'}", x))
    result = []
    for label, x in candidates:
        try:
            point = physical_parameters(registry, x)
        except ValueError:
            continue
        if _novel(x, occupied, duplicate_tolerance):
            result.append(dict(kind=label, coordinates=x.tolist(), parameters=point,
                               requires_actual_native_measurement=True))
            occupied.append(x)
    return result


def _independent_probe(registry, anchor, design, occupied, *, radius=1., tolerance=1e-8):
    """Prefer a null/weak singular direction, then unused coordinate axes."""
    dim = len(anchor)
    _, _, vh = np.linalg.svd(design, full_matrices=True)
    directions = [*vh[::-1], *np.eye(dim)]
    low, high = _bounds(registry)
    old_s = np.linalg.svd(design, compute_uv=False)
    rank_cutoff = 1e-10*old_s[0] if len(old_s) and old_s[0] > 0 else 1e-10
    old_rank = int(np.count_nonzero(old_s > rank_cutoff))
    for direction in directions:
        for sign in (1., -1.):
            delta = sign*direction/max(np.max(np.abs(direction)), 1e-15)
            available = [radius]
            for i in range(dim):
                if delta[i] > 1e-15:
                    available.append((high[i]-anchor[i])/delta[i])
                elif delta[i] < -1e-15:
                    available.append((low[i]-anchor[i])/delta[i])
            if registry["phase"] == "bridge":
                rows = registry["parameters"]
                total = sum(row["center"]+row["step"]*anchor[i] for i, row in enumerate(rows))
                change = sum(row["step"]*delta[i] for i, row in enumerate(rows))
                if abs(change) > 1e-15:
                    available.append(((.25-total) if change > 0 else (-.25-total))/change)
            size = min(available)
            if size <= tolerance:
                continue
            x = anchor+size*delta
            if not _novel(x, occupied, tolerance):
                continue
            # A probe must add a missing direction, or improve a near-singular one.
            new_s = np.linalg.svd(np.vstack([design, size*delta]), compute_uv=False)
            if old_rank < dim:
                if np.count_nonzero(new_s > rank_cutoff) <= old_rank:
                    continue
            elif new_s[-1] <= old_s[-1]*(1.+1e-6):
                continue
            try:
                point = physical_parameters(registry, x)
            except ValueError:
                continue
            return dict(coordinates=x.tolist(), parameters=point, direction=delta.tolist(),
                        requires_actual_native_measurement=True, reason="new_independent_or_weak_direction")
    return None


def fit_linear_response(X, Y, metadata, *, registry, anchor_index=0, pending=(),
                        rank_rtol=1e-10, condition_limit=1e6):
    """Fit dY=dX B only when measured local perturbations identify every column."""
    low, _ = _bounds(registry)
    X = _array(X, 2, "normalized measured parameter coordinates")
    _require(len(X) > 0 and X.shape[1] == len(low) and type(anchor_index) is int
             and 0 <= anchor_index < len(X), "Measured design and an actual anchor required")
    _require(math.isfinite(rank_rtol) and rank_rtol > 0 and math.isfinite(condition_limit)
             and condition_limit > 1, "Positive SVD tolerance and condition limit required")
    _require(len(metadata) == len(X), "One trusted metadata record per actual measurement required")
    identity = _metadata_identity(metadata, registry["task"])
    for x in X:
        physical_parameters(registry, x)
    _require(set(Y) == {"accuracy", "DT"}, "Separate signed normalized accuracy and DT cell arrays required")
    residuals = {name: _array(Y[name], 2, f"{name} measured cell residuals") for name in ("accuracy", "DT")}
    _require(all(array.shape[0] == len(X) and array.shape[1] > 0 for array in residuals.values()),
             "Residual row counts must match measured parameter rows")
    design = X-X[anchor_index]
    singular = np.linalg.svd(design, compute_uv=False)
    cutoff = rank_rtol*singular[0] if len(singular) and singular[0] > 0 else rank_rtol
    rank = int(np.count_nonzero(singular > cutoff))
    condition = float(singular[0]/singular[-1]) if rank == X.shape[1] and singular[-1] > 0 else None
    result = dict(schema=FIT_SCHEMA, registry_sha256=registry["registry_sha256"], identity=identity,
        anchor_index=anchor_index, anchor_coordinates=X[anchor_index].tolist(),
        anchor_residuals={name: values[anchor_index].tolist() for name, values in residuals.items()},
        measured_coordinates=X.tolist(), rank=rank, dimensions=X.shape[1], singular_values=singular.tolist(),
        condition_number=condition, condition_limit=condition_limit, coefficients=None,
        predictions_are_not_results=True, actual_measurements=len(X),
        objective="max(mean(abs(accuracy_signed_normalized)),mean(abs(DT_signed_normalized)))")
    if rank != X.shape[1] or condition > condition_limit:
        occupied = [*X, *_pending_coordinates(registry, pending)]
        result.update(status="needs_independent_probe", reason="rank_deficient" if rank != X.shape[1] else "ill_conditioned",
                      suggested_probe=_independent_probe(registry, X[anchor_index], design, occupied))
        return result
    coefficients, errors = {}, {}
    for name, values in residuals.items():
        differences = values-values[anchor_index]
        fitted = np.linalg.lstsq(design, differences, rcond=rank_rtol)[0]
        coefficients[name] = fitted.tolist()
        errors[name] = float(np.sqrt(np.mean((design@fitted-differences)**2)))
    result.update(status="identified_linear_response", coefficients=coefficients, residual_RMSE=errors,
                  suggested_probe=None)
    return result


def _linear_constraints(registry, anchor):
    # The dependent class log gain also belongs to [-.25,.25].
    if registry["phase"] != "bridge":
        return [], []
    rows = registry["parameters"]
    weights = np.array([row["step"] for row in rows])
    total = sum(row["center"]+row["step"]*anchor[i] for i, row in enumerate(rows))
    return [weights, -weights], [.25-total, .25+total]


def propose_local_step(registry, fitted, *, trust_radius=1., l1_penalty=.01, pending=(),
                       duplicate_tolerance=1e-8):
    """LP minimax mean absolute residuals + small L1 step regularization.

    Report predicted J separately from the penalized planning criterion. An
    already measured/pending optimum is withheld rather than relabeled as new.
    """
    low, high = _bounds(registry)
    _require(fitted.get("schema") == FIT_SCHEMA and fitted.get("registry_sha256") == registry["registry_sha256"],
             "Linear response and parameter registry must agree")
    _require(math.isfinite(trust_radius) and trust_radius > 0 and math.isfinite(l1_penalty)
             and 0 <= l1_penalty <= .1 and duplicate_tolerance > 0, "Positive trust radius and small nonnegative L1 penalty required")
    if fitted["status"] != "identified_linear_response":
        return dict(status="needs_independent_probe", proposal=None, diagnostics=fitted,
                    actual_objective_changed=False, predictions_are_not_results=True)
    anchor = _array(fitted["anchor_coordinates"], 1, "anchor coordinates")
    residuals = {name: _array(fitted["anchor_residuals"][name], 1, "anchor residuals") for name in ("accuracy", "DT")}
    coefficients = {name: _array(fitted["coefficients"][name], 2, "linear sensitivity") for name in ("accuracy", "DT")}
    dim = len(anchor)
    _require(dim == len(low) and all(coefficients[name].shape == (dim, len(residuals[name])) for name in residuals),
             "Linear sensitivity dimensions differ")
    # Variables: delta[dim], abs_residuals[nacc+ndt], abs_delta[dim], J[1].
    nacc, ndt = len(residuals["accuracy"]), len(residuals["DT"])
    count = 2*dim+nacc+ndt+1
    abs_step, j_index = dim+nacc+ndt, count-1
    cost = np.zeros(count)
    cost[j_index] = 1.
    cost[abs_step:abs_step+dim] = l1_penalty
    A, b = [], []
    offset = dim
    for name in ("accuracy", "DT"):
        for cell, residual in enumerate(residuals[name]):
            for sign in (1., -1.):
                row = np.zeros(count)
                row[:dim] = sign*coefficients[name][:, cell]
                row[offset+cell] = -1.
                A.append(row)
                b.append(-sign*residual)
        row = np.zeros(count)
        row[offset:offset+len(residuals[name])] = 1./len(residuals[name])
        row[j_index] = -1.
        A.append(row)
        b.append(0.)
        offset += len(residuals[name])
    for i in range(dim):
        for sign in (1., -1.):
            row = np.zeros(count)
            row[i], row[abs_step+i] = sign, -1.
            A.append(row)
            b.append(0.)
    constraint_rows, constraint_bounds = _linear_constraints(registry, anchor)
    for constraint, bound in zip(constraint_rows, constraint_bounds):
        row = np.zeros(count)
        row[:dim] = constraint
        A.append(row)
        b.append(bound)
    delta_bounds = list(zip(np.maximum(low-anchor, -trust_radius), np.minimum(high-anchor, trust_radius)))
    solved = linprog(cost, A_ub=np.asarray(A), b_ub=np.asarray(b),
                     bounds=[*delta_bounds, *[(0., None)]*(nacc+ndt+dim+1)], method="highs",
                     options={"presolve": True})
    _require(solved.success, f"Trust region LP failed: {solved.message}")
    delta = solved.x[:dim]
    point = anchor+delta
    predicted = {name: residuals[name]+delta@coefficients[name] for name in residuals}
    predicted_J = residual_objective(predicted)
    result = dict(status="proposal_requires_native_measurement", proposal=None,
                  predicted_J=predicted_J, anchor_J=residual_objective(residuals),
                  penalized_planning_objective=predicted_J+l1_penalty*float(np.abs(delta).sum()),
                  l1_step_penalty=l1_penalty*float(np.abs(delta).sum()),
                  actual_objective_changed=False, predictions_are_not_results=True)
    occupied = [_array(row, 1, "measured coordinates") for row in fitted["measured_coordinates"]]
    occupied.extend(_pending_coordinates(registry, pending))
    if not _novel(point, occupied, duplicate_tolerance):
        result.update(status="optimum_already_measured_or_pending",
                      suggested_probe=_independent_probe(registry, anchor,
                          np.asarray(fitted["measured_coordinates"])-anchor, occupied, radius=trust_radius))
        return result
    result["proposal"] = dict(coordinates=point.tolist(), normalized_step=delta.tolist(),
        parameters=physical_parameters(registry, point),
        predicted_signed_residuals={name: values.tolist() for name, values in predicted.items()},
        requires_actual_native_measurement=True)
    return result


def expansion_usefulness_gate(record, *, minimum_response=.05, minimum_independent_fraction=.1):
    """Extra coordinates need isolated, promising, independent actual native R3 response."""
    parameter = record.get("parameter")
    result = dict(eligible=False, parameter=parameter, task=None, reasons=[])
    reasons = result["reasons"]
    _require(math.isfinite(minimum_response) and minimum_response > 0
             and 0 < minimum_independent_fraction <= 1, "Positive usefulness thresholds required")
    try:
        _require(parameter in EXPANDED, "Unknown or aliased expanded parameter")
        metadata = record["metadata"]
        primary_metadata = record["primary_probe_metadata"]
        identity = _metadata_identity([metadata, record["baseline_metadata"], *primary_metadata], metadata["task"])
        result["task"] = identity["task"]
        _require(identity["repeat_ids"] == [0, 1, 2], "Matched actual native R3 is required")
        reference, point = record["reference_parameters"], record["parameters"]
        _require(set(reference) == set(point) and {key for key in reference if reference[key] != point[key]} == {parameter},
                 "An isolated actual one-parameter perturbation is required")
        improvements = _array(record["paired_J_improvement"], 1, "paired R3 J improvements")
        _require(improvements.shape == (3,) and np.all(improvements <= 0.) and np.mean(improvements) < 0.
                 and record.get("promising_native_R3") is True, "Promising repeatable actual native R3 improvement is required")
        delta = record["signed_residual_delta"]
        response = np.concatenate([_array(delta[name], 1, f"{name} response") for name in ("accuracy", "DT")])
        basis = _array(record["primary_response_basis"], 2, "measured primary response basis")
        _require(basis.shape == (len(PRIMARY), len(response)) and len(primary_metadata) == len(PRIMARY),
                 "Actual response probes for all four primary parameters are required")
        _require(record.get("primary_probe_parameters") == list(PRIMARY), "Primary basis rows must identify tauE/tauI/w+/inhibition")
        projection = basis.T@np.linalg.lstsq(basis.T, response, rcond=1e-10)[0]
        amplitude = float(np.sqrt(np.mean(response**2)))
        independent = float(np.sqrt(np.mean((response-projection)**2)))
        fraction = independent/amplitude if amplitude > 0 else 0.
        result.update(response_RMS=amplitude, independent_response_RMS=independent, independent_fraction=fraction,
                      native_validation_sha256=metadata["native_validation_sha256"])
        _require(amplitude >= minimum_response and independent >= minimum_response
                 and fraction >= minimum_independent_fraction, "Expanded response is negligible or confounded with existing primary parameters")
        result["eligible"] = True
    except (KeyError, TypeError, ValueError) as error:
        reasons.append(str(error))
    return result
