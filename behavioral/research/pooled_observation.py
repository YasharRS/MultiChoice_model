"""Fast, fold-restricted calibration of pooled arithmetic behavioral means.

The seven-parameter report model is unchanged.  Mean DT/RT identify only two
effective coefficients, so TRAIN moment dispersions are held fixed and the two
mean coefficients are fitted by a bounded L1 linear program.  No circuit,
connector, choice, or missing neural response is fitted or manufactured here.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time
import warnings

import numpy as np
from scipy.optimize import linprog, minimize
from scipy.special import expit, logit, rel_entr

from behavioral.pilot.observation import (
    BOUNDS, balanced_weights, parameter_report, quadrature, weighted_quantile,
)

FIELDS = {"DT": "decision_time_s", "RT": "reaction_time_s", "C": "confidence_0_100"}
VALIDITY = {"choice": "valid_choice", "DT": "valid_DT", "RT": "valid_RT", "C": "valid_C"}


def truth(value):
    if isinstance(value, str):
        if value not in ("True", "False", "true", "false", "1", "0"):
            raise ValueError("Explicit boolean value required")
        return value.lower() in ("true", "1")
    return bool(value)


def endpoint_valid(row, name):
    if VALIDITY[name] in row and not truth(row[VALIDITY[name]]):
        return False
    try:
        value = float(row["choice_vision"] if name == "choice" else row[FIELDS[name]])
    except (ValueError, TypeError, KeyError):
        return False
    if not math.isfinite(value):
        return False
    if name == "choice":
        return value == int(value) and value >= 0
    return 0 <= value <= 100 if name == "C" else value > 0


def condition(row, human):
    return float(row["noise_level"]), int(row["true_label_vision"] if human else row["label"])


def normalized_rows(rows, k):
    result = []
    for source in rows:
        row = dict(source)
        if "source_context_valid" in row and not truth(row["source_context_valid"]):
            continue
        noise, label = condition(row, True)
        if not math.isfinite(noise) or noise <= 0 or not 0 <= label < k:
            raise ValueError("Human fitting requires valid noisy stimulus/class identity")
        if not row.get("subject_id") or not row.get("source_id"):
            raise ValueError("Subject/source identities are required for balanced pooling")
        row.update(noise_level=noise, true_label_vision=label)
        if endpoint_valid(row, "choice"):
            row["choice_vision"] = int(float(row["choice_vision"]))
            if row["choice_vision"] >= k:
                raise ValueError("Choice is outside this task")
        for name, field in FIELDS.items():
            if endpoint_valid(row, name):
                row[field] = float(row[field])
        result.append(row)
    if not result:
        raise ValueError("No valid source-context rows")
    return result


@dataclass
class PooledTarget:
    rows: list
    k: int
    groups: list
    matrix: np.ndarray
    means: dict
    counts: dict
    norms: dict


def make_target(rows, k, *, norms):
    """Endpoint-specific masks never remove another valid human outcome."""
    if any(key not in norms or not math.isfinite(float(norms[key])) or float(norms[key]) <= 0
           for key in ("choice_jsd", "DT", "RT", "C")):
        raise ValueError("Positive TRAIN-registered choice/DT/RT/C scales required")
    rows = normalized_rows(rows, k)
    groups = sorted({condition(r, True) for r in rows})
    gi = {g: i for i, g in enumerate(groups)}
    matrix = np.full((len(groups), k + 2), np.nan)
    means, counts = {}, {}
    for name in ("choice", *FIELDS):
        valid = [r for r in rows if endpoint_valid(r, name)]
        weights = balanced_weights(valid, True) if valid else np.array([])
        totals = np.zeros(len(groups)); sums = np.zeros(len(groups)); n = np.zeros(len(groups), int)
        if name == "choice":
            values = np.zeros_like(matrix)
        for r, w in zip(valid, weights):
            index = gi[condition(r, True)]
            totals[index] += w; n[index] += 1
            if name == "choice":
                values[index, r["choice_vision"]] += w
            else:
                sums[index] += w * r[FIELDS[name]]
        keep = totals > 0
        if name == "choice":
            matrix[keep] = values[keep] / totals[keep, None]
        else:
            means[name] = np.divide(sums, totals, out=np.full(len(groups), np.nan), where=keep)
        counts[name] = n.tolist()
    return PooledTarget(rows, k, groups, matrix, means, counts,
                        {key: float(norms[key]) for key in ("choice_jsd", *FIELDS)})


def _human_values(target, name):
    rows = [r for r in target.rows if endpoint_valid(r, name)]
    return rows, balanced_weights(rows, True) if rows else np.array([])


def fit_histogram(target, native):
    """Deterministic weighted empirical midranks; both CDFs are TRAIN only."""
    rows, human_weights = _human_values(target, "C")
    if not rows or not len(native.valid_indices):
        raise ValueError("Confidence calibration needs human C and unique neural choices")
    raw = np.expm1(native.log_gap)
    weights = native.weights[native.valid_indices]
    x, inverse = np.unique(raw, return_inverse=True)
    mass = np.bincount(inverse, weights=weights)
    cdf = (np.cumsum(mass) - .5 * mass) / mass.sum()
    y = weighted_quantile([r[FIELDS["C"]] for r in rows], human_weights, cdf)
    return dict(kind="histogram", x=x.tolist(), y=y.tolist(), source_midrank=cdf.tolist(),
                algorithm="weighted empirical midrank and monotone interpolation; endpoint clamp",
                source_unique_scores=len(x), degenerate=len(x) == 1,
                common_across_classes_noise=True, learned_on="TRAIN only")


def _weighted_stats(values, weights):
    values, weights = np.asarray(values, float), np.asarray(weights, float)
    mean = float(np.average(values, weights=weights))
    return mean, float(np.average((values - mean) ** 2, weights=weights))


def initial_theta(target, native):
    if not len(native.valid_indices):
        raise ValueError("No unique neural responses to calibrate")
    drows, dw = _human_values(target, "DT")
    crows, cw = _human_values(target, "C")
    paired = [r for r in target.rows if endpoint_valid(r, "DT") and endpoint_valid(r, "RT")
              and r[FIELDS["RT"]] >= r[FIELDS["DT"]]
              and ("valid_time_pair" not in r or truth(r["valid_time_pair"]))]
    if not drows or not crows or not paired:
        raise ValueError("TRAIN moments need valid DT, C and time-pair observations")
    nw = native.weights[native.valid_indices]
    md, vd = _weighted_stats(np.log([r[FIELDS["DT"]] for r in drows]), dw)
    ml, vl = _weighted_stats(native.log_latency, nw)
    mm, vm = _weighted_stats(np.log(np.maximum([r[FIELDS["RT"]] - r[FIELDS["DT"]]
                                               for r in paired], .0001)), balanced_weights(paired, True))
    mc, vc = _weighted_stats(logit(np.clip(np.array([r[FIELDS["C"]] for r in crows]) / 100,
                                          1e-6, 1 - 1e-6)), cw)
    mg, vg = _weighted_stats(native.log_gap, nw)
    return np.clip([md - ml, np.sqrt(max(0, vd - vl)), mm, np.sqrt(vm),
                    mc - mg, 1., np.sqrt(max(0, vc - vg))], BOUNDS[:, 0], BOUNDS[:, 1])


def _native_group(native):
    ids = {g: i for i, g in enumerate(native.groups)}
    group = np.array([ids[condition(native.rows[i], False)] for i in native.valid_indices], int)
    weights = native.weights[native.valid_indices]
    total = np.bincount(group, weights=weights, minlength=len(native.groups))
    return group, weights, total


def _pool(values, group, weights, total):
    sums = np.bincount(group, weights=weights * np.asarray(values), minlength=len(total))
    return np.divide(sums, total, out=np.full(len(total), np.nan), where=total > 0)


def predict_means(native, theta, confidence):
    theta = np.asarray(theta, float)
    if (theta.shape != (7,) or not np.isfinite(theta).all() or
            np.any(theta < BOUNDS[:, 0] - 1e-12) or np.any(theta > BOUNDS[:, 1] + 1e-12)):
        raise ValueError("Report parameters outside existing registered model bounds")
    group, weights, total = _native_group(native)
    z = quadrature(0)
    dt = np.exp(native.log_latency + theta[0]) * np.exp(theta[1] * z[:, 0]).mean()
    completion = np.exp(theta[2] + theta[3] * z[:, 1]).mean()
    if confidence["kind"] == "histogram":
        c = np.interp(np.expm1(native.log_gap), confidence["x"], confidence["y"])
    elif confidence["kind"] == "parametric":
        c = (100 * expit(theta[4] + theta[5] * native.log_gap[:, None]
                         + theta[6] * z[None, :, 2])).mean(axis=1)
    else:
        raise ValueError("Unknown confidence map")
    return {"DT": _pool(dt, group, weights, total),
            "RT": _pool(dt + completion, group, weights, total),
            "C": _pool(c, group, weights, total)}


def _mae(truth, prediction, scale):
    observed = np.isfinite(truth)
    available = observed & np.isfinite(prediction)
    missing = observed & ~np.isfinite(prediction)
    if not observed.any():
        return dict(raw=None, standardized=1., observed_groups=0, missing_model_groups=0)
    errors = np.abs(truth[available] - prediction[available])
    value = (errors.sum() / scale + missing.sum()) / observed.sum()
    return dict(raw=float(errors.mean()) if len(errors) else None, standardized=float(value),
                observed_groups=int(observed.sum()), missing_model_groups=int(missing.sum()))


def score(target, native, calibration):
    if target.groups != native.groups:
        raise ValueError("Human/model class-noise condition coverage differs")
    means = predict_means(native, calibration["theta"], calibration["confidence"])
    valid = np.isfinite(target.matrix).all(axis=1)
    if not valid.any():
        raise ValueError("No observed human choice distributions")
    h, m = target.matrix[valid], native.matrix[valid]
    midpoint = .5 * (h + m)
    jsd = float(np.mean(np.sum(.5 * rel_entr(h, midpoint) + .5 * rel_entr(m, midpoint), axis=1)) / np.log(2))
    labels = np.array([g[1] for g in target.groups])[valid]
    accuracy_mae = float(np.mean(np.abs(h[np.arange(len(h)), labels] - m[np.arange(len(m)), labels])))
    errors = {name: _mae(target.means[name], means[name], target.norms[name]) for name in FIELDS}
    choice = jsd / target.norms["choice_jsd"]
    time_error = .5 * (errors["DT"]["standardized"] + errors["RT"]["standardized"])
    conf = errors["C"]["standardized"]
    curves = []
    for i, (noise, label) in enumerate(target.groups):
        curves.append(dict(noise_level=noise, label=label,
            human={n:float(target.means[n][i]) if np.isfinite(target.means[n][i]) else None for n in FIELDS},
            model={n:float(means[n][i]) if np.isfinite(means[n][i]) else None for n in FIELDS},
            human_accuracy=float(target.matrix[i, label]) if valid[i] else None,
            model_accuracy=float(native.matrix[i, label]),
            unique_fraction=float(native.matrix[i, :native.k].sum())))
    return dict(total=float((choice + time_error + conf) / 3), choice_jsd=jsd,
                choice_standardized=choice, accuracy_mae=accuracy_mae,
                DT_mean_mae_s=errors["DT"]["raw"], RT_mean_mae_s=errors["RT"]["raw"],
                C_mean_mae=errors["C"]["raw"], time_standardized=float(time_error),
                confidence_standardized=float(conf), endpoint_errors=errors,
                human_trials=len(target.rows), human_valid_counts=target.counts,
                native_paths=len(native.rows), unique_native_responses=len(native.valid_indices),
                curves=curves, human_response_matrix=[[float(v) if np.isfinite(v) else None for v in row]
                                                     for row in target.matrix],
                native_response_matrix=native.matrix.tolist(),
                condition_groups=[list(g) for g in target.groups], observation_integration_points=64,
                integration_points_are_not_native_repetitions=True,
                estimand="balanced arithmetic means in seconds/original confidence points",
                interpretation="summary matching; not an exact image likelihood")


def fit_staged(target, native, kind, *, deadline=None, max_nfev=400, progress=None):
    """Two mean-time coefficients first, then common confidence calibration."""
    if kind not in ("histogram", "parametric"):
        raise ValueError(kind)
    started = time.monotonic()
    def check(stage):
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("Pooled calibration deadline")
        if progress:
            progress(dict(stage=stage, elapsed_seconds=time.monotonic() - started))
    check("train_moments")
    theta = initial_theta(target, native)
    confidence = fit_histogram(target, native) if kind == "histogram" else {"kind":"parametric"}
    initial = score(target, native, dict(theta=theta, confidence=confidence))
    group, weights, total = _native_group(native)
    lmean = _pool(np.exp(native.log_latency), group, weights, total)
    equations, targets, penalty = [], [], []
    for name in ("DT", "RT"):
        keep = np.isfinite(target.means[name]) & np.isfinite(lmean)
        if not keep.any():
            raise ValueError("No covered condition for time calibration")
        for index in np.flatnonzero(keep):
            equations.append([lmean[index], float(name == "RT")])
            targets.append(target.means[name][index])
            penalty.append(1. / (2 * int(np.isfinite(target.means[name]).sum()) * target.norms[name]))
    design = np.asarray(equations); y = np.asarray(targets); count = len(y)
    z = quadrature(0)
    fd = float(np.exp(theta[1] * z[:, 0]).mean())
    fm = float(np.exp(theta[3] * z[:, 1]).mean())
    bounds = [(float(np.exp(BOUNDS[0, 0]) * fd), float(np.exp(BOUNDS[0, 1]) * fd)),
              (float(np.exp(BOUNDS[2, 0]) * fm), float(np.exp(BOUNDS[2, 1]) * fm))] + [(0, None)] * count
    a = np.vstack([np.column_stack([design, -np.eye(count)]),
                   np.column_stack([-design, -np.eye(count)])])
    b = np.r_[y, -y]
    options = {"threads":1}
    if deadline is not None:
        options["time_limit"] = max(.001, deadline - time.monotonic())
    check("mean_time_linear_program")
    # scipy forwards the native HiGHS threads option while warning it is not
    # enumerated in scipy's public option list. Retain one-thread execution.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options detected:.*threads")
        result = linprog(np.r_[0., 0., penalty], A_ub=a, b_ub=b, bounds=bounds,
                         method="highs", options=options)
    if not result.success:
        return dict(status="time_fit_failed", time_solver_message=result.message,
                    wall_seconds=time.monotonic() - started)
    theta[0] = np.log(result.x[0] / fd); theta[2] = np.log(result.x[1] / fm)
    theta = np.clip(theta, BOUNDS[:, 0], BOUNDS[:, 1])
    time_score = score(target, native, dict(theta=theta, confidence=confidence))
    if time_score["time_standardized"] > initial["time_standardized"] + 1e-8:
        return dict(status="time_fit_regression", wall_seconds=time.monotonic() - started)
    confidence_attempt = dict(status="deterministic_train_histogram", evaluations=0)
    if kind == "parametric":
        check("confidence_parameter_fit")
        last = time.monotonic(); calls = 0
        start = theta[4:].copy()
        start_value = time_score["confidence_standardized"]
        # Only confidence varies here. Reuse native grouping instead of
        # rebuilding choice/time summaries and JSON curves at every evaluation.
        gap, zc = native.log_gap[:, None], z[None, :, 2]
        def objective(values):
            nonlocal calls, last
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("Confidence parameter deadline")
            calls += 1
            predicted = (100 * expit(values[0] + values[1] * gap + values[2] * zc)).mean(axis=1)
            value = _mae(target.means["C"], _pool(predicted, group, weights, total), target.norms["C"])["standardized"]
            if progress and time.monotonic() - last > 5:
                check("confidence_parameter_fit"); last = time.monotonic()
            return value
        fit = minimize(objective, start, method="Powell", bounds=BOUNDS[4:],
                       options=dict(maxfev=int(max_nfev), maxiter=60, xtol=1e-4, ftol=1e-5))
        accepted = bool(fit.success and np.isfinite(fit.fun) and fit.fun <= start_value + 1e-8)
        confidence_attempt = dict(status="converged" if accepted else "nonconverged_or_regressed",
                                  evaluations=calls, message=str(fit.message),
                                  start_objective=float(start_value), objective=float(fit.fun))
        if not accepted:
            return dict(status="confidence_fit_failed", confidence_attempt=confidence_attempt,
                        wall_seconds=time.monotonic() - started)
        theta[4:] = fit.x
    check("calibration_complete")
    calibration = dict(status="converged", theta=theta.tolist(), confidence=confidence,
        parameters=parameter_report(theta), confidence_attempt=confidence_attempt,
        training=score(target, native, dict(theta=theta, confidence=confidence)),
        time_solver=dict(kind="bounded_L1_linear_program", status=int(result.status),
                         effective_DT_multiplier=float(result.x[0]),
                         effective_completion_mean_s=float(result.x[1])),
        shape_parameters=dict(source="TRAIN moments; fixed during mean calibration",
                              sigma_D=float(theta[1]), sigma_completion=float(theta[3]),
                              identified_from_means=False),
        fitted_free_parameters=2 + (3 if kind == "parametric" else 0),
        wall_seconds=time.monotonic() - started)
    if calibration["training"]["total"] > initial["total"] + 1e-8:
        raise RuntimeError("Accepted staged calibration regressed from its initial point")
    return calibration
