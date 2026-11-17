"""Score reviewed native Wang decisions under a pooled accuracy and RT objective."""

from collections.abc import Mapping
from dataclasses import dataclass, replace

from tools.score_final_wang_additive_dt import fit_offset, native_latency
from tools.score_final_wang_fit import GUARDS, TOL, choice_only, curves

import numpy as np

from behavioral.pilot.observation import balanced_weights, choice_matrix
from behavioral.research.pooled_observation import _native_group, _pool


FORMULA = ".5*(accuracy_mae/mAccuracy + RT_mean_mae_s/mRT)"
RT_RULE = "human_RT_s = neural_latency_s + fixed_reference_R1_offset_s"
ERROR_KEYS = {"accuracy_mae": "accuracy", "RT_mean_mae_s": "RT"}


@dataclass
class _Decisions:
    rows: list
    weights: np.ndarray
    groups: list
    matrix: np.ndarray
    valid_indices: np.ndarray


def _decisions(target, native_rows):
    rows = list(native_rows.values() if isinstance(native_rows, Mapping) else native_rows)
    if not rows:
        raise ValueError("Reviewed noisy native paths are required")
    for row in rows:
        choice, tie, timeout = row["choice"], row["tie"], row["timeout"]
        if (type(choice) is not int or type(tie) is not bool or type(timeout) is not bool
                or not ((0 <= choice < target.k and not (tie or timeout)) or (choice == -1 and tie != timeout))):
            raise ValueError("Native choice, tie and timeout must be recorded exactly")
        if choice >= 0 and (not np.isfinite(row["L_s"]) or row["L_s"] < 0):
            raise ValueError("Unique native choices require finite nonnegative neural latency")
    weights = balanced_weights(rows, False)
    groups, matrix = choice_matrix(rows, target.k, False, weights)
    if groups != list(target.groups):
        raise ValueError("Native and human class/noise coverage differ")
    valid = np.array([i for i, row in enumerate(rows) if row["choice"] >= 0], dtype=int)
    return _Decisions(rows, weights, groups, matrix, valid)


def calibrate_rt(target, reference_rows):
    """Return the equal-cell L1 offset of the frozen archived reference R1."""
    native = _decisions(target, reference_rows)
    if (any(type(row["repeat"]) is not int or row["repeat"] != 0 for row in native.rows)
            or len({row["index"] for row in native.rows}) != len(native.rows)):
        raise ValueError("RT calibration requires one reference repeat 0 per image")
    return fit_offset(native, target.means["RT"])["offset_s"]


def _margins(margins):
    scales = {metric: float(margins[key]) for metric, key in ERROR_KEYS.items()}
    if any(not np.isfinite(scale) or scale <= 0 for scale in scales.values()):
        raise ValueError("Positive frozen human–human accuracy and RT margins are required")
    return scales


def _arm(target, matrix, rt, margins, coverage=None):
    scales = _margins(margins)
    human_rt = target.means["RT"]
    if not np.isfinite(target.matrix).all() or not np.isfinite(human_rt).all():
        raise ValueError("Human accuracy and RT must have support in every class/noise cell")
    metrics = choice_only(target, matrix)
    metrics["RT_mean_mae_s"] = float(np.mean(np.abs(human_rt - rt))) if np.isfinite(rt).all() else None
    objective = None
    if metrics["RT_mean_mae_s"] is not None:
        normalized = {key: metrics[key] / scale for key, scale in scales.items()}
        objective = dict(J=float(np.mean(list(normalized.values()))), normalized=normalized)
    rt_target = replace(target, means={"RT": human_rt},
                        counts={n: target.counts[n] for n in ("choice", "RT")})
    return dict(metrics=metrics, objective=objective,
                conditions=curves(rt_target, {"matrix": matrix, "means": {"RT": rt}}, coverage))


def score_arm(target, native_rows, margins, offset):
    """Compute accuracy and RT using the frozen calibration and actual native choices."""
    native = _decisions(target, native_rows)
    if not np.isfinite(offset):
        raise ValueError("Finite frozen reference RT offset required")
    group, weights, total = _native_group(native)
    latency = native_latency(native) + offset
    invalid = ~np.isfinite(latency) | (latency <= 0)
    # Keep choices and expose unsupported RT cells without substituting a time.
    rt = _pool(np.where(invalid, np.nan, latency), group, weights, total)
    observed = {key: [0, 0] for key in target.groups}
    for row in native.rows:
        count = observed[row["noise_level"], row["label"]]
        count[0] += 1
        count[1] += row["choice"] >= 0
    return dict(_arm(target, native.matrix, rt, margins, observed),
                native_paths=len(native.rows), native_unique_decisions=len(native.valid_indices),
                invalid_additive_RT_paths=int(invalid.sum()))


def score_no_image(target, margins):
    """Same-cohort no-image control with equal class weights within each noise."""
    by_noise = {}
    for level in sorted({level for level, _ in target.groups}):
        ids = [i for i, key in enumerate(target.groups) if key[0] == level]
        by_noise[level] = target.matrix[ids].mean(axis=0), target.means["RT"][ids].mean()
    matrix = np.array([by_noise[level][0] for level, _ in target.groups])
    rt = np.array([by_noise[level][1] for level, _ in target.groups])
    return _arm(target, matrix, rt, margins)


def compare_arms(reference, candidate, no_image, margins):
    """Compare already matched arms at the same native repetition tier."""
    def coverage(arm):
        return [(r["noise_level"], r["label"], r["native_paths"]) for r in arm["conditions"]]

    if coverage(reference) != coverage(candidate):
        raise ValueError("Candidate and reference need the same stimulus and repetition coverage")
    deltas = {key: candidate["metrics"][key] - reference["metrics"][key] for key in GUARDS}
    guards = {key: delta <= TOL for key, delta in deltas.items()}
    limits = {
        key: candidate["metrics"][key] is not None and candidate["metrics"][key] <= limit + TOL
        for key, limit in _margins(margins).items()
    }
    objective = candidate["objective"]
    cost = objective["J"] if objective is not None else None
    better = {
        name: bool(cost is not None and arm["objective"] is not None
                   and cost < arm["objective"]["J"] - TOL)
        for name, arm in (("reference", reference), ("no_image", no_image))
    }
    eligible = all(guards.values()) and all(better.values())
    return dict(J=cost, guard_deltas=deltas, matched_reference_choice_guards=guards,
                endpoints_within_pooled_human_margins=limits, joint_better_than=better,
                eligible_for_promotion=eligible, passes_scientific_gates=eligible and all(limits.values()))
