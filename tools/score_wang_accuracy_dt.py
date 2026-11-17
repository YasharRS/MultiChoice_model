"""Fixed-offset accuracy and DT objective for local and aggregate-only Wang scoring."""

from collections.abc import Mapping
import math
from types import SimpleNamespace

import numpy as np
from scipy.special import rel_entr

from tools.final_wang_kaggle_objective import (
    CHOICE_GUARDS, TASKS, TIERS, TOLERANCE, _available_mean, _intervals, require,
)


SCHEMA = "final_wang_kaggle_accuracy_DT_objective_v1"
SCOPE = "original_source_fold_0_TRAIN"
HELD_SCOPE = "original_source_fold_0_held"
FORMULA = ".5*(accuracy_mae/mAccuracy + DT_mean_mae_s/mDT)"
DT_RULE = "human_DT_s = neural_latency_s + fixed_TRAIN_reference_R1_offset_s"
ERROR_KEYS = {"accuracy_mae": "accuracy", "DT_mean_mae_s": "DT"}


def calibrate_dt(train_target, train_reference_rows):
    """Fit from the preselected human TRAIN cells and matching reference repeat 0."""
    from tools.score_final_wang_additive_dt import fit_offset
    from tools.score_wang_accuracy_rt import _decisions

    native = _decisions(train_target, train_reference_rows)
    require(all(type(row["repeat"]) is int and row["repeat"] == 0 for row in native.rows)
            and len({row["index"] for row in native.rows}) == len(native.rows),
            "DT calibration requires one registered TRAIN reference repeat 0 per image")
    return fit_offset(native, train_target.means["DT"])["offset_s"]


def _scales(margins):
    scales = {name: float(margins[key]) for name, key in ERROR_KEYS.items()}
    require(all(math.isfinite(v) and v > 0 for v in scales.values()),
            "Positive locked human–human accuracy and DT margins are required")
    return scales


def aggregate_target(base_capsule, offset, registration_sha256):
    """Construct the separate human-only summary before the new reference is scored."""
    require(base_capsule.get("contains_individual_or_image_level_human_outcomes") is False,
            "An aggregate-only source target is required")
    target = {key: base_capsule[key] for key in
              ("task", "classes", "images", "image_ids", "observations", "noise_levels", "scope")}
    target.update(
        schema=SCHEMA, formula=FORMULA, DT_rule=DT_RULE, DT_offset_s=None if offset is None else float(offset),
        registration_sha256=registration_sha256, tolerance=TOLERANCE,
        choice_guards=list(CHOICE_GUARDS), error_keys=ERROR_KEYS.copy(),
        contains_individual_or_image_level_human_outcomes=False,
        margins={key: base_capsule["margins"][key] for key in ERROR_KEYS.values()},
        cells=[dict(noise_level=cell["noise_level"], label=cell["label"],
                    choice=list(cell["choice"]), DT=cell["DT"],
                    valid_observations={key: cell["valid_observations"][key] for key in ("choice", "DT")})
               for cell in base_capsule["cells"]],
    )
    checked_target(target, allow_uncalibrated=True)
    return target


def checked_target(target, *, allow_uncalibrated=False):
    """Check coverage, margins and the absence of individual or confidence targets."""
    require(target.get("schema") == SCHEMA and target.get("task") in TASKS
            and target.get("scope") in (SCOPE, HELD_SCOPE) and target.get("formula", FORMULA) == FORMULA
            and target.get("DT_rule", DT_RULE) == DT_RULE and target.get("tolerance") == TOLERANCE
            and target.get("choice_guards") == list(CHOICE_GUARDS) and target.get("error_keys") == ERROR_KEYS
            and target.get("contains_individual_or_image_level_human_outcomes") is False,
            "Use the registered accuracy/DT class-by-noise objective")
    k, all_images, _ = TASKS[target["task"]]
    sources_per_class = 28 if target["scope"] == SCOPE else 8
    images = 5*k*sources_per_class
    observations = images*20
    image_ids, offset = target["image_ids"], target["DT_offset_s"]
    levels, cells = target["noise_levels"], target["cells"]
    digest = target["registration_sha256"]
    require(isinstance(digest, str) and len(digest) == 64 and all(c in "0123456789abcdef" for c in digest)
            and len(target["classes"]) == k and target["images"] == images and target["observations"] == observations
            and isinstance(image_ids, list) and len(image_ids) == images and image_ids == sorted(set(image_ids))
            and all(type(index) is int and index in range(all_images) for index in image_ids)
            and len(levels) == 5 and levels == sorted(set(levels)) and all(0 < noise <= 1 for noise in levels)
            and len(cells) == 5*k and ((offset is None and allow_uncalibrated and target["scope"] == SCOPE)
                                     or (offset is not None and math.isfinite(offset)))
            and set(target["margins"]) == set(ERROR_KEYS.values())
            and all(set(cell) == {"noise_level", "label", "choice", "DT", "valid_observations"}
                    and set(cell["valid_observations"]) == {"choice", "DT"}
                    and all(type(count) is int and 0 < count <= observations
                            for count in cell["valid_observations"].values()) for cell in cells),
            "Each original class/noise cell needs the frozen accuracy and DT aggregates only")
    _scales(target["margins"])
    order = [(cell["noise_level"], cell["label"]) for cell in cells]
    response = np.array([cell["choice"] for cell in cells], dtype=float)
    dt = np.array([cell["DT"] for cell in cells], dtype=float)
    require(order == [(noise, label) for noise in levels for label in range(k)]
            and response.shape == (5*k, k+2) and np.isfinite(response).all() and np.all(response >= 0)
            and np.allclose(response.sum(axis=1), 1., rtol=0, atol=TOLERANCE)
            and np.isfinite(dt).all() and np.all(dt > 0),
            "Invalid choice or DT aggregates for the original class/noise cells")
    return order, response, {"DT": dt}


def _aggregate_view(target):
    order, matrix, means = checked_target(target)
    counts = {key: [cell["valid_observations"][key] for cell in target["cells"]] for key in ("choice", "DT")}
    return SimpleNamespace(k=TASKS[target["task"]][0], groups=order, matrix=matrix, means=means, counts=counts)


def _evaluate(target, matrix, dt, margins, coverage=None):
    human, human_dt = target.matrix, target.means["DT"]
    require(np.isfinite(human).all() and np.isfinite(human_dt).all(),
            "Complete human accuracy and DT support is required")
    labels = np.array([label for _, label in target.groups])
    indices = np.arange(len(labels))
    midpoint = (human + matrix) / 2.
    k = target.k
    metrics = dict(
        choice_jsd=float(np.mean(np.sum(.5*(rel_entr(human, midpoint) + rel_entr(matrix, midpoint)), axis=1))
                         / np.log(2)),
        accuracy_mae=float(np.mean(np.abs(human[indices, labels] - matrix[indices, labels]))),
        max_response_bias=float(np.max(np.abs((human - matrix).mean(axis=0)[:k]))),
        tie_fraction=float(matrix[:, k].mean()), timeout_fraction=float(matrix[:, k+1].mean()),
        DT_mean_mae_s=float(np.mean(np.abs(human_dt - dt))) if np.isfinite(dt).all() else None,
    )
    scales = _scales(margins)
    objective = None
    if metrics["DT_mean_mae_s"] is not None:
        normalized = {key: metrics[key] / scale for key, scale in scales.items()}
        objective = dict(J=float(np.mean(list(normalized.values()))), normalized=normalized)
    conditions = []
    for i, (noise, label) in enumerate(target.groups):
        response = matrix[i]
        cell = dict(
            noise_level=noise, label=label, human_response=human[i].tolist(), model_response=response.tolist(),
            human_accuracy=float(human[i, label]), model_accuracy=float(response[label]),
            tie_fraction=float(response[k]), timeout_fraction=float(response[k+1]),
            human={"DT": float(human_dt[i])}, model={"DT": float(dt[i]) if np.isfinite(dt[i]) else None},
            human_valid_observations={key: int(target.counts[key][i]) for key in ("choice", "DT")},
        )
        if coverage is not None:
            cell["native_paths"], cell["native_unique_decisions"] = map(int, coverage[noise, label])
        conditions.append(cell)
    return dict(metrics=metrics, objective=objective, conditions=conditions)


def score_arm(target, native_rows, margins, offset):
    """Score reviewed local endpoints with the already locked TRAIN offset."""
    from behavioral.research.pooled_observation import _native_group, _pool
    from tools.score_final_wang_additive_dt import native_latency
    from tools.score_wang_accuracy_rt import _decisions

    require(math.isfinite(offset), "Finite locked TRAIN reference DT offset required")
    native = _decisions(target, native_rows)
    group, weights, total = _native_group(native)
    adjusted = native_latency(native) + offset
    invalid = ~np.isfinite(adjusted) | (adjusted <= 0)
    dt = _pool(np.where(invalid, np.nan, adjusted), group, weights, total)
    coverage = {key: [0, 0] for key in target.groups}
    for row in native.rows:
        counts = coverage[row["noise_level"], row["label"]]
        counts[0] += 1
        counts[1] += row["choice"] >= 0
    report = _evaluate(target, native.matrix, dt, margins, coverage)
    return dict(report, native_paths=len(native.rows), native_unique_decisions=len(native.valid_indices),
                invalid_additive_DT_paths=int(invalid.sum()))


def score_no_image(target, margins):
    """Use noise-only human summaries with equal class weights."""
    by_noise = {}
    for level in sorted({level for level, _ in target.groups}):
        ids = [i for i, key in enumerate(target.groups) if key[0] == level]
        by_noise[level] = target.matrix[ids].mean(axis=0), target.means["DT"][ids].mean()
    matrix = np.array([by_noise[level][0] for level, _ in target.groups])
    dt = np.array([by_noise[level][1] for level, _ in target.groups])
    return _evaluate(target, matrix, dt, margins)


def compare_arms(reference, candidate, no_image, margins):
    """Apply the unchanged paired choice guards and separate new objective margins."""
    def coverage(arm):
        return [(r["noise_level"], r["label"], r["native_paths"]) for r in arm["conditions"]]

    require(coverage(reference) == coverage(candidate), "Candidate and reference native coverage must match")
    scales = _scales(margins)
    for arm in (reference, candidate, no_image):
        metrics, objective = arm["metrics"], arm["objective"]
        require(set(metrics) == set(CHOICE_GUARDS) | {"DT_mean_mae_s"},
                "Every arm must be scored under this accuracy/DT objective")
        if objective is not None:
            expected = {key: metrics[key] / scale for key, scale in scales.items()}
            require(set(objective["normalized"]) == set(expected)
                    and all(abs(objective["normalized"][key] - value) <= TOLERANCE for key, value in expected.items())
                    and abs(objective["J"] - np.mean(list(expected.values()))) <= TOLERANCE,
                    "Every arm must use the same locked human–human accuracy and DT margins")
    delta = {key: candidate["metrics"][key] - reference["metrics"][key] for key in CHOICE_GUARDS}
    guards = {key: value <= TOLERANCE for key, value in delta.items()}
    endpoints = {key: candidate["metrics"][key] is not None and candidate["metrics"][key] <= scale + TOLERANCE
                 for key, scale in scales.items()}
    objective = candidate["objective"]
    cost = objective["J"] if objective is not None else None
    better = {name: bool(cost is not None and arm["objective"] is not None
                         and cost < arm["objective"]["J"] - TOLERANCE)
              for name, arm in (("reference", reference), ("no_image", no_image))}
    eligible = all(guards.values()) and all(better.values())
    return dict(J=cost, guard_deltas=delta, matched_reference_choice_guards=guards,
                endpoints_within_pooled_human_margins=endpoints, joint_better_than=better,
                eligible_for_promotion=eligible, passes_scientific_gates=eligible and all(endpoints.values()))


def _native_arrays(target, rows, repeat_ids):
    k = TASKS[target["task"]][0]
    image_ids = set(target["image_ids"])
    per_class = len(image_ids) // (5*k)
    noise_pos = {noise: i for i, noise in enumerate(target["noise_levels"])}
    repeat_pos = {repeat: i for i, repeat in enumerate(repeat_ids)}
    shape = len(repeat_ids), k, per_class, 5
    states = np.full(shape, -1, dtype=int)
    latency = np.full(shape, np.nan)
    unique_sources = [dict() for _ in range(k)]
    source_classes, images_by_id, seen = {}, {}, set()
    for row in rows:
        index, repeat, label, noise, source = (row[key] for key in
                                               ("index", "repeat", "label", "noise_level", "source_id"))
        key = index, repeat
        require(type(index) is int and index in image_ids and type(repeat) is int and repeat in repeat_pos
                and type(label) is int and label in range(k) and noise in noise_pos and key not in seen
                and isinstance(source, str) and bool(source) and source_classes.setdefault(source, label) == label
                and images_by_id.setdefault(index, (source, label, noise)) == (source, label, noise),
                "Duplicate or foreign native image, class, noise or repeat")
        seen.add(key)
        source_index = unique_sources[label].setdefault(source, len(unique_sources[label]))
        require(source_index < per_class, "Too many independent image sources for one class")
        cell = repeat_pos[repeat], label, source_index, noise_pos[noise]
        require(states[cell] == -1, "Native source, noise and repeat must be unique")
        choice, tie, timeout = (row[key] for key in ("choice", "tie", "timeout"))
        require(type(choice) is int and type(tie) is bool and type(timeout) is bool
                and ((choice in range(k) and not (tie or timeout)) or (choice == -1 and tie != timeout)),
                "Native choices, ties and timeouts require their registered categories")
        states[cell] = choice if choice >= 0 else k + int(timeout)
        if choice >= 0:
            raw = row["L_s"]
            require(math.isfinite(raw) and raw >= 0, "Unique decisions need finite native latency")
            latency[cell] = raw
    require(len(seen) == len(image_ids)*len(repeat_ids) and np.all(states >= 0),
            "Every registered split image needs one actual native decision record per repeat")
    return states, latency


def calibrate_dt_aggregate(train_target, train_reference_rows):
    """Fit the single offset from the verified split TRAIN reference repeat 0."""
    _, _, means = checked_target(train_target, allow_uncalibrated=True)
    require(train_target["scope"] == SCOPE and train_target["DT_offset_s"] is None,
            "Only the uncalibrated TRAIN target can fit the DT offset")
    rows = train_reference_rows.values() if isinstance(train_reference_rows, Mapping) else train_reference_rows
    _, latency = _native_arrays(train_target, rows, [0])
    reference = _available_mean(latency, (0, 2)).T.ravel()
    require(np.isfinite(reference).all(), "Reference TRAIN DT cells are incomplete")
    offset = float(np.median(means["DT"] - reference))
    adjusted = latency[np.isfinite(latency)] + offset
    require(np.isfinite(adjusted).all() and (adjusted > 0).all(),
            "The DT offset must give positive times for every unique TRAIN reference decision")
    return offset


def _add_offset(target, states, latency):
    k = TASKS[target["task"]][0]
    dt = latency + target["DT_offset_s"]
    invalid = (states < k) & (~np.isfinite(dt) | (dt <= 0))
    dt[invalid] = np.nan
    return dt, invalid


def native_arm(target, rows, repeat_ids=None):
    """Evaluate a verified complete stimulus grid using only frozen aggregates."""
    view = _aggregate_view(target)
    rows = list(rows.values() if isinstance(rows, Mapping) else rows)
    repeats = sorted({row["repeat"] for row in rows}) if repeat_ids is None else list(repeat_ids)
    require(bool(repeats) and repeats == sorted(set(repeats))
            and all(type(rep) is int and rep in range(10) for rep in repeats), "Invalid native repeat IDs")
    states, latency = _native_arrays(target, rows, repeats)
    dt, invalid = _add_offset(target, states, latency)
    matrix = np.eye(view.k+2)[states].mean(axis=(0, 2)).transpose(1, 0, 2).reshape(-1, view.k+2)
    prediction = _available_mean(dt, (0, 2)).T.ravel()
    prediction[invalid.any(axis=(0, 2)).T.ravel()] = np.nan
    unique = (states < view.k).sum(axis=(0, 2)).T.ravel()
    per_cell = len(rows) // len(view.groups)
    coverage = dict(zip(view.groups, [(per_cell, count) for count in unique], strict=True))
    report = _evaluate(view, matrix, prediction, target["margins"], coverage)
    return dict(report, native_paths=len(rows), native_unique_decisions=int(unique.sum()),
                invalid_additive_DT_paths=int(invalid.sum()))


def no_image_arm(target):
    return score_no_image(_aggregate_view(target), target["margins"])


def _report(target, repeats, arms, reference, candidate):
    return dict(task=target["task"], repeats=repeats, scope=target["scope"], arms=arms,
                status="scored" if candidate else "scored_reference",
                registration_sha256=target["registration_sha256"], margins=target["margins"],
                original_observations=target["observations"], complete_coverage=True,
                actual_native_objective=reference["objective"] is not None,
                confidence_in_objective=False, RT_scored=False, observer_refits=0)


def score(target, rows, repeats):
    require(repeats in TIERS and str(repeats) in target["reference_arms"], "Matched native reference tier missing")
    candidate = native_arm(target, rows, range(repeats))
    reference = target["reference_arms"][str(repeats)]
    no_image = no_image_arm(target)
    arms = dict(candidate=candidate, reference=reference, no_image=no_image)
    result = _report(target, repeats, arms, reference, candidate=True)
    comparison = compare_arms(reference, candidate, no_image, target["margins"])
    result.update(comparison)
    if candidate["objective"] is None or not result["actual_native_objective"]:
        result.update(status="invalid_additive_DT_or_missing_endpoint", J=None, actual_native_objective=False)
    return dict(result, pooled_fit_accepted=repeats == 10 and comparison["passes_scientific_gates"])


def score_reference(target, repeats):
    require(repeats in TIERS and str(repeats) in target["reference_arms"], "Verified matched reference tier missing")
    reference = target["reference_arms"][str(repeats)]
    no_image = no_image_arm(target)
    result = _report(target, repeats, dict(reference=reference, no_image=no_image), reference, candidate=False)
    comparison = compare_arms(reference, reference, no_image, target["margins"])
    result.update(comparison)
    return dict(result, reference_acceptance_thresholds_met=bool(repeats == 10
                and comparison["joint_better_than"]["no_image"]
                and all(comparison["endpoints_within_pooled_human_margins"].values())))


def paired_R3(target, rows):
    rows = list(rows.values() if isinstance(rows, Mapping) else rows)
    pooled = score(target, rows, 3)
    paired = []
    for repeat in range(3):
        arm = native_arm(target, [row for row in rows if row["repeat"] == repeat], [repeat])
        ref = target["reference_repeats"][str(repeat)]
        a, b = arm["objective"], ref["objective"]
        paired.append(dict(
            repeat=repeat, paired_J_delta=None if a is None or b is None else a["J"] - b["J"],
            paired_guard_deltas={key: arm["metrics"][key] - ref["metrics"][key] for key in CHOICE_GUARDS},
        ))
    wins = sum(row["paired_J_delta"] is not None and row["paired_J_delta"] < -TOLERANCE for row in paired)
    return dict(status="R3_reviewed_paired_full_corpus", pooled_score=pooled, per_repeat_comparisons=paired,
                improved_pairs=wins, eligible_to_lock=pooled["eligible_for_promotion"] and wins >= 2)


def neural_intervals(target, rows, repeats, *, draws=2000, seed=20261117):
    """Resample actual whole-stimulus neural repeats for accuracy and DT."""
    view = _aggregate_view(target)
    require(repeats in TIERS and type(draws) is int and draws > 0, "Use a registered native repeat tier")
    states, latency = _native_arrays(
        target, rows.values() if isinstance(rows, Mapping) else rows, range(repeats))
    dt, invalid = _add_offset(target, states, latency)
    require(not invalid.any(), "Invalid native DT cannot produce error bars")
    accuracy = 100.*(states == np.arange(view.k)[None, :, None, None])
    values = np.stack((accuracy, dt), axis=-1)
    point = _available_mean(values, (0, 2))
    omissions = 100.*np.stack((states == view.k, states == view.k+1), axis=-1).mean(axis=(1, 2))
    sample, omission_sample = None, None
    if repeats > 1:
        sums = np.nansum(values, axis=2)
        counts = np.isfinite(values).sum(axis=2)
        draw = np.random.default_rng(seed).integers(repeats, size=(draws, repeats))
        support = counts[draw].sum(axis=1)
        sample = np.divide(sums[draw].sum(axis=1), support, out=np.full(support.shape, np.nan), where=support > 0)
        omission_sample = omissions[draw].mean(axis=1)
    return dict(by_class=_intervals(point, sample),
                pooled=_intervals(point.mean(axis=0), sample.mean(axis=1) if sample is not None else None),
                omissions=_intervals(omissions.mean(axis=0), omission_sample), repeats=repeats, draws=draws, seed=seed)
