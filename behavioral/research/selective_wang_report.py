"""Held-object comparison for selective Conv3 pools and the Wang circuit."""

import numpy as np


REFERENCE = "reference"
PRIMARY = "human_normalized_refit"
FINAL_PRIMARY = "final_normalized_refit"
ARMS = (REFERENCE, "visual_fixed", "visual_refit", "human_raw_fixed", "human_raw_refit",
        "human_normalized_fixed", PRIMARY)
GUARDS = ("dJSD", "dAccuracy", "dEasyMAE", "dUnresolved", "dFocal")


def _factorial_arms(primary):
    if primary not in (PRIMARY, FINAL_PRIMARY):
        raise ValueError("Unknown primary selective-Wang arm")
    prefix = primary.removesuffix("_normalized_refit")
    return (f"{prefix}_raw_fixed", f"{prefix}_raw_refit", f"{prefix}_normalized_fixed", primary)


def _factorial_contrasts(names):
    raw_fixed, raw_refit, normalized_fixed, normalized_refit = names
    return {
        "normalization_with_fixed_wang": {normalized_fixed: 1, raw_fixed: -1},
        "normalization_with_refit_wang": {normalized_refit: 1, raw_refit: -1},
        "refit_wang_with_raw_counts": {raw_refit: 1, raw_fixed: -1},
        "refit_wang_with_normalized_counts": {normalized_refit: 1, normalized_fixed: -1},
        "interaction": {normalized_refit: 1, raw_refit: -1, normalized_fixed: -1, raw_fixed: 1},
    }


def _validate_seeds(seeds):
    if len(seeds) != 3 or len(set(seeds)) != 3 or any(type(seed) is not int or seed <= 0 for seed in seeds):
        raise ValueError("Expected three distinct positive integer evaluation seeds")


def _validate_paths(fold, seeds):
    calibration = set(fold["split"]["train_panel"])
    held = set(fold["split"]["held"])
    if REFERENCE not in fold["paths"]:
        raise ValueError("Every reported fold requires reference paths")
    scope = calibration | held
    expected_held = {(image, repeat) for image in held for repeat in range(len(seeds))}
    calibrated_repeats = None
    for name, bank in fold["paths"].items():
        current = set()
        current_held = set()
        for row in bank:
            image, repeat = row["index"], row["repeat"]
            key = (image, repeat)
            if key in current or image not in scope or type(repeat) is not int or repeat < 0:
                raise ValueError(f"Unexpected or duplicated native path in arm {name}")
            current.add(key)
            if image in held:
                if repeat >= len(seeds) or row.get("seed") != seeds[repeat]:
                    raise ValueError(f"Native held seed does not match the paired seed in arm {name}")
                current_held.add(key)
        if current_held != expected_held:
            raise ValueError(f"Three paired held paths are required for every image in arm {name}")
        current_calibration = current - current_held
        if calibrated_repeats is None:
            calibrated_repeats = current_calibration
        if {image for image, _ in current_calibration} != calibration or current_calibration != calibrated_repeats:
            raise ValueError(f"Calibration paths are missing or unpaired in arm {name}")


def _validate_folds(rows, folds, seeds, expected_folds):
    _validate_seeds(seeds)
    if not folds or expected_folds < 1 or len(folds) > expected_folds:
        raise ValueError("Expected at least one fold within the configured fold count")
    indices = [fold["fold"] for fold in folds]
    if len(set(indices)) != len(indices) or not set(indices) <= set(range(expected_folds)):
        raise ValueError("Fold identities must be distinct and within the expected range")
    objects = [row["object_id"] if "object_id" in row else row["source_id"].rsplit("-", 2)[0] for row in rows]
    used = set()
    for fold in folds:
        split = fold["split"]
        groups = [list(split[name]) for name in ("train", "validation", "held", "train_panel")]
        if any(not group or len(group) != len(set(group)) or any(type(i) is not int or not 0 <= i < len(rows)
               for i in group) for group in groups):
            raise ValueError("Fold scopes must be nonempty unique lists of valid image indices")
        train, validation, held, calibration = map(set, groups)
        group_objects = [{objects[i] for i in scope} for scope in (train, validation, held)]
        if not calibration <= train or any(a & b for i, a in enumerate(group_objects) for b in group_objects[:i]):
            raise ValueError("A physical object crossed a fold boundary or calibration is outside TRAIN")
        held_objects = group_objects[2]
        if used & held_objects or any(objects[i] in held_objects and i not in held for i in range(len(rows))):
            raise ValueError("A physical object was partly held out or held out in more than one fold")
        used |= held_objects
        _validate_paths(fold, seeds)
    if len(folds) == expected_folds and used != set(objects):
        raise ValueError("The complete fold set does not hold out every physical object")


def _mask_common_support(prepared):
    """Use comparable time/confidence support for a set of contrasts."""
    models = prepared["models"]
    report = np.logical_and.reduce([np.isfinite(model["report"]).all(axis=1) for model in models.values()])
    conditional = np.logical_and.reduce([
        np.isfinite(model["conditional"]).all(axis=2) for model in models.values()])
    return dict(prepared, models={name: dict(model, report=np.where(report[:, None], model["report"], np.nan),
                    conditional=np.where(conditional[:, :, None], model["conditional"], np.nan))
                    for name, model in models.items()})


def _prepare(metrics, task, rows, human, folds, names):
    before, after = names[:2]
    parts = []
    for fold in folds:
        split = fold["split"]
        part = metrics.prepare(task, rows, human, {name: fold["paths"][name] for name in names}, before, after,
                               split["train_panel"], split["held"], matched_observer_arms=names)
        parts.append(_mask_common_support(part) if len(names) > 2 else part)
    prepared = metrics.stitch_prepared(parts, before=before, after=after)
    return prepared, [{"fold": fold["fold"], "parameters": part["parameters"], "warnings": part["warnings"],
                       "calibration_images": part["calibration_images"],
                       "shared_calibration_images": part["shared_calibration_images"]}
                      for fold, part in zip(folds, parts, strict=True)]


def _composite_bootstrap(metrics, prepared, margins, contrasts, draws):
    """Resample physical objects jointly and recompute the five-error objective."""
    objectives = metrics.OBJECTIVES
    labels, noise, objects, scope = [prepared[key] for key in ("labels", "noise", "objects", "comparison")]
    cells = metrics._cells(labels, noise, scope)
    masks = [mask for _, _, mask in cells]
    cell_labels = [label for label, _, _ in cells]
    names = tuple(dict.fromkeys(name for contrast in contrasts.values() for name in contrast))
    human, models = prepared["human"], prepared["models"]
    shared = scope & np.isfinite(human["report"]).all(axis=1)
    for name in names:
        shared &= np.isfinite(models[name]["report"]).all(axis=1)
    observed = np.where(shared[:, None], human["report"], np.nan)
    model_reports = {name: np.where(shared[:, None], models[name]["report"], np.nan) for name in names}
    normalized_by = np.array([margins[name] for name in objectives])
    values = {name: [] for name in contrasts}
    rng = np.random.default_rng(8431)
    k = int(prepared["task"][0])
    for _ in range(draws):
        weights = metrics._group_weights(labels, objects, scope, rng)
        if any(not np.any(mask & (weights > 0)) for mask in masks):
            continue
        target = metrics._condition_summary(human["choice"], observed, masks, weights)
        errors = {name: metrics._condition_errors(metrics._condition_summary(
                  models[name]["choice"], model_reports[name], masks, weights), target, cell_labels, k)
                  for name in names}
        for name, contrast in contrasts.items():
            delta = sum(weight * errors[arm] for arm, weight in contrast.items())
            if np.isfinite(delta).all():
                values[name].append(float(np.mean(delta / normalized_by)))
    return {name: {"requested": draws, "complete": len(results),
                   "objective_delta_95": np.quantile(results, (.025, .975)).tolist()
                   if results and len(results) >= .9 * draws else None}
            for name, results in values.items()}


def _paired_comparison(metrics, task, rows, human, folds, margins, before, after, draws):
    prepared, observers = _prepare(metrics, task, rows, human, folds, (before, after))
    score = metrics.score_prepared(prepared, before, after, margins)
    previous, proposed = [score["arms"][name]["objective"] for name in (before, after)]
    delta = proposed - previous if proposed is not None and previous is not None else None
    bootstrap = _composite_bootstrap(metrics, prepared, margins, {"pair": {after: 1, before: -1}}, draws)["pair"]
    guards = score["guards"]
    interval = bootstrap["objective_delta_95"]
    passed = all(guards.get(name) is not None and guards[name] <= 1e-12 for name in GUARDS)
    status = "complete" if score["complete"] and score["guard_support"] else "insufficient_support"
    return dict(status=status, score=score, objective_delta=delta, bootstrap=bootstrap,
                guards_passed=passed, improved=bool(delta is not None and delta < 0 and interval and interval[1] < 0
                                                    and passed), observers_by_fold=observers)


def _factorial_comparison(metrics, task, rows, human, folds, margins, names, draws):
    prepared, observers = _prepare(metrics, task, rows, human, folds, names)
    score = metrics.score_prepared(prepared, names[0], names[-1], margins)
    contrasts = _factorial_contrasts(names)
    bootstrap = _composite_bootstrap(metrics, prepared, margins, contrasts, draws)
    contrast_output = {}
    for name, contrast in contrasts.items():
        arm_errors = {arm: score["arms"][arm] for arm in contrast}
        objectives = {arm: value["objective"] for arm, value in arm_errors.items()}
        changes = {}
        for measure in metrics.OBJECTIVES:
            errors = {arm: value["errors"][measure] for arm, value in arm_errors.items()}
            changes[measure] = (sum(contrast[arm] * value for arm, value in errors.items())
                                if all(value is not None for value in errors.values()) else None)
        delta = (sum(contrast[arm] * value for arm, value in objectives.items())
                 if all(value is not None for value in objectives.values()) else None)
        contrast_output[name] = dict(weights=contrast, objective_delta=delta, error_changes=changes,
                                     bootstrap=bootstrap[name])
    status = "complete" if score["complete"] else "insufficient_support"
    return dict(status=status, score=score, contrasts=contrast_output, observers_by_fold=observers)


def held_report(task, rows, human, folds, *, seeds, bootstrap_draws=1000, expected_folds=5, primary=PRIMARY,
                metrics=None):
    """Compare frozen arms only after all physical-object held folds are present.

    Each fold's paths map from an arm name to its combined native calibration
    and held endpoint bank. Held paths carry a repeat index and verified seed.
    A missing arm denotes an unavailable fit, never a reference fallback.
    """
    if metrics is None:
        import joint_fit_metrics as metrics

    folds = sorted(folds, key=lambda fold: fold["fold"])
    seeds = tuple(seeds)
    if bootstrap_draws < 1:
        raise ValueError("At least one paired object bootstrap draw is required")
    _validate_folds(rows, folds, seeds, expected_folds)
    fold_ids = set(range(expected_folds))
    factorial_arms = _factorial_arms(primary)
    diagnostic = ("expanded_normalized_fixed", "expanded_normalized_refit") if primary == FINAL_PRIMARY else ()
    names = tuple(dict.fromkeys((*ARMS[:3], *diagnostic, *factorial_arms,
                                *(name for fold in folds for name in fold["paths"]))))
    available = {name: {fold["fold"] for fold in folds if name in fold["paths"]} for name in names}
    margins = {name: float(np.mean([fold["margins"][name] for fold in folds])) for name in metrics.OBJECTIVES}

    def missing(arms):
        return sorted(fold_ids - set.intersection(*(available[arm] for arm in arms)))

    def compare(before, after):
        absent = missing((before, after))
        if absent:
            return dict(status="unavailable", missing_folds=absent, improved=False)
        return _paired_comparison(metrics, task, rows, human, folds, margins, before, after, bootstrap_draws)

    listed = {name: compare(REFERENCE, name) for name in names if name != REFERENCE}
    composition = {stage: compare(f"visual_{stage}", arm) for stage, arm in zip(
                   ("fixed", "refit"), factorial_arms[2:], strict=True)}
    absent = missing(factorial_arms)
    factorial = (dict(status="unavailable", missing_folds=absent) if absent else
                 _factorial_comparison(metrics, task, rows, human, folds, margins, factorial_arms, bootstrap_draws))
    return dict(schema="selective_conv3_wang_held_v1", task=task, seeds=list(seeds), expected_folds=expected_folds,
                margins=margins, arm_coverage={name: sorted(available[name]) for name in names},
                folds=[{"fold": fold["fold"], "held_images": len(fold["split"]["held"]),
                        "train_margins": fold["margins"], "selection": fold.get("selection")} for fold in folds],
                comparisons_to_reference=listed, composition_comparisons=composition, factorial=factorial,
                primary=primary, improved=listed[primary]["improved"],
                interval_scope="Pointwise paired 95% intervals by physical object within class. "
                    "Conditional on the shared participants, fixed observers and native seeds. "
                    "The visual checkpoint previously saw other views of these objects.")


def descriptive_report(task, rows, human, paths, split, margins, *, seeds, selection, metrics=None):
    """Score a deliberately in-sample refit on the original full TEST archive."""
    if metrics is None:
        import joint_fit_metrics as metrics

    seeds = tuple(seeds)
    _validate_seeds(seeds)
    universe = set(range(len(rows)))
    training = split["train"]
    calibration = split["train_panel"]
    scoring = split.get("score", split.get("held", list(range(len(rows)))))
    if (not universe or set(training) != universe or set(scoring) != universe or not calibration
            or not set(calibration) <= universe
            or any(len(ids) != len(set(ids)) or any(type(i) is not int for i in ids)
                   for ids in (training, calibration, scoring))):
        raise ValueError("Descriptive refit must train and score on every archived image")
    if REFERENCE not in paths:
        raise ValueError("Descriptive comparison requires the native reference")
    expected = {(image, repeat) for image in universe for repeat in range(len(seeds))}
    for name, endpoints in paths.items():
        keys = set()
        for row in endpoints:
            image, repeat = row["index"], row["repeat"]
            key = (image, repeat)
            if (type(image) is not int or type(repeat) is not int or key not in expected
                    or key in keys or row.get("seed") != seeds[repeat]):
                raise ValueError(f"Unexpected, duplicate, or unpaired descriptive path in {name}")
            keys.add(key)
        if keys != expected:
            raise ValueError(f"Descriptive arm {name} lacks three paired paths per archived image")

    comparisons = {}
    for name in paths:
        if name == REFERENCE:
            continue
        banks = {arm: paths[arm] for arm in (REFERENCE, name)}
        prepared = metrics.prepare(task, rows, human, banks, REFERENCE, name, calibration, scoring)
        comparisons[name] = metrics.score_prepared(prepared, REFERENCE, name, margins)
    status = "complete" if comparisons else "reference_only"
    return dict(schema="selective_conv3_wang_full_data_v1", task=task, status=status, evaluation="in_sample",
                generalization_claim=False, image_count=len(rows), seeds=list(seeds),
                calibration_images=len(calibration), margins=margins, selection=selection,
                comparisons_to_reference=comparisons,
                scope="The original TEST archive provided human outcomes for fitting and scoring the descriptive model. "
                      "The displayed native scores reuse these images and cannot establish held-object improvement.")
