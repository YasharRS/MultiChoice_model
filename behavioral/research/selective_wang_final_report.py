"""Absolute human-fit gates for the two-round selective Conv3–Wang protocol."""

import numpy as np


OBJECTIVES = ("choice_jsd", "accuracy_mae", "DT", "RT", "C")
CLASSES = {"3class": ("cow", "dog", "horse"), "4class": ("car", "cow", "cup", "pear")}
LEVELS = (.68, .74, .80, .86, .92)
FLOOR = 1e-6
TOLERANCE = 1e-12
UNRESOLVED_LIMIT = .02  # Established two-point timeout allowance, applied here to all unresolved paths.


def _metrics(module):
    if module is None:
        import joint_fit_metrics as module
    return module


def _directions(task, metrics):
    names = CLASSES[task]
    return {f"{stimulus}_to_{response}": (names.index(stimulus), names.index(response))
            for stimulus, response in metrics.DEFAULT_FOCAL[task]}


def _guard_cells(task, rows, scope, metrics):
    labels = np.array([row["label"] for row in rows])
    noise = np.array([row["noise_level"] for row in rows])
    cells = metrics._cells(labels, noise, scope)
    expected = {(label, level) for label in range(int(task[0])) for level in LEVELS}
    if {(label, level) for label, level, _ in cells} != expected:
        raise ValueError("Behavioral scoring and calibration must cover all class-by-noise cells")
    easy_cells = [(label, mask) for label, level, mask in cells if level <= .74]
    focal_cells = {name: (response, scope & (labels == stimulus) & (noise == .92))
                   for name, (stimulus, response) in _directions(task, metrics).items()}
    return labels, easy_cells, focal_cells


def train_guard_limits(task, rows, human, train_ids, *, margins=None, draws=200, seed=42, metrics=None):
    """Fit absolute human–human guard limits on the designated calibration role."""
    metrics = _metrics(metrics)
    human = np.asarray(human, dtype=float)
    k = len(CLASSES[task])
    if human.ndim != 3 or human.shape[0] != len(rows) or human.shape[1] < 2 or human.shape[2] != k + 3:
        raise ValueError("Human calibration needs matched image rows and at least two participants")
    if draws < 1:
        raise ValueError("Human–human guard calibration needs at least one bootstrap draw")
    scope = metrics._image_mask(train_ids, len(rows))
    responses = human[:, :, :k]
    train_choices = responses[scope]
    if (not len(train_choices) or not np.isfinite(train_choices).all() or np.any(train_choices < 0)
            or not np.allclose(train_choices.sum(axis=2), 1., rtol=0., atol=1e-8)):
        raise ValueError("Calibration human choices must be complete probability vectors")
    if margins is None:
        margins = metrics.train_margins(task, rows, human, train_ids, draws=draws, seed=seed)
    if set(margins) != set(OBJECTIVES) or any(not np.isfinite(x) or x <= 0 for x in margins.values()):
        raise ValueError("Expected five positive finite human–human objective scales")

    objects = np.array([row["object_id"] if "object_id" in row else row["source_id"].rsplit("-", 2)[0] for row in rows])
    labels, easy, focal = _guard_cells(task, rows, scope, metrics)
    easy_errors = []
    focal_errors = {name: [] for name in focal}
    rng = np.random.default_rng(seed)
    participants = human.shape[1]
    for _ in range(draws):
        weights = metrics._group_weights(labels, objects, scope, rng)
        if any(not (weights[mask] > 0).any() for _, mask in (*easy, *focal.values())):
            continue
        a, b = rng.integers(participants, size=(2, participants))
        difference = responses[:, a].mean(axis=1) - responses[:, b].mean(axis=1)
        easy_errors.append(np.mean([abs(np.average(difference[mask, label], weights=weights[mask]))
                                    for label, mask in easy]))
        for name, (response, mask) in focal.items():
            focal_errors[name].append(abs(np.average(difference[mask, response], weights=weights[mask])))
    if not easy_errors:
        raise ValueError("No human–human guard resample covered all required cells")

    def upper(errors):
        return max(FLOOR, float(np.quantile(errors, .95)))

    return dict(margins={name: float(margins[name]) for name in OBJECTIVES}, easy_accuracy_mae=upper(easy_errors),
                unresolved_fraction=UNRESOLVED_LIMIT,
                focal={name: upper(errors) for name, errors in focal_errors.items()},
                calibration_images=int(scope.sum()), bootstrap_draws=draws, valid_guard_draws=len(easy_errors),
                quantile=.95)


def _guard(value, limit):
    observed = None if value is None or not np.isfinite(value) else float(value)
    if not np.isfinite(limit) or limit <= 0:
        raise ValueError("Guard bounds must be finite and positive")
    return dict(observed=observed, limit=float(limit), delta=None if observed is None else observed - limit,
                passed=observed is not None and observed <= limit + TOLERANCE)


def score_absolute(task, rows, human, paths, calibration_ids, score_ids, limits, *, native_controls, metrics=None):
    """Fit an observer on its declared scope and score this arm with absolute gates."""
    metrics = _metrics(metrics)
    if type(native_controls) is not bool:
        raise ValueError("Pass the verified native circuit controls as a boolean")
    scope = metrics._image_mask(score_ids, len(rows))
    _guard_cells(task, rows, scope, metrics)
    margins = limits["margins"]
    prepared = metrics.prepare(task, rows, human, {"candidate": paths}, "candidate", "candidate",
                               calibration_ids, score_ids)
    scored = metrics.score_prepared(prepared, "candidate", "candidate", margins)
    result = scored["arms"]["candidate"]
    errors = result["errors"]
    choice = result["choice"]
    observed_focal = {f"{entry['stimulus']}_to_{entry['response']}": entry["error"] for entry in result["focal"]}
    if set(observed_focal) != set(limits["focal"]):
        raise ValueError("Absolute focal directions do not agree with the human–human limits")
    guards = {"choice_jsd": _guard(errors["choice_jsd"], margins["choice_jsd"]),
              "accuracy_mae": _guard(errors["accuracy_mae"], margins["accuracy_mae"]),
              "easy_accuracy_mae": _guard(choice["easy_accuracy_mae"], limits["easy_accuracy_mae"]),
              "unresolved_fraction": _guard(choice["tie_fraction"] + choice["timeout_fraction"],
                                            limits["unresolved_fraction"]),
              **{name: _guard(observed, limits["focal"][name]) for name, observed in observed_focal.items()}}
    guard_support = all(item["observed"] is not None for item in guards.values())
    objective = result["objective"] if result["complete"] and guard_support else None
    passed = bool(native_controls and all(item["passed"] for item in guards.values()))
    sufficient = bool(passed and objective is not None and objective <= 1. + TOLERANCE)
    return dict(status="measured" if objective is not None else "insufficient_support", objective=objective,
                guards=guards, guards_passed=passed, guard_support=guard_support, complete=objective is not None,
                native_controls_passed=native_controls,
                round_one_sufficient=sufficient, normalized_errors=result["normalized_errors"], errors=errors,
                choice=result["choice"], reports=result["reports"], focal=result["focal"], support=scored["support"],
                observers=scored["observers"], observer_warnings=scored["observer_warnings"])


def optimizer_measurement(score):
    """Map absolute score margins to the existing constrained-search keys."""
    if score is None or not score["native_controls_passed"] or score["objective"] is None:
        return None
    guards = score["guards"]
    names = {"dJSD": "choice_jsd", "dAccuracy": "accuracy_mae", "dEasyMAE": "easy_accuracy_mae",
             "dUnresolved": "unresolved_fraction"}
    deltas = {key: guards[name]["delta"] for key, name in names.items()}
    focal = [value["delta"] for name, value in guards.items() if name not in names.values()]
    if not focal or any(delta is None or not np.isfinite(delta) for delta in (*deltas.values(), *focal)):
        return None
    return dict(objective=score["objective"], guards=dict(deltas, dFocal=max(focal)))


def _snapshot(scoring, other):
    if other and other.get("used") is False:
        return True
    if not scoring or not other or "id" not in scoring or "id" not in other:
        return False
    return bool(scoring["id"] != other["id"] and scoring.get("sha256") and other.get("sha256")
                and scoring["sha256"] != other["sha256"] and scoring.get("image_ids") and other.get("image_ids")
                and not set(scoring["image_ids"]) & set(other["image_ids"]))


def _scope(role_manifest):
    roles = role_manifest
    scoring = roles.get("scoring", {})
    observed = [roles.get(name, {}) for name in ("human_selection", "wang_fitting", "observer_calibration",
                                                "guard_calibration")]
    if not scoring.get("id"):
        raise ValueError("Record the identity of the panel used to score behavioral fit")
    untouched = (scoring["id"] != "test_noisy" and scoring.get("untouched_verified") is True
                 and all(_snapshot(scoring, panel) for panel in observed))
    return "independent_panel" if untouched else "descriptive"


def _comparison(before, after):
    prior, current = before.get("objective"), after.get("objective")
    differences = {}
    for endpoint in OBJECTIVES:
        a, b = before["errors"].get(endpoint), after["errors"].get(endpoint)
        differences[endpoint] = None if a is None or b is None else b - a
    return dict(objective_delta=None if prior is None or current is None else current - prior,
                raw_error_deltas=differences, matched_report_support=False)


def compare_paired(task, rows, human, paths, before, after, calibration_ids, score_ids, limits, *, metrics=None):
    """Compute a final contrast on matched native paths and shared report support."""
    metrics = _metrics(metrics)
    banks = {name: paths[name] for name in (before, after)}
    paired_seeds = [{(row["index"], row["repeat"], row.get("seed")) for row in bank} for bank in banks.values()]
    if paired_seeds[0] != paired_seeds[1]:
        raise ValueError("Matched final comparisons require paired image, repeat, and seed identities")
    prepared = metrics.prepare(task, rows, human, banks, before, after, calibration_ids, score_ids)
    result = metrics.score_prepared(prepared, before, after, limits["margins"])
    contrast = _comparison(result["arms"][before], result["arms"][after])
    complete = result["complete"]
    if not complete:
        contrast["objective_delta"] = None
        for endpoint in ("DT", "RT", "C"):
            contrast["raw_error_deltas"][endpoint] = None
    return dict(contrast, matched_report_support=True, shared_report_support_complete=complete,
                status="complete" if complete else "insufficient_shared_report_support",
                support_scope="Choice metrics include every evaluated image. Timing and confidence compare shared "
                              "resolved-image support and require coverage of every class-by-noise cell.",
                score=result)


def protocol_report(task, results, *, role_manifest, settings=None, paired_comparisons=None):
    """Assemble one task's locked round and matched-gain/noise control comparisons."""
    evaluation = _scope(role_manifest)
    settings = {} if settings is None else settings
    first, second = (results.get(key) for key in ("round_one", "round_two"))
    control, incumbent = (results.get(key) for key in ("gain_sigma_control", "incumbent"))
    comparisons = {}
    if first is not None and second is not None:
        comparisons["round_two_vs_round_one"] = _comparison(first, second)
    if control is not None:
        if second is None or any(key not in settings for key in ("round_two", "gain_sigma_control")):
            raise ValueError("Gain/sigma control requires a round-two result and both settings")
        fields = ("gain", "sigma_hz")
        fitted, fixed = [settings[name] for name in ("round_two", "gain_sigma_control")]
        if any(key not in fitted or key not in fixed or not np.isfinite(fitted[key]) or fitted[key] != fixed[key]
               for key in fields):
            raise ValueError("Gain/sigma control must use round two's exact gain and sigma")
        comparisons["round_two_vs_gain_sigma_control"] = _comparison(control, second)
    if incumbent is not None:
        for name, fitted in (("round_one", first), ("round_two", second)):
            if fitted is not None:
                comparisons[f"{name}_vs_incumbent"] = _comparison(incumbent, fitted)
    for name, paired in (paired_comparisons or {}).items():
        if name not in comparisons or paired.get("matched_report_support") is not True:
            raise ValueError("Paired output does not identify a completed final comparison")
        comparisons[name] = paired
    gate = None if first is None else first["round_one_sufficient"]
    return dict(schema="selective_conv3_wang_final_task_v1", task=task, roles=role_manifest, evaluation=evaluation,
                independent_generalization=evaluation == "independent_panel", round_one_sufficient=gate,
                results=results, settings=settings, comparisons=comparisons,
                interpretation="No untouched human scoring panel was established. Metrics are descriptive."
                if evaluation == "descriptive" else "The declared scoring panel was frozen and verified untouched.")
