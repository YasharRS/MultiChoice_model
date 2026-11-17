"""Select a gap-to-confidence map after a Wang choice lock, using TRAIN only."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json
import time

import numpy as np
from scipy.optimize import minimize
from scipy.special import logit
from threadpoolctl import threadpool_limits

from behavioral.pilot.observation import BOUNDS, balanced_weights, make_native
from behavioral.research.pooled_observation import (
    _native_group, _pool, endpoint_valid, fit_histogram, make_target, truth,
)
from behavioral.research.pooled_protocol import NOISES, fingerprint, read_rows, sha
from behavioral.research.study import folds
from behavioral.research.timed_confidence import confidence_values
from tools.cpu_fit_slots import reserve


CHOICE_SCHEMA = "wang_accuracy_dt_choice_lock_v1"
CONFIDENCE_SCHEMA = "wang_postlock_confidence_v1"
SCORE_SCHEMA = "wang_postlock_confidence_held_v1"
TASK_CLASSES = {"3class": 3, "4class": 4}
KINDS = ("parametric", "histogram")
INNER_FOLDS = 3
ATTEMPT_SECONDS = 120
MAX_EVALUATIONS = 2000
RULE = {
    "inner_folds": INNER_FOLDS,
    "grouping": "source, stratified by class, all noise levels and native repeats together",
    "selection_metric": "mean of inner held class-by-noise confidence mean MAE, points out of 100",
    "tie_rule": "parametric first on exact tie",
    "reporting": "same-cohort adaptive internal evaluation, separate from native choice fitting",
    "mechanism": "winner minus strongest competing population rate at native decision",
    "native_no_decision": "no confidence for ties or timeouts",
}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def native_signature(rows):
    """Bind exactly the independently verified native rows, independent of ordering."""
    return fingerprint(sorted(rows, key=lambda r: (r["index"], r["repeat"])))


def _read_bound(path, digest=None):
    path = Path(path).resolve()
    data = path.read_bytes()
    if digest is not None:
        require(hashlib.sha256(data).hexdigest() == digest, "Lock SHA256 does not match")
    return json.loads(data.decode("utf-8-sig"))


def _write_new(output, document):
    payload = json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with Path(output).open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(payload)
    return document


def _source_set(sources):
    require(isinstance(sources, (list, tuple, set, frozenset)) and bool(sources) and
            all(isinstance(s, str) and s for s in sources) and len(set(sources)) == len(sources),
            "Source declarations must be nonempty and duplicate-free")
    return set(sources)


def _checked_choice_lock(path, task, train_sources, held_sources, train_digest=None, digest=None):
    lock = _read_bound(path, digest)
    require(task in TASK_CLASSES and lock.get("schema") == CHOICE_SCHEMA and lock.get("task") == task
            and lock.get("status") == "train_wang_choice_locked" and lock.get("objective") == "accuracy_and_DT"
            and lock.get("confidence_used_in_selection") is False and isinstance(lock.get("parameters"), dict)
            and lock["parameters"] and type(lock.get("threshold_hz")) in (int, float)
            and np.isfinite(lock["threshold_hz"]) and lock["threshold_hz"] > 0,
            "A choice identity trained and locked without confidence is required")
    split = lock["split"]
    require(train_sources.isdisjoint(held_sources) and
            _source_set(split["train_sources"]) == train_sources and _source_set(split["held_sources"]) == held_sources,
            "TRAIN and held sources must match the preceding disjoint choice split")
    if train_digest is not None:
        require(lock.get("train_native_sha256") == train_digest, "TRAIN native rows differ from the locked choice bank")
    return lock


def _validate_inputs(human, native, task, sources, choice_lock):
    k = TASK_CLASSES[task]
    require(bool(human) and bool(native), "Human outcomes and reviewed native paths are required")
    images = {}
    sources_by_class = {}
    people = set()
    trial_ids = set()
    subjects_by_image = defaultdict(set)
    human_c = []
    for row in human:
        source, index, noise, label = row["source_id"], int(row["vision_sample_index"]), float(row["noise_level"]), int(row["true_label_vision"])
        person = row["subject_id"]
        key = (source, noise, label)
        require(row["task"] == task and source in sources and noise in NOISES and 0 <= label < k
                and index >= 0 and row["trial_id"] and row["trial_id"] not in trial_ids
                and person and person not in subjects_by_image[index]
                and images.get(index, key) == key and sources_by_class.get(source, label) == label,
                "Wrong human split, class, trial, image, noise or participant identity")
        images[index] = key
        sources_by_class[source] = label
        trial_ids.add(row["trial_id"])
        people.add(person)
        subjects_by_image[index].add(person)
        # No choice, RT or DT values enter the confidence estimator.
        human_c.append({"source_id": source, "subject_id": person, "noise_level": noise,
                        "vision_sample_index": index,
                        "true_label_vision": label, "confidence_0_100": row.get("confidence_0_100"),
                        "valid_C": row["valid_C"], "source_context_valid": row.get("source_context_valid", True)})
    require(len(people) == 20 and all(people == s for s in subjects_by_image.values())
            and set(sources_by_class) == sources and len(set(images.values())) == len(images)
            and {(s, n) for s, n, _ in images.values()} == {(s, n) for s in sources for n in NOISES}
            and set(sources_by_class.values()) == set(range(k)),
            "Original participant grid and all five noise descendants per registered source are required")

    split = choice_lock["split"]
    name = "train_image_ids" if sources == set(split["train_sources"]) else "held_image_ids"
    if name in split:
        require(set(split[name]) == set(images), "Image indices disagree with the locked original split")

    support = defaultdict(set)
    native_c = []
    for row in native:
        index, repeat = row["index"], row["repeat"]
        key = (row["source_id"], float(row["noise_level"]), row["label"])
        choice, tie, timeout = row["choice"], row["tie"], row["timeout"]
        require(row["task"] == task and type(index) is int and images.get(index) == key
                and type(repeat) is int and repeat >= 0 and repeat not in support[index]
                and type(choice) is int and type(tie) is bool and type(timeout) is bool
                and ((0 <= choice < k and not tie and not timeout) or (choice == -1 and tie != timeout)),
                "Wrong native split, image/repeat support or decision coding")
        if "threshold_hz" in row:
            require(row["threshold_hz"] == choice_lock["threshold_hz"], "Native readout threshold differs from choice lock")
        if "parameters" in row:
            require(row["parameters"] == choice_lock["parameters"], "Native parameters differ from choice lock")
        if choice >= 0:
            require(all(type(row[n]) in (int, float) and np.isfinite(row[n]) and row[n] >= 0
                        for n in ("gap_hz", "L_s")), "Unique native choice requires a real nonnegative gap and latency")
        support[index].add(repeat)
        native_c.append(row)
    series = support[min(support)]
    require(set(images) == set(support) and series == set(range(len(series)))
            and len(series) in (1, 3, 10) and all(repeats == series for repeats in support.values()),
            "A complete actually measured R1, R3 or R10 native bank is required")
    return human_c, native_c, {
        "people_sha256": fingerprint(sorted(people)),
        "image_indices": sorted(images),
        "confidence_rows_sha256": fingerprint(
            [(row["source_id"], row["noise_level"], row["true_label_vision"], row["subject_id"],
              float(row["confidence_0_100"]) if endpoint_valid(row, "C") else None,
              truth(row["source_context_valid"])) for row in
             sorted(human_c, key=lambda r: (r["source_id"], r["noise_level"], r["subject_id"]))]
        ),
    }


def _views(human, native, k):
    # Positive unused scales satisfy the original endpoint container. It sees confidence only.
    target = make_target(human, k, norms={"choice_jsd": 1, "DT": 1, "RT": 1, "C": 1})
    native = make_native(native, k)
    require(native.groups == target.groups == [(noise, label) for noise in NOISES for label in range(k)],
            "Every class-by-noise cell must be represented")
    return target, native


def _predict(native, mapping):
    values = mapping.get("theta", [0., 0., 0.])
    row = np.r_[np.zeros(4), values, 0.]
    return confidence_values(row, native, mapping).mean(axis=1)


def _summary(target, native, mapping, *, by_image=False):
    group, weights, total = _native_group(native)
    prediction = _predict(native, mapping)
    models = _pool(prediction, group, weights, total)
    people = target.means["C"]
    valid = np.isfinite(models) & np.isfinite(people)

    def nullable(value):
        return float(value) if np.isfinite(value) else None

    native_rows = defaultdict(Counter)
    for row in native.rows:
        category = str(row["choice"]) if row["choice"] >= 0 else "tie" if row["tie"] else "timeout"
        native_rows[float(row["noise_level"]), int(row["label"])][category] += 1
    counts = np.bincount(group, minlength=len(native.groups))
    cells = [{"noise_level": noise, "label": label, "human_mean": nullable(people[i]),
              "model_mean": nullable(models[i]), "human_valid_C": target.counts["C"][i],
              "unique_native_decisions": int(counts[i]),
              "native_paths": sum(native_rows[noise, label].values()),
              "native_response_counts": dict(native_rows[noise, label])}
             for i, (noise, label) in enumerate(native.groups)]
    summary = {"confidence_mean_mae": float(np.mean(np.abs(models - people))) if valid.all() else None,
            "complete_cell_coverage": bool(valid.all()), "cells": cells, "native_paths": len(native.rows),
            "unique_native_decisions": len(native.valid_indices),
            "native_paths_without_confidence": len(native.rows) - len(native.valid_indices)}
    if by_image:
        summary["images"] = _image_confidence(target, native, prediction)
    return summary


def _image_confidence(target, native, prediction):
    human_values = defaultdict(list)
    native_values = defaultdict(list)
    identities = {}
    counts = Counter()
    for row in target.rows:
        if endpoint_valid(row, "C"):
            human_values[row["vision_sample_index"]].append(row["confidence_0_100"])
    for row in native.rows:
        index = row["index"]
        identities[index] = {key: row[key] for key in ("source_id", "noise_level", "label")}
        counts[index] += 1
    for position, value in zip(native.valid_indices, prediction):
        native_values[native.rows[position]["index"]].append(value)
    return [dict(identities[index], index=index, native_paths=counts[index],
                 unique_native_decisions=len(native_values[index]), human_valid_C=len(human_values[index]),
                 model_mean=float(np.mean(native_values[index])) if native_values[index] else None,
                 human_mean=float(np.mean(human_values[index])) if human_values[index] else None)
            for index in sorted(identities)]


def _fit_parametric(target, native):
    group, weights, total = _native_group(native)
    confidence = [row for row in target.rows if endpoint_valid(row, "C")]
    cw = balanced_weights(confidence, True)
    mean = np.average([float(r["confidence_0_100"]) / 100 for r in confidence], weights=cw)
    intercept = float(logit(np.clip(mean, 1e-6, 1 - 1e-6)))
    mean_gap = float(np.average(native.log_gap, weights=weights))
    attempts = []
    bounds = BOUNDS[4:]

    def error(theta):
        mapping = {"kind": "parametric", "theta": theta}
        pred = _pool(_predict(native, mapping), group, weights, total)
        return float(np.mean(np.abs(pred - target.means["C"])))

    for start in ([intercept, 0., 0.], [intercept - mean_gap, 1., 1.], [0., 1., .5]):
        initial = np.clip(start, bounds[:, 0], bounds[:, 1])
        started = time.monotonic()
        cpu_started = time.process_time()
        calls = 0

        def objective(theta):
            nonlocal calls
            if time.monotonic() - started > ATTEMPT_SECONDS:
                raise TimeoutError("Confidence fit exceeded its candidate watchdog")
            calls += 1
            return error(theta)

        initial_error = objective(initial)
        try:
            result = minimize(objective, initial, method="Powell", bounds=bounds,
                              options={"maxfev": MAX_EVALUATIONS, "maxiter": 60, "xtol": 1e-4, "ftol": 1e-5})
            eligible = bool(result.success and np.isfinite(result.fun) and result.fun <= initial_error + 1e-8
                            and np.isfinite(result.x).all() and
                            np.all(result.x >= bounds[:, 0] - 1e-12) and np.all(result.x <= bounds[:, 1] + 1e-12))
            attempts.append({"eligible": eligible, "theta": result.x.tolist() if eligible else None,
                             "error": float(result.fun) if np.isfinite(result.fun) else None,
                             "initial_error": initial_error, "evaluations": calls, "message": str(result.message)})
        except TimeoutError as exc:
            attempts.append({"eligible": False, "theta": None, "error": None, "initial_error": initial_error,
                             "evaluations": calls, "message": str(exc)})
        attempts[-1].update(wall_seconds=time.monotonic() - started, process_seconds=time.process_time() - cpu_started)
    eligible = [a for a in attempts if a["eligible"]]
    return ({"kind": "parametric", "theta": min(eligible, key=lambda a: a["error"])["theta"]}
            if eligible else None), attempts


def _fit_family(target, native, kind):
    _, _, total = _native_group(native)
    if not np.isfinite(target.means["C"]).all() or not np.all(total > 0):
        return None, {"status": "incomplete_train_confidence_cell_coverage"}
    if kind == "histogram":
        return fit_histogram(target, native), {"status": "valid_train_histogram"}
    mapping, attempts = _fit_parametric(target, native)
    return mapping, {"status": "converged" if mapping else "no_valid_fit", "attempts": attempts}


def _fit_and_validate(train, held, kind):
    mapping, fit = _fit_family(*train, kind)
    return {"fit": fit, "validation": _summary(*held, mapping) if mapping else None}


def select_and_lock(*, task, train_sources, held_sources, train_human, train_native, choice_lock_path, output):
    """Accept no held human or neural rows. Return the immutable TRAIN selection."""
    output = Path(output)
    cpu_started = time.process_time()
    started = time.monotonic()
    if output.exists():
        raise FileExistsError(output)
    train, held = _source_set(train_sources), _source_set(held_sources)
    choice_lock_sha256 = sha(choice_lock_path)
    train_digest = native_signature(train_native)
    lock = _checked_choice_lock(choice_lock_path, task, train, held, train_digest, choice_lock_sha256)
    human, native, identity = _validate_inputs(train_human, train_native, task, train, lock)
    partition = folds(human, "source", n=INNER_FOLDS)
    k = TASK_CLASSES[task]
    views = []
    for i in range(INNER_FOLDS):
        views.append(tuple(_views([r for r in human if (partition[r["source_id"]] == i) == validation],
                                  [r for r in native if (partition[r["source_id"]] == i) == validation], k)
                           for validation in (False, True)))
    candidates = {}
    for kind in KINDS:
        validations = [_fit_and_validate(train_view, val_view, kind) for train_view, val_view in views]
        errors = [r["validation"]["confidence_mean_mae"] if r["validation"] else None for r in validations]
        candidates[kind] = {"folds": validations, "inner_mean_mae": float(np.mean(errors))
                            if all(value is not None for value in errors) else None}
    eligible = [kind for kind in KINDS if candidates[kind]["inner_mean_mae"] is not None]
    selected = min(eligible, key=lambda kind: candidates[kind]["inner_mean_mae"]) if eligible else None
    mapping, fit = _fit_family(*_views(human, native, k), selected) if selected else (None, None)
    return _write_new(output, {
        "schema": CONFIDENCE_SCHEMA, "task": task, "status": "confidence_locked" if mapping else "confidence_ineligible",
        "rule": RULE, "choice_lock": {"path": str(Path(choice_lock_path).resolve()), "sha256": choice_lock_sha256},
        "train_native_sha256": train_digest, "train_sources": sorted(train), "held_sources": sorted(held),
        "train_identity": identity,
        "inner_source_folds": partition, "candidates": candidates, "selected_family": selected,
        "map": mapping, "fit": fit, "held_outcomes_read": False,
        "process_seconds": time.process_time() - cpu_started, "wall_seconds": time.monotonic() - started,
    })


def score_held(*, confidence_lock_path, expected_lock_sha256, held_human, held_native, expected_held_native_sha256, output):
    """Apply one previously selected map once to the independent held split."""
    require(isinstance(expected_lock_sha256, str) and len(expected_lock_sha256) == 64 and
            isinstance(expected_held_native_sha256, str) and len(expected_held_native_sha256) == 64,
            "Explicit SHA256 pins for the confidence lock and independently verified held bank are required")
    lock = _read_bound(confidence_lock_path, expected_lock_sha256)
    require(lock.get("schema") == CONFIDENCE_SCHEMA and lock.get("status") == "confidence_locked"
            and lock.get("held_outcomes_read") is False and lock["rule"] == RULE
            and lock["selected_family"] in KINDS and lock["map"]["kind"] == lock["selected_family"],
            "An eligible, untouched TRAIN confidence lock is required")
    task = lock["task"]
    held, train = _source_set(lock["held_sources"]), _source_set(lock["train_sources"])
    choice_pin = lock["choice_lock"]
    choice = _checked_choice_lock(choice_pin["path"], task, train, held, lock["train_native_sha256"], choice_pin["sha256"])
    digest = native_signature(held_native)
    require(digest == expected_held_native_sha256, "Held native rows differ from the verified bank")
    if "held_native_sha256" in choice:
        require(digest == choice["held_native_sha256"], "Held native rows differ from the locked choice bank")
    human, native, identity = _validate_inputs(held_human, held_native, task, held, choice)
    require(identity["people_sha256"] == lock["train_identity"]["people_sha256"]
            and set(identity["image_indices"]).isdisjoint(lock["train_identity"]["image_indices"]),
            "Held evaluation needs the same 20 people and distinct source/image identities")
    summary = _summary(*_views(human, native, TASK_CLASSES[task]), lock["map"], by_image=True)
    return _write_new(output, {
        "schema": SCORE_SCHEMA, "task": task, "summary": summary,
        "status": "held_scored" if summary["complete_cell_coverage"] else "incomplete_held_confidence_cell_coverage",
        "confidence_lock": {"path": str(Path(confidence_lock_path).resolve()), "sha256": expected_lock_sha256},
        "choice_lock": choice_pin, "held_native_sha256": digest, "map_family": lock["selected_family"],
        "held_identity": identity, "selection_reopened": False, "native_choices_modified": False, "rule": RULE,
    })


def _load_rows(path):
    path = Path(path)
    if path.suffix.lower() == ".csv":
        return read_rows(path)
    with path.open(encoding="utf-8-sig") as stream:
        if path.suffix.lower() in (".jsonl", ".ndjson"):
            return [json.loads(line) for line in stream if line.strip()]
        return json.load(stream)


def main():
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    select = modes.add_parser("select")
    select.add_argument("--choice-lock", type=Path, required=True)
    score = modes.add_parser("score")
    score.add_argument("--confidence-lock", type=Path, required=True)
    score.add_argument("--confidence-lock-sha256", required=True)
    score.add_argument("--held-native-sha256", required=True)
    for mode in select, score:
        mode.add_argument("--human", type=Path, required=True)
        mode.add_argument("--native", type=Path, required=True)
        mode.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "select":
        lock = _read_bound(args.choice_lock)
        split = lock["split"]
        with reserve(Path(__file__).resolve().parents[2] / "work/cpu_fit_slots", timeout=120), threadpool_limits(limits=1):
            result = select_and_lock(task=lock["task"], train_sources=split["train_sources"], held_sources=split["held_sources"],
                                     train_human=_load_rows(args.human), train_native=_load_rows(args.native),
                                     choice_lock_path=args.choice_lock, output=args.output)
    else:
        check = _read_bound(args.confidence_lock, args.confidence_lock_sha256)
        require(check.get("status") == "confidence_locked", "Confidence map must be locked before reading held outcomes")
        result = score_held(confidence_lock_path=args.confidence_lock, expected_lock_sha256=args.confidence_lock_sha256,
                            held_human=_load_rows(args.human), held_native=_load_rows(args.native),
                            expected_held_native_sha256=args.held_native_sha256, output=args.output)
    print(json.dumps({"output": str(args.output.resolve()), "sha256": sha(args.output), "status": result["status"]}))


if __name__ == "__main__":
    main()
