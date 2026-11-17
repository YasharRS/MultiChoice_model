"""Record plot aggregates from the already evaluated, locked held Wang comparison."""

import numpy as np

from behavioral.pilot.common import write
from behavioral.pilot.observation import make_native
from behavioral.research.pooled_observation import condition, endpoint_valid, normalized_rows
from tools import fit_postlock_wang_confidence as confidence
from tools.propose_final_wang_fit import bind, checked, require


SCHEMA = "wang_accuracy_dt_held_curves_v1"


def _cells(rows, groups):
    cells = {(row["label"], row["noise_level"]): row for row in rows}
    require(len(rows) == len(cells) and set(cells) == set(groups), "Held curves require the exact class/noise grid")
    return [cells[group] for group in groups]


def _block_means(records, blocks, classes, levels):
    shape = len(blocks), len(classes), len(levels)
    totals, counts = np.zeros(shape), np.zeros(shape, dtype=int)
    block_index = {key: index for index, key in enumerate(blocks)}
    noise_index = {key: index for index, key in enumerate(levels)}
    for block, label, noise, value in records:
        index = block_index[block], label, noise_index[noise]
        totals[index] += value
        counts[index] += 1
    return np.divide(totals, counts, out=np.full(shape, np.nan), where=counts > 0)


def _series(points, n_classes, block_means=None):
    points = np.asarray(points, dtype=float).reshape(n_classes, -1)
    mean = np.concatenate((points.mean(axis=0, keepdims=True), points))
    counts = np.zeros_like(mean, dtype=int)
    sem = np.full_like(mean, np.nan)
    if block_means is not None:
        block_means = np.concatenate((block_means.mean(axis=1, keepdims=True), block_means), axis=1)
        counts = np.isfinite(block_means).sum(axis=0)
        centers = np.divide(np.nansum(block_means, axis=0), counts,
                            out=np.full_like(mean, np.nan), where=counts > 0)
        squares = np.nansum(np.square(block_means - centers), axis=0)
        np.divide(squares, counts * (counts - 1), out=sem, where=(counts > 1) & np.isfinite(mean))
        sem = np.sqrt(sem)
    return dict(mean=np.where(np.isfinite(mean), mean, None).tolist(),
                sem=np.where(np.isfinite(sem), sem, None).tolist(), blocks=counts.tolist())


def _human_blocks(human, people, classes, levels, endpoint):
    records = []
    for row in human:
        if endpoint_valid(row, endpoint):
            noise, label = condition(row, True)
            if endpoint == "choice":
                value = float(row["choice_vision"] == label)
            else:
                value = row["decision_time_s" if endpoint == "DT" else "confidence_0_100"]
            records.append((row["subject_id"], label, noise, value))
    return _block_means(records, people, classes, levels)


def _native_blocks(rows, repeats, classes, levels, offset):
    accuracy, dt = [], []
    for row in rows:
        label = row["label"]
        key = (row["repeat"], label, row["noise_level"])
        accuracy.append((*key, float(row["choice"] == label)))
        if row["choice"] >= 0:
            value = row["L_s"] + offset
            if np.isfinite(value) and value > 0:
                dt.append((*key, value))
    return (_block_means(accuracy, repeats, classes, levels),
            _block_means(dt, repeats, classes, levels))


def write_held_curves(path, score_pin, classes, levels, held_human, native_arms, confidence_record=None):
    """Save centers from the sealed scores, with separately measured human/native SEM."""
    report = checked(score_pin)
    require(report["held_human_outcomes_used"] and report["actual_repeats"] == list(range(10))
            and set(native_arms) == {"reference", "candidate"},
            "Held curves require the completed locked R10 score with both native arms")
    groups = [(label, noise) for label in range(len(classes)) for noise in levels]
    people = sorted({row["subject_id"] for row in held_human})
    human = normalized_rows(held_human, len(classes))
    arms = {}
    for arm in ("human", "reference", "candidate", "no_image"):
        scored = "reference" if arm == "human" else arm
        side = "human" if arm == "human" else "model"
        cells = _cells(report["held_arms"][scored]["conditions"], groups)
        if arm == "human":
            accuracy = _human_blocks(human, people, classes, levels, "choice")
            dt = _human_blocks(human, people, classes, levels, "DT")
        elif arm in native_arms:
            accuracy, dt = _native_blocks(native_arms[arm], report["actual_repeats"], classes, levels,
                                          report["DT_offset_s"])
        else:
            accuracy = dt = None
        arms[arm] = dict(
            accuracy=_series([row[f"{side}_accuracy"] for row in cells], len(classes), accuracy),
            DT_s=_series([row[side]["DT"] for row in cells], len(classes), dt),
        )

    confidence_pin = (confidence_record or {}).get("held_report")
    if confidence_pin is not None:
        held_confidence = checked(confidence_pin)
        map_pin = confidence_record["confidence_lock"]
        require(held_confidence["task"] == report["task"] and held_confidence["confidence_lock"] == map_pin,
                "Confidence curves belong to another task or mapping")
        mapping = checked(map_pin)
        choice = checked(mapping["choice_lock"])
        native_rows = [dict(row, task=report["task"], threshold_hz=report["threshold_hz"],
                            parameters=report["parameters"]) for row in native_arms["candidate"]]
        require(choice["train_lock"] == report["train_lock"]
                and held_confidence["choice_lock"] == mapping["choice_lock"]
                and held_confidence["held_native_sha256"] == choice["held_native_sha256"]
                == confidence.native_signature(native_rows),
                "Confidence curves require the same frozen choice setting and native endpoints")
        cells = _cells(held_confidence["summary"]["cells"], groups)
        human_confidence = _human_blocks(human, people, classes, levels, "C")
        native = make_native(native_rows, len(classes))
        predicted = confidence._predict(native, mapping["map"])
        native_confidence = _block_means(
            ((native.rows[index]["repeat"], native.rows[index]["label"], native.rows[index]["noise_level"], value)
             for index, value in zip(native.valid_indices, predicted, strict=True)),
            report["actual_repeats"], classes, levels,
        )
        arms["human"]["confidence"] = _series([row["human_mean"] for row in cells], len(classes), human_confidence)
        arms["candidate"]["confidence"] = _series([row["model_mean"] for row in cells], len(classes), native_confidence)

    curves = dict(schema=SCHEMA, task=report["task"], classes=classes, noise_levels=levels,
                  train_lock=report["train_lock"], held_accuracy_dt=score_pin, confidence=confidence_pin, arms=arms,
                  uncertainty=dict(
                      statistic="descriptive_SEM_across_finite_block_means",
                      human_blocks="participants", native_blocks="actual_matched_neural_repeats",
                      W0_native_streams="same_seed_distinct_slots_per_image",
                      no_image_blocks="deterministic_TRAIN_summary",
                  ))
    if path.is_file():
        previous = checked(bind(path))
        if previous == curves:
            return bind(path)
        accuracy_dt = dict(curves, confidence=None, arms={
            arm: {key: val for key, val in endpoints.items() if key != "confidence"}
            for arm, endpoints in arms.items()
        })
        require(confidence_pin is not None and previous == accuracy_dt,
                "Existing held curves differ from the exact score or locked confidence")
    write(path, curves)
    return bind(path)
