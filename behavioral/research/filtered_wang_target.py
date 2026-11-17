"""Pinned, endpoint-aware DT3+C1 human targets and actual native Wang scoring.

This module does not run or decode a circuit. The caller must attest the fixed
native geometry, 500 ms stimulus and 25 Hz decoder before passing its decoded
endpoints here. Confidence is reserved for a separate, matching-mask analysis.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean, median


SCHEMA = "filtered_wang_accuracy_DT_target_v1"
SCORE_SCHEMA = "filtered_wang_accuracy_DT_native_score_v1"
FORMULA = "max(accuracy_mae/mAccuracy, DT_mean_mae_s/mDT)"
NOISES = (.68, .74, .8, .86, .92)
CHOICE_GUARDS = ("choice_jsd", "accuracy_mae", "max_response_bias", "tie_fraction", "timeout_fraction")
TASKS = {"3class": (3, 540), "4class": (4, 720)}
ENDPOINT_FIELDS = {"choice": "choice_vision", "DT": "decision_time_s",
                   "RT": "reaction_time_s", "C": "confidence_0_100"}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _pin(path):
    path = Path(path).resolve()
    data = path.read_bytes()
    return dict(path=str(path), sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))


def _checked_pin(record, relative_to):
    _require(isinstance(record, Mapping) and _sha(record.get("sha256")), "A SHA256 input pin is required")
    path = Path(record["path"])
    if not path.is_absolute():
        path = Path(relative_to) / path
    actual = _pin(path)
    _require(actual["sha256"] == record["sha256"]
             and ("bytes" not in record or actual["bytes"] == record["bytes"]),
             "Pinned input changed: " + str(path))
    return actual


def _same_pin(records):
    return len({(r["sha256"], r.get("bytes")) for r in records}) == 1


def _boolean(value):
    _require(value in ("True", "False"), "Explicit endpoint validity flags are required")
    return value == "True"


def _integer(value, description):
    try:
        result = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Integer " + description + " required") from exc
    _require(str(result) == str(value), "Integer " + description + " required")
    return result


def _number(value, description):
    try:
        result = float(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError("Finite " + description + " required") from exc
    _require(not isinstance(value, bool) and math.isfinite(result), "Finite " + description + " required")
    return result


def _close(a, b):
    return math.isclose(a, b, rel_tol=0., abs_tol=1e-11)


def prepare_target(selection_path, task):
    """Verify selected manifest/CSV/targets and export a JSON-safe human capsule.

    Each endpoint uses its own validity flag. Within each noise/class cell,
    arithmetic source means are averaged equally over available participants,
    exactly as in the pinned targets; unequal retained image counts are allowed.
    Neither valid_joint nor the confidence image mask removes choice or DT.
    """
    _require(task in TASKS, "Only the original three- and four-choice tasks are supported")
    selection_pin = _pin(selection_path)
    selection = json.loads(Path(selection_pin["path"]).read_bytes())
    _require(selection.get("schema") == "user_selected_next_fit_behavioral_preprocessing_v1"
             and selection.get("endpoint_aware_validity_required") is True,
             "Use the user-selected endpoint-aware preprocessing registration")
    base = Path(selection_pin["path"]).parent
    manifest_pin = _checked_pin(selection["dataset_manifest"], base)
    targets_pin = _checked_pin(selection["targets"], base)
    csv_pin = _checked_pin(selection["datasets"][task], base)
    manifest = json.loads(Path(manifest_pin["path"]).read_bytes())
    targets = json.loads(Path(targets_pin["path"]).read_bytes())
    _require(manifest.get("schema") == "user_selected_behavioral_DT3_C1_datasets_v1"
             and targets.get("schema") == "combined_DT3_C1_pooled_targets_v1",
             "The selected DT3+C1 manifest and target schemas are required")
    receipt, human = manifest["tasks"][task], targets["tasks"][task]
    _require(_same_pin([selection["targets"], manifest["targets"]])
             and _same_pin([selection["datasets"][task], manifest["datasets"][task],
                            receipt["local_file"], human["source_dataset"]]),
             "Selection, manifest and human targets must pin the same processed inputs")
    k, n_images = TASKS[task]
    classes, noises = human["classes"], human["noise_levels"]
    _require(len(classes) == k and len(set(classes)) == k and all(isinstance(c, str) and c for c in classes)
             and noises == list(NOISES), "The original class and five-noise grid is required")
    margins = {name: _number(human["margins"][name], "human-human margin")
               for name in ("accuracy", "DT", "choice_jsd")}
    _require(all(v > 0 for v in margins.values()), "Positive pinned human-human margins are required")

    # Keeping human records local prevents individual outcomes entering the capsule.
    samples = {name: defaultdict(lambda: defaultdict(list)) for name in ENDPOINT_FIELDS}
    counts = {name: Counter() for name in ENDPOINT_FIELDS}
    image_metadata, image_counts, valid_c_images = {}, Counter(), set()
    seen_trials, seen_design, participants, source_labels = set(), set(), set(), {}
    with Path(csv_pin["path"]).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            index = _integer(row["vision_sample_index"], "human image index")
            label = _integer(row["true_label_vision"], "human class")
            noise = _number(row["noise_level"], "human noise")
            source, subject, trial = row["source_id"], row["subject_id"], row["trial_id"]
            _require(row["task"] == task and 0 <= index < n_images and 0 <= label < k and noise in NOISES
                     and source and subject and trial and row["class_name"] == classes[label]
                     and ("source_context_valid" not in row or _boolean(row["source_context_valid"])),
                     "Invalid processed human stimulus identity")
            identity, design = [source, noise, label], (subject, source, noise)
            _require(trial not in seen_trials and design not in seen_design
                     and image_metadata.setdefault(str(index), identity) == identity
                     and source_labels.setdefault(source, label) == label,
                     "Duplicate human trial or inconsistent image/source identity")
            seen_trials.add(trial)
            seen_design.add(design)
            participants.add(subject)
            image_counts[index] += 1
            group = noise, label
            for name, field in ENDPOINT_FIELDS.items():
                if not _boolean(row["valid_" + name]):
                    continue
                value = (_integer(row[field], "human choice") if name == "choice"
                         else _number(row[field], "valid human " + name))
                _require((name == "choice" and 0 <= value < k)
                         or (name == "C" and 0 <= value <= 100)
                         or (name in ("DT", "RT") and value > 0), "Invalid value marked endpoint-valid")
                samples[name][group][subject].append(value)
                counts[name][group] += 1
                if name == "C":
                    valid_c_images.add(index)

    _require(set(image_counts) == set(range(n_images)) and len(participants) == 20
             and len(source_labels) == 36*k and all(
                 len({tuple(v[:2]) for v in image_metadata.values() if v[2] == label}) == 180
                 and sum(c == label for c in source_labels.values()) == 36 for label in range(k))
             and all({v[1] for v in image_metadata.values() if v[0] == source} == set(NOISES)
                     for source in source_labels), "All original images, sources and twenty participants are required")
    endpoint_counts = {name: sum(counter.values()) for name, counter in counts.items()}
    _require(receipt["retained_rows"] == len(seen_trials)
             and receipt["participants"] == len(participants)
             and receipt["images_choice_DT_RT"] == n_images
             and receipt["minimum_rows_per_presented_image"] == min(image_counts.values())
             and 18 <= min(image_counts.values()) <= max(image_counts.values()) <= 20
             and all(receipt["valid_" + name + "_rows"] == count for name, count in endpoint_counts.items())
             and receipt["images_C"] == human["C_valid_images"] == len(valid_c_images),
             "Processed endpoint validity counts disagree with the pinned manifest")
    cells = []
    for pos, (noise, label) in enumerate((n, c) for n in NOISES for c in range(k)):
        group = noise, label
        _require(all(samples[name][group] for name in ("choice", "DT")), "Every human choice and DT cell is required")
        per_subject = samples["choice"][group].values()
        choice = [fmean(sum(v == c for v in values)/len(values) for values in per_subject)
                  for c in range(k)] + [0., 0.]
        dt = fmean(fmean(values) for values in samples["DT"][group].values())
        _require(len(human["choice_matrix"]) == 5*k
                 and len(human["choice_matrix"][pos]) == k+2
                 and all(_close(a, b) for a, b in zip(choice, human["choice_matrix"][pos]))
                 and _close(dt, human["human"]["DT"][label][NOISES.index(noise)])
                 and _close(choice[label], human["human"]["accuracy"][label][NOISES.index(noise)]),
                 "Recomputed endpoint-aware human aggregates disagree with pinned targets")
        cells.append(dict(noise_level=noise, label=label, choice=choice, DT=dt,
                          valid_observations={name: counts[name][group] for name in ("choice", "DT")}))
    target = dict(schema=SCHEMA, task=task, scope="all_user_selected_DT3_C1_images", formula=FORMULA,
                  classes=classes, noise_levels=noises, images=n_images, image_ids=list(range(n_images)),
                  image_metadata=image_metadata, observations=len(seen_trials), participants=len(participants),
                  endpoint_valid_counts=endpoint_counts, cells=cells, margins=margins,
                  rows_per_image_range=[min(image_counts.values()), max(image_counts.values())],
                  confidence_valid_image_ids=sorted(valid_c_images), confidence_scored=False,
                  contains_individual_or_image_level_human_outcomes=False,
                  input_pins=dict(selection=selection_pin, dataset_manifest=manifest_pin,
                                  targets=targets_pin, dataset=csv_pin))
    target["target_sha256"] = _digest(target)
    return target


def _checked_target(target):
    _require(isinstance(target, Mapping) and target.get("schema") == SCHEMA
             and target.get("task") in TASKS and target.get("formula") == FORMULA
             and target.get("confidence_scored") is False
             and target.get("contains_individual_or_image_level_human_outcomes") is False
             and _sha(target.get("target_sha256"))
             and _digest({key: value for key, value in target.items() if key != "target_sha256"}) == target["target_sha256"],
             "The pinned filtered target identity changed; old/raw target scores cannot be reused")
    k, images = TASKS[target["task"]]
    _require(target["images"] == images and target["image_ids"] == list(range(images))
             and set(target["image_metadata"]) == {str(i) for i in range(images)}
             and [(c["noise_level"], c["label"]) for c in target["cells"]]
             == [(noise, label) for noise in NOISES for label in range(k)], "Complete filtered human target required")
    return k


def _native_rows(target, rows):
    k = _checked_target(target)
    rows = list(rows.values() if isinstance(rows, Mapping) else rows)
    _require(bool(rows), "Actual native endpoints are required")
    seen, repeats, grouped = {}, set(), defaultdict(list)
    for row in rows:
        index, repeat, label = (row.get(name) for name in ("index", "repeat", "label"))
        noise, source = row.get("noise_level"), row.get("source_id")
        _require(type(index) is int and 0 <= index < target["images"]
                 and type(repeat) is int and 0 <= repeat < 10 and type(label) is int
                 and type(noise) in (int, float) and math.isfinite(noise)
                 and target["image_metadata"][str(index)] == [source, noise, label]
                 and (index, repeat) not in seen, "Duplicate or foreign native image, repeat, class, source or noise")
        choice, tie, timeout = (row.get(name) for name in ("choice", "tie", "timeout"))
        _require(type(choice) is int and type(tie) is bool and type(timeout) is bool
                 and ((0 <= choice < k and not (tie or timeout)) or (choice == -1 and tie != timeout)),
                 "Native integer choices, ties and timeouts must be disjoint actual endpoints")
        if choice >= 0:
            latency = row.get("L_s")
            _require(type(latency) in (int, float) and math.isfinite(latency) and latency >= 0,
                     "Unique native decisions require finite nonnegative measured latency")
        seen[index, repeat] = row
        repeats.add(repeat)
        grouped[noise, label].append(row)
    _require(len(seen) == target["images"]*len(repeats)
             and all((index, repeat) in seen for repeat in repeats for index in target["image_ids"]),
             "Every original image requires one actual native record per repeat; full coverage is mandatory")
    return rows, seen, sorted(repeats), grouped


def _paired_field(row, names, description):
    values = [row[name] for name in names if name in row]
    _require(values and all(type(v) is int and v >= 0 for v in values) and len(set(values)) == 1,
             "Paired native comparisons require consistent measured " + description)
    return values[0]


def calibrate_dt_offset(target, reference_rows):
    """Return one equally-cell-weighted L1 offset from full-corpus reference R1.

    Only unique native choices contribute latency; ties and timeouts retain their
    choice mass and never receive invented DTs. Every cell needs a real latency.
    The returned offset must be frozen by the caller for all candidate scores.
    """
    rows, _, repeats, grouped = _native_rows(target, reference_rows)
    _require(repeats == [0], "DT offset calibration requires complete reference R1 (repeat 0) only")
    differences = []
    for cell in target["cells"]:
        values = [row["L_s"] for row in grouped[cell["noise_level"], cell["label"]] if row["choice"] >= 0]
        _require(values, "Every reference cell needs a unique actual native decision for DT calibration")
        differences.append(cell["DT"] - fmean(values))
    offset = float(median(differences))
    _require(all(row["L_s"] + offset > 0 for row in rows if row["choice"] >= 0),
             "The fixed reference offset must give positive DTs for every unique decision")
    return offset


def score_native(target, rows, dt_offset_s, reference_rows=None):
    """Score actual full-corpus endpoints with a caller-frozen additive DT offset.

    Optional reference records must match every image/repeat's seed and physical
    slot. This produces measured metrics, not a fit acceptance or GPU attestation.
    """
    k = _checked_target(target)
    offset = _number(dt_offset_s, "fixed reference DT offset")
    rows, indexed, repeats, grouped = _native_rows(target, rows)
    if reference_rows is not None:
        _, reference, reference_repeats, _ = _native_rows(target, reference_rows)
        _require(repeats == reference_repeats and set(indexed) == set(reference),
                 "Paired native reference coverage and repeats must match")
        for key, row in indexed.items():
            other = reference[key]
            _require(_paired_field(row, ("seed", "native_seed"), "seed")
                     == _paired_field(other, ("seed", "native_seed"), "seed")
                     and _paired_field(row, ("expected_slot", "slot"), "physical slot")
                     == _paired_field(other, ("expected_slot", "slot"), "physical slot"),
                     "Paired native seed or physical slot mismatch")

    conditions, accuracy_residuals, dt_residuals, distributions, invalid_paths = [], [], [], [], 0
    jsds, biases = [], [0.] * k
    for cell in target["cells"]:
        part = grouped[cell["noise_level"], cell["label"]]
        frequencies = Counter(row["choice"] if row["choice"] >= 0 else k + int(row["timeout"]) for row in part)
        response = [frequencies[c]/len(part) for c in range(k+2)]
        unique = [row for row in part if row["choice"] >= 0]
        invalid = sum(row["L_s"] + offset <= 0 or not math.isfinite(row["L_s"] + offset) for row in unique)
        invalid_paths += invalid
        dt = fmean(row["L_s"] + offset for row in unique) if unique and not invalid else None
        acc_delta = response[cell["label"]] - cell["choice"][cell["label"]]
        dt_delta = None if dt is None else dt - cell["DT"]
        accuracy_residuals.append(acc_delta)
        dt_residuals.append(dt_delta)
        distributions.append(response)
        middle = [(h+m)/2 for h, m in zip(cell["choice"], response)]
        jsds.append(.5*sum(p*math.log2(p/mid) for distribution in (cell["choice"], response)
                          for p, mid in zip(distribution, middle) if p > 0))
        for c in range(k):
            biases[c] += (response[c] - cell["choice"][c])/len(target["cells"])
        conditions.append(dict(noise_level=cell["noise_level"], label=cell["label"],
                               human_response=cell["choice"], model_response=response,
                               human_accuracy=cell["choice"][cell["label"]], model_accuracy=response[cell["label"]],
                               human={"DT": cell["DT"]}, model={"DT": dt},
                               native_paths=len(part), native_unique_decisions=len(unique),
                               human_valid_observations=cell["valid_observations"]))
    metrics = dict(accuracy_mae=fmean(abs(v) for v in accuracy_residuals),
                   DT_mean_mae_s=(fmean(abs(v) for v in dt_residuals) if all(v is not None for v in dt_residuals) else None),
                   choice_jsd=fmean(jsds), max_response_bias=max(map(abs, biases)),
                   tie_fraction=sum(row["tie"] for row in rows)/len(rows),
                   timeout_fraction=sum(row["timeout"] for row in rows)/len(rows))
    normalized = dict(accuracy_mae=metrics["accuracy_mae"]/target["margins"]["accuracy"],
                      DT_mean_mae_s=(None if metrics["DT_mean_mae_s"] is None
                                     else metrics["DT_mean_mae_s"]/target["margins"]["DT"]))
    objective = None if normalized["DT_mean_mae_s"] is None else dict(J=max(normalized.values()), normalized=normalized)
    residuals = dict(accuracy=accuracy_residuals, DT_s=dt_residuals,
                     normalized_accuracy=[v/target["margins"]["accuracy"] for v in accuracy_residuals],
                     normalized_DT=[None if v is None else v/target["margins"]["DT"] for v in dt_residuals])
    return dict(schema=SCORE_SCHEMA, task=target["task"], target_sha256=target["target_sha256"], formula=FORMULA,
                DT_offset_s=offset, repeats=repeats, metrics=metrics, objective=objective, residuals=residuals,
                conditions=conditions, native_response_matrix=distributions, native_paths=len(rows),
                native_unique_decisions=sum(row["choice"] >= 0 for row in rows),
                invalid_additive_DT_paths=invalid_paths, complete_coverage=True,
                coverage=dict(expected_paths=target["images"]*len(repeats), observed_paths=len(rows),
                              images_per_repeat={str(r): target["images"] for r in repeats}),
                paired_reference_verified=reference_rows is not None,
                actual_native_objective=objective is not None, confidence_scored=False)
