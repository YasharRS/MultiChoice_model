"""Post-lock, descriptive confidence reports for the frozen DT3+C1 cohort.

No circuit, choice, report clock, human value or mask is fitted here. The public
entry point admits only a final identity and its independently verified R10 bank.
Pure numerical functions below also support small synthetic regression fixtures.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import contextmanager
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from behavioral.research.native_sampling_design import describe


SCHEMA = "masked_cohort_postlock_confidence_v1"
PROTOCOL_SCHEMA = "masked_cohort_confidence_protocol_v1"
NOISES = (.68, .74, .8, .86, .92)
FAMILIES = ("sigmoid", "histogram")
POLICY = {
    "families": list(FAMILIES),
    "sigmoid": "100*sigmoid(intercept+slope*log1p(winner_runnerup_gap_hz)); slope>=0",
    "sigmoid_bounds": [[-12., 12.], [0., 20.]],
    "sigmoid_fit": {"method": "Powell", "initial": [0., 1.], "max_evaluations": 2000, "watchdog_seconds": 120},
    "histogram": "Monotone weighted empirical quantile mapping, 101 fixed quantiles, linear interpolation",
    "calibration": "Descriptive in-sample calibration after the circuit and threshold identity lock",
    "criterion": "Equal class-by-noise MAE of full C1 human means versus conditional unique-decision native means",
    "family_tie_preference": "sigmoid",
    "reference_freedom": "Every distinct reference and finalist receives the same two families and fitting limits",
    "confidence_in_circuit_cost": False,
    "confidence_acceptance_threshold": None,
    "undefined_native_confidence": "Ties/timeouts stay undefined, with all-path coverage reported separately",
    "human_uncertainty": "Between-person SEM of available within-person cell means; frozen DT3/C1 validity",
    "native_uncertainty": "SEM of actual R10 conditional unique-decision means, labeled with observed seed/slot design",
    "controls": "Fixed selected map; uniform[0,100] image confidence and within-class-by-noise shuffled image predictions",
    "control_draws": 999,
    "control_seed": 2026111807,
    "control_tail": "One-sided upper tail for Pearson association; no control refitting",
    "reporting_scope": "Same filtered cohort and stimuli; adaptive descriptive reconstruction",
}
CPU_COORDINATION_ROOT = ROOT.parent/"work/native_intrinsic_observer_coordination"


@contextmanager
def shared_numerical_slot(lock_factory=None):
    """Use the same OS-held two slots as the native fitting observers."""
    from tools.monitor_intrinsic_filtered_wang import numerical_slot
    if lock_factory is None:
        from tools.kaggle_parallel_vision import state_lock
        lock_factory = state_lock
    with numerical_slot(lock_factory, CPU_COORDINATION_ROOT):
        yield


def require(value, message):
    if not value:
        raise ValueError(message)


def physical(path):
    path = Path(path).resolve()
    return Path("\\\\?\\"+str(path)) if os.name == "nt" and not str(path).startswith("\\\\?\\") else path


def pin(path):
    path = Path(path).resolve()
    with physical(path).open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"path": str(path), "sha256": digest}


def checked(receipt):
    require(pin(receipt["path"])["sha256"] == receipt["sha256"], "Pinned confidence input changed")
    return json.loads(physical(receipt["path"]).read_text(encoding="utf-8-sig"))


def valid_flag(value):
    require(type(value) is bool or value in ("True", "False"), "Explicit confidence validity flag required")
    return value is True or value == "True"


def moments(values):
    values = np.asarray(values, dtype=float)
    require(values.ndim == 1 and np.isfinite(values).all(), "Finite observed confidence values required")
    return {"mean": float(values.mean()) if len(values) else None,
            "SEM": float(values.std(ddof=1)/math.sqrt(len(values))) if len(values) > 1 else None,
            "n": len(values)}


def human_view(rows, target, expected):
    """Keep every retained row, but read C values only under frozen valid_C."""
    images, groups, seen, participants = defaultdict(list), defaultdict(lambda: defaultdict(list)), set(), set()
    trial_ids, all_images = set(), Counter()
    task, k = target["task"], len(target["classes"])
    metadata = target["image_metadata"]
    masked = set(target["confidence_valid_image_ids"])
    for row in rows:
        index, label, noise = int(row["vision_sample_index"]), int(row["true_label_vision"]), float(row["noise_level"])
        person, trial = row["subject_id"], row["trial_id"]
        require(row["task"] == task and index in target["image_ids"] and 0 <= label < k
                and noise in NOISES and person and trial and trial not in trial_ids and (index, person) not in seen
                and metadata[str(index)] == [row["source_id"], noise, label], "Human image/person/condition identity changed")
        seen.add((index, person))
        trial_ids.add(trial)
        all_images[index] += 1
        participants.add(person)
        if not valid_flag(row["valid_C"]):
            continue
        value = float(row["confidence_0_100"])
        require(index in masked and math.isfinite(value) and 0 <= value <= 100, "Invalid C1 confidence or image mask")
        images[index].append((person, value))
        groups[noise, label][person].append(value)
    require(len(rows) == target["observations"] == expected["retained_rows"]
            and len(participants) == expected["participants"]
            and set(all_images) == set(target["image_ids"])
            and max(all_images.values()) <= expected["participants"]
            and set(images) == masked and len(masked) == expected["images_C"]
            and sum(map(len, images.values())) == expected["valid_C_rows"], "Selected DT3/C1 counts or mask changed")
    cells = {}
    for noise in NOISES:
        for label in range(k):
            people = groups[noise, label]
            require(people, "A human confidence condition is absent")
            cells[noise, label] = dict(moments([np.mean(values) for values in people.values()]),
                                      valid_rows=sum(map(len, people.values())))
    return {"images": images, "cells": cells, "masked": masked, "groups": groups,
            "participants": sorted(participants), "retained_rows": len(rows)}


def native_view(rows, target):
    """Validate full R10 even though confidence uses only the C1 image mask."""
    masked = set(target["confidence_valid_image_ids"])
    images, groups, unique = defaultdict(list), defaultdict(list), []
    seen = set()
    k = len(target["classes"])
    for row in rows:
        index, repeat, label = row["index"], row["repeat"], row["label"]
        key = index, repeat
        choice, tie, timeout = row["choice"], row["tie"], row["timeout"]
        require(type(index) is int and index in target["image_ids"] and type(repeat) is int
                and repeat in range(10) and key not in seen
                and target["image_metadata"][str(index)] == [row["source_id"], row["noise_level"], label]
                and type(choice) is int and type(tie) is bool and type(timeout) is bool
                and ((0 <= choice < k and not tie and not timeout) or (choice == -1 and tie != timeout)),
                "Native confidence path is duplicated, incomplete or misidentified")
        seen.add(key)
        images[index].append(row)
        if choice >= 0:
            gap = row["gap_hz"]
            require(type(gap) in (int, float) and math.isfinite(gap) and gap >= 0,
                    "Unique native decision needs its actual finite nonnegative gap")
            if index in masked:
                groups[row["noise_level"], label, repeat].append(len(unique))
                unique.append(row)
    require(seen == {(i, r) for i in target["image_ids"] for r in range(10)}, "Complete actual R10 image grid required")
    sampling = describe(rows, expected_image_ids=target["image_ids"], expected_repeat_ids=list(range(10)))
    require(sampling["all_images_have_distinct_actual_streams_across_repeats"], "Native repeats reuse an image's stream")
    return {"rows": rows, "images": images, "groups": groups, "unique": unique,
            "gaps": np.array([r["gap_hz"] for r in unique]), "sampling_design": sampling}


def cell_predictions(prediction, native, keys):
    result = {}
    for key in keys:
        values = [float(np.mean(prediction[native["groups"][*key, r]]))
                  for r in range(10) if native["groups"].get((*key, r))]
        result[key] = moments(values)
    return result


def mean_error(mapping, human, native):
    predicted = cell_predictions(apply(mapping, native["gaps"]), native, human["cells"])
    errors = [abs(value["mean"]-human["cells"][key]["mean"]) for key, value in predicted.items() if value["mean"] is not None]
    return float(np.mean(errors)) if len(errors) == len(human["cells"]) else None


def apply(mapping, gaps):
    gaps = np.asarray(gaps, dtype=float)
    if mapping["kind"] == "sigmoid":
        return 100*expit(mapping["intercept"]+mapping["slope"]*np.log1p(gaps))
    require(mapping["kind"] == "histogram", "Unknown registered confidence mapping")
    return np.interp(gaps, mapping["x"], mapping["y"])


def weighted_quantile(values, weights, quantiles):
    order = np.argsort(values, kind="stable")
    values, weights = np.asarray(values)[order], np.asarray(weights)[order]
    require(len(values) and np.isfinite(values).all() and np.isfinite(weights).all() and np.all(weights > 0),
            "Weighted empirical mapping needs finite positive support")
    centers = (np.cumsum(weights)-weights/2)/weights.sum()
    return np.interp(quantiles, centers, values)


def histogram(human, native):
    hvalues, hweights = [], []
    for people in human["groups"].values():
        for values in people.values():
            hvalues.extend(values)
            hweights.extend([1/len(people)/len(values)]*len(values))
    weights = []
    for row in native["unique"]:
        keys = row["noise_level"], row["label"]
        available = sum(bool(native["groups"].get((*keys, r))) for r in range(10))
        weights.append(1/available/len(native["groups"][*keys, row["repeat"]]))
    q = np.linspace(0, 1, 101)
    x = weighted_quantile(native["gaps"], weights, q)
    y = weighted_quantile(hvalues, hweights, q)
    knots = np.unique(x)
    ordinates = [float(np.mean(y[x == point])) for point in knots]
    return {"kind": "histogram", "x": knots.tolist(), "y": ordinates}


def fit_mappings(human, native):
    """Fit only two global numeric readouts, with the same freedom for each arm."""
    if not len(native["unique"]) or any(not any(native["groups"].get((*key, r)) for r in range(10)) for key in human["cells"]):
        return {"status": "missing_native_confidence_condition", "selected": None, "families": {}}
    started, process_started = time.monotonic(), time.process_time()
    def objective(theta):
        if time.monotonic()-started > 120:
            raise TimeoutError("Confidence calibration operational watchdog")
        return mean_error(dict(kind="sigmoid", intercept=float(theta[0]), slope=float(theta[1])), human, native)
    initial = np.array([0., 1.])
    try:
        start_error = objective(initial)
        fitted = minimize(objective, initial, method="Powell", bounds=POLICY["sigmoid_bounds"],
                          options={"maxfev": 2000, "maxiter": 100, "xtol": 1e-5, "ftol": 1e-6})
        bounds = np.asarray(POLICY["sigmoid_bounds"])
        valid = bool(fitted.success and np.isfinite(fitted.fun) and np.isfinite(fitted.x).all()
                     and np.all(fitted.x >= bounds[:, 0]) and np.all(fitted.x <= bounds[:, 1])
                     and fitted.fun <= start_error+1e-8)
        sigmoid = dict(kind="sigmoid", intercept=float(fitted.x[0]), slope=float(fitted.x[1])) if valid else None
        sigmoid_fit = {"valid": valid, "message": str(fitted.message), "evaluations": int(fitted.nfev),
                       "initial_error": start_error, "parameters": sigmoid}
    except TimeoutError as error:
        sigmoid_fit = {"valid": False, "message": str(error), "parameters": None}
    mappings = {"sigmoid": sigmoid_fit, "histogram": {"valid": True, "parameters": histogram(human, native)}}
    for family in mappings.values():
        family["calibration_MAE"] = mean_error(family["parameters"], human, native) if family["valid"] else None
    selected = min((name for name in FAMILIES if mappings[name]["valid"]), key=lambda name: mappings[name]["calibration_MAE"])
    return {"status": "descriptive_mapping_selected", "selected": selected, "families": mappings,
            "mapping": mappings[selected]["parameters"], "wall_seconds": time.monotonic()-started,
            "process_seconds": time.process_time()-process_started}


def correlation(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.ptp(x) < 1e-12 or np.ptp(y) < 1e-12:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def controls(images, *, draws=POLICY["control_draws"], seed=POLICY["control_seed"]):
    """Shuffle already mapped image predictions; calibration is never repeated."""
    available = [row for row in images if row["in_C1_mask"] and row["model"]["mean"] is not None]
    x = np.array([row["human"]["mean"] for row in available], dtype=float)
    y = np.array([row["model"]["mean"] for row in available], dtype=float)
    groups = defaultdict(list)
    for i, row in enumerate(available):
        groups[row["noise_level"], row["label"]].append(i)
    def residual(values):
        result = values.copy()
        for indices in groups.values():
            result[indices] -= result[indices].mean()
        return result
    residual_x = residual(x)
    observed = {"global_r": correlation(x, y), "within_class_noise_r": correlation(residual_x, residual(y))}
    rng = np.random.default_rng(seed)
    nulls = {"uniform": {key: [] for key in observed}, "class_noise_shuffle": {key: [] for key in observed}}
    for _ in range(draws):
        random = rng.uniform(0, 100, size=len(y))
        shuffled = y.copy()
        for indices in groups.values():
            shuffled[indices] = rng.permutation(y[indices])
        for name, prediction in (("uniform", random), ("class_noise_shuffle", shuffled)):
            values = {"global_r": correlation(x, prediction),
                      "within_class_noise_r": correlation(residual_x, residual(prediction))}
            for key, value in values.items():
                if value is not None:
                    nulls[name][key].append(value)
    summary = {}
    for name, null in nulls.items():
        summary[name] = {key: {"valid_draws": len(values),
                              "mean": float(np.mean(values)) if values else None,
                              "q95": float(np.quantile(values, .95)) if values else None,
                              "p_upper": (1+sum(value >= observed[key] for value in values))/(1+len(values))
                              if values and observed[key] is not None else None}
                         for key, values in null.items()}
    return {"observed": observed, "nulls": summary, "draws": draws, "seed": seed,
            "tested_images": len(available), "C1_images": sum(row["in_C1_mask"] for row in images),
            "fixed_mapping": True, "refits": 0, "independent_population_test": False}


def report_arm(human, native, target, fitted, *, control_draws=POLICY["control_draws"]):
    prediction = apply(fitted["mapping"], native["gaps"]) if fitted["selected"] else None
    predicted_images = defaultdict(list)
    if prediction is not None:
        for row, value in zip(native["unique"], prediction, strict=True):
            predicted_images[row["index"]].append(float(value))
    images = []
    for index in target["image_ids"]:
        source, noise, label = target["image_metadata"][str(index)]
        paths = native["images"][index]
        in_mask = index in human["masked"]
        images.append({"index": index, "source_id": source, "noise_level": noise, "label": label,
                       "in_C1_mask": in_mask, "human": moments([v for _, v in human["images"].get(index, [])]),
                       "model": moments(predicted_images[index]), "actual_native_paths": len(paths),
                       "unique_decisions": sum(row["choice"] >= 0 for row in paths),
                       "ties": sum(row["tie"] for row in paths), "timeouts": sum(row["timeout"] for row in paths)})
    model = cell_predictions(prediction, native, human["cells"]) if prediction is not None else {}
    cells = [{"noise_level": noise, "label": label, "human": value,
              "model": model.get((noise, label), moments([]))} for (noise, label), value in human["cells"].items()]
    per_person = [float(np.mean([np.mean(people[person]) for people in human["groups"].values() if person in people]))
                  for person in human["participants"]]
    per_repeat = []
    if prediction is not None:
        for repeat in range(10):
            means = [float(np.mean(prediction[native["groups"][*key, repeat]]))
                     for key in human["cells"] if native["groups"].get((*key, repeat))]
            if len(means) == len(human["cells"]):
                per_repeat.append(float(np.mean(means)))
    coverage = {"choice_DT_images_preserved": len(target["image_ids"]), "C1_requested_images": len(human["masked"]),
                "valid_human_C_rows": sum(len(v) for v in human["images"].values()),
                "C1_images_with_unique_decisions": sum(any(r["choice"] >= 0 for r in native["images"][i]) for i in human["masked"]),
                "C1_images_with_mapped_confidence": sum(bool(predicted_images[i]) for i in human["masked"]),
                "C1_unique_native_decisions": len(native["unique"]),
                "C1_native_paths": len(human["masked"])*10,
                "C1_complete_unique_decision_images": sum(all(r["choice"] >= 0 for r in native["images"][i]) for i in human["masked"]),
                "C1_repeat_cells_with_unique_decisions": len(native["groups"]),
                "C1_repeat_cells_expected": 10*len(human["cells"])}
    return {"calibration": fitted, "images": images, "cells": cells,
            "pooled": {"human": moments(per_person), "model": moments(per_repeat),
                       "weighting": "Equal class-by-noise means within person or native repeat"}, "coverage": coverage,
            "sampling_design": native["sampling_design"],
            "controls": controls(images, draws=control_draws) if prediction is not None else None,
            "native_choices_modified": False, "confidence_in_circuit_cost": False,
            "confidence_acceptance_threshold": None, "independent_population_validation": False}


def evaluate(protocol, final_lock, final_bank, final_reader_sha256, output):
    """Admit actual final R10 through the separately reviewed final-bank reader."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    protocol_pin = pin(protocol)
    registration = checked(protocol_pin)
    require(registration["schema"] == PROTOCOL_SCHEMA and registration["policy"] == POLICY,
            "Use the prospectively registered masked-cohort confidence protocol")
    require(registration["evaluator_source"]["sha256"] == pin(__file__)["sha256"],
            "Confidence evaluator changed after protocol registration")
    reader_path = ROOT/"tools/final_native_r10_wang.py"
    reader_pin = pin(reader_path)
    require(reader_pin["sha256"] == final_reader_sha256, "Final native reader source changed")
    spec = importlib.util.spec_from_file_location("_postlock_confidence_final_reader", reader_path)
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    admitted = reader.verify_final_bank(final_bank, final_lock)
    lock, target = admitted["lock"], admitted["target"]
    require(lock["schema"] == "filtered_wang_final_R10_identity_lock_v1"
            and lock["mode"] == "final_native_R10_confirmation_only" and lock["task"] == target["task"]
            and admitted["bank"]["schema"] == "filtered_wang_verified_final_R10_bank_v1"
            and lock["DT_slope"] == 1. and lock["target_sha256"] == target["target_sha256"],
            "Confidence requires one locked final circuit and independently verified actual R10")
    clock = checked(lock["reference_lock"])
    require(clock["confidence_in_objective"] is False and clock["DT_slope"] == 1.
            and clock["offset_frozen_for_all_candidates"] is True and clock["DT_offset_s"] == lock["DT_offset_s"],
            "Confidence must stay outside the fixed native circuit objective and DT clock")
    selection = checked(target["input_pins"]["selection"])
    require(selection["schema"] == "user_selected_next_fit_behavioral_preprocessing_v1"
            and target["input_pins"]["selection"]["sha256"] == registration["behavioral_selection"]["sha256"],
            "Final fit target uses a different selected cohort")
    manifest = checked(selection["dataset_manifest"])
    require(manifest["schema"] == "user_selected_behavioral_DT3_C1_datasets_v1", "Selected DT3/C1 cohort required")
    task = target["task"]
    require(target["input_pins"]["dataset"]["sha256"] == selection["datasets"][task]["sha256"]
            == manifest["datasets"][task]["sha256"], "Final C1 dataset pin differs")
    require(pin(selection["datasets"][task]["path"])["sha256"] == selection["datasets"][task]["sha256"],
            "Human confidence dataset changed")
    with physical(selection["datasets"][task]["path"]).open(encoding="utf-8-sig", newline="") as stream:
        human = human_view(list(csv.DictReader(stream)), target, manifest["tasks"][task])
    identities = {}
    native_pins = []
    for identifier in sorted(set(admitted["role_map"].values())):
        record = admitted["records"][identifier]
        require(checked(record["endpoints"]) == record["rows"], "Native confidence endpoints changed after final admission")
        native_pins.append(record["endpoints"])
        native = native_view(record["rows"], target)
        fitted = fit_mappings(human, native)
        identities[identifier] = report_arm(human, native, target, fitted)
    require(pin(reader_path) == reader_pin and pin(protocol) == protocol_pin,
            "Bound confidence protocol or final reader changed during evaluation")
    for receipt in (registration["evaluator_source"], target["input_pins"]["selection"], selection["dataset_manifest"],
                    selection["datasets"][task], lock["reference_lock"], admitted["lock_pin"], admitted["bank_pin"], *native_pins):
        require(pin(receipt["path"])["sha256"] == receipt["sha256"], "Confidence input changed during evaluation")
    result = {"schema": SCHEMA, "protocol": protocol_pin, "final_lock": admitted["lock_pin"],
              "final_bank": admitted["bank_pin"], "native_reader": reader_pin,
              "target_sha256": target["target_sha256"], "final_identity_sha256": lock["final_identity_sha256"],
              "DT_offset_s": lock["DT_offset_s"],
              "cohort": target["input_pins"], "task": task, "policy": POLICY,
              "role_map": admitted["role_map"], "identities": identities,
              "confidence_in_circuit_cost": False, "confidence_acceptance_threshold": None,
              "scientific_scope": POLICY["reporting_scope"], "new_neural_runs": 0,
              "parameters_or_native_choices_modified": False}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return pin(output)


if __name__ == "__main__":
    from argparse import ArgumentParser
    from threadpoolctl import threadpool_limits
    parser = ArgumentParser(description=__doc__)
    for name in ("protocol", "final-lock", "final-bank", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--final-reader-sha256", required=True)
    args = parser.parse_args()
    with shared_numerical_slot(), threadpool_limits(limits=1):
        print(json.dumps(evaluate(**vars(args))))
