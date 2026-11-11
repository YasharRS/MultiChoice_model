"""Calibrate and score the registered secondary Wang readout on paired native R3."""

from argparse import ArgumentParser
from collections import defaultdict
import csv
import json
import os
from pathlib import Path
import time

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from threadpoolctl import threadpool_limits

from behavioral.pilot.observation import make_native
from behavioral.research.accumulated_readout import (
    DWELL_MS, STEP_MS, WINDOW_MS, accumulate, background_boundary, decide,
)
from behavioral.research.control_eligibility import preferred_response
from behavioral.research.pooled_observation import make_target, score
from behavioral.research.pooled_protocol import training_signature
from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.fit_goal38_accumulated_wang import endpoints, fit_observer, old_calibrations
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read, sha
from tools.replay_goal38_fixed_reporting_repeats import rows
from tools.score_goal38_descriptive_native import NORM_KEYS, choice_only, joint, no_image
from tools.validate_goal38_reporting_folds import CONTEXTS, TASKS, WORK, checked, load_registration, new_path, require


SCHEMA = "goal38_paired_recurrence_secondary_observers_v1"
EXPOSURE_MS = 250
MODES = ("ON", "OFF")
CONTINUOUS = {"DT_mean_mae_s": "DT", "RT_mean_mae_s": "RT", "C_mean_mae": "C"}


def validate_inputs(registration_ref, native_ref):
    registration = read(checked(registration_ref))
    require(
        registration["schema"] == "goal38_paired_recurrence_behavioral_review_registration_v1"
        and registration["status"] == "registered_after_nominal_controls_before_new_native_results_and_held_scoring"
        and registration["fitting_performed"] is False
        and registration["human_outcomes_opened"] is False
        and (STEP_MS, DWELL_MS, WINDOW_MS) == (5, 50, 1000),
        "Exact prospective paired recurrence registration required",
    )
    for binding in registration["code"].values():
        checked(binding)
    official = read(checked(registration["server_submission"]))
    require(official["status"] == "verified" and len(official["jobs"]) == 6,
            "All six official submitted identities must be verified")
    manifest = read(checked(registration["jobs"]))
    prep = read(checked(registration["preparation"]))
    checked(registration["input_rehearsal"])
    ready = registration["native_readiness"]
    require(ready["original_images"] == TASKS and ready["actual_repeats"] == [0, 1, 2]
            and ready["archived_matched_ON_paths"] == 3 * sum(TASKS.values()),
            "Only the registered complete native R3 bank may be scored")
    native = read(checked(native_ref))
    require(native["schema"] == "verified_goal38_paired_recurrence_R3_v1"
            and native["status"] == "verified" and native["human_outcomes_used"] is False
            and native["behavioral_fits_run"] == 0 and native["final_R10"] is False
            and native["source"] == registration["code"]["native_verifier"]
            and native["preparation"] == registration["preparation"]
            and native["native_paths"] == ready["fresh_OFF_paths"]
            and sum(t["cached_OFF"] for t in native["tasks"].values()) == ready["reused_verified_OFF_paths"]
            and set(native["tasks"]) == set(TASKS)
            and all(t["native_pairs"] == 3 * TASKS[name] for name, t in native["tasks"].items()),
            "An independently verified native collection covering both tasks is required")
    plans = {j["kernel_slug"]: j for j in manifest["jobs"]}
    counts = {ref: job["native_plan"]["coverage"]["native_data_paths"] for ref, job in plans.items()}
    published = {j["ref"]: j["verified_data_paths"] for j in native["jobs"]}
    require(prep["run_id"] == manifest["run_id"] == registration["run_id"]
            and prep["jobs_manifest"] == registration["jobs"]
            and official["jobs_manifest_sha256"] == registration["jobs"]["sha256"]
            and len(plans) == len(native["jobs"]) == 6 and counts == published
            and {(j["ref"], j["version"]) for j in native["jobs"]}
                == {(j["ref"], j["version"]) for j in official["jobs"]} == {(ref, 1) for ref in plans},
            "Collected shard version, coverage or official identity differs")
    ref = registration["original_fold_registration"]
    plan = load_registration(checked(ref), ref["sha256"])
    require(plan["protocol"] == registration["protocol"]
            and plan["trials"] == registration["original_trial_file_identity"]
            and plan["original_observer_review"] == registration["original_R10_reference_and_observer"],
            "Original observation protocol or archived R10 reference changed")
    return registration, plan, native


def load_native(plan, proof, task):
    archived = sorted(rows(plan["tasks"][task]["endpoints"]), key=lambda row: (row["repeat"], row["index"]))
    n = TASKS[task]
    require(len(archived) == n * 10 and all(
        (row["repeat"], row["index"]) == divmod(index, n)
        for index, row in enumerate(archived)), "Complete original R10 identity required")
    paired = rows(proof["tasks"][task]["pairs"])
    require(len(paired) == n * 3, "Every original stimulus must have three physical pairs")
    identity = ("index", "repeat", "source_id", "label", "noise_level")
    for pair, original in zip(paired, archived[:len(paired)], strict=True):
        on = pair["original_ON"]
        off = pair["OFF_physical"]
        require(all(pair[key] == original[key] for key in identity)
                and on == original["physical_native_path"]
                and on["seed"] == off["seed"] and on["slot"] == off["slot"]
                and on["version"] == off["version"] == 1,
                "Paired image, repeat or physical stream differs from original archive")
    return paired, archived


def trajectory(path, k):
    with np.load(path, allow_pickle=False) as source:
        counts, clock = source["pool_counts"], source["time_ms"]
    require(counts.shape == (20, k, 30000), "Physical native count dimensions changed")
    return accumulate(counts, clock)


def registered_boundaries(registration, task):
    controls = registration["evaluation"]["readout_controls"][task]
    result = {}
    k = int(task[0])
    for mode in MODES:
        control = controls[mode]
        require(control["version"] == 1 and len(control["batch_indices"]) == 2,
                "Original nominal control archive required")
        archive = []
        for index in control["batch_indices"]:
            prefix = f"{control['ref']}/1/human_outputs/batches/batch_{index:04d}/"
            meta = read(checked(control["files"][prefix + "batch.json"]))
            data = trajectory(checked(control["files"][prefix + "activity.npz"]), k)
            archive.append((meta, data))
        (background_meta, background), (preferred_meta, preferred) = archive
        require(background_meta["phase"] == "background_control" and preferred_meta["phase"] == "rotating_control",
                "Control stimulus ordering changed")
        bound = background_boundary(background, EXPOSURE_MS)
        unique = int(np.count_nonzero(decide(background, EXPOSURE_MS, bound)[:, 0] >= 0))
        preference = preferred_response(preferred_meta["items"], decide(preferred, EXPOSURE_MS, bound)[:, 0], k)
        require(bound == control["boundary"] and unique == control["background_unique_decisions"]
                and unique <= 1 and preference == control["preferred"] and preference["eligible"],
                "Registered label-free boundary or nominal response did not reproduce")
        result[mode] = bound
    return result


def causal_bank(pairs, task, boundaries):
    """Keep a common row order and decode each verified activity archive once per mode."""
    result = np.full((len(MODES), len(pairs), 5), np.nan)
    for arm, mode in enumerate(MODES):
        grouped = defaultdict(list)
        for index, pair in enumerate(pairs):
            activity = pair["original_ON_activity"] if mode == "ON" else pair["OFF_activity"]
            physical = pair["original_ON"] if mode == "ON" else pair["OFF_physical"]
            grouped[activity["path"], activity["sha256"]].append((index, physical["slot"]))
        for (path, digest), members in grouped.items():
            index, slots = zip(*members, strict=True)
            activity = trajectory(checked({"path": path, "sha256": digest}), int(task[0]))
            result[arm, list(index)] = decide(activity, EXPOSURE_MS, boundaries[mode])[list(slots)]
    validate_decisions(result, len(pairs), int(task[0]))
    return result


def validate_decisions(values, n, k):
    require(values.shape == (len(MODES), n, 5), "Paired decisions have the wrong shape")
    choice, tie, timeout, latency, gap = np.moveaxis(values, -1, 0)
    unique = choice >= 0
    require(np.isin(choice, np.arange(-1, k)).all() and np.isin(tie, (0, 1)).all()
            and np.isin(timeout, (0, 1)).all()
            and np.array_equal(unique.astype(int) + tie + timeout, np.ones(unique.shape))
            and np.array_equal(unique, np.isfinite(latency) & np.isfinite(gap))
            and np.isnan(latency[~unique]).all() and np.isnan(gap[~unique]).all()
            and np.all(latency[unique] >= (EXPOSURE_MS + DWELL_MS) / 1000.0)
            and np.all(latency[unique] <= WINDOW_MS / 1000.0) and np.all(gap[unique] > 0),
            "A rejection became a decision or a decision lacks physical support")


def fold_targets(trials, protocol, task, grouping, fold, include_held=False):
    spec = protocol["folds"][grouping][fold]
    train_ids, held_ids = set(spec["train_ids"]), set(spec["validation_ids"])
    require(not train_ids & held_ids, "Human groups overlap")
    train, held = [], []
    with Path(trials).open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["task"] != task:
                continue
            key = row[grouping + "_id"]
            if key in train_ids:
                destination = train
            elif include_held and key in held_ids:
                destination = held
            else:
                continue
            for field in ("decision_time_s", "reaction_time_s", "confidence_0_100", "noise_level"):
                row[field] = float(row[field]) if row[field] else float("nan")
            for field in ("true_label_vision", "choice_vision"):
                row[field] = int(row[field]) if row[field] else -1
            for flag in ("valid_choice", "valid_DT", "valid_RT", "valid_C"):
                require(row[flag] in ("True", "False"), "Missing explicit human endpoint validity")
                row[flag] = row[flag] == "True"
            destination.append(row)
    require(len(train) == spec["train_rows"] and training_signature(train) == spec["train_signature"]
            and (not include_held or len(held) == spec["validation_rows"]), "Original fold membership or observations changed")
    norms = dict(spec["norms"], accuracy=spec["accuracy_margin"])
    target = make_target(train, int(task[0]), norms=norms)
    validation = make_target(held, int(task[0]), norms=norms) if include_held else None
    return spec, norms, target, validation


def native_mask(native, grouping, ids):
    return np.array([row["source_id"] in ids for row in native]) if grouping == "source" else np.ones(len(native), dtype=bool)


def choose_rows(native, mask):
    return [row for row, take in zip(native, mask, strict=True) if take]


def score_one(target, native_rows, fit, norms):
    """Choice remains observable when continuous reports cannot be calibrated."""
    native = make_native(native_rows, target.k)
    require(native.groups == target.groups, "Different human/native condition coverage")
    choice = choice_only(target, native.matrix)
    result = dict(
        choice, DT_mean_mae_s=None, RT_mean_mae_s=None, C_mean_mae=None,
        unique_fraction=1.0 - choice["tie_fraction"] - choice["timeout_fraction"],
        calibration_status=fit["status"], comparable_continuous_endpoints=False,
        condition_groups=[list(group) for group in target.groups],
        human_response_matrix=[[float(v) if np.isfinite(v) else None for v in row] for row in target.matrix],
        native_response_matrix=native.matrix.tolist(),
    )
    if fit["status"] == "converged":
        measured = score(target, native, fit)
        require(all(np.isclose(measured[key], choice[key], atol=1e-12, rtol=0)
                    for key in ("choice_jsd", "accuracy_mae")), "Choice calculation changed during calibration")
        result.update(measured)
        for key, field in CONTINUOUS.items():
            if (measured["endpoint_errors"][field]["missing_model_groups"] > 0
                    or measured["endpoint_errors"][field]["observed_groups"] == 0):
                result[key] = None
        result["comparable_continuous_endpoints"] = all(result[key] is not None for key in CONTINUOUS)
    result["joint"] = joint(result, norms)
    result["inside_original_human_human_margin"] = {
        key: result[key] is not None and result[key] <= norms[name] for key, name in NORM_KEYS.items()
    }
    return result


def fit(registration_ref, native_ref, task, output):
    registration, plan, proof = validate_inputs(registration_ref, native_ref)
    trials = checked(plan["trials"])
    protocol = read(checked(plan["protocol"]))["tasks"][task]
    pairs, original = load_native(plan, proof, task)
    native = original[:len(pairs)]
    boundaries = registered_boundaries(registration, task)
    output = new_path(output)
    output.mkdir()
    started = time.perf_counter()
    with reserve(WORK / "cpu_fit_slots", timeout=30), threadpool_limits(limits=1):
        decisions = causal_bank(pairs, task, boundaries)
        cache = output / "causal_endpoints.npz"
        np.savez_compressed(cache, decisions=decisions)
        folds = {}
        for grouping, number in sorted(CONTEXTS):
            context = f"{grouping}_{number}"
            spec, norms, target, _ = fold_targets(trials, protocol, task, grouping, number)
            mask = native_mask(native, grouping, set(spec["train_ids"]))
            base = choose_rows(native, mask)
            attempts = {}
            for arm, mode in enumerate(MODES):
                model = endpoints(base, decisions[arm][mask])
                start = time.process_time()
                try:
                    calibrated = fit_observer(target, make_native(model, target.k))
                except (RuntimeError, FloatingPointError) as exc:
                    calibrated = dict(status="invalid", error=str(exc), exception=type(exc).__name__)
                attempts[mode] = save_new(output / f"{context}_{mode}.json", dict(
                    schema=SCHEMA, context=context, mode=mode, boundary=boundaries[mode],
                    human_train_signature=spec["train_signature"], ownTRAIN_rows=len(target.rows),
                    actual_train_paths=len(base), fit=calibrated, process_seconds=time.process_time() - start,
                    ownTRAIN=score_one(target, model, calibrated, norms), held_outcomes_used=False))
                print(f"{task} {context} {mode} {calibrated['status']}", flush=True)
            folds[context] = attempts
    return save_new(output / "TRAIN_lock.json", dict(
        schema=SCHEMA, status="sealed_paired_recurrence_observer_TRAIN", task=task,
        source=bind(__file__), registration=registration_ref, native_proof=native_ref, boundaries=boundaries,
        exposure_ms=EXPOSURE_MS, dwell_ms=DWELL_MS, observation_step_ms=STEP_MS, cutoff_ms=WINDOW_MS,
        fixed_decisions=bind(cache), folds=folds, held_outcomes_used=False, new_native_paths=0,
        wall_seconds=time.perf_counter() - started, final_R10=False, goal_complete=False, recorded_at=now()))


def evaluate(train_ref, output):
    lock = read(checked(train_ref))
    require(lock["schema"] == SCHEMA and lock["status"] == "sealed_paired_recurrence_observer_TRAIN"
            and lock["source"] == bind(__file__) and lock["held_outcomes_used"] is False
            and set(lock["folds"]) == {f"{g}_{i}" for g, i in CONTEXTS}, "Complete immutable ownTRAIN lock required")
    registration, plan, proof = validate_inputs(lock["registration"], lock["native_proof"])
    task = lock["task"]
    require(lock["boundaries"] == registered_boundaries(registration, task)
            and (lock["exposure_ms"], lock["dwell_ms"], lock["observation_step_ms"], lock["cutoff_ms"])
            == (EXPOSURE_MS, DWELL_MS, STEP_MS, WINDOW_MS), "Decision rule changed after TRAIN")
    trials = checked(plan["trials"])
    protocol = read(checked(plan["protocol"]))["tasks"][task]
    pairs, original = load_native(plan, proof, task)
    native = original[:len(pairs)]
    with np.load(checked(lock["fixed_decisions"]), allow_pickle=False) as source:
        decisions = source["decisions"]
    validate_decisions(decisions, len(pairs), int(task[0]))
    protected = old_calibrations(plan["tasks"][task]["observer"])
    output = new_path(output)
    folds = {}
    with threadpool_limits(limits=1):
        for grouping, number in sorted(CONTEXTS):
            context = f"{grouping}_{number}"
            spec, norms, train, _ = fold_targets(trials, protocol, task, grouping, number)
            train_mask = native_mask(native, grouping, set(spec["train_ids"]))
            train_rows = choose_rows(native, train_mask)
            calibrations = {}
            for arm, mode in enumerate(MODES):
                fit_ref = lock["folds"][context][mode]
                record = read(checked(fit_ref))
                require(record["context"] == context and record["mode"] == mode
                        and record["held_outcomes_used"] is False
                        and record["boundary"] == lock["boundaries"][mode]
                        and record["human_train_signature"] == spec["train_signature"],
                        "Observation fit does not belong to this TRAIN context")
                calibrated = record["fit"]
                if calibrated["status"] == "converged":
                    replay = score(train, make_native(endpoints(train_rows, decisions[arm][train_mask]), train.k), calibrated)
                    require(replay == calibrated["training"], "Stored converged fit failed ownTRAIN replay")
                calibrations[mode] = calibrated
            require(protected[context]["signature"] == spec["train_signature"], "Protected R10 TRAIN provenance differs")
            # This is the first read of this fold's held outcomes.
            _, _, _, target = fold_targets(trials, protocol, task, grouping, number, include_held=True)
            held = set(spec["validation_ids"])
            mask = native_mask(native, grouping, held)
            base = choose_rows(native, mask)
            baseline = dict(protected[context]["calibration"], status="converged")
            modes = {
                mode: score_one(target, endpoints(base, decisions[arm][mask]), calibrations[mode], norms)
                for arm, mode in enumerate(MODES)
            }
            controls = {
                "ownTRAIN_no_image": no_image(target, train),
                "original_readout_R3_with_archived_R10_calibration": score_one(target, base, baseline, norms),
                "original_protected_R10": score_one(target, choose_rows(original, native_mask(original, grouping, held)), baseline, norms),
            }
            folds[context] = dict(
                context=context, human_held_rows=len(target.rows), actual_matched_R3_pairs=len(base),
                original_human_human_margins=norms, ON=modes["ON"], OFF=modes["OFF"], controls=controls,
                OFF_minus_ON={key: modes["OFF"][key] - modes["ON"][key]
                              if modes["ON"][key] is not None and modes["OFF"][key] is not None else None
                              for key in NORM_KEYS},
            )
    return save_new(output, dict(
        schema=SCHEMA, status="secondary_paired_recurrence_held_scored", task=task, source=bind(__file__),
        TRAIN_lock=train_ref, registration=lock["registration"], native_proof=lock["native_proof"],
        secondary_calibrated_comparison=True, same_cohort_internal_validation=True,
        primary_fixed_clock_attribution=False, folds=folds, new_native_paths=0, model_promoted=False,
        final_R10=False, goal_complete=False, recorded_at=now()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    train = stages.add_parser("fit")
    for field in ("registration", "native-proof"):
        train.add_argument("--" + field, type=Path, required=True)
    train.add_argument("--registration-sha256", required=True)
    train.add_argument("--native-sha256", required=True)
    train.add_argument("--task", choices=TASKS, required=True)
    train.add_argument("--output-dir", type=Path, required=True)
    held = stages.add_parser("evaluate")
    held.add_argument("--TRAIN-lock", type=Path, required=True)
    held.add_argument("--TRAIN-sha256", required=True)
    held.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "fit":
        result = fit(dict(path=str(args.registration.resolve()), sha256=args.registration_sha256),
                     dict(path=str(args.native_proof.resolve()), sha256=args.native_sha256), args.task, args.output_dir)
    else:
        result = evaluate(dict(path=str(args.TRAIN_lock.resolve()), sha256=args.TRAIN_sha256), args.output)
    print(json.dumps(result), flush=True)

