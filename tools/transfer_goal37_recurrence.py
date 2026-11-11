"""Lock a verified recurrence point on TRAIN, then evaluate only source_0 held.

This is a conditional R1 comparison of already measured native trajectories.
There is no simulator, observer optimization, held selection, or promotion.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import time

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.special import rel_entr

from behavioral.pilot.observation import make_native
from behavioral.research.goal32_native_objective import joint_from_raw
from behavioral.research.mean_confidence_transfer import means as predict_M1_means
from behavioral.research.pooled_observation import make_target, predict_means, truth
from behavioral.research.pooled_protocol import NOISES
from behavioral.research.recurrence_interaction_objective import (
    BANK_SCHEMA, CONFIDENCE, GUARDS, HEADS, NATIVE_SEED, RESULT_SCHEMA, REVIEW_SCHEMA, SUPPORT,
    bind, bound, choice_constraint_deltas, observer_replay, prepare, read, registration_inputs, require,
)
from tools.summarize_pooled_human_fit import learn_noimage, predict_noimage

TASKS = ("3class", "4class")
LOCK_SCHEMA = "goal37_recurrence_locked_source0_held_transfer_v1"
FIELDS = dict(choice_jsd="choice_jsd", accuracy_mae="accuracy", DT_mean_mae_s="DT",
              RT_mean_mae_s="RT", C_mean_mae="C")
REPORTING_SOURCES = (
    "behavioral/pilot/observation.py",
    "behavioral/research/mean_confidence_transfer.py",
    "behavioral/research/pooled_observation.py",
    "behavioral/research/pooled_protocol.py",
    "tools/summarize_pooled_human_fit.py",
)


def fresh(path, result):
    payload = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
    with Path(path).open("x", encoding="utf-8") as stream:
        stream.write(payload + "\n")


def checked_protocol(spec):
    """Check original byte bindings without parsing the trial table."""
    protocol = bound(spec)
    require(protocol["schema"] == "pooled_human_fit_protocol_v1", "Original pooled protocol required")
    dataset = protocol["dataset"]
    for name in ("trials", "cohort", "preprocessing_manifest"):
        require(bind(dataset[name + "_path"])["sha256"] == dataset[name + "_sha256"],
                "Original protocol dataset bytes changed: " + name)
    return protocol


def reporting_sources(registration):
    return {name: registration["source_sha256"][name] for name in REPORTING_SOURCES}


def checked_wave(loop_path, registration, number):
    """Require every reserved point and its independent terminal ownTRAIN record."""
    loop = read(loop_path)
    require(loop["schema"] == "goal37_finite_native_recurrence_loop_v1"
            and loop["status"] == "finite_block_complete" and loop["registration"] == registration
            and len(loop["waves"]) == 1 and loop["waves"][0]["wave"] == number,
            "Both measured waves must be terminal and bound to their own registration")
    if number == 2:
        require(loop["policy"] == "sparse_nominal_feasibility_continuation"
                and loop["stop_reason"] == "one_registered_continuation_measured_and_reviewed",
                "The continuation must actually finish its native measurements and reviews")
    wave = loop["waves"][0]
    requests, bank, measured = (bound(wave[name]) for name in ("requests", "native_bank", "measurements"))
    require(bank["schema"] == BANK_SCHEMA and bank["status"] == "verified"
            and bank["registration"] == registration and bank["held_human_outcomes_read"] is False
            and measured["schema"] == "goal37_recurrence_actual_measurements_v1"
            and measured["status"] == "verified" and measured["registration"] == registration
            and measured["requests"] == wave["requests"] and measured["native_bank"] == wave["native_bank"]
            and measured["held_human_outcomes_read"] is False and measured["measurements"] == loop["measurements"]
            and requests["registration"] == registration and requests["held_human_outcomes_read"] is False,
            "Native bank, immutable requests and terminal reviewed measurements must agree")
    requested = {(task, row["trial_index"]): row for task, group in requests["tasks"].items()
                 for row in group["candidates"]}
    observed = {(row["task"], row["trial_index"]): row for row in measured["measurements"]}
    native = {(row["task"], row["recurrence_point"]["trial_index"]): row for row in bank["candidates"]}
    require(requested and requested.keys() == observed.keys() == native.keys()
            and len(observed) == len(measured["measurements"]) == len(bank["candidates"])
            == sum(len(group["candidates"]) for group in requests["tasks"].values()),
            "Every unique requested point must have a native entry and independent review")
    rows = []
    for identity, point in requested.items():
        task, trial = identity
        row, entry = observed[identity], native[identity]
        value, review = bound(row["measurement"]), bound(row["independent_review"])
        require(task in TASKS and 1 + 3 * (number - 1) <= trial <= 3 * number
                and value["schema"] == RESULT_SCHEMA and review["schema"] == REVIEW_SCHEMA
                and review["status"] == "verified" and review["measurement"] == row["measurement"]
                and value["registration"] == review["registration"] == registration
                and value["native_bank"] == review["native_bank"] == wave["native_bank"]
                and value["task"] == review["task"] == task and value["trial_index"] == review["trial_index"] == trial
                and value["context"] == review["context"] == "source_0"
                and value["original_TRAIN_signature"] == review["original_TRAIN_signature"] == SUPPORT[task]
                and value["held_human_outcomes_read"] is False and review["held_human_outcomes_read"] is False
                and value["actual_native_objective"] is True and value["score_is_surrogate_prediction"] is False
                and value["actual_output_head_sha256"] == HEADS[task]
                and value["primary_confidence"] == CONFIDENCE[task]
                and value["status"] == review["measurement_status"]
                and value["objective"] == review["J"]
                and value["choice_guard_deltas"] == review["choice_guard_deltas"]
                and value["native_controls_eligible"] == review["native_controls_eligible"] == entry["readout_eligible"],
                "Behavioral measurement must retain native, TRAIN and independent-review provenance")
        require(all(value[key] == point[key] == entry["recurrence_point"][key]
                    for key in ("parameter_key", "evaluation_key", "unit_point", "parameters")),
                "Physical parameters or reservation changed")
        rows.append((row, value, review))
    return wave, rows


def frozen_arm(task, endpoint, calibration, replay):
    folder = Path(calibration["path"]).parent
    result = bound(calibration)
    certificate = bound(replay["certificate"])
    require(replay["result"] == calibration and certificate["result"] == calibration
            and certificate["status"] == "independently_replayed_TRAIN_calibration"
            and result["status"] == "TRAIN_calibration_locked" and result["held_evaluation_performed"] is False
            and result["primary_confidence"] == CONFIDENCE[task], "An independently locked matched observer is required")
    arm = dict(endpoint=endpoint, calibration=calibration, certificate=replay["certificate"])
    if task == "3class":
        arm.update(time=bind(folder / "time_histogram.json"), confidence=bind(folder / "M1.json"))
    return arm


def lock(registration, wave1_loop, wave2_loop, output):
    cpu, started = time.process_time(), time.monotonic()
    require(not Path(output).exists(), "Preserve the existing held-transfer lock")
    registration_spec = bind(registration)
    reg, _ = registration_inputs(registration)
    policy = reg["proposal_policy"]
    parent_spec = policy["parent_scientific_registration"]
    parent, _ = registration_inputs(parent_spec["path"])
    require(bind(parent_spec["path"]) == parent_spec
            and policy["schema"] == "goal37_sparse_nominal_feasibility_policy_v1"
            and all(parent[name] == reg[name] for name in ("goal", "protocol", "context", "anchors", "parameterization",
                    "objective_signature_sha256", "choice_guards", "nonworse_tolerance", "confidence_families"))
            and all(reg["source_sha256"].get(name) == digest for name, digest in parent["source_sha256"].items()),
            "Only the compatible two original recurrence waves may enter selection")
    w1, first = checked_wave(wave1_loop, parent_spec, 1)
    w2, second = checked_wave(wave2_loop, registration_spec, 2)
    old_review = bound(policy["independent_wave_review"])
    require(old_review["status"] == "verified_ownTRAIN_results_not_final_acceptance"
            and old_review["loop"] == bind(wave1_loop) and old_review["measured_wave"] == w1["measurements"]
            and old_review["held_human_outcomes_read"] is False, "Original independent wave-1 review changed")
    protocol = checked_protocol(reg["protocol"])
    selected = {}
    for task in TASKS:
        points = [p for p in first + second if p[1]["task"] == task]
        anchor = bound(reg["anchors"][task]["measurement"])
        require(math.isfinite(anchor["objective"]) and anchor["original_TRAIN_signature"] == SUPPORT[task]
                and all(v["anchor_measurement"] == reg["anchors"][task]["measurement"]
                        and v["anchor_independent_review"] == reg["anchors"][task]["independent_review"]
                        and v["reference_calibration"] == anchor["candidate_calibration"]
                        and v["anchor_objective"] == anchor["objective"] for _, v, _ in points),
                "The two waves must compare to the same exact TRAIN anchor")
        qualified = [(item, v, review) for item, v, review in points
                     if v["status"] == "valid" and v["native_controls_eligible"] is True
                     and v["choice_feasible"] is True and review["choice_feasible"] is True
                     and v["independent_observer_replay_passed"] is True and v["all_required_mean_groups_predicted"] is True
                     and set(v["choice_guard_deltas"]) == set(GUARDS)
                     and all(math.isfinite(delta) and delta <= 0 for delta in v["choice_guard_deltas"].values())
                     and math.isfinite(v["objective"]) and 0 <= v["objective"] < anchor["objective"]]
        if not qualified:
            selected[task] = dict(status="anchor_retained_no_qualified_candidate", anchor_J=anchor["objective"])
            continue
        item, winner, independent = min(qualified, key=lambda p: (p[1]["objective"], p[1]["trial_index"]))
        data = prepare(winner["registration"]["path"], winner["native_bank"]["path"], task, winner["candidate"])
        fold = data["fold"]
        require(fold == protocol["tasks"][task]["folds"]["source"][0]
                and data["gate"]["eligible"] is True and data["endpoint"] == winner["candidate_endpoint"]
                and data["reference_endpoint"] == winner["reference_endpoint"]
                and choice_constraint_deltas(data["models"], reg["nonworse_tolerance"]) == winner["choice_guard_deltas"],
                "The native endpoint or original TRAIN decision guards changed")
        replay = observer_replay(winner["candidate_calibration"], data["train"], data["rows"], task, fold)
        require(replay == independent["independently_replayed_calibration"], "Candidate TRAIN certificate changed")
        selected[task] = dict(status="locked_for_conditional_transfer", trial_index=winner["trial_index"],
            candidate=winner["candidate"], candidate_J=winner["objective"], anchor_J=anchor["objective"],
            parameter_key=winner["parameter_key"], parameters=winner["parameters"],
            primary_confidence=CONFIDENCE[task], original_TRAIN_signature=fold["train_signature"],
            measurement=item["measurement"], independent_review=item["independent_review"],
            candidate_arm=frozen_arm(task, data["endpoint"], winner["candidate_calibration"], replay),
            anchor_arm=frozen_arm(task, data["reference_endpoint"], winner["reference_calibration"], data["anchor"]["calibration"]),
            noimage_mapping=learn_noimage(data["train"], int(task[0])),
            noimage_mapping_scope="Deterministic noise-only estimate from original source_0 TRAIN")
    result = dict(schema=LOCK_SCHEMA, status="locked_before_held", registration=registration_spec,
        protocol=reg["protocol"], source=bind(__file__), reporting_source_sha256=reporting_sources(reg),
        wave1=bind(wave1_loop), wave2=bind(wave2_loop),
        measurement_waves=[w1["measurements"], w2["measurements"]], tasks=selected, context="source_0",
        selection="Minimum finite actual TRAIN J among existing eligible guards and strict anchor improvement. Exact J ties between candidates prefer earlier trial; a tie with the anchor retains it.",
        locked_at=datetime.now(timezone.utc).isoformat(), held_human_outcomes_read=False,
        actual_process_seconds=time.process_time() - cpu, wall_seconds=time.monotonic() - started,
        prior_costs=reg["prior_costs"], prior_costs_not_reset=True,
        new_fits=0, new_native_paths=0, human_fit_accepted=False, incumbent_promoted=False, goal_complete=False)
    fresh(output, result)
    return result


def original_subject_ids(task_protocol):
    folds = task_protocol["folds"]["subject"]
    subjects = {person for fold in folds for person in fold["validation_ids"]}
    require(len(folds) == 5 and len(subjects) == 20
            and all(len(fold["validation_ids"]) == 4 and len(fold["train_ids"]) == 16
                    and set(fold["train_ids"]) == subjects.difference(fold["validation_ids"]) for fold in folds),
            "Original five disjoint held-subject groups required")
    return subjects


def held_rows(path, task, fold, subjects, labels):
    """Filter task and source identity before converting any outcome field."""
    sources, rows, seen = set(fold["validation_ids"]), [], set()
    pairs = {(source, noise) for source in sources for noise in NOISES}
    require(not sources.intersection(fold["train_ids"]) and set(labels) == pairs,
            "Native pair table must cover exactly the original held sources and noises")
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["task"] != task or row["source_id"] not in sources:
                continue
            pair = row["source_id"], float(row["noise_level"])
            key = row["subject_id"], *pair
            require(key[0] in subjects and pair in labels and key not in seen
                    and int(row["true_label_vision"]) == labels[pair],
                    "Held participant, source/noise, true label or duplicate key differs from the original design")
            seen.add(key)
            row["noise_level"], row["true_label_vision"] = pair[1], labels[pair]
            for name in ("decision_time_s", "reaction_time_s", "confidence_0_100"):
                row[name] = float(row[name]) if row[name] else float("nan")
            row["choice_vision"] = int(row["choice_vision"]) if row["choice_vision"] else -1
            for name in ("valid_choice", "valid_DT", "valid_RT", "valid_C"):
                require(row[name] in ("True", "False"), "Explicit original validity mask required")
                row[name] = row[name] == "True"
            rows.append(row)
    require(len(rows) == fold["validation_rows"] and seen == {(person, *pair) for person in subjects for pair in pairs},
            "The original held subject/source/noise Cartesian keys are incomplete")
    return rows


def native_held(spec, task, fold):
    require(bind(spec["path"]) == spec, "Locked native endpoint changed")
    sources = set(fold["validation_ids"])
    rows = [r for r in map(json.loads, Path(spec["path"]).read_text(encoding="utf-8").splitlines())
            if r["source_id"] in sources]
    pairs, paths = set(), set()
    for row in rows:
        path = row["physical_native_path"]
        require(row["task"] == task and row["split"] == "test_noisy" and row["repeat"] == 0
                and path["version"] == 1 and path["seed"] == row["native_seed"] == NATIVE_SEED
                and path["slot"] == row["slot"] == row["expected_slot"] and path["batch"] == row["batch"],
                "Only previously verified exact R0 native paths may be used")
        pairs.add((row["source_id"], row["noise_level"]))
        paths.add(tuple(path[name] for name in ("ref", "version", "batch", "slot", "seed")))
    require(pairs == {(source, noise) for source in sources for noise in NOISES}
            and len(rows) == len(pairs) == len(paths) == len({row["index"] for row in rows}),
            "Incomplete or duplicated held R0 paths")
    return sorted(rows, key=lambda row: row["index"])


def held_target(human, k, fold):
    """Preserve every designed cell even when all of its human outcomes are invalid."""
    groups = [(noise, label) for noise in NOISES for label in range(k)]
    matrix = np.full((len(groups), k + 2), np.nan)
    means = {name: np.full(len(groups), np.nan) for name in ("DT", "RT", "C")}
    counts = {name: np.zeros(len(groups), int) for name in ("choice", *means)}
    if any(truth(row.get("source_context_valid", True)) for row in human):
        target = make_target(human, k, norms=fold["norms"])
        indices = [groups.index(group) for group in target.groups]
        matrix[indices] = target.matrix
        for name, values in means.items():
            values[indices] = target.means[name]
        for name, values in counts.items():
            values[indices] = target.counts[name]
    return dict(groups=groups, matrix=matrix, means=means, counts={name: values.tolist() for name, values in counts.items()})


def coverage(observed, predicted):
    return dict(total_groups=len(observed), observed_groups=int(observed.sum()),
                missing_model_groups=int((observed & ~predicted).sum()), compared_groups=int((observed & predicted).sum()))


def finite_or_null(value):
    return float(value) if math.isfinite(value) else None


def held_report(target, prediction, fold, k):
    """Use the original errors on comparable cells, with coverage reported separately."""
    human, model = target["matrix"], prediction["matrix"]
    observed, predicted = np.isfinite(human).all(axis=1), np.isfinite(model).all(axis=1)
    included = observed & predicted
    endpoints = {"choice": coverage(observed, predicted)}
    labels = np.array([label for _, label in target["groups"]])
    raw = dict(choice_jsd=None, accuracy_mae=None)
    bias = None
    if included.any():
        h, m = human[included], model[included]
        mid = (h + m) / 2
        index, chosen = np.arange(len(h)), labels[included]
        raw.update(choice_jsd=float(np.mean(np.sum(.5 * rel_entr(h, mid) + .5 * rel_entr(m, mid), axis=1)) / np.log(2)),
                   accuracy_mae=float(np.mean(np.abs(h[index, chosen] - m[index, chosen]))))
        bias = float(np.max(np.abs((m[:, :k] - h[:, :k]).mean(axis=0))))
    for name, metric in (("DT", "DT_mean_mae_s"), ("RT", "RT_mean_mae_s"), ("C", "C_mean_mae")):
        h, m = target["means"][name], prediction["means"][name]
        observed, predicted = np.isfinite(h), np.isfinite(m)
        endpoints[name] = coverage(observed, predicted)
        included = observed & predicted
        raw[metric] = float(np.mean(np.abs(h[included] - m[included]))) if included.any() else None
    complete = {name: value["observed_groups"] > 0 and value["missing_model_groups"] == 0
                for name, value in endpoints.items()}
    objective = (joint_from_raw(raw, fold["human_human_margins"]) if all(complete.values())
                 else dict(status="incomplete_behavioral_support", total=None))
    ratios = {name: raw[name] / fold["human_human_margins"][margin] if raw[name] is not None else None
              for name, margin in FIELDS.items()}
    within = {name: value <= 1 if value is not None and complete["choice" if name in ("choice_jsd", "accuracy_mae")
                                                               else FIELDS[name]] else None
              for name, value in ratios.items()}
    curves = [dict(noise_level=noise, label=label, human_accuracy=finite_or_null(human[i, label]),
                   model_accuracy=finite_or_null(model[i, label]), unique_fraction=finite_or_null(model[i, :k].sum()),
                   human={n: finite_or_null(v[i]) for n, v in target["means"].items()},
                   model={n: finite_or_null(v[i]) for n, v in prediction["means"].items()})
              for i, (noise, label) in enumerate(target["groups"])]
    return dict(status=objective["status"], J=objective["total"], raw=raw, margin_ratios=ratios,
                within_original_margin=within, endpoint_coverage=endpoints, curves=curves,
                choice_guards=dict(choice_jsd=raw["choice_jsd"], accuracy_mae=raw["accuracy_mae"],
                                   max_response_bias=bias, tie_fraction=finite_or_null(model[:, k].mean()),
                                   timeout_fraction=finite_or_null(model[:, k + 1].mean())),
                human_response_matrix=[[finite_or_null(x) for x in row] for row in human],
                native_response_matrix=[[finite_or_null(x) for x in row] for row in model])


def evaluate(lock_path, lock_sha256, output):
    cpu, started = time.process_time(), time.monotonic()
    require(not Path(output).exists(), "Preserve every held comparison")
    locked_spec = bind(lock_path)
    require(locked_spec["sha256"] == lock_sha256, "Explicit pre-held lock digest required")
    locked = bound(locked_spec)
    require(locked["schema"] == LOCK_SCHEMA and locked["status"] == "locked_before_held"
            and locked["source"] == bind(__file__) and locked["context"] == "source_0"
            and locked["held_human_outcomes_read"] is False and set(locked["tasks"]) == set(TASKS),
            "A valid unmodified source_0 lock is required")
    reg, _ = registration_inputs(locked["registration"]["path"])
    require(bind(locked["registration"]["path"]) == locked["registration"] and locked["protocol"] == reg["protocol"]
            and locked["reporting_source_sha256"] == reporting_sources(reg), "Locked registration/protocol/helpers changed")
    protocol = checked_protocol(locked["protocol"])
    for field in ("wave1", "wave2"):
        bound(locked[field])
    for spec in locked["measurement_waves"]:
        bound(spec)
    results, opened_held = {}, False
    for task, entry in locked["tasks"].items():
        if entry["status"] == "anchor_retained_no_qualified_candidate":
            results[task] = entry
            continue
        require(entry["status"] == "locked_for_conditional_transfer", "Invalid pre-held routing")
        winner, independent = bound(entry["measurement"]), bound(entry["independent_review"])
        require(independent["status"] == "verified" and independent["measurement"] == entry["measurement"]
                and winner["status"] == "valid" and entry["candidate_J"] == winner["objective"] < entry["anchor_J"]
                and entry["primary_confidence"] == winner["primary_confidence"] == CONFIDENCE[task]
                and entry["original_TRAIN_signature"] == winner["original_TRAIN_signature"] == SUPPORT[task]
                and entry["candidate_arm"]["endpoint"] == winner["candidate_endpoint"]
                and entry["anchor_arm"]["endpoint"] == winner["reference_endpoint"]
                and entry["candidate_arm"]["calibration"] == winner["candidate_calibration"]
                and entry["anchor_arm"]["calibration"] == winner["reference_calibration"], "Selected proof or endpoint changed")
        task_protocol = protocol["tasks"][task]
        k, fold = int(task[0]), task_protocol["folds"]["source"][0]
        native = {name: native_held(entry[name + "_arm"]["endpoint"], task, fold) for name in ("candidate", "anchor")}
        pairing = lambda r: tuple(r[f] for f in ("index", "source_id", "noise_level", "label", "repeat", "native_seed", "slot"))
        require(list(map(pairing, native["candidate"])) == list(map(pairing, native["anchor"])), "Held streams are not paired")
        reports = {}
        for name in native:
            arm = entry[name + "_arm"]
            result, certificate = bound(arm["calibration"]), bound(arm["certificate"])
            require(certificate["result"] == arm["calibration"] and result["status"] == "TRAIN_calibration_locked"
                    and result["primary_confidence"] == CONFIDENCE[task], "Observer proof changed after lock")
            reports[name] = (bound(arm["time"]), bound(arm["confidence"])) if k == 3 else (result["calibrations"]["parametric"],)
        labels = {(r["source_id"], r["noise_level"]): r["label"] for r in native["candidate"]}
        human = held_rows(protocol["dataset"]["trials_path"], task, fold, original_subject_ids(task_protocol), labels)
        opened_held = True
        target = held_target(human, k, fold)
        arms = {}
        for name, rows in native.items():
            n = make_native(rows, k)
            require(n.groups == target["groups"], "Native class/noise support differs from the original design")
            calibration = reports[name][0]
            require(calibration["status"] == "converged", "Invalid report calibration has no held prediction")
            means = predict_means(n, calibration["theta"], calibration["confidence"])
            if k == 3:
                confidence = reports[name][1]
                require(confidence["family"] == "M1", "The locked M1 confidence family cannot change")
                means["C"] = predict_M1_means(n, confidence)
            arms[name] = held_report(target, dict(matrix=n.matrix, means=means), fold, k)
        prediction = predict_noimage(entry["noimage_mapping"], [noise for noise, _ in target["groups"]])
        arms["noimage"] = held_report(target, prediction, fold, k)
        complete = all(arm["status"] == "valid_complete_means" for arm in arms.values())
        comparison = {}
        if complete:
            comparison = dict(no_worse_than_anchor={m: arms["candidate"]["raw"][m] <= arms["anchor"]["raw"][m] + 1e-12 for m in FIELDS},
                better_than_noimage={m: arms["candidate"]["raw"][m] < arms["noimage"]["raw"][m] - 1e-12 for m in FIELDS})
        results[task] = dict(status="conditional_transfer_measured" if complete else "incomplete_endpoint_groups",
            candidate=entry["candidate"], trial_index=entry["trial_index"], primary_confidence=entry["primary_confidence"],
            human_rows=len(human), participants=20, noisy_images=len(native["candidate"]), native_repeats_per_image=1,
            human_valid_counts=target["counts"], paired_original_R0_streams=True, arms=arms, comparison=comparison)
    result = dict(schema="goal37_recurrence_conditional_source0_held_comparison_v1", status="evaluated_locked_scope",
        lock=locked_spec, context="source_0", tasks=results, held_human_outcomes_read=opened_held,
        same_cohort_adaptive_internal=True, original_five_source_and_five_subject_evaluation=False,
        actual_process_seconds=time.process_time() - cpu, wall_seconds=time.monotonic() - started,
        prior_costs_not_reset=True,
        new_fits=0, new_native_paths=0, new_held_selection=False, final_R10_confirmation=False,
        human_fit_accepted=False, incumbent_promoted=False, goal_complete=False)
    fresh(output, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    p = actions.add_parser("lock")
    for name in ("registration", "wave1-loop", "wave2-loop", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p = actions.add_parser("evaluate")
    p.add_argument("--lock", type=Path, required=True)
    p.add_argument("--lock-sha256", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = (lock(args.registration, args.wave1_loop, args.wave2_loop, args.output) if args.action == "lock"
              else evaluate(args.lock, args.lock_sha256, args.output))
    print(json.dumps(dict(status=result["status"], output=bind(args.output),
                          tasks={task: value["status"] for task, value in result["tasks"].items()})))


if __name__ == "__main__":
    main()
