"""Prospectively register and score the same-cohort pooled native Wang fit."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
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
from behavioral.research import pooled_observation, pooled_protocol
from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.prepare_goal47_regional_rates import WORK, bind, checked, read, require
from tools.score_goal38_descriptive_native import choice_only
from tools.summarize_pooled_human_fit import learn_noimage, metrics_for_prediction, predict_noimage


SCHEMA = "final_wang_full_data_objective_v1"
SCOPE = "same_cohort_all_original_presented_noisy_stimuli"
PROTOCOL = WORK / "pooled_human_fit_20261101/protocol_01.json"
ARCHIVE = WORK / "pooled_human_fit_20261111_v38/full_corpus_choice_reporting_registration_03.json"
TASKS = {"3class": (3, 540, 10800, "t11"), "4class": (4, 720, 14400, "W0")}
BOOTSTRAPS = 200
WATCHDOG_SECONDS = 120.
MAX_EVALUATIONS = 2000
TOL = 1e-12
ERROR_KEYS = {
    "choice_jsd": "choice_jsd", "accuracy_mae": "accuracy", "DT_mean_mae_s": "DT",
    "RT_mean_mae_s": "RT", "C_mean_mae": "C",
}
GUARDS = ("choice_jsd", "accuracy_mae", "max_response_bias", "tie_fraction", "timeout_fraction")
SETTING_KEYS = ("mapping_sha256", "evidence_case", "gain", "contrast", "window_ms")
READOUT_KEYS = ("threshold_hz", "readout_rule", "readout_dwell_ms", "readout_gate_fraction", "readout_margin_hz")
STIMULUS_KEYS = ("source_id", "noise_level", "label")
FORMULA = "(.5*(choice_jsd/mJSD + accuracy_mae/mAcc) + .5*(DT_mean_mae_s/mDT + RT_mean_mae_s/mRT) + C_mean_mae/mC)/3"


def trials(reference):
    rows = pooled_protocol.read_rows(checked(reference))
    require(len(rows) == 25200 and len({r["trial_id"] for r in rows}) == len(rows)
            and Counter(r["task"] for r in rows) == {t: spec[2] for t, spec in TASKS.items()},
            "All original observations must be present exactly once")
    return {task: [r for r in rows if r["task"] == task] for task in TASKS}


def verify_human(human, task, classes):
    k, images, observations, _ = TASKS[task]
    people = {r["subject_id"] for r in human}
    identity = {}
    grid = defaultdict(set)
    for row in human:
        index = int(row["vision_sample_index"])
        source, noise, label = row["source_id"], row["noise_level"], row["true_label_vision"]
        key = source, noise, label
        require(0 <= label < k and noise in pooled_protocol.NOISES and source.split("/")[0] == classes[label]
                and row["subject_id"] not in grid[index] and identity.get(index, key) == key,
                "Original class, image, noise or repeated participant row differs")
        identity[index] = key
        grid[index].add(row["subject_id"])
    require(len(human) == observations and len(people) == 20
            and len(set(identity.values())) == images and set(identity) == set(range(images))
            and all(selected == people for selected in grid.values()), "Incomplete original participant × image support")
    return identity


def rows(reference):
    with checked(reference).open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def frozen_conditions(row):
    return {k: row["setting"][k] for k in SETTING_KEYS} | {k: row[k] for k in READOUT_KEYS}


def register(output):
    source = bind(PROTOCOL)
    protocol = read(checked(source))
    archive_ref = bind(ARCHIVE)
    old = read(checked(archive_ref))
    data = protocol["dataset"]
    trials_ref = dict(path=data["trials_path"], sha256=data["trials_sha256"])
    require(old["trials"] == trials_ref, "Protected archive and original protocol use different human data")
    specs = {}
    for task, human in trials(trials_ref).items():
        k, images, _, label = TASKS[task]
        classes = protocol["tasks"][task]["classes"]
        verify_human(human, task, classes)
        human_grid = pooled_protocol.make_grid(human, k)
        margin = pooled_protocol.bootstrap_margins(
            human, k, subject_draws=20, source_draws=[len(v) for v in human_grid["sources"]],
            iterations=BOOTSTRAPS, seed=int(pooled_protocol.rank(task, "pooled_native_selection_v1")[:8], 16),
        )
        margin["bootstrap"]["sampling_pool"] = "all original observations for authorized same-cohort pooled fit"
        margins = dict(margin["norms"], accuracy=margin["accuracy_margin"])
        ref = old["tasks"][task]["endpoints"]
        native = rows(ref)
        conditions = frozen_conditions(native[0])
        require(len(native) in (images, 10 * images) and all(frozen_conditions(r) == conditions for r in native),
                "Baseline archive or frozen input/readout contract changed")
        specs[task] = dict(
            archived_baseline=ref, identity=label, classes=classes, images=images, observations=len(human),
            human_data_signature=pooled_protocol.training_signature(human), matched_conditions=conditions,
            archived_setting=native[0]["setting"], accuracy_margin=margin["accuracy_margin"],
            margins=margins, **{n: margin[n] for n in ("bootstrap", "human_human_margins")},
        )
    return save_new(output, dict(
        schema=SCHEMA, status="registered_before_new_candidate_native_scoring", scope=SCOPE,
        objective=FORMULA, endpoint_keys=ERROR_KEYS, choice_guards=list(GUARDS), tolerance=TOL,
        instructions=dict(guard="All five named choice/omission errors no worse than the matched native reference",
                          acceptance="All five endpoint errors within independently regenerated pooled human-human margins",
                          inference="In-sample reconstruction of the original participants and stimuli",
                          no_image="One class-balanced response distribution and mean per noise; no image or true class as predictor"),
        observer=dict(kind="parametric", max_nfev=MAX_EVALUATIONS, attempt_seconds=WATCHDOG_SECONDS,
                      shared_across_classes_and_noise=True, same_capacity_for_candidate_and_reference=True,
                      unique_decisions_only=True),
        protocol=source, archive=archive_ref, trials=trials_ref, tasks=specs,
        sources=[bind(Path(__file__)), bind(Path(pooled_observation.__file__)), bind(Path(pooled_protocol.__file__)),
                 bind(Path(choice_only.__code__.co_filename)), bind(Path(learn_noimage.__code__.co_filename))],
        original_reporting_protocol_changed=False, uses_held_evaluation=False, new_neural_paths=0,
    ))


def validate_native(native, task, identities, conditions, repeats):
    k = TASKS[task][0]
    index = {}
    physical = set()
    support = defaultdict(set)
    require(repeats in (1, 3, 10), "Registered native tiers are R1, R3 or R10")
    for row in native:
        i, repeat = row["index"], row["repeat"]
        path = row["physical_native_path"]
        key = tuple(path[c] for c in ("ref", "version", "batch", "slot"))
        seed, slot = path["seed"], path["slot"]
        choice, tie, timeout = row["choice"], row["tie"], row["timeout"]
        require(type(i) is int and i in identities and type(repeat) is int and repeat in range(repeats)
                and (i, repeat) not in index and row["task"] == task and row["split"] == "test_noisy"
                and tuple(row[c] for c in STIMULUS_KEYS) == identities[i] and frozen_conditions(row) == conditions,
                "Foreign, duplicate or mismatched native image/connector/readout")
        require(type(seed) is int and 0 < seed < 2**32 and type(slot) is int and 0 <= slot < 20
                and type(path["batch"]) is int and path["batch"] >= 0 and type(path["version"]) is int
                and path["version"] >= 1 and isinstance(path["ref"], str) and path["ref"] and key not in physical
                and (seed, slot) not in support[i]
                and (row["native_seed"], row["batch"], row["slot"]) == (seed, path["batch"], slot),
                "Missing, duplicated or reused physical native stream")
        require(type(choice) is int and type(tie) is bool and type(timeout) is bool
                and ((0 <= choice < k and not (tie or timeout)) or (choice == -1 and tie != timeout)),
                "Native choice, tie and timeout must be reported exactly")
        require(choice < 0 or all(np.isfinite(row[n]) and row[n] >= 0 for n in ("gap_hz", "L_s")),
                "Unique native choice has invalid neural timing or gap")
        index[i, repeat] = row
        physical.add(key)
        support[i].add((seed, slot))
    require(set(index) == {(i, r) for i in identities for r in range(repeats)}, "Incomplete required native grid")
    return index


def pair(candidate, reference):
    require(candidate.keys() == reference.keys(), "Candidate and reference images/repeats must match")
    for k in candidate:
        current, baseline = candidate[k], reference[k]
        require(all(current[n] == baseline[n] for n in ("native_seed", "slot"))
                and (current.get("paired_baseline_native_path", baseline["physical_native_path"])
                     == baseline["physical_native_path"]),
                "Common random numbers require the exact same seed and physical slot")
        np.testing.assert_allclose(current["input_mean_hz"], baseline["input_mean_hz"], rtol=0, atol=1e-9)


def loss(metrics, margins):
    if any(metrics.get(key) is None or not np.isfinite(metrics[key]) for key in ERROR_KEYS):
        return None
    normalized = {key: metrics[key] / margins[value] for key, value in ERROR_KEYS.items()}
    choice = .5 * (normalized["choice_jsd"] + normalized["accuracy_mae"])
    timing = .5 * (normalized["DT_mean_mae_s"] + normalized["RT_mean_mae_s"])
    confidence = normalized["C_mean_mae"]
    return dict(J=float((choice + timing + confidence) / 3.), choice=float(choice),
                time=float(timing), confidence=float(confidence), normalized=normalized)


def curves(target, prediction, n_unique=None):
    result = []
    k = target.k
    for i, (noise, label) in enumerate(target.groups):
        model = prediction["matrix"][i]
        record = dict(
            noise_level=noise, label=label, human_response=target.matrix[i].tolist(), model_response=model.tolist(),
            human_accuracy=float(target.matrix[i, label]), model_accuracy=float(model[label]),
            tie_fraction=float(model[k]), timeout_fraction=float(model[k + 1]),
            human={n: float(v[i]) for n, v in target.means.items()},
            model={n: float(v[i]) if np.isfinite(v[i]) else None for n, v in prediction["means"].items()},
            human_valid_observations={n: v[i] for n, v in target.counts.items()},
        )
        if n_unique is not None:
            record["native_paths"], record["native_unique_decisions"] = n_unique[noise, label]
        result.append(record)
    return result


def fitted(target, native_rows, margins, arm):
    native = make_native(native_rows, target.k)
    guard_values = choice_only(target, native.matrix)
    started = time.process_time()
    def progress(event):
        print(json.dumps(dict(arm=arm, **event)), flush=True)

    try:
        with reserve(WORK / "cpu_fit_slots", timeout=120.), threadpool_limits(limits=1):
            fit = pooled_observation.fit_staged(target, native, "parametric", max_nfev=MAX_EVALUATIONS,
                deadline=time.monotonic() + WATCHDOG_SECONDS, progress=progress)
    except (ValueError, RuntimeError, TimeoutError) as error:
        fit = dict(status="invalid_preserved", error_type=type(error).__name__, error=str(error))
    result = dict(status=fit["status"], observer=fit, metrics=guard_values.copy(),
                  native_paths=len(native_rows), unique_native_decisions=len(native.valid_indices))
    counts = {g: [0, 0] for g in target.groups}
    for r in native_rows:
        bucket = counts[r["noise_level"], r["label"]]
        bucket[0] += 1
        bucket[1] += r["choice"] >= 0
    means = {n: np.full(len(target.groups), np.nan) for n in target.means}
    if fit["status"] == "converged":
        means = pooled_observation.predict_means(native, fit["theta"], fit["confidence"])
        if all(np.isfinite(v).all() for v in means.values()):
            result["metrics"] = dict(metrics_for_prediction(target, dict(matrix=native.matrix, means=means)),
                                     **{n: guard_values[n] for n in GUARDS[2:]})
        else:
            result["status"] = "invalid_missing_unique_decision_condition"
    result["conditions"] = curves(target, dict(matrix=native.matrix, means=means), counts)
    result["objective"] = loss(result["metrics"], margins)
    result["actual_process_seconds"] = time.process_time() - started
    return result


def no_image(target, margins):
    calibration = learn_noimage(target.rows, target.k)
    predicted = predict_noimage(calibration, [row[0] for row in target.groups])
    metrics = metrics_for_prediction(target, predicted)
    return dict(status="computed", calibration=calibration, conditions=curves(target, predicted),
                metrics=metrics, objective=loss(metrics, margins))


def load_target(registration, task):
    lock = read(registration)
    require(lock["schema"] == SCHEMA and lock["status"] == "registered_before_new_candidate_native_scoring"
            and lock["objective"] == FORMULA and lock["choice_guards"] == list(GUARDS)
            and lock["observer"]["max_nfev"] == MAX_EVALUATIONS
            and lock["observer"]["attempt_seconds"] == WATCHDOG_SECONDS and lock["tolerance"] == TOL,
            "Prospectively frozen pooled objective is required")
    for ref in (*lock["sources"], lock["protocol"], lock["archive"], lock["trials"]):
        checked(ref)
    spec = lock["tasks"][task]
    human = trials(lock["trials"])[task]
    identities = verify_human(human, task, spec["classes"])
    require(pooled_protocol.training_signature(human) == spec["human_data_signature"], "Original human outcomes changed")
    target = pooled_observation.make_target(human, TASKS[task][0], norms=spec["margins"])
    require(len(target.rows) == len(human) and len(target.groups) == 5 * target.k
            and np.isfinite(target.matrix).all() and all(np.isfinite(v).all() for v in target.means.values()),
            "Pooled target drops original rows or has a missing condition")
    return spec, identities, target


def reference_rows(spec, identities, task, repeats, source=None):
    archive_r0 = [row for row in rows(spec["archived_baseline"]) if row["repeat"] == 0]
    stream = source or spec["archived_baseline"]
    selected = [row for row in rows(stream) if row["repeat"] < repeats]
    exact = validate_native(selected, task, identities, spec["matched_conditions"], repeats)
    require(all(row == exact[row["index"], 0] for row in archive_r0)
            and all(row["setting"] == spec["archived_setting"] for row in selected),
            "Matched reference must preserve the archived R0 and exact reference parameters")
    return exact


def baseline(registration, task, repeats, output, reference_bank=None):
    spec, identities, target = load_target(registration, task)
    archive = reference_rows(spec, identities, task, repeats, source=bind(reference_bank) if reference_bank else None)
    result = fitted(target, list(archive.values()), spec["margins"], "reference")
    return save_new(output, dict(status=result["status"], scope=SCOPE, task=task, repeats=repeats,
        registration=bind(registration), reference=bind(reference_bank) if reference_bank else spec["archived_baseline"],
        margins=spec["margins"], arms=dict(reference=result, no_image=no_image(target, spec["margins"])),
        original_observations=len(target.rows), actual_native_objective=result["objective"] is not None,
        complete_coverage=True, J=result["objective"]["J"] if result["objective"] else None,
        guard_deltas=dict.fromkeys(GUARDS, 0.), goal_complete=False))


def score(registration, bank_path, output):
    bank = read(bank_path)
    require(bank["status"] == "verified" and bank["task"] in TASKS and bank["native_controls_eligible"] is True,
            "Verified complete native bank and passed native circuit controls are required")
    task, repeats = bank["task"], bank["repeats_per_image"]
    spec, identities, target = load_target(registration, task)
    margins = spec["margins"]
    reference = reference_rows(spec, identities, task, repeats, bank.get("reference_endpoints"))
    contender = validate_native(rows(bank["endpoints"]), task, identities, spec["matched_conditions"], repeats)
    setting = next(iter(contender.values()))["setting"]
    require(all(r["setting"] == setting for r in contender.values()),
            "One distinct candidate identity is required per verified evaluation")
    pair(contender, reference)
    arms = {"candidate": fitted(target, list(contender.values()), margins, "candidate"),
            "reference": fitted(target, list(reference.values()), margins, "reference"),
            "no_image": no_image(target, margins)}
    a, b = arms["candidate"], arms["reference"]
    deltas = {k: a["metrics"][k] - b["metrics"][k] for k in GUARDS}
    guards = {k: value <= TOL for k, value in deltas.items()}
    endpoints = {k: a["metrics"].get(k) is not None and a["metrics"][k] <= margins[m] + TOL
                 for k, m in ERROR_KEYS.items()}
    gains = {k: a["objective"] is not None and v["objective"] is not None
             and a["objective"]["J"] < v["objective"]["J"] - TOL
             for k, v in arms.items() if k != "candidate"}
    usable = a["objective"] is not None and b["objective"] is not None
    return save_new(output, dict(status="scored" if usable else "invalid_observer_preserved",
        scope=SCOPE, task=task, repeats=repeats, bank=bind(bank_path), registration=bind(registration), arms=arms,
        original_observations=len(target.rows), margins=margins, matched_reference_choice_guards=guards,
        endpoints_within_pooled_human_margins=endpoints, joint_better_than=gains,
        eligible_for_promotion=usable and all(guards.values()) and all(gains.values()),
        pooled_fit_accepted=repeats == 10 and usable and all(guards.values()) and all(endpoints.values()) and all(gains.values()),
        candidate_setting=setting, actual_native_objective=usable, complete_coverage=True,
        J=a["objective"]["J"] if usable else None, guard_deltas=deltas,
        independent_prediction_established=False, goal_complete=False))


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("register", "baseline", "score"):
        action = commands.add_parser(command)
        action.add_argument("--output", type=Path, required=True)
        if command != "register":
            action.add_argument("--registration", type=Path, required=True)
        if command == "baseline":
            action.add_argument("--task", choices=tuple(TASKS), required=True)
            action.add_argument("--repeats", type=int, choices=(1, 3, 10), required=True)
            action.add_argument("--reference-endpoints", type=Path)
        if command == "score":
            action.add_argument("--bank", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "register":
        result = register(args.output)
    elif args.command == "baseline":
        result = baseline(args.registration, args.task, args.repeats, args.output, args.reference_endpoints)
    else:
        result = score(args.registration, args.bank, args.output)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
