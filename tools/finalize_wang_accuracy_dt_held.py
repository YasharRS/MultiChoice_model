"""Freeze a full-TRAIN Wang setting, then confirm it once on held R10 data."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import json
import math

import numpy as np
from threadpoolctl import threadpool_limits

from behavioral.research.wang_accuracy_dt_stage import verify_compact_plan
from tools import fit_postlock_wang_confidence as confidence
from tools import plan_wang_accuracy_dt_search as search
from tools import score_wang_accuracy_dt as scoring
from tools.cpu_fit_slots import reserve
from tools.final_wang_kaggle_gpu import digest
from tools.prepare_wang_accuracy_dt_study import aggregate_training
from tools.propose_final_wang_fit import bind, checked, require, save
from tools.score_final_wang_fit import trials, verify_human
from tools.sized_wang_hosted_entry import verify_rows
from tools.wang_accuracy_dt_held_curves import write_held_curves


LOCK_SCHEMA = "wang_accuracy_dt_final_train_choice_v1"
FINAL_SCHEMA = "wang_accuracy_dt_final_held_review_v1"
R10 = tuple(range(10))
CONFIDENCE_SHUFFLES = 999


def _context(preflight, task, plan_pin):
    doc = checked(preflight)
    registration = doc["registration"]
    root = checked(registration)
    base = root["tasks"][task]
    plan = checked(plan_pin)
    manifest = verify_compact_plan(plan, task)
    require(manifest["registration_sha256"] == registration["sha256"],
            "Compact plans must be bound to the exact prospective registration")
    full_target = checked(doc["files"][task]["train_target"])
    require(full_target["registration_sha256"] == registration["sha256"],
            "The prospective full TRAIN target changed")
    return registration, root, base, plan, full_target


def _same_plan(pin, registered):
    return (pin is not None and pin["sha256"] == registered["sha256"]
            and bind(pin["path"]) == pin)


def freeze(preflight, task, plan_pin, target_pin, measurement_pin, output):
    """Bind one R3-qualified setting before any held human score is computed."""
    registration, _, base, _, full = _context(preflight, task, plan_pin)
    stage = checked(target_pin)
    measured = checked(measurement_pin)
    require(measured["task"] == task and measured["registration_sha256"] == registration["sha256"]
            and measured["stage_target_sha256"] == digest(stage)
            and stage["image_ids"] == full["image_ids"]
            and stage["cells"] == full["cells"] and stage["margins"] == full["margins"],
            "Freeze only a measurement scored on the original complete TRAIN target")
    require(search.next_stage(measured) == "lock_on_TRAIN_for_R10",
            "R10 confirmation needs a full TRAIN candidate with R3 paired improvement")
    selected = measured["selected"]
    reference_pin, candidate_pin = measured["reference_bank"], selected["bank"]
    reference, candidate = checked(reference_pin), checked(candidate_pin)
    require(all(_same_plan(bank["paired_plan"], plan_pin) and bank["phase"] == "train_full" for bank in (reference, candidate))
            and reference["parameters"] == base["geometry"]["center"]
            and reference["threshold_hz"] == base["native_protocol"]["threshold_hz"],
            "Nomination circuit and comparison reference must share the prospective compact TRAIN plan")
    expected_offset = scoring.calibrate_dt_aggregate(full, [
        row for row in checked(reference["endpoints"]) if row["repeat"] == 0
    ])
    require(stage["DT_offset_s"] == expected_offset, "DT alignment must come from actual 25 Hz reference TRAIN R0")
    replay = search.measure(stage, [reference_pin], [candidate_pin],
                            reference_threshold_hz=reference["threshold_hz"])
    require(replay["selected"] == selected and replay["parameters"] == measured["parameters"]
            and search.next_stage(replay) == "lock_on_TRAIN_for_R10",
            "The nominated R3 score does not reproduce from the selected measured banks")
    return _save_lock(output, preflight, task, registration, base, plan_pin, target_pin, measurement_pin,
                      reference_pin, reference, candidate_pin, candidate, expected_offset)


def _save_lock(output, preflight, task, registration, base, plan, target, measurement,
               reference_pin, reference, candidate_pin, candidate, offset):
    return save(output, dict(schema=LOCK_SCHEMA, task=task, status="train_choice_frozen",
        preflight=preflight, registration=registration, paired_plan=plan, train_target=target,
        train_measurement=measurement, geometry_sha256=base["geometry"]["geometry_sha256"],
        reference_R3=reference_pin, candidate_R3=candidate_pin,
        reference_parameters=reference["parameters"], reference_threshold_hz=reference["threshold_hz"],
        candidate_parameters=candidate["parameters"], candidate_threshold_hz=candidate["threshold_hz"],
        DT_offset_s=offset, split=base["split"], confidence_in_selection=False, held_human_outcomes_used=False))


def freeze_reference(preflight, task, plan_pin, target_pin, reference_pin, output):
    """Accept a prospectively registered center that already meets both TRAIN margins at R3."""
    registration, _, base, _, full = _context(preflight, task, plan_pin)
    stage = checked(target_pin)
    view = search._stage_view(stage)
    require(stage["task"] == task and stage["registration_sha256"] == registration["sha256"]
            and stage["fidelity"] == 140 and stage["image_ids"] == full["image_ids"]
            and stage["cells"] == full["cells"] and stage["margins"] == full["margins"],
            "A fixed-reference nomination also needs the original full TRAIN target")
    threshold = base["native_protocol"]["threshold_hz"]
    reference, native, _, _ = search._load_banks([reference_pin], stage)[threshold]
    require(_same_plan(reference["paired_plan"], plan_pin) and reference["phase"] == "train_full"
            and reference["repeat_ids"] == [0, 1, 2] and reference["geometry_sha256"] == base["geometry"]["geometry_sha256"]
            and reference["parameters"] == base["geometry"]["center"] and reference["native_controls_eligible"],
            "A reference lock needs an exact eligible full-TRAIN R3 center")
    offset = scoring.calibrate_dt_aggregate(full, [row for row in native if row["repeat"] == 0])
    require(offset == stage["DT_offset_s"], "The reference TRAIN R0 must define the actual DT offset")
    arm = search._usable_arm(view, native, stage)
    require(arm is not None, "Reference R3 does not produce valid DT")
    no_image = scoring.score_no_image(view, stage["margins"])
    comparison = scoring.compare_arms(arm, arm, no_image, stage["margins"])
    require(all(comparison["endpoints_within_pooled_human_margins"].values())
            and comparison["joint_better_than"]["no_image"], "Reference R3 must pass both TRAIN metrics and no-image comparison")
    return _save_lock(output, preflight, task, registration, base, plan_pin, target_pin, None,
                      reference_pin, reference, reference_pin, reference, offset)


def _final_bank(pin, task, registration, plan_pin, plan, geometry, parameters, threshold_hz):
    doc = checked(pin)
    streams = {(rep["repeat"], row["index"]): (row, rep["seed"])
               for rep in plan["repeats"] for batch in rep["batches"] for row in batch}
    require(doc["schema"] == search.BANK_SCHEMA and doc["task"] == task and doc["phase"] == "all"
            and _same_plan(doc["paired_plan"], plan_pin) and doc["registration"] == registration
            and doc["parameters"] == parameters and doc["threshold_hz"] == threshold_hz
            and tuple(doc["repeat_ids"]) == R10 and doc["geometry_sha256"] == geometry["geometry_sha256"],
            "R10 candidate and matched reference must have the exact frozen circuits and compact stream plan")
    if doc["status"] != "independently_verified_native_bank":
        require(doc["status"] in ("native_controls_ineligible", "native_coverage_incomplete") and doc["endpoints"] is None,
                "Only reviewed native banks can support a final conclusion")
        return doc, None
    require(doc["native_controls_eligible"] and doc["endpoints"],
            "R10 reviewed native banks must pass their required controls")
    native = verify_rows(checked(doc["endpoints"]), streams, geometry, R10)
    return doc, native


def _initial_train(prefix, repeated):
    ids = {row["index"] for row in prefix}
    filtered = [row for row in repeated if row["repeat"] in (0, 1, 2) and row["index"] in ids]
    require(confidence.native_signature(prefix) == confidence.native_signature(filtered),
            "The full R10 bank does not replay exactly the streams used for the TRAIN lock")


def _held_target(task, full, rows, lock):
    split = lock["split"]
    target = aggregate_training(task, rows, {"classes": full["classes"]},
        {"norms": dict(DT=full["margins"]["DT"], C=1., RT=1., choice_jsd=1.),
         "accuracy_margin": full["margins"]["accuracy"]}, {"train_image_ids": split["held_image_ids"]},
        lock["registration"]["sha256"])
    target.update(scope=scoring.HELD_SCOPE, DT_offset_s=lock["DT_offset_s"])
    scoring.checked_target(target)
    return target


def _predict_no_image_from_train(train, held):
    order, human_choice, human_means = scoring.checked_target(train)
    grouped = defaultdict(list)
    for i, (noise, _) in enumerate(order):
        grouped[noise].append(i)
    source = {noise: (human_choice[indices].mean(axis=0), human_means["DT"][indices].mean())
              for noise, indices in grouped.items()}
    view = scoring._aggregate_view(held)
    matrix = np.asarray([source[noise][0] for noise, _ in view.groups])
    dt = np.asarray([source[noise][1] for noise, _ in view.groups])
    return scoring._evaluate(view, matrix, dt, held["margins"])


def confidence_conditional(images, *, draws=CONFIDENCE_SHUFFLES, seed=20261117):
    """Test held image agreement beyond class/noise with whole-source permutations."""
    by_source = defaultdict(list)
    for row in images:
        by_source[row["source_id"]].append(row)
    complete = [sorted(rows, key=lambda row: row["noise_level"]) for rows in by_source.values()
                if len(rows) == 5 and all(row["human_mean"] is not None and row["model_mean"] is not None for row in rows)]
    grouped = defaultdict(list)
    for rows in complete:
        grouped[rows[0]["label"]].append(rows)
    count = dict(images=len(images), complete_sources=len(complete),
                 complete_source_images=5*len(complete), total_sources=len(by_source))
    if not grouped or any(len(rows) < 2 for rows in grouped.values()):
        return dict(count, status="insufficient_complete_pairs", correlation=None, permutation_p_value=None)
    arrays = []
    for label in sorted(grouped):
        human, model = (np.asarray([[row[key] for row in source] for source in grouped[label]], dtype=float)
                        for key in ("human_mean", "model_mean"))
        human -= human[0].copy()
        model -= model[0].copy()
        arrays.append((human-human.mean(axis=0), model-model.mean(axis=0)))
    scale = math.sqrt(sum(float(np.square(h).sum()) for h, _ in arrays)
                      * sum(float(np.square(m).sum()) for _, m in arrays))
    if scale == 0:
        return dict(count, status="zero_residual_variance", correlation=None, permutation_p_value=None)
    observed = sum(float(np.sum(h*m)) for h, m in arrays) / scale
    rng = np.random.default_rng(seed)
    tail = 0
    for _ in range(draws):
        permuted = sum(float(np.sum(h*m[rng.permutation(len(m))])) for h, m in arrays) / scale
        tail += permuted >= observed
    return dict(count, status="held_conditional_agreement_measured", correlation=observed,
                permutation_p_value=(1 + tail)/(1 + draws), draws=draws, seed=seed,
                null="shuffle whole five-noise source profiles within true class",
                matched_covariates=["true_class", "noise"])


def _confidence_fit(task, train_lock, train_human, held_human, train_native, held_native, output):
    definition = checked(train_lock)
    split = definition["split"]
    params, threshold = definition["candidate_parameters"], definition["candidate_threshold_hz"]
    readout_train, readout_held = ([dict(row, task=task, threshold_hz=threshold, parameters=params) for row in data]
                                  for data in (train_native, held_native))
    choice = dict(schema=confidence.CHOICE_SCHEMA, task=task, status="train_wang_choice_locked",
                  objective="accuracy_and_DT", confidence_used_in_selection=False, split=split,
                  parameters=params, threshold_hz=threshold, train_lock=train_lock,
                  train_native_sha256=confidence.native_signature(readout_train),
                  held_native_sha256=confidence.native_signature(readout_held))
    lock_path = output / "choice_lock.json"
    if lock_path.exists():
        require(checked(bind(lock_path)) == choice, "A different choice lock already exists")
    else:
        save(lock_path, choice)
    confidence_file = output / "confidence_lock.json"
    if confidence_file.exists():
        fitted = checked(bind(confidence_file))
        require(fitted["choice_lock"] == bind(lock_path), "Saved confidence belongs to another choice lock")
    else:
        fitted = confidence.select_and_lock(task=task, train_sources=split["train_sources"],
            held_sources=split["held_sources"], train_human=train_human, train_native=readout_train,
            choice_lock_path=lock_path, output=confidence_file)
    if fitted["status"] != "confidence_locked":
        return dict(status="confidence_ineligible_on_TRAIN", confidence_lock=bind(confidence_file))
    held_path = output / "held_confidence.json"
    report = (checked(bind(held_path)) if held_path.exists() else confidence.score_held(
        confidence_lock_path=confidence_file, expected_lock_sha256=bind(confidence_file)["sha256"],
        held_human=held_human, held_native=readout_held, expected_held_native_sha256=choice["held_native_sha256"],
        output=held_path))
    require(report["confidence_lock"] == bind(confidence_file)
            and report["held_native_sha256"] == choice["held_native_sha256"],
            "Saved confidence result belongs to another exact native bank")
    return dict(status=report["status"], confidence_lock=bind(confidence_file), held_report=bind(held_path),
                mapping=report["map_family"], confidence_MAE=report["summary"]["confidence_mean_mae"],
                conditional=confidence_conditional(report["summary"]["images"]))


def evaluate(train_lock, reference_pin, candidate_pin, output, *, fit_confidence=True):
    """Score the locked model on the held-source data while keeping confidence out of acceptance."""
    lock = checked(train_lock)
    task, plan_pin = lock["task"], lock["paired_plan"]
    registration, root, base, plan, full = _context(lock["preflight"], task, plan_pin)
    require(lock["schema"] == LOCK_SCHEMA and lock["status"] == "train_choice_frozen"
            and lock["registration"] == registration and lock["split"] == base["split"]
            and lock["held_human_outcomes_used"] is False and lock["confidence_in_selection"] is False,
            "A frozen TRAIN-only choice lock is required before held evaluation")
    banks = [_final_bank(pin, task, registration, plan_pin, plan, base["geometry"],
                        lock[f"{kind}_parameters"], lock[f"{kind}_threshold_hz"])
             for pin, kind in ((reference_pin, "reference"), (candidate_pin, "candidate"))]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    final_path = output / "held_accuracy_dt.json"
    outcome = dict(schema=FINAL_SCHEMA, task=task, train_lock=train_lock, reference=reference_pin, candidate=candidate_pin,
                   actual_repeats=list(R10), native_bank_status=[bank["status"] for bank, _ in banks],
                   training_selection_reopened=False, independent_population_validation=False)
    combined_path = output / "held_accuracy_dt_and_confidence.json"
    baseline = None
    if final_path.exists():
        baseline = checked(bind(final_path))
        require(all(baseline[key] == value for key, value in outcome.items()),
                "One held evaluation is allowed for the frozen circuit and exact R10 banks")
        if not fit_confidence or baseline["held_human_outcomes_used"] is False:
            return bind(final_path)
        if combined_path.exists():
            combined = checked(bind(combined_path))
            require({key: value for key, value in combined.items() if key != "confidence"} == baseline,
                    "An existing combined report belongs to a different held score")
            return bind(combined_path)
    if any(raw is None for _, raw in banks):
        return save(final_path, dict(outcome, status="R10_native_controls_or_coverage_failed",
                                     held_human_outcomes_used=False, accepted=False))
    reference, candidate = [raw for _, raw in banks]
    for raw, pin in ((reference, lock["reference_R3"]), (candidate, lock["candidate_R3"])):
        _initial_train(checked(checked(pin)["endpoints"]), raw)

    all_human = trials(checked(root["pooled_provenance"])["trials"])[task]
    verify_human(all_human, task, full["classes"])
    train_ids, held_ids = set(lock["split"]["train_image_ids"]), set(lock["split"]["held_image_ids"])
    train_human = [row for row in all_human if int(row["vision_sample_index"]) in train_ids]
    held_human = [row for row in all_human if int(row["vision_sample_index"]) in held_ids]
    train_candidate = [row for row in candidate if row["index"] in train_ids]
    held_candidate = [row for row in candidate if row["index"] in held_ids]
    held_reference = [row for row in reference if row["index"] in held_ids]
    if baseline is None:
        full["DT_offset_s"] = lock["DT_offset_s"]
        held = _held_target(task, full, held_human, lock)
        ref_arm, fit_arm = (scoring.native_arm(held, rows, R10) for rows in (held_reference, held_candidate))
        no_image = _predict_no_image_from_train(full, held)
        comparison = scoring.compare_arms(ref_arm, fit_arm, no_image, held["margins"])
        accepted = (comparison["J"] is not None
                    and all(comparison["endpoints_within_pooled_human_margins"].values())
                    and all(comparison["matched_reference_choice_guards"].values())
                    and comparison["joint_better_than"]["no_image"])
        baseline = dict(outcome, status="held_wang_fit_accepted" if accepted else "held_wang_fit_rejected",
                        training_selection_reopened=False, held_human_outcomes_used=True,
                        threshold_hz=lock["candidate_threshold_hz"], parameters=lock["candidate_parameters"],
                        DT_offset_s=held["DT_offset_s"], margins=held["margins"],
                        observed_held_rows=len(held_human), held_stimuli=len(held_ids), accepted=accepted,
                        no_image_fitted_on=full["scope"],
                        held_arms=dict(reference=ref_arm, candidate=fit_arm, no_image=no_image),
                        comparison=comparison)
        save(final_path, baseline)
    score_pin = bind(final_path)
    curves_path = output / "held_curves.json"
    native_arms = dict(reference=held_reference, candidate=held_candidate)
    if not fit_confidence:
        write_held_curves(curves_path, score_pin, full["classes"], full["noise_levels"], held_human, native_arms)
        return score_pin
    slots = Path(__file__).resolve().parents[2] / "work/cpu_fit_slots"
    with reserve(slots, timeout=120), threadpool_limits(limits=1):
        confidence_record = _confidence_fit(task, train_lock, train_human, held_human,
                                            train_candidate, held_candidate, output)
    write_held_curves(curves_path, score_pin, full["classes"], full["noise_levels"], held_human, native_arms,
                      confidence_record)
    return save(combined_path, dict(baseline, confidence=confidence_record))


def main():
    parser = ArgumentParser(description=__doc__)
    stage = parser.add_subparsers(dest="mode", required=True)
    lock = stage.add_parser("freeze")
    lock.add_argument("--task", required=True, choices=("3class", "4class"))
    for arg in ("preflight", "plan", "target", "measurement", "output"):
        lock.add_argument("--"+arg, required=True, type=Path)
    center = stage.add_parser("freeze-reference")
    center.add_argument("--task", required=True, choices=("3class", "4class"))
    for arg in ("preflight", "plan", "target", "reference", "output"):
        center.add_argument("--"+arg, required=True, type=Path)
    review = stage.add_parser("evaluate")
    for arg in ("lock", "reference", "candidate", "output"):
        review.add_argument("--"+arg, required=True, type=Path)
    review.add_argument("--without-confidence", action="store_true")
    args = parser.parse_args()
    if args.mode == "freeze":
        result = freeze(bind(args.preflight), args.task, bind(args.plan), bind(args.target), bind(args.measurement), args.output)
    elif args.mode == "freeze-reference":
        result = freeze_reference(bind(args.preflight), args.task, bind(args.plan), bind(args.target),
                                  bind(args.reference), args.output)
    else:
        result = evaluate(bind(args.lock), bind(args.reference), bind(args.candidate),
                          args.output, fit_confidence=not args.without_confidence)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
