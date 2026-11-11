"""Freeze one matched K3 observer, then evaluate the original source_0 held images once."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from tools.fit_goal37_k3_competition_history import ROOT, SEAL, checked, prediction, require, work_path
from tools.kaggle_parallel_vision import state_lock, write_json
from tools.protected_kinetic_api import bind, read, sha
from tools.summarize_pooled_human_fit import predict_noimage
from tools.transfer_goal37_recurrence import (
    FIELDS, held_report, held_rows, held_target, native_held, original_subject_ids,
)


LOCK_SCHEMA = "goal37_k3_competition_history_held_lock_v1"
EXTRACTOR = ROOT / "tools/extract_goal37_k3_competition_held_endpoints.py"


def freeze_candidate(fitted, endpoint):
    calibration = fitted["result"]
    folder = checked(calibration).parent
    certificate = bind(folder / "independent_replay.json")
    saved = read(calibration["path"])
    require(read(certificate["path"]) == fitted and fitted["primary_confidence"] == "M1"
            and saved["status"] == "TRAIN_calibration_locked" and not saved["held_evaluation_performed"],
            "The independently verified candidate observer must remain immutable")
    return dict(endpoint=endpoint, calibration=calibration, certificate=certificate,
                time=bind(folder / "time_histogram.json"), confidence=bind(folder / "M1.json"))


def lock(training_path, review_path, output):
    started = time.process_time()
    train, review = read(training_path), read(review_path)
    training = bind(training_path)
    require(train["status"] == "verified_ownTRAIN_matched_observer" and train["native_controls_eligible"]
            and train["eligible_for_conditional_held_lock"] is True and not train["held_human_outcomes_read"]
            and train["candidate_objective"] < train["reference_objective"]
            and review["status"] == "verified" and review["training_result"] == training
            and review["eligible_for_conditional_held_lock"] is True,
            "Independent ownTRAIN qualification is required before opening held outcomes")
    reg = read(checked(train["registration"]))
    for source in reg["source_bindings"]:
        checked(source)
    seal_binding = reg["candidate_readout"]
    require(checked(seal_binding) == SEAL, "This lock is for the single verified K3 rule")
    seal = read(SEAL)
    extraction = read(checked(reg["endpoints_extraction"]))
    availability = seal["exact_full_R0_availability"]
    archive = read(checked(availability))
    protocol = archive["protocol"]
    fold = read(checked(protocol))["tasks"]["3class"]["folds"]["source"][0]
    require(archive["endpoint"] == extraction["original_full_endpoints"]
            and fold["train_signature"] == train["original_train_signature"]
            and fold["validation_rows"] == 2400 and len(fold["validation_ids"]) == 24,
            "The exact original held split or native archive differs")
    noimage = reg["noimage_mapping"]
    require(read(checked(noimage)) == train["noimage_mapping"], "Original noise-only map changed")
    reference = train["reference_frozen_reports"]
    for dependency in reference.values():
        checked(dependency)
    result = dict(schema=LOCK_SCHEMA, status="locked_before_held", passed=True,
                  source=bind(__file__), ownTRAIN_result=training, ownTRAIN_independent=bind(review_path),
                  registration=train["registration"], original_full_endpoints=archive["endpoint"],
                  rule_source=seal["source"], held_extractor_source=bind(EXTRACTOR), seal=seal_binding,
                  availability=availability, protocol=protocol, prior_costs=seal_binding,
                  candidate=freeze_candidate(train["candidate"], reg["candidate_endpoints"]),
                  reference=reference, noimage_mapping=noimage,
                  task="3class", context="source_0", actual_native_repeats=1,
                  planned_held_stimuli=120, planned_held_observations=2400,
                  selection="Exact same-path reference and all original TRAIN choice guards, independently valid "
                            "matched M1 observers, and lower original joint J.",
                  held_human_outcomes_read=False, human_fit_accepted=False, incumbent_promoted=False,
                  goal_complete=False, locked_at=datetime.now(timezone.utc).isoformat(),
                  actual_process_seconds=time.process_time()-started)
    output = work_path(output)
    with state_lock(output):
        require(not output.exists(), "Keep the original prospective held lock")
        write_json(output, result)
    return result


def native_arms(lock_path, lock_sha, extraction_path):
    locked = bind(lock_path)
    require(locked["sha256"] == lock_sha, "Explicit immutable lock digest required")
    record = read(lock_path)
    require(record["schema"] == LOCK_SCHEMA and record["status"] == "locked_before_held"
            and record["source"] == bind(__file__) and record["passed"] is True
            and record["held_human_outcomes_read"] is False, "Only the original fixed held lock is accepted")
    for field in ("ownTRAIN_result", "ownTRAIN_independent", "registration", "rule_source", "held_extractor_source",
                  "seal", "availability", "original_full_endpoints"):
        checked(record[field])
    extracted = read(extraction_path)
    require(extracted["status"] == "verified_held_native_endpoints" and extracted["lock"] == locked
            and extracted["native_paths"] == 120 and not extracted["held_human_outcomes_read"],
            "The exact paired held neural paths must be independently available")
    protocol = read(checked(record["protocol"]))
    task_protocol = protocol["tasks"]["3class"]
    fold = task_protocol["folds"]["source"][0]
    paths = {name: native_held(extracted[name + "_endpoints"], "3class", fold)
             for name in ("reference", "candidate")}
    archived = native_held(record["original_full_endpoints"], "3class", fold)
    require(len(archived) == len(paths["reference"]) == len(paths["candidate"]) == 120
            and archived == paths["reference"], "The reference must be the original held archive")
    mutable = {"choice", "tie", "timeout", "L_s", "gap_hz", "readout_rule", "base_readout_rule", "readout_variant"}
    for old, new in zip(archived, paths["candidate"], strict=True):
        require({k: v for k, v in old.items() if k not in mutable} ==
                {k: v for k, v in new.items() if k not in mutable} and old["readout_rule"] != new["readout_rule"],
                "The locked readout may not change physical identity")
    for name in ("candidate", "reference"):
        for dependency in record[name].values():
            checked(dependency)
    checked(record["noimage_mapping"])
    return record, protocol, task_protocol, fold, paths


def evaluate(lock_path, lock_sha, extraction_path, output):
    start = time.process_time()
    record, protocol, task_protocol, fold, paths = native_arms(lock_path, lock_sha, extraction_path)
    source = protocol["dataset"]
    require(sha(source["trials_path"]) == source["trials_sha256"], "Original trial bytes changed")
    output = work_path(output)
    with state_lock(output):
        require(not output.exists(), "Preserve every held evaluation attempt")
        output.mkdir()
        result = dict(schema="goal37_k3_competition_history_held_result_v1", status="started",
                      lock=bind(lock_path), extraction=bind(extraction_path), source=bind(__file__),
                      held_human_outcomes_read=False, original_margins=fold["human_human_margins"],
                      actual_native_repeats=1, new_native_paths=0, new_fits=0, incumbent_promoted=False,
                      human_fit_accepted=False, goal_complete=False)
        write_json(output / "result.json", result)
        try:
            labels = {(row["source_id"], row["noise_level"]): row["label"] for row in paths["reference"]}
            result["held_human_outcomes_read"] = True
            write_json(output / "result.json", result)
            human = held_rows(source["trials_path"], "3class", fold, original_subject_ids(task_protocol), labels)
            require(len(human) == fold["validation_rows"] == 2400, "Use all original held observations")
            target = held_target(human, 3, fold)
            arms = {name: held_report(target, prediction(rows, record[name], target), fold, 3)
                    for name, rows in paths.items()}
            arms["candidate_with_reference_observer"] = held_report(
                target, prediction(paths["candidate"], record["reference"], target), fold, 3)
            noimage = predict_noimage(read(record["noimage_mapping"]["path"]), [noise for noise, _ in target["groups"]])
            arms["noimage"] = held_report(target, noimage, fold, 3)
            candidate, ref, control = (arms[name] for name in ("candidate", "reference", "noimage"))
            complete = all(arm["status"] == "valid_complete_means" for arm in arms.values())
            if complete:
                passes = {field: bool(candidate["within_original_margin"][field]) for field in FIELDS}
                vs_ref = {field: candidate["raw"][field] < ref["raw"][field] - 1e-12 for field in FIELDS}
                vs_control = {field: candidate["raw"][field] < control["raw"][field] - 1e-12 for field in FIELDS}
                guards = {field: candidate["choice_guards"][field] <= ref["choice_guards"][field] + 1e-12
                          for field in candidate["choice_guards"]}
                result.update(candidate_original_margins=passes, better_than_reference=vs_ref,
                              better_than_noimage=vs_control, original_choice_guards=guards,
                              candidate_minus_reference_J=candidate["J"]-ref["J"])
            result.update(status="verified_scoped_held_metrics" if complete else "incomplete_held_support",
                          arms=arms, held_stimuli=len(labels), original_held_observations=len(human),
                          scope="Same-cohort adaptive internal source_0 validation on the exact archived R0 paths.")
        except Exception as error:
            result.update(status="held_attempt_preserved", error_type=type(error).__name__, error=str(error))
        result.update(actual_process_seconds=time.process_time()-start,
                      completed_at=datetime.now(timezone.utc).isoformat())
        write_json(output / "result.json", result)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    freezing = sub.add_parser("lock")
    freezing.add_argument("--training", required=True, type=Path)
    freezing.add_argument("--review", required=True, type=Path)
    evaluating = sub.add_parser("evaluate")
    evaluating.add_argument("--lock", required=True, type=Path)
    evaluating.add_argument("--lock-sha256", required=True)
    evaluating.add_argument("--extraction", required=True, type=Path)
    for action in (freezing, evaluating):
        action.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    if args.action == "lock":
        result = lock(args.training, args.review, args.output)
    else:
        result = evaluate(args.lock, args.lock_sha256, args.extraction, args.output)
    print(json.dumps({field: result.get(field) for field in ("status", "held_stimuli", "candidate_minus_reference_J")}))
    raise SystemExit(int(result["status"] == "held_attempt_preserved"))


if __name__ == "__main__":
    main()
