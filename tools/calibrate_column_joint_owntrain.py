"""Fit the original paired observation models after an ownTRAIN choice gate."""
from __future__ import annotations

import argparse
from pathlib import Path
import json
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.score_column_joint_owntrain import REFERENCE_ROLES, require, stream_rows
from behavioral.research.goal32_native_objective import bind, bound, calibrate_and_verify, own_rows, sha
from tools.kaggle_parallel_vision import safe_message, write_json


def calibrate(screen_path, output):
    screen = json.loads(screen_path.read_text(encoding="utf-8-sig"))
    require(screen["schema"] == "goal36_native_choice_screen_result_v1"
            and screen["status"] == "verified_TRAIN_choice_screen"
            and screen["held_human_outcomes_read"] is False and screen["native_bank"],
            "A real native candidate with an original choice screen is required")
    reg = bound(screen["registration"])
    bank = bound(screen["native_bank"])
    protocol = bound(reg["protocol"])
    parity = bound(reg["parity_proof"])
    archived = {item["role"]: item for item in parity["controls"]}
    jobs = bound(parity["joint_jobs_manifest"])["jobs"]
    controls = bound(reg["original_observer_contract"])
    trial_path = protocol["dataset"]["trials_path"]
    require(sha(trial_path) == protocol["dataset"]["trials_sha256"], "Original human rows changed")
    output.mkdir(parents=True, exist_ok=False)
    result = dict(schema="goal36_matched_TRAIN_observers_v1", choice_screen=bind(screen_path),
                  native_bank=screen["native_bank"], held_human_outcomes_read=False,
                  human_fit_accepted=False, goal_complete=False, status="running", tasks={})
    write_json(output / "result.json", result)
    for task, data in screen["tasks"].items():
        eligible = [point for point in data["candidates"]
                    if point["eligible_for_matched_observer_fit"] and not point["reused_cache"]]
        if not eligible:
            result["tasks"][task] = {"status": "no_new_choice_qualified_candidate"}
            continue
        selected = next(j["column_joint_spec"]["pilot_selection"] for j in jobs if j["tasks"] == [task])
        samples = {row["index"]: row for row in selected["rows"]}
        sources = set(selected["selected_source_ids"])
        fold = protocol["tasks"][task]["folds"]["source"][0]
        require(sources.issubset(fold["train_ids"]) and selected["TRAIN_signature"] == fold["train_signature"],
                "Source_0 TRAIN scope changed")
        train = [row for row in own_rows(trial_path, task, fold) if row["source_id"] in sources]
        require(len(train) == data["human_TRAIN_rows"], "Matched original participant rows changed")
        baseline = archived[REFERENCE_ROLES[task]]
        policy = baseline["locked_readout"]
        reference, expected = stream_rows(baseline["archived_endpoint"], task, samples, policy, subset=True)
        task_result = {"status": "running", "candidates": []}
        result["tasks"][task] = task_result
        cpu = time.process_time()
        try:
            ref_fit = calibrate_and_verify(train, reference, task, fold, output / task / "reference", controls)
            task_result["reference"] = ref_fit
        except (ValueError, RuntimeError, OSError, AssertionError) as exc:
            task_result.update(status="invalid_reference_fit", reason=safe_message(str(exc)),
                               actual_process_seconds=time.process_time() - cpu)
            write_json(output / "result.json", result)
            continue
        for point in eligible:
            key = point["evaluation_key"]
            matches = [row for row in bank["candidates"] if row["evaluation_key"] == key and row["task"] == task]
            require(len(matches) == 1 and matches[0]["readout_eligible"]
                    and point["endpoint"] == dict(path=matches[0]["endpoint_path"],
                                                  sha256=matches[0]["endpoint_sha256"])
                    and point["parameters"] == matches[0]["parameters"]
                    and all(point["original_choice_gate"]["guards"].values())
                    and point["choice_component_reduction"] > 1e-12,
                    "Candidate must have its own passed choice screen and measured endpoints")
            item = dict(candidate=point["candidate"], evaluation_key=key, status="running")
            task_result["candidates"].append(item)
            try:
                rows, streams = stream_rows(point["endpoint"], task, samples, policy, subset=False)
                require(streams == expected, "Every native stream must remain paired")
                fit = calibrate_and_verify(train, rows, task, fold, output / task / key, controls)
                j = fit["objective"]["total"]
                item.update(status="valid", objective=fit, J_reg=j,
                            improvement_over_reference=ref_fit["objective"]["total"] - j,
                            constraint_deltas=point["constraint_deltas"],
                            actual_native_objective=True, held_human_outcomes_read=False)
                write_json(output / task / key / "objective.json", item)
            except (ValueError, RuntimeError, OSError, AssertionError) as exc:
                item.update(status="invalid_objective", reason=safe_message(str(exc)),
                            actual_native_objective=True, held_human_outcomes_read=False)
            write_json(output / "result.json", result)
        task_result.update(status="TRAIN_calibrations_reviewed", actual_process_seconds=time.process_time() - cpu)
    result["status"] = "terminal_TRAIN_calibration_review"
    write_json(output / "result.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screen", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = calibrate(args.screen, args.output)
    print(json.dumps({task: result["status"] for task, result in report["tasks"].items()}))
