"""Measure one registered recurrence point's actual ownTRAIN mean objective.

No simulation or remote operation. Choice-infeasible native points retain a
finite measured J when their report fit is valid; failed controls/fits get no J.
"""
import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from behavioral.research.recurrence_interaction_objective import (
    prepare, bind, read, RESULT_SCHEMA, HEADS, SUPPORT, CONFIDENCE, choice_constraint_deltas,
)
from behavioral.research.goal32_native_objective import calibrate_and_verify
from tools.kaggle_parallel_vision import write_json, state_lock


def score(registration, bank, task, candidate, output):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Preserve completed, invalid and active objective attempts")
    output.mkdir(parents=True, exist_ok=False)
    cpu, tick = time.process_time(), time.monotonic()
    record = dict(schema=RESULT_SCHEMA, status="starting", task=task, context="source_0", candidate=candidate,
                  registration=bind(registration), native_bank=bind(bank), objective=None,
                  choice_guard_deltas=None, noise_variance=None, constraint_noise_variances=None,
                  noise_variance_status="unresolved_single_actual_repeat_not_zero_variance",
                  actual_native_objective=True, score_is_surrogate_prediction=False,
                  held_human_outcomes_read=False, new_native_paths=0, human_fit_accepted=False, goal_complete=False,
                  observer_fits_started=False, independent_observer_replay_passed=False,
                  all_required_mean_groups_predicted=False, independent_review_ready=False)
    control = dict(status="running", pid=os.getpid(), command=sys.argv,
                   started_at=datetime.now(timezone.utc).isoformat())
    watchdog = 1200.0

    def progress(value):
        elapsed = time.monotonic() - tick
        if elapsed > watchdog:
            raise TimeoutError("Registered operational recurrence objective watchdog")
        message = dict(value, task=task, candidate=candidate, pid=os.getpid(), elapsed_seconds=elapsed)
        write_json(output / "progress.json", message)
        print("GOAL37_RECURRENCE_OBJECTIVE " + json.dumps(message), flush=True)

    with state_lock(output / "controller.json"):
        write_json(output / "controller.json", control)
        try:
            data = prepare(registration, bank, task, candidate)
            reg, fold, point = data["reg"], data["fold"], data["point"]
            watchdog = float(reg.get("worker_watchdog_seconds", 1200.0))
            if not 0 < watchdog < float("inf"):
                raise ValueError("A positive finite operational watchdog is required")
            anchor = data["anchor"]
            record.update(parameter_key=point["parameter_key"], unit_point=point["unit_point"],
                          parameters=data["entry"]["candidate"]["circuit"],
                          trial_index=point["trial_index"], evaluation_key=point["evaluation_key"],
                          optimizer_identity_sha256=point["optimizer_identity_sha256"],
                          owner_identity=point["optimizer_identity_sha256"],
                          actual_output_head_sha256=HEADS[task], human_supervised_connector=task == "3class",
                          original_TRAIN_signature=SUPPORT[task], human_TRAIN_rows=len(data["train"]),
                          ownTRAIN_native_paths=len(data["rows"]),
                          full_presented_native_images=data["entry"]["native_paths"],
                          expected_full_presented_images=180 * int(task[0]),
                          original_TRAIN_margins=fold["human_human_margins"],
                          candidate_endpoint=data["endpoint"], reference_endpoint=data["reference_endpoint"],
                          native_controls_eligible=data["gate"]["controls_eligible"],
                          anchor_measurement=reg["anchors"][task]["measurement"],
                          anchor_independent_review=reg["anchors"][task]["independent_review"],
                          anchor_calibration=anchor["calibration"], anchor_objective=anchor["measurement"]["objective"],
                          reference_calibration=anchor["measurement"]["candidate_calibration"],
                          reference_observer_reused=True, primary_confidence=CONFIDENCE[task],
                          prior_costs=reg["prior_costs"], source_sha256=reg["source_sha256"],
                          noimage=anchor["measurement"].get("noimage"))
            if data["models"] is not None:
                record.update(choice_metrics=data["models"], choice_guards=data["gate"]["guards"],
                              choice_guard_deltas=choice_constraint_deltas(data["models"], reg["nonworse_tolerance"]),
                              choice_feasible=data["gate"]["eligible"])
                write_json(output / "ownTRAIN_choices.json", dict(status="complete", metrics=data["models"],
                           gate=data["gate"], human_response_matrix=data["target"].matrix.tolist(),
                           original_TRAIN_signature=fold["train_signature"], held_outcomes_read=False))
            if not data["gate"]["controls_eligible"]:
                record.update(status="native_control_infeasible", choice_feasible=False,
                              reason="actual_native_control_failure_scientific_not_retryable",
                              no_image_paths_measured=data["entry"]["native_paths"] == 0)
            else:
                # The exact incumbent has already had the same observer fitted
                # and independently replayed. Never fit it again per proposal.
                record["observer_fits_started"] = True
                progress(dict(phase="candidate_observer_only"))
                fitted = calibrate_and_verify(data["train"], data["rows"], task, fold,
                                              output / "observers/candidate", reg, progress)
                objective = fitted["objective"]
                if (objective.get("status") != "valid_complete_means"
                        or any(objective.get(n) is None or not math.isfinite(objective[n]) or objective[n] < 0
                               for n in ("total", "choice_component", "time_component", "confidence_component"))):
                    raise ValueError("Incomplete or nonfinite report components have no valid J")
                record.update(status="valid" if data["gate"]["eligible"] else "measured_infeasible",
                              objective=objective["total"], objective_details=objective,
                              matched_reference_objective=anchor["calibration"]["objective"],
                              candidate_minus_reference_J=objective["total"] - anchor["measurement"]["objective"],
                              candidate_calibration=fitted["result"],
                              independent_observer_replay_passed=True,
                              all_required_mean_groups_predicted=True)
            record["independent_review_ready"] = True
        except Exception as exc:
            failure = output / "failure.txt"
            failure.write_text(traceback.format_exc(), encoding="utf-8")
            record.update(status="invalid", objective=None, failure=bind(failure),
                          error=type(exc).__name__ + ": " + str(exc), failure_is_not_a_valid_J=True,
                          independent_review_ready="parameter_key" in record)
        record.update(actual_process_seconds=time.process_time() - cpu, wall_seconds=time.monotonic() - tick,
                      completed_at=datetime.now(timezone.utc).isoformat(), costs_are_additive_new_attempt_only=True,
                      prior_costs_not_reset=True)
        write_json(output / "result.json", record)
        control.update(status="terminal_" + record["status"], result=bind(output / "result.json"),
                       completed_at=record["completed_at"])
        write_json(output / "controller.json", control)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("registration", "bank", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--task", choices=("3class", "4class"), required=True)
    parser.add_argument("--candidate", required=True)
    args = parser.parse_args()
    result = score(args.registration, args.bank, args.task, args.candidate, args.output)
    print(json.dumps({k: result.get(k) for k in ("status", "task", "parameter_key", "objective", "choice_guard_deltas")}))
    raise SystemExit(1 if result["status"] == "invalid" else 0)
