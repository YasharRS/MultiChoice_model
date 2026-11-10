"""Independently seal one recurrence point for Ax tell, without fitting or held IO."""
import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from behavioral.research.recurrence_interaction_objective import (
    prepare, bind, bound, read, require, observer_replay, RESULT_SCHEMA, REVIEW_SCHEMA,
    GUARDS, SUPPORT, HEADS, CONFIDENCE,
)
from tools.kaggle_parallel_vision import write_json


def independent_J(raw, margins):
    """Separate arithmetic implementation of the fixed original mean objective."""
    names = ("choice_jsd", "accuracy_mae", "DT_mean_mae_s", "RT_mean_mae_s", "C_mean_mae")
    require(all(raw.get(k) is not None and np.isfinite(raw[k]) and raw[k] >= 0 for k in names),
            "All five observed raw endpoints must be finite")
    require(all(np.isfinite(margins[k]) and margins[k] > 0 for k in ("choice_jsd", "accuracy", "DT", "RT", "C")),
            "Original positive human-human scales required")
    choice = (raw["choice_jsd"] / margins["choice_jsd"] + raw["accuracy_mae"] / margins["accuracy"]) / 2
    timing = (raw["DT_mean_mae_s"] / margins["DT"] + raw["RT_mean_mae_s"] / margins["RT"]) / 2
    confidence = raw["C_mean_mae"] / margins["C"]
    return dict(total=float((choice + timing + confidence) / 3), choice_component=float(choice),
                time_component=float(timing), confidence_component=float(confidence))


def review(fits, registration, output):
    fits, registration, output = map(lambda p: Path(p).resolve(), (fits, registration, output))
    if output.exists():
        raise FileExistsError("Preserve every independent point review")
    cpu, tick = time.process_time(), time.monotonic()
    score_path = fits / "result.json"
    score = read(score_path)
    require(score["schema"] == RESULT_SCHEMA and score["registration"] == bind(registration)
            and score["context"] == "source_0" and score["held_human_outcomes_read"] is False
            and score["actual_native_objective"] is True and score["score_is_surrogate_prediction"] is False
            and score["independent_review_ready"] is True,
            "Only a completed actual ownTRAIN point may receive an independent seal")
    bank_path = score["native_bank"]["path"]
    require(bind(bank_path) == score["native_bank"], "Native bank changed since scoring")
    d = prepare(registration, bank_path, score["task"], score["candidate"])
    task, point, fold = score["task"], d["point"], d["fold"]
    for name in ("parameter_key", "unit_point", "trial_index", "evaluation_key", "optimizer_identity_sha256"):
        require(score[name] == point[name], "Point proposal ownership changed: " + name)
    require(score["owner_identity"] == point["optimizer_identity_sha256"]
            and score["parameters"] == d["entry"]["candidate"]["circuit"]
            and score["actual_output_head_sha256"] == HEADS[task]
            and score["original_TRAIN_signature"] == SUPPORT[task] == fold["train_signature"]
            and score["original_TRAIN_margins"] == fold["human_human_margins"]
            and score["human_TRAIN_rows"] == len(d["train"])
            and score["ownTRAIN_native_paths"] == len(d["rows"])
            and score["candidate_endpoint"] == d["endpoint"] and score["reference_endpoint"] == d["reference_endpoint"]
            and score["source_sha256"] == d["reg"]["source_sha256"],
            "Frozen head, ownTRAIN masks, sensory epoch or source identity changed")
    require(score["anchor_measurement"] == d["reg"]["anchors"][task]["measurement"]
            and score["anchor_independent_review"] == d["reg"]["anchors"][task]["independent_review"]
            and score["reference_calibration"] == d["anchor"]["measurement"]["candidate_calibration"]
            and score["reference_observer_reused"] is True and score["primary_confidence"] == CONFIDENCE[task],
            "Reference must reuse the byte-exact incumbent calibration")
    require(score["noise_variance"] is None and score["constraint_noise_variances"] is None,
            "One actual native repeat cannot establish zero observation variance")
    eligible = d["gate"]["controls_eligible"]
    require(score["native_controls_eligible"] == eligible, "Actual native control status changed")
    deltas = None
    if d["models"] is not None:
        for arm in ("candidate", "reference"):
            for name in GUARDS:
                np.testing.assert_allclose(score["choice_metrics"][arm][name], d["models"][arm][name], rtol=0, atol=1e-12)
        deltas = {name: float(d["models"]["candidate"][name] - d["models"]["reference"][name] - 1e-12) for name in GUARDS}
        for name, value in deltas.items():
            np.testing.assert_allclose(score["choice_guard_deltas"][name], value, rtol=0, atol=1e-15)
        require(score["choice_guards"] == d["gate"]["guards"] and score["choice_feasible"] == d["gate"]["eligible"],
                "Observer calibration must not alter native feasibility")
    else:
        require(score["choice_guard_deltas"] is None and score["objective"] is None,
                "Early-stopped controls have no measured image constraints or J")
    value, calibration = None, None
    if not eligible:
        require(score["status"] == "native_control_infeasible" and score["objective"] is None
                and score["observer_fits_started"] is False, "Failed controls cannot receive observer rescue")
    elif score["status"] == "invalid":
        require(score["objective"] is None and score["failure_is_not_a_valid_J"] is True,
                "Nonconvergence and missing groups cannot receive valid J")
        bound_failure = score["failure"]
        require(bind(bound_failure["path"]) == bound_failure, "Preserved numerical failure changed")
    else:
        require(score["status"] == ("valid" if d["gate"]["eligible"] else "measured_infeasible")
                and score["independent_observer_replay_passed"] is True
                and score["all_required_mean_groups_predicted"] is True,
                "Finite objective does not remove signed native constraints")
        calibration = observer_replay(score["candidate_calibration"], d["train"], d["rows"], task, fold)
        value = independent_J(calibration["raw"], fold["human_human_margins"])
        for name, number in value.items():
            np.testing.assert_allclose(number, score["objective_details"][name], rtol=0, atol=1e-9)
        np.testing.assert_allclose(value["total"], score["objective"], rtol=0, atol=1e-9)
        reference = d["anchor"]["calibration"]["objective"]
        for name in ("total", "choice_component", "time_component", "confidence_component"):
            np.testing.assert_allclose(reference[name], score["matched_reference_objective"][name], rtol=0, atol=1e-9)
        np.testing.assert_allclose(value["total"] - d["anchor"]["measurement"]["objective"],
                                   score["candidate_minus_reference_J"], rtol=0, atol=1e-9)
    result = dict(schema=REVIEW_SCHEMA, status="verified", registration=bind(registration),
                  measurement=bind(score_path), native_bank=score["native_bank"], task=task, context="source_0",
                  candidate=score["candidate"], trial_index=point["trial_index"], parameter_key=point["parameter_key"],
                  evaluation_key=point["evaluation_key"], optimizer_identity_sha256=point["optimizer_identity_sha256"],
                  measurement_status=score["status"], J=None if value is None else value["total"],
                  choice_guard_deltas=deltas, choice_feasible=bool(d["gate"]["eligible"]),
                  native_controls_eligible=eligible, independently_replayed_calibration=calibration,
                  anchor_measurement=score["anchor_measurement"], anchor_independent_review=score["anchor_independent_review"],
                  ownTRAIN_images=len(d["rows"]), human_TRAIN_rows=len(d["train"]),
                  original_TRAIN_signature=fold["train_signature"], review_source=bind(__file__),
                  held_human_outcomes_read=False, new_fits=0, new_native_paths=0,
                  actual_process_seconds=time.process_time() - cpu, wall_seconds=time.monotonic() - tick,
                  reviewed_at=datetime.now(timezone.utc).isoformat(), human_fit_accepted=False, goal_complete=False)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "review.json", result)
    write_json(output / "actual_measurements.json", dict(schema="goal37_recurrence_actual_measurements_v1",
               status="verified", registration=bind(registration), held_human_outcomes_read=False,
               measurements=[dict(measurement=bind(score_path), independent_review=bind(output / "review.json"))]))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fits", "registration", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = review(args.fits, args.registration, args.output)
    print(json.dumps({k: result[k] for k in ("status", "task", "measurement_status", "J")}))
