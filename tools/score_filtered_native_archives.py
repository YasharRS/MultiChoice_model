"""Rescore preserved full-corpus intrinsic controls without new simulations.

These controls have zero new class gains. Their costs must never be inserted in
the active fixed-intrinsic class-gain search as though only the gains changed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.run_filtered_native_wang import checked, pin, require, write_new
from behavioral.research.filtered_wang_target import score_native


def score_archived(prepared, banks, output):
    prepared_pin = pin(prepared)
    state = checked(prepared_pin)
    reports = []
    for path in banks:
        bank_pin = pin(path)
        bank = checked(bank_pin)
        task = bank["task"]
        target = checked(state["tasks"][task]["target"])
        lock = checked(state["tasks"][task]["reference_lock"])
        reference = checked(lock["native_bank"])
        require(bank["status"] == "independently_verified_native_bank" and bank["phase"] == "all"
                and bank["native_controls_eligible"] is True
                and bank["repeat_ids"] in ([0], [0, 1, 2], list(range(10)))
                and bank["threshold_hz"] == 25. and bank["image_ids"] == target["image_ids"]
                and bank["geometry_sha256"] == reference["geometry_sha256"]
                and bank["protocol_sha256"] == reference["protocol_sha256"],
                "Only full current-size/clock/threshold independently verified R1 controls may be reused")
        review_pin = pin(Path(path).with_name("review.json"))
        review = checked(review_pin)
        require(review["schema"] == "wang_accuracy_dt_native_review_v1" and review["task"] == task
                and any(row["sha256"] == bank_pin["sha256"] for row in review["banks"])
                and review["inventory"]["sha256"] == bank["inventory"]["sha256"],
                "Original independent review must attest this exact bank and inventory")
        inventory = checked(bank["inventory"])
        require(inventory["status"] == "backed_up" and inventory["backup_complete"] is True
                and inventory["session_status"] == "COMPLETE"
                and inventory["ref"] == bank["remote"]["ref"]
                and inventory["version_number"] == bank["remote"]["version"],
                "Terminal exact-version output preservation is required")
        registration = checked(bank["registration"])
        original_registration = checked(reference["registration"])
        capsule = registration["tasks"][task]["capsule"]
        require(capsule["sha256"] == original_registration["tasks"][task]["capsule"]["sha256"]
                and pin(capsule["path"])["sha256"] == capsule["sha256"]
                and checked(bank["paired_plan"]) == checked(reference["paired_plan"]),
                "Frozen sensory input and complete physical paired plan must match")
        source_rows, reference_rows = checked(bank["endpoints"]), checked(reference["endpoints"])
        require(len(source_rows) == target["images"]*len(bank["repeat_ids"])
                and {(row["index"], row["repeat"]) for row in source_rows}
                == {(image, repeat) for image in target["image_ids"] for repeat in bank["repeat_ids"]},
                "All actual source repeats need complete unique image coverage before selecting paired R0")
        for row in source_rows:
            require(row["geometry_sha256"] == bank["geometry_sha256"]
                    and row["native_protocol_sha256"] == bank["protocol_sha256"]
                    and row["total_neurons"] == int(task[0])*1000,
                    "Each preserved raw endpoint must carry the matching physical identity")
        rows = [row for row in source_rows if row["repeat"] == 0]
        value = score_native(target, rows, lock["DT_offset_s"], reference_rows=reference_rows)
        baseline = checked(state["tasks"][task]["baseline_score"])
        report = dict(schema="filtered_native_archived_intrinsic_control_score_v1", task=task,
                      prepared=prepared_pin, bank=bank_pin, original_review=review_pin,
                      score=value, actual_parameters=bank["parameters"],
                      baseline_score=state["tasks"][task]["baseline_score"],
                      J_delta=value["objective"]["J"]-baseline["objective"]["J"],
                      guard_deltas={key: value["metrics"][key]-baseline["metrics"][key] for key in (
                          "accuracy_mae", "choice_jsd", "max_response_bias", "tie_fraction", "timeout_fraction")},
                      scope="zero_class_scaling_archived_intrinsic_control",
                      source_repeat_ids=bank["repeat_ids"], scored_repeat_ids=[0],
                      admitted_to_active_fixed_intrinsic_bridge_history=False,
                      new_native_runs=0, new_human_fitting=False, final_identity_locked=False, accepted=False)
        reports.append(write_new(Path(output)/f"{task}_{bank_pin['sha256'][:12]}.json", report))
    return write_new(Path(output)/"review.json", dict(
        schema="filtered_native_archived_intrinsic_control_review_v1", prepared=prepared_pin,
        reports=reports, source=pin(__file__), new_native_runs=0, new_human_fitting=False,
        objective_and_reference_DT_clock_unchanged=True, accepted=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--bank", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(score_archived(args.prepared, args.bank, args.output)))


if __name__ == "__main__":
    main()
