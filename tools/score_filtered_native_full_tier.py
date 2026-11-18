"""Evaluate all actual repeats of an already authenticated archived control.

This is an endpoint assessment of one preserved identity, not a paired R10
comparison against an R1 reference and not a new fitted model.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import fmean, stdev
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.run_filtered_native_wang import checked, pin, require, write_new
from behavioral.research.filtered_wang_target import score_native


def evaluate(prepared, source_report, output):
    prepared_pin, report_pin = pin(prepared), pin(source_report)
    prepared_doc, report = checked(prepared_pin), checked(report_pin)
    require(report["schema"] == "filtered_native_archived_intrinsic_control_score_v1"
            and report["prepared"] == prepared_pin and report["source_repeat_ids"] == list(range(10))
            and report["accepted"] is False, "Use the authenticated current full-corpus R10 source control")
    task = report["task"]
    target = checked(prepared_doc["tasks"][task]["target"])
    lock = checked(prepared_doc["tasks"][task]["reference_lock"])
    bank = checked(report["bank"])
    review = checked(report["original_review"])
    require(any(p["sha256"] == report["bank"]["sha256"] for p in review["banks"])
            and bank["repeat_ids"] == list(range(10)) and bank["parameters"] == report["actual_parameters"]
            and bank["geometry_sha256"] == lock["geometry"]["geometry_sha256"]
            and bank["protocol_sha256"] == lock["native_protocol"]["protocol_sha256"]
            and bank["native_controls_eligible"] is True,
            "The source identity, full actual repeats and native controls must remain verified")
    rows = checked(bank["endpoints"])
    full = score_native(target, rows, lock["DT_offset_s"])
    by_repeat = [score_native(target, [row for row in rows if row["repeat"] == r], lock["DT_offset_s"])
                 for r in range(10)]
    uncertainty = []
    for pos, cell in enumerate(full["conditions"]):
        values = {name: [score["conditions"][pos][field][name] for score in by_repeat]
                  for name, field in (("DT", "model"),)}
        values["accuracy"] = [score["conditions"][pos]["model_accuracy"] for score in by_repeat]
        require(all(all(v is not None and math.isfinite(v) for v in part) for part in values.values()),
                "Ten real per-cell observations are required for a repeat SEM")
        uncertainty.append(dict(noise_level=cell["noise_level"], label=cell["label"],
                                per_repeat=values, repeat_mean={k: fmean(v) for k, v in values.items()},
                                repeat_SEM={k: stdev(v)/math.sqrt(10) for k, v in values.items()}))
    result = dict(schema="filtered_native_preserved_R10_endpoint_assessment_v1", task=task,
                  prepared=prepared_pin, source_control_report=report_pin, source_bank=report["bank"],
                  score=full, per_repeat_metrics=[s["metrics"] for s in by_repeat],
                  neural_repeat_uncertainty=uncertainty, uncertainty_scope="actual stochastic repeats; not human or parameter uncertainty",
                  both_primary_endpoint_bounds_passed=all(v <= 1. for v in full["objective"]["normalized"].values()),
                  paired_R10_reference_available=False, five_guard_selection_review_completed=False,
                  new_neural_runs=0, observer_or_parameter_fitting=False, accepted=False, source=pin(__file__))
    return write_new(output, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--source-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.prepared, args.source_report, args.output)))


if __name__ == "__main__":
    main()
