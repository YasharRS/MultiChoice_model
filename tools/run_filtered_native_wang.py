"""Reproducible local state for the selected DT3+C1 native Wang fitting goal.

Human data and scoring remain local. This entry point never substitutes a
probabilistic choice decoder or a fitted time slope for native endpoints.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from behavioral.research.filtered_wang_target import (  # noqa: E402
    prepare_target, calibrate_dt_offset, score_native, FORMULA,
)
from behavioral.research.targeted_wang_search import (  # noqa: E402
    parameter_registry, initial_axis_probes, physical_parameters,
)


SCHEMA = "filtered_DT3_C1_native_fitting_run_v1"


def require(value, message):
    if not value:
        raise ValueError(message)


def pin(path):
    path = Path(path).resolve()
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return dict(path=str(path), sha256=h.hexdigest(), bytes=path.stat().st_size)


def checked(record):
    actual = pin(record["path"])
    require(actual["sha256"] == record["sha256"], "Changed pinned input: " + record["path"])
    return json.loads(Path(actual["path"]).read_text(encoding="utf-8-sig"))


def write_new(path, value):
    """Immutable scientific records: identical re-entry is safe; no overwrite."""
    path = Path(path)
    data = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(json.loads(path.read_text(encoding="utf-8-sig")) == value,
                "Existing record differs; use a fresh attempt directory: " + str(path))
    else:
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(data)
    return pin(path)


def native_reference(models, task):
    """Check the preserved native bank, not model_parameters' green readout fit."""
    model = models["models"][task]
    bank = checked(model["native_bank"])
    review = checked(model["native_review"])
    inventory = checked(model["native_inventory"])
    require(bank["schema"] == "verified_wang_accuracy_dt_native_bank_v1"
            and bank["status"] == "independently_verified_native_bank"
            and bank["task"] == task and bank["phase"] == "all"
            and bank["native_controls_eligible"] is True
            and bank["threshold_hz"] == 25. and bank["repeat_ids"] == [0],
            "A complete technically eligible current native reference R1 is required")
    require(review["schema"] == "wang_accuracy_dt_native_review_v1"
            and review["task"] == task
            and any(item["sha256"] == model["native_bank"]["sha256"] for item in review["banks"])
            and review["inventory"]["sha256"] == model["native_inventory"]["sha256"]
            and bank["inventory"]["sha256"] == model["native_inventory"]["sha256"]
            and inventory["backup_complete"] is True
            and inventory["status"] == "backed_up"
            and inventory["session_status"].upper() == "COMPLETE"
            and inventory["ref"] == bank["remote"]["ref"]
            and inventory["version_number"] == bank["remote"]["version"],
            "Reference bank, terminal inventory and independent review must identify the same exact run")
    geometry, protocol = model["geometry"], model["native_protocol"]
    require(geometry["total_neurons"] == 1000 * int(task[0])
            and bank["geometry_sha256"] == geometry["geometry_sha256"]
            and protocol["stimulus_onset_ms"] == 50.
            and protocol["stimulus_duration_ms"] == 500.
            and protocol["rate_window_ms"] == 50.
            and protocol["threshold_hz"] == 25.
            and protocol["decision_rule"] == "first_strict_threshold_crossing"
            and bank["protocol_sha256"] == protocol["protocol_sha256"]
            and bank["parameters"] == model["intrinsic_parameters"]
            and bank["physical_trial_identity"] == model["physical_trial_identity"],
            "Current input/size/circuit/decoder identity changed")
    rows = checked(bank["endpoints"])
    checked(bank["paired_plan"])
    require(bank["image_ids"] == list(range(180 * int(task[0])))
            and len(rows) == 180 * int(task[0])
            and all(row["geometry_sha256"] == bank["geometry_sha256"]
                    and row["native_protocol_sha256"] == bank["protocol_sha256"]
                    and row["total_neurons"] == geometry["total_neurons"] for row in rows),
            "Reference endpoint geometry/protocol or complete image coverage changed")
    require(len(model["verified_activity"]) == len(rows)//20 + 2,
            "Every canonical batch and both control proofs are required")
    for proof in model["verified_activity"]:
        actual = pin(proof["proof"]["path"])
        require(actual["sha256"] == proof["proof"]["sha256"], "A preserved native proof changed")
    return model, bank, rows


def prepare(selection, model_path, output):
    output = Path(output).resolve()
    models = json.loads(Path(model_path).read_text(encoding="utf-8-sig"))
    tasks = {}
    for task in ("3class", "4class"):
        folder = output / task
        target = prepare_target(selection, task)
        model, bank, rows = native_reference(models, task)
        offset = calibrate_dt_offset(target, rows)
        baseline = score_native(target, rows, offset, reference_rows=rows)
        center = {key: value for key, value in bank["parameters"].items()
                  if key not in ("w_minus", "effective_w_plus", "effective_w_minus")}
        registry = parameter_registry(task, "bridge", center=center)
        neutral = physical_parameters(registry, [0.] * (int(task[0]) - 1))
        probes = initial_axis_probes(registry, measured=[neutral])
        target_pin = write_new(folder / "target.json", target)
        score_pin = write_new(folder / "baseline_score.json", baseline)
        registry_pin = write_new(folder / "parameter_registry.json", registry)
        lock = dict(schema="filtered_DT3_C1_reference_and_clock_lock_v1", task=task,
                    target=target_pin, baseline_score=score_pin, native_bank=model["native_bank"],
                    native_endpoints=bank["endpoints"], native_review=model["native_review"],
                    geometry=model["geometry"], native_protocol=model["native_protocol"],
                    physical_trial_identity=bank["physical_trial_identity"],
                    intrinsic_parameters=bank["parameters"], DT_offset_s=offset,
                    DT_slope=1., offset_frozen_for_all_candidates=True,
                    fitted_probabilistic_choice_readout=False, fitted_DT_regression=False,
                    evaluation_scope="descriptive reconstruction of the same filtered cohort",
                    confidence_in_objective=False)
        lock_pin = write_new(folder / "reference_lock.json", lock)
        proposal = dict(schema="filtered_DT3_C1_initial_independent_probes_v1", task=task,
                        registry=registry_pin, reference_lock=lock_pin, probes=probes,
                        stage="post_frozen_nonnegative_evidence_class_scaling",
                        formula="e_new[t,k] = e_frozen[t,k] * exp(u[k]); u=(v,-sum(v))",
                        shared_across_images_and_noise=True, absolute_log_gain_limit=.25,
                        q95_and_global_gain_fixed=True, geometric_mean_gain=1.,
                        per_image_sum_preserved=False,
                        note="This post-contrast input-strength block is not a refit of pre-contrast Conv3 weights.",
                        actual_native_measurements_required=True,
                        max_initial_nonzero_probes_per_task=2*(int(task[0])-1))
        probes_pin = write_new(folder / "initial_probes.json", proposal)
        tasks[task] = dict(target=target_pin, reference_lock=lock_pin,
                           baseline_score=score_pin, registry=registry_pin, initial_probes=probes_pin,
                           initial_stage="prepared_not_submitted")
    manifest = dict(schema=SCHEMA, selected_data=pin(selection), current_models=pin(model_path),
                    objective_formula=FORMULA, scope="filtered_DT3_C1_full_cohort_fit",
                    tasks=tasks, accepted=False, final_identity_locked=False,
                    raw_human_upload_allowed=False, duplicate_submission_allowed=False)
    return write_new(output / "prepared.json", manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--selection", type=Path, required=True)
    prep.add_argument("--models", type=Path, required=True)
    prep.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = prepare(args.selection, args.models, args.output)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
