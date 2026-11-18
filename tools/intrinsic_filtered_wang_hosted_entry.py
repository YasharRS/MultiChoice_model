"""Measure PRIMARY4 circuits on one qualified, fixed sensory class head.

No human outcomes, qualification scores or optimizer diagnostics are read here.
The frozen compiled workers and all kinetic/dual-device gates are reused.
"""
from __future__ import annotations

from pathlib import Path
import time

from behavioral.pilot.common import read, sha, write
from tools.filtered_wang_native import require, validate_gain_spec
from tools.intrinsic_filtered_wang_native import BINDING_SCHEMA, identity_extra, validate_trials
from tools.final_wang_kaggle_gpu import native_geometry, protocol_for_job
from tools.staged_wang_native_runner import StagedNativeRunner
from tools.adaptive_filtered_wang_hosted_entry import emit_progress


def run(code, output, *, deadline, package_sha256):
    code, output = Path(code), Path(output)
    job = read(code / "base_job.json")
    request = read(code / "accuracy_dt_native_request.json")
    binding = read(code / "adaptive_execution_binding.json")
    task, = job["tasks"]
    geometry = native_geometry(job, task)
    protocol = protocol_for_job(job, geometry)
    require(binding["schema"] == BINDING_SCHEMA and binding["task"] == request["task"] == task
            and binding["version_number"] == 1
            and binding["native_request_sha256"] == sha(code / "accuracy_dt_native_request.json")
            and protocol["threshold_hz"] == 25.
            and sha(code / "paired_plan.json") == request["paired_plan_sha256"],
            "Exact intrinsic full native request required")
    trials = request["trials"]
    repeats = validate_trials(request, binding["current_intrinsic_parameters"], binding["selected_class_gain_spec"], binding["reference_mode"])
    require(all(binding[name] == request[name] for name in
                ("bridge_lock_sha256", "selected_head_sha256", "selected_reference_bank_sha256")),
            "Selected head ancestry changed")
    identity = dict(schema="filtered_wang_native_identity_v1", task=task, package_sha256=package_sha256,
                    request_sha256=sha(code / "accuracy_dt_native_request.json"),
                    geometry_sha256=geometry["geometry_sha256"], protocol_sha256=protocol["protocol_sha256"],
                    phase="all", full_images=540 if task == "3class" else 720, **identity_extra(request, binding))
    output.mkdir(parents=True, exist_ok=True)
    path = output / "source_identity.json"
    if path.exists():
        require(read(path) == identity, "Output belongs to another intrinsic request")
    else:
        write(path, identity)
    cache = code / "import_native_cache.json"
    if cache.is_file():
        from tools.wang_staged_cache import restore
        require(sha(cache) == binding["cache_manifest_sha256"], "Cache import lost its request binding")
        manifest = read(cache)
        require(manifest["native_request_sha256"] == binding["native_request_sha256"]
                and manifest["selected_head_sha256"] == request["selected_head_sha256"], "Cache belongs to another selected head")
        write(output / "restored_native_cache.json", dict(parents=restore(output, manifest)))
    else:
        require(binding["cache_manifest_sha256"] is None and binding["cached_data_batches"] == 0, "Expected cache is missing")
    measurements = {}
    write(output / "progress.json", dict(status="fresh_technical_gates", phase="fresh_technical_gates", identity=identity))
    emit_progress(code, output / "native")
    with StagedNativeRunner(code, output / "native", deadline) as native:
        # These use the ORIGINAL geometry center and ZERO class gains, regardless
        # of the selected nonzero head or intrinsic data parameters below.
        for repeat in repeats:
            native._pair(native.plan["repeats"][repeat]["seed"])
        fresh = []
        for repeat in repeats:
            seed = native.plan["repeats"][repeat]["seed"]
            approval = native.work / str(seed) / "replay/approved.json"
            fresh.append(dict(seed=seed, approval=approval.relative_to(output).as_posix(), sha256=sha(approval)))
        write(output / "fresh_technical_gate_receipt.json", dict(schema="adaptive_filtered_wang_fresh_gates_v1",
            request_sha256=identity["request_sha256"], ref=binding["ref"], version_number=1, sessions=fresh))
        for trial in trials:
            require(time.monotonic() < deadline-60, "Intrinsic native measurement needs continuation")
            native.class_gain_spec = validate_gain_spec(trial["class_gain_spec"], int(task[0]))
            write(output / "progress.json", dict(status="native_measurement", phase="native_measurement",
                  identity=identity, trial=trial["id"], repeat_ids=repeats))
            emit_progress(code, output / "native")
            result = native.run_stage(trial["parameters"], repeats, "all", [25.])
            require(result["readouts"]["25.0"]["native_controls_eligible"], "Nominal native controls failed")
            measurements[trial["id"]] = result
            write(output / "native_stage_measurements.json", measurements)
            emit_progress(code, output / "native")
    stage = dict(schema="filtered_wang_native_stage_v1", status="native_stage_measured", identity=identity,
                 measurements_sha256=sha(output / "native_stage_measurements.json"), trials=list(measurements),
                 accepted=False, recommended=None, human_outcomes_uploaded=False)
    write(output / "stage_result.json", stage)
    write(output / "progress.json", dict(stage, phase="native_stage_measured"))
    emit_progress(code, output / "native")
    return stage
