"""Future matched R1/R3 measurements using the frozen class-scaling physics.

No human targets or optimizer diagnostics are read here. Reused repeat-0 data
come only from the exact attested manifest; fresh technical gates still run.
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import time

from behavioral.pilot.common import read, sha, write
from tools.filtered_wang_native import require, validate_gain_spec, zero_gain_spec
from tools.final_wang_kaggle_gpu import native_geometry, protocol_for_job
from tools.staged_wang_native_runner import StagedNativeRunner


def now():
    return datetime.now(timezone.utc).isoformat()


def progress_payload(binding, native_root, *, measured_at=None):
    """Counts are saved verified batches; cached and fresh counts stay distinct."""
    native_root = Path(native_root)
    done = sum(1 for _ in native_root.glob("trials/*/repeat-*/batch-*/verified.json"))
    cached = binding["cached_data_batches"]
    progress_path = native_root.parent / "progress.json"
    current = read(progress_path) if progress_path.is_file() else {}
    return dict(ref=binding["ref"], version_number=binding["version_number"], task=binding["task"],
                measured_at=measured_at or now(), phase=current.get("phase", "fresh_technical_gates"),
                trial=current.get("trial"), batches_done=done,
                batches_total=binding["total_data_batches"], cached_data_batches=cached,
                fresh_data_batches_done=max(0, done-cached),
                native_acceptance_verified=False)


def emit_progress(code, native_root):
    binding = read(Path(code) / "adaptive_execution_binding.json")
    payload = progress_payload(binding, native_root)
    print("WANG_PROGRESS " + json.dumps(payload, separators=(",", ":")), flush=True)
    return payload


def gpu_payload(binding, csv_output, *, measured_at=None):
    """Publish an actual nvidia-smi sample, including a valid measured zero."""
    devices = []
    for row in csv.reader(io.StringIO(csv_output)):
        if not row:
            continue
        require(len(row) == 4, "Unexpected nvidia-smi measurement columns")
        index, name, utilization, used_mib = (x.strip() for x in row)
        device = dict(index=int(index), name=name, utilization_percent=int(utilization),
                      memory_used_bytes=int(used_mib) * 2**20, memory_total_bytes=None)
        require(0 <= device["utilization_percent"] <= 100 and device["memory_used_bytes"] >= 0,
                "Invalid measured GPU utilization or memory")
        devices.append(device)
    require(len(devices) == 2 and {d["index"] for d in devices} == {0, 1},
            "A measurement of both actual devices is required")
    return dict(schema="vision_gpu_telemetry_v1", ref=binding["ref"],
                version_number=binding["version_number"], measured_at=measured_at or now(),
                source="notebook_nvidia_smi", gpus=devices)


def emit_gpu_progress(code, native_root, csv_output):
    binding = read(Path(code) / "adaptive_execution_binding.json")
    # VISION_GPU is already recognized by both exact-version telemetry readers
    # and by the portal's research display; event receipt time is not used.
    payload = gpu_payload(binding, csv_output)
    print("VISION_GPU " + json.dumps(payload, separators=(",", ":")), flush=True)
    emit_progress(code, native_root)
    return payload


def run(code, output, *, deadline, package_sha256):
    code, output = Path(code), Path(output)
    job = read(code / "base_job.json")
    request = read(code / "accuracy_dt_native_request.json")
    binding = read(code / "adaptive_execution_binding.json")
    task, = job["tasks"]
    geometry = native_geometry(job, task)
    protocol = protocol_for_job(job, geometry)
    require(binding["schema"] == "adaptive_filtered_wang_execution_binding_v1"
            and binding["task"] == request["task"] == task and binding["version_number"] == 1
            and binding["native_request_sha256"] == sha(code / "accuracy_dt_native_request.json")
            and request["schema"] == "wang_accuracy_dt_native_requests_v1" and request["phase"] == "all"
            and protocol["threshold_hz"] == 25.
            and sha(code / "paired_plan.json") == request["paired_plan_sha256"], "Exact adaptive full native request required")
    trials = request["trials"]
    repeats = trials[0]["repeat_ids"] if trials else None
    require(repeats in ([0], [0, 1, 2]) and len(trials) == 2
            and trials[0]["id"] == "reference-zero"
            and trials[0]["class_gain_spec"] == zero_gain_spec(int(task[0])),
            "A matched R1/R3 zero reference and one candidate are required")
    fixed = trials[0]["parameters"]
    require(all(t["parameters"] == fixed and t["thresholds_hz"] == [25.] and t["repeat_ids"] == repeats
                for t in trials), "Adaptive bridge stage must keep the current intrinsic circuit/readout and matched seeds")
    require(trials[1]["class_gain_spec"] != trials[0]["class_gain_spec"], "A duplicate zero candidate is not new work")
    for trial in trials:
        validate_gain_spec(trial["class_gain_spec"], int(task[0]))
    identity = dict(schema="filtered_wang_native_identity_v1", task=task, package_sha256=package_sha256,
                    request_sha256=sha(code / "accuracy_dt_native_request.json"),
                    geometry_sha256=geometry["geometry_sha256"], protocol_sha256=protocol["protocol_sha256"],
                    phase="all", full_images=540 if task == "3class" else 720)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "source_identity.json"
    if path.exists():
        require(read(path) == identity, "Output belongs to another adaptive request")
    else:
        write(path, identity)
    cache = code / "import_native_cache.json"
    if cache.is_file():
        from tools.wang_staged_cache import restore
        require(sha(cache) == binding["cache_manifest_sha256"], "Cache import lost its request binding")
        manifest = read(cache)
        require(manifest["native_request_sha256"] == binding["native_request_sha256"], "Cache belongs to another adaptive request")
        restored = restore(output, manifest)
        write(output / "restored_native_cache.json", dict(parents=restored))
    else:
        require(binding["cache_manifest_sha256"] is None and binding["cached_data_batches"] == 0,
                "The expected cache is missing")
    measurements = {}
    write(output / "progress.json", dict(status="fresh_technical_gates", phase="fresh_technical_gates", identity=identity))
    emit_progress(code, output / "native")
    with StagedNativeRunner(code, output / "native", deadline) as native:
        # A fully cached R1 must not bypass fresh package/kinetic/dual-device
        # full and masked replay. All requested physical seeds are opened.
        for repeat in repeats:
            native._pair(native.plan["repeats"][repeat]["seed"])
        fresh = []
        for repeat in repeats:
            seed = native.plan["repeats"][repeat]["seed"]
            approval = native.work / str(seed) / "replay/approved.json"
            fresh.append(dict(seed=seed, approval=approval.relative_to(output).as_posix(), sha256=sha(approval)))
        write(output / "fresh_technical_gate_receipt.json", dict(
            schema="adaptive_filtered_wang_fresh_gates_v1", request_sha256=identity["request_sha256"],
            ref=binding["ref"], version_number=1, sessions=fresh))
        for trial in trials:
            require(time.monotonic() < deadline-60, "Adaptive native measurement needs continuation")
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
