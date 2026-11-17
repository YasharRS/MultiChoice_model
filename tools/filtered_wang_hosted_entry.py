"""Full-corpus native measurements; the filtered human target stays local."""
from pathlib import Path
import time

from behavioral.pilot.common import read, sha, write
from tools.filtered_wang_native import validate_gain_spec, zero_gain_spec, require
from tools.final_wang_kaggle_gpu import native_geometry, protocol_for_job
from tools.staged_wang_native_runner import StagedNativeRunner


def run(code, output, *, deadline, package_sha256):
    code, output = Path(code), Path(output)
    job, request = read(code / "base_job.json"), read(code / "accuracy_dt_native_request.json")
    task, = job["tasks"]
    geometry, protocol = native_geometry(job, task), protocol_for_job(job, native_geometry(job, task))
    require(request["schema"] == "wang_accuracy_dt_native_requests_v1" and request["task"] == task
            and request["phase"] == "all" and protocol["threshold_hz"] == 25.
            and sha(code / "paired_plan.json") == request["paired_plan_sha256"], "Exact full native request required")
    trials = request["trials"]
    require(trials and trials[0]["class_gain_spec"] == zero_gain_spec(int(task[0])), "Zero-vector native reference must run first")
    fixed = trials[0]["parameters"]
    require(all(t["parameters"] == fixed and t["thresholds_hz"] == [25.] and t["repeat_ids"] == [0] for t in trials),
            "The bridge phase must retain the current intrinsic circuit, threshold and seed")
    identity = dict(schema="filtered_wang_native_identity_v1", task=task, package_sha256=package_sha256,
                    request_sha256=sha(code / "accuracy_dt_native_request.json"),
                    geometry_sha256=geometry["geometry_sha256"], protocol_sha256=protocol["protocol_sha256"],
                    phase="all", full_images=540 if task == "3class" else 720)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "source_identity.json"
    if path.exists():
        require(read(path) == identity, "Output belongs to another exact input-strength request")
    else:
        write(path, identity)
    measurements = {}
    with StagedNativeRunner(code, output / "native", deadline) as native:
        for trial in trials:
            require(time.monotonic() < deadline - 60, "Native measurement needs continuation")
            require(trial["id"] not in measurements, "Duplicate trial identifier")
            native.class_gain_spec = validate_gain_spec(trial["class_gain_spec"], int(task[0]))
            write(output / "progress.json", dict(status="native_measurement", identity=identity, trial=trial["id"]))
            result = native.run_stage(trial["parameters"], trial["repeat_ids"], "all", [25.])
            require(result["readouts"]["25.0"]["native_controls_eligible"], "Nominal native controls failed")
            measurements[trial["id"]] = result
            write(output / "native_stage_measurements.json", measurements)
    stage = dict(schema="filtered_wang_native_stage_v1", status="native_stage_measured", identity=identity,
                 measurements_sha256=sha(output / "native_stage_measurements.json"), trials=list(measurements),
                 accepted=False, recommended=None, human_outcomes_uploaded=False)
    write(output / "stage_result.json", stage)
    write(output / "progress.json", stage)
    return stage
