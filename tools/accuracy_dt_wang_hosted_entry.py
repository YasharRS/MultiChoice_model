"""Measure preregistered accuracy/DT physics without reading human outcomes."""

from pathlib import Path
from shutil import disk_usage
import json
import time

from behavioral.pilot.common import read, sha, write
from behavioral.research.final_wang_native import require
from decision.synaptic_precision import SynapticCircuit
from tools.final_wang_kaggle_gpu import native_geometry, protocol_for_job
from tools.staged_wang_native_runner import StagedNativeRunner


def run(code, output, *, deadline, package_sha256):
    code, output = Path(code).resolve(), Path(output).resolve()
    job = read(code / "base_job.json")
    request_path = code / "accuracy_dt_native_request.json"
    request = read(request_path)
    task, = job["tasks"]
    geometry = native_geometry(job, task)
    protocol = protocol_for_job(job, geometry)
    require(request["schema"] == "wang_accuracy_dt_native_requests_v1"
            and request["task"] == task and protocol is not None
            and protocol["threshold_hz"] == 25.0 and request["trials"]
            and sha(code / "paired_plan.json") == request["paired_plan_sha256"],
            "Use the sealed compact 500 ms native request")
    output.mkdir(parents=True, exist_ok=True)
    identity = dict(task=task, total_neurons=geometry["total_neurons"], package_sha256=package_sha256,
                    geometry_sha256=geometry["geometry_sha256"], request_sha256=sha(request_path),
                    protocol_sha256=protocol["protocol_sha256"], phase=request["phase"])
    path = output / "source_identity.json"
    if path.is_file():
        require(read(path) == identity, "Existing output belongs to a different native study")
    else:
        write(path, identity)
    progress = output / "progress.json"
    stage_path = output / "stage_result.json"
    if stage_path.is_file():
        stage = read(stage_path)
        require(stage["identity"] == identity, "Existing stage output changed its identity")
        return stage

    cache_manifest = code / "import_native_cache.json"
    if cache_manifest.is_file():
        from tools.wang_staged_cache import restore
        restored = restore(output, read(cache_manifest))
        write(output / "restored_native_cache.json", dict(parents=restored))
    measurements = {}
    trials, phase = request["trials"], request["phase"]

    def start(trial):
        if time.monotonic() >= deadline - 60 or disk_usage(output).free < 512 * 2**20:
            raise TimeoutError("Native measurement needs continuation")
        parameters = SynapticCircuit.from_dict(trial["parameters"]).to_dict()
        require(parameters == trial["parameters"] and trial["id"] not in measurements,
                "Native request uses noncanonical or duplicate parameters")
        write(progress, dict(status="native_measurement", identity=identity, trial=trial["id"],
                             parameters=parameters, repeats=trial["repeat_ids"]))
        return parameters

    def one_trial_at_a_time(native):
        for trial in trials:
            parameters = start(trial)
            result = native.run_stage(parameters, trial["repeat_ids"], phase, trial["thresholds_hz"])
            yield trial["id"], result

    try:
        with StagedNativeRunner(code, output / "native", deadline) as native:
            paired_r10 = (phase == "all" and len(trials) > 1
                          and all(trial["repeat_ids"] == list(range(10)) for trial in trials))
            results = native.run_paired_r10(trials, start) if paired_r10 else one_trial_at_a_time(native)
            for trial_id, result in results:
                measurements[trial_id] = result
                summary = {key: dict(native_controls_eligible=value["native_controls_eligible"],
                                     paths=len(value["rows"]))
                           for key, value in result["readouts"].items()}
                print(json.dumps(dict(status="native_measurement_saved", task=task, trial=trial_id,
                                      physical_identity=result["physical_identity"], readouts=summary)), flush=True)
                write(output / "native_stage_measurements.json", measurements)
    except TimeoutError:
        write(progress, dict(status="paused_checkpoint", identity=identity))
        raise
    stage = dict(schema="wang_accuracy_dt_native_stage_v1", status="native_stage_measured",
                 identity=identity, measurements_sha256=sha(output / "native_stage_measurements.json"),
                 trials=list(measurements), accepted=False, recommended=None)
    write(stage_path, stage)
    write(progress, stage)
    return stage
