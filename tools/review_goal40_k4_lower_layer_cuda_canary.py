"""Independently verify terminal K4 frozen Conv2 CUDA canary artifacts offline."""
from __future__ import annotations

from argparse import ArgumentParser
import ast
import base64
from hashlib import file_digest, sha256
import json
import math
from pathlib import Path
import re

import numpy as np

from tools.collect_kaggle_wang_results import Inventory
from tools.kaggle_parallel_vision import notebook_fingerprint


SCHEMA = "goal40_k4_lower_layer_cuda_canary_v1"
PREFIX = "goal40-k4-lower-layer-cuda-canary-"
JOB = "vision-g40-k4-conv2-canary"
ACCOUNT = "yasharrshahir"
PROFILE = "personal"
TERMINAL = {"COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED"}
OUTPUT_ROOT = "goal40_k4_lower_layer_canary/"
LOCK_SHA = "bf1abe21e527a1ddc951b23c70b99495ba94a7ad2d5dfb1d8a3d5c5cfe5f2eb4"
CPU_SHA = "be94902f72464975ce6dc23c0980e484505a0fb184159142c64e983eec03b5ba"
SOURCE_SHA = "51ed4ca72cb0596f33c0c82cdb1ce2521d4fe61bf6e3fba00f5969baaba0ed80"
VENDOR_SHA = "9af22cb2b52cceb24630b0659dd868900aa39a17e812913ee289496f15a67bcb"
ORIGINAL_MANIFEST_SHA = "ca42bbdd7282c31af41c3274d02b33ef6923a3a0ae2fdd7c06041979fab36eb5"
ORIGINAL_REPORT_SHA = "69611bf371022c699fc48f564945b1c181373b764af2c18e42ccf014a219e0ca"
DOCKER = "gcr.io/kaggle-private-byod/python@sha256:9a6bcfda6d03b2cd9aa347ee8c1bae62043328ed0f4afe9bda014e4f8bbf9435"
TRAINED_KERNEL = "aahm18766/snn-4c-k8teach-20261031t201300z/1"
DATA_PINS = {
    "multi-choice": dict(owner="yasharrs", version=21, version_id=18653442),
    "eth-animal": dict(owner="yasharrs", version=32, version_id=18624252),
}
ENCODER = "aa302c77cb61de6ec64e40927313137a9855ec6a"
PREPROCESSING = dict(profile="gray_background", timesteps=30, grayscale=True, intensity_scale=255,
                     dog_kernel=7, dog_sigmas=[[1, 2], [2, 1]], dog_threshold=50, dog_padding=6,
                     local_normalization=8, image_padding_value=127, spike_padding_value=0,
                     encoder_commit=ENCODER, sparse_policy="one_positive_entry_per_leading_bin",
                     time_units="ordered_latency_bins_not_ms")
FROZEN_FIELDS = ("source_id", "label", "noise_level")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def bind(path):
    path = Path(path).resolve(strict=True)
    with path.open("rb") as stream:
        return dict(path=str(path), sha256=file_digest(stream, "sha256").hexdigest())


def checked(receipt, *, expected=None, override=None):
    ref = bind(receipt["path"] if override is None else override)
    require(ref["sha256"] == receipt["sha256"] and (expected is None or ref["sha256"] == expected),
            "Immutable source, input or receipt SHA256 differs: " + Path(ref["path"]).name)
    return Path(ref["path"])


def array_identity(value):
    return dict(shape=list(value.shape), dtype=str(value.dtype),
                sha256=sha256(np.ascontiguousarray(value).tobytes()).hexdigest())


def canonical_digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def match_archive(fixture, lock, cpu):
    """Recompute all ten expected array digests from the original archived rows."""
    registered = lock["cases"]["4class"]
    require(lock["status"] == "locked_before_forward" and lock["human_outcomes_opened"] is False
            and cpu["status"] == "CPU_GPU_feature_mismatch" and cpu["human_outcomes_opened"] is False
            and fixture["model"] == registered["model"] == cpu["tasks"]["4class"]["identity"]
            and fixture["epochs"] == lock["epochs"] == [[0, 5], [5, 15], [15, 30]]
            and [row["noise_level"] for row in fixture["rows"]] == [.68, .74, .8, .86, .92]
            and len({row["index"] for row in fixture["rows"]}) == 5,
            "Expected the registered original ownTRAIN five-image fixture")
    for row, expected in zip(fixture["rows"], registered["rows"], strict=True):
        cached = expected["archived_conv3"]
        archived = read(checked(cached["row_file"]))[cached["offset"]]
        require(row["index"] == expected["index"] == archived["row_index"]
                and all(row[field] == expected[field] == archived[field] for field in FROZEN_FIELDS)
                and archived["split"] == "test_noisy"
                and row["relative_path"] == archived["input"]["relative_path"]
                and row["jpeg_sha256"] == expected["jpeg"]["sha256"] == archived["input"]["image_sha256"],
                "Fixture stimulus identity differs from original archive")
        checked(expected["jpeg"])
        with np.load(checked(cached["array"]), allow_pickle=False) as arrays:
            actual = {name: array_identity(arrays[f"trained__{name}"][cached["offset"]])
                      for name in ("global_sum", "regional_sum")}
        require(actual == row["expected_conv3"], "Archived Conv3 hashes do not match the embedded fixture")


def provenance(jobs_path, state_path, builder_snapshot):
    manifest, state = read(jobs_path), read(state_path)
    run = manifest["run_id"]
    require(re.fullmatch(PREFIX + r"\d{8}t\d{6}z", run) and run == state["run_id"] == state_path.parent.name
            and manifest["schema"] == "parallel_vision_jobs_v1" and manifest["raw_human_upload"] is False
            and state["schema"] == "parallel_vision_deployment_v1" and set(state["jobs"]) == {JOB},
            "Expected the exact K4 canary manifest and deployment")
    job, = manifest["jobs"]
    saved = state["jobs"][JOB]
    ref = f"{ACCOUNT}/{JOB}-{run.removeprefix(PREFIX)}"
    require(all(value["job"] == JOB and value["account"] == ACCOUNT and value["profile"] == PROFILE
                for value in (job, saved))
            and job["kernel_slug"] == saved["ref"] == ref and job["expected_version_number"] == saved["version_number"] == 1
            and job["run_id"] == run and job["tasks"] == ["4class"] and job["profiles"] == ["gray_background"]
            and job["expected_input_versions"] == DATA_PINS and job["exact_trained_kernel_input"] == TRAINED_KERNEL
            and job["gpu_required"] is True and job["requested_machine_shape"] == "NvidiaTeslaT4"
            and all(job[key] is False for key in ("snn_training", "human_data_uploaded", "human_fit_accepted"))
            and saved["status"] in TERMINAL and saved["machine_shape"] == "NvidiaTeslaT4",
            "The prepared and submitted exact v1 canary identities differ or the worker is not terminal")
    run_root = state_path.parent
    cold_path = run_root / "cold_source_preflight.json"
    server_path = run_root / "server_submission_validation_01.json"
    docker_path = run_root / "server_docker_pin_validation_01.json"
    cold, server, docker = (read(path) for path in (cold_path, server_path, docker_path))
    require(cold["schema"] == SCHEMA and cold["status"] == "offline_prepared_not_submitted"
            and cold["run_id"] == run and cold["cold_import"] == "K4_CANARY_ISOLATED_IMPORTS_PASS"
            and cold["code_compiles"] is True and cold["five_archived_conv3_rows_verified"] is True
            and cold["humans_uploaded"] is False and cold["original_report_sha256"] == ORIGINAL_REPORT_SHA
            and cold["original_docker_requested"] == DOCKER
            and bind(jobs_path)["sha256"] == cold["jobs"]["sha256"] == server["jobs_manifest_sha256"]
            and Path(cold["deployment"]["path"]).resolve() == state_path,
            "Exact cold preparation and terminal deployment bindings differ")
    builder = checked(cold["builder"], override=builder_snapshot)
    prepared_jobs = checked(cold["jobs"])
    original = checked(cold["original_manifest"], expected=ORIGINAL_MANIFEST_SHA)
    for name in ("original_source_validation", "original_notebook", "original_inventory"):
        checked(cold[name])
    original_job, = read(original)["jobs"]
    require(original_job["expected_input_versions"] == DATA_PINS, "Original K4 dataset pins differ")
    original_inventory = read(checked(cold["original_inventory"]))
    report_record, = (item for item in original_inventory["files"] if item["name"] == "research_outputs/report.json")
    original_report = read(checked(dict(path=report_record["local_path"], sha256=ORIGINAL_REPORT_SHA)))
    require(original_report["ref"] == original_job["kernel_slug"] == original_inventory["ref"]
            and original_report["version_number"] == original_inventory["version_number"] == 1
            and original_report["torch"] == cold["original_reported_torch"]
            == dict(version="2.11.0+cu128", cuda_runtime="12.8", cuda_available=True, devices=2),
            "Exact original worker runtime proof differs")
    shards = []
    for item in original_inventory["files"]:
        if item["name"] in ("research_outputs/feature_cache/shard0/cache_manifest.json",
                            "research_outputs/feature_cache/shard1/cache_manifest.json"):
            report = read(checked(dict(path=item["local_path"], sha256=item["sha256"])))
            require(report["status"] == "complete" and report["gpu_name"] == "Tesla T4",
                    "Original CUDA shard runtime differs")
            shards.append(report["device"])
    require(sorted(shards) == ["cuda:0", "cuda:1"], "Original T4 pair proof missing")
    fixture_path = checked(cold["fixture"])
    fixture = read(fixture_path)
    require(fixture["schema"] == SCHEMA and canonical_digest(fixture) == job["fixture_sha256"]
            == cold["canonical_fixture_sha256"], "Canonical fixture bytes differ")
    match_archive(fixture, read(checked(cold["registered_ownTRAIN_fixture"], expected=LOCK_SHA)),
                  read(checked(cold["prior_cpu_mismatch"], expected=CPU_SHA)))
    notebook_path, metadata_path = (checked(cold[key]) for key in ("notebook", "metadata"))
    notebook, metadata = read(notebook_path), read(metadata_path)
    notebook_directory = Path(job["directory"]).resolve()
    require(prepared_jobs.parent == notebook_directory.parent == fixture_path.parent
            and notebook_path == notebook_directory / metadata["code_file"]
            and metadata_path == notebook_directory / "kernel-metadata.json"
            and cold["notebook"]["sha256"] == job["notebook_sha256"]
            and metadata["id"] == ref and metadata["is_private"] is True and metadata["enable_gpu"] is True
            and metadata["enable_internet"] is False and metadata["docker_image"] == DOCKER
            and metadata["docker_image_pinning_type"] == "original"
            and metadata["kernel_sources"] == [TRAINED_KERNEL]
            and metadata["dataset_sources"] == [f"{item['owner']}/{name}" for name, item in DATA_PINS.items()],
            "Prepared notebook metadata differs from exact original input scope")
    preflight = saved["preflight"]
    require(preflight["ok"] is True and all(
            preflight["datasets"][name] == dict(version=pin["version"], is_private=True, access="ok")
            for name, pin in DATA_PINS.items()), "Recorded exact-version private dataset access differs")
    code = notebook["cells"][1]["source"]
    code = "".join(code) if isinstance(code, list) else code
    bindings = {}
    for assignment in ast.parse(code).body[:4]:
        target, = assignment.targets
        bindings[target.id] = ast.literal_eval(assignment.value)
    require(set(bindings) == {"JOB", "FIXTURE", "SOURCE", "VENDOR"} and bindings["FIXTURE"] == fixture
            and bindings["JOB"] == {name: value for name, value in job.items() if name != "notebook_sha256"},
            "Notebook embeds a different job or fixture")
    for key, archive, path, digest in (
        ("SOURCE", "exact_original_source", Path(job["bundle_path"]), SOURCE_SHA),
        ("VENDOR", "exact_original_vendor", prepared_jobs.parent / "vendor.zip", VENDOR_SHA),
    ):
        original_bytes = checked(cold[archive], expected=digest).read_bytes()
        require(base64.b64decode(bindings[key], validate=True) == original_bytes == path.read_bytes(),
                "Notebook embedded exact original source bytes differ: " + key)
    require(job["bundle_sha256"] == SOURCE_SHA and job["vendor_sha256"] == VENDOR_SHA,
            "Prepared source or vendor hash changed")
    fingerprint = notebook_fingerprint(notebook_path.read_text(encoding="utf-8"))
    official, = server["jobs"]
    require(server["schema"] == "official_private_GPU_exact_submission_review_v1" and server["status"] == "verified"
            and official["is_private"] is True and official["enable_gpu"] is True
            and official["ref"] == docker["ref"] == ref and official["version"] == docker["version"] == 1
            and official["requested_machine"] == docker["gpu_request"] == "NvidiaTeslaT4"
            and docker["status"] == "verified_official_docker_and_source" and docker["private"] is True
            and docker["docker_image"] == DOCKER
            and all(fingerprint == proof["source_fingerprint"] for proof in (cold, saved, official, docker)),
            "Official private exact-v1 source or Docker proof differs")
    refs = dict(cold_build=bind(cold_path), cold_builder=bind(builder), fixture=bind(fixture_path),
                jobs_manifest=bind(jobs_path), terminal_deployment=bind(state_path),
                official_source=bind(server_path), official_docker=bind(docker_path))
    return job, saved, fixture, refs


def preserve_inventory(state_path, job, saved):
    root = state_path.parent
    inv_path = root / "artifact_inventory" / f"{JOB}.json"
    inventory = Inventory(inv_path, job, saved, root)
    value = inventory.value
    n = len(inventory.files)
    require(value["session_status"] == saved["status"] and value["listing_stale"] is False
            and value["currently_published_files"] == value["downloaded_files"] == n
            and not inventory.unavailable
            and (value["backup_complete"] is True and value["status"] == "backed_up"
                 if n else value["backup_complete"] is False and value["status"] == "no_outputs")
            and all(item["currently_published"] is True
                    and (item["size_bytes"] is None or item["size_bytes"] == item["downloaded_bytes"])
                    for item in inventory.files.values()),
            "Wait for complete non-stale exact-version terminal backup")
    log_refs = {}
    for key in ("log_backup", "live_log_backup"):
        log = value.get(key, {})
        if "local_path" in log:
            path = checked(dict(path=log["local_path"], sha256=log["sha256"]))
            require(path.parent == Path(value["local_directory"]).resolve() and path.stat().st_size == log["bytes"],
                    "Exact-version log is outside its backup or differs in size")
            log_refs[key] = bind(path)
        if "manifest_path" in log:
            manifest_path = Path(log["manifest_path"]).resolve(strict=True)
            manifest = read(manifest_path)
            require(manifest_path.parent == Path(value["local_directory"]).resolve()
                    and manifest["schema"] == "vision_live_log_backup_v1" and manifest["ref"] == job["kernel_slug"]
                    and manifest["version_number"] == 1 and len(manifest["events"]) == log["events"],
                    "Exact-version live log manifest differs")
            expected = [("[stderr] " if event["stream_name"] == "stderr" else "") + event["data"]
                        for event in manifest["events"]]
            require(path.read_text(encoding="utf-8") == "\n".join(expected) + ("\n" if expected else ""),
                    "Live log JSON and text backup differ")
            log_refs["live_log_manifest"] = bind(manifest_path)
    return inventory, bind(inv_path), log_refs


def review_runtime(runtime, fixture, *, reached_model):
    if not reached_model and "gpu_name" not in runtime:
        return False
    require(runtime["torch"] == "2.11.0+cu128" and runtime["cuda_runtime"] == "12.8"
            and runtime["source_imports_verified"] is True and runtime["vendored_spyketorch"] == fixture["vendored_spyketorch"]
            and runtime["capability"] == [7, 5] and runtime["gpu_name"] in {"Tesla T4", "NVIDIA T4"}
            and type(runtime["devices"]) is int and runtime["devices"] >= 1
            and type(runtime["cudnn"]) is int and runtime["cudnn"] > 0 and runtime["torch_threads"] == 1
            and runtime["cudnn_deterministic"] is True
            and all(runtime[key] is False for key in ("cudnn_benchmark", "cudnn_allow_tf32", "matmul_allow_tf32",
                                                      "deterministic_algorithms")),
            "Actual T4/Torch/CUDA or deterministic flags differ")
    devices = [row.split(", ") for row in runtime["nvidia_smi"].splitlines()]
    require(len(devices) == runtime["devices"]
            and all(len(row) == 4 and row[1] in {"Tesla T4", "NVIDIA T4"}
                    and re.fullmatch(r"GPU-[a-fA-F0-9-]{36}", row[2]) and re.fullmatch(r"\d+\.\d+(?:\.\d+)?", row[3])
                    for row in devices)
            and {int(row[0]) for row in devices} == set(range(runtime["devices"]))
            and len({row[2] for row in devices}) == runtime["devices"],
            "Runtime GPU diagnostic does not identify distinct actual T4 devices")
    return True


def conv2_artifact(inventory, name):
    path = inventory.get(name)
    with np.load(path, allow_pickle=False) as data:
        require(data.files == ["conv2_epoch_regional"], "Unexpected Conv2 NPZ member")
        epochs = data["conv2_epoch_regional"]
    require(epochs.shape == (3, 400, 3, 3) and epochs.dtype == np.float32
            and np.isfinite(epochs).all() and (epochs >= 0).all() and (epochs <= 100).all()
            and (np.diff(epochs, axis=0) >= 0).all(), "Invalid cumulative Conv2 three-epoch regional summary")
    return dict(artifact=bind(path), array=array_identity(epochs),
                maximum_total_events=float(epochs.sum(axis=(1, 2, 3), dtype=np.float64).max()))


def review_worker(inventory, job, saved, fixture, logs):
    status = saved["status"]
    report_name = OUTPUT_ROOT + "report.json"
    actual_artifacts = {name: conv2_artifact(inventory, name) for name in inventory.verified
                        if name.startswith(OUTPUT_ROOT) and name.endswith(".npz")}
    allowed_artifacts = {OUTPUT_ROOT + f"conv2_{row['index']:03d}.npz" for row in fixture["rows"]}
    require(set(actual_artifacts) <= allowed_artifacts, "Unexpected Conv2 image index in published artifacts")
    if report_name not in inventory.verified:
        require(status != "COMPLETE", "Completed notebook failed to publish the canary report")
        return dict(classification="terminal_without_worker_report", published_worker_report=False,
                    runtime_cuda_verified=False, forwards_completed=None, exact_rows=None,
                    published_conv2_artifacts=len(actual_artifacts), fixture_passed=False,
                    unreferenced_conv2_artifacts=actual_artifacts)
    report = inventory.json(report_name)
    runtime = report.get("runtime", {})
    require(report["schema"] == SCHEMA and report["ref"] == job["kernel_slug"] and report["version_number"] == 1
            and report["fixture_sha256"] == job["fixture_sha256"] and report["source_sha256"] == SOURCE_SHA
            and report["vendor_sha256"] == VENDOR_SHA and report["images_planned"] == 5
            and report["neural_decision_runs"] == 0 and math.isfinite(report["elapsed_seconds"])
            and report["elapsed_seconds"] >= 0
            and all(report[key] is False for key in ("human_outcomes_opened", "human_data_uploaded", "snn_training",
                                                    "full_maps_saved")),
            "Published report differs from the five-image provenance-only scope")
    rows = report["rows"]
    forwards = report["forwards_completed"]
    require(type(forwards) is int and 0 <= len(rows) <= forwards <= 5,
            "Canary claimed impossible forward or saved-row counts")
    reached_model = "identity" in report
    cuda = review_runtime(runtime, fixture, reached_model=reached_model)
    require(not forwards or reached_model, "Forward results without frozen model identity")
    if reached_model:
        require(report["identity"] == fixture["model"] and report["preprocessing"] == PREPROCESSING
                and report["original_order_sha256"] == fixture["sample_order_sha256"],
                "Worker's frozen activation, class order, preprocessing or image ordering differs")
    exact_rows, declared, reviewed = 0, set(), []
    for row, expected in zip(rows, fixture["rows"][:len(rows)], strict=True):
        index = expected["index"]
        archived = expected["expected_conv3"]
        observed = row["observed_conv3"]
        require(row["index"] == index and row["noise_level"] == expected["noise_level"]
                and row["jpeg_sha256"] == expected["jpeg_sha256"] and row["archived_conv3"] == archived
                and set(observed) == set(archived) and math.isfinite(row["seconds"]) and row["seconds"] >= 0,
                "Canary row identity differs")
        for name in archived:
            value = observed[name]
            require(value["shape"] == archived[name]["shape"] and value["dtype"] == archived[name]["dtype"]
                    and re.fullmatch(r"[0-9a-f]{64}", value["sha256"]), "Invalid observed Conv3 identity")
        exact = observed == archived
        require(row["exact_conv3"] is exact, "Worker Conv3 parity flag differs from independent digest comparison")
        summary = row["conv2_first_crossings"]
        require(summary["shape"] == [30, 400, 30, 30]
                and summary["y_edges"] == summary["x_edges"] == [0, 10, 20, 30]
                and re.fullmatch(r"[0-9a-f]{64}", summary["full_first_event_sha256"])
                and type(summary["total_events"]) is int and 0 <= summary["total_events"] <= 360000
                and type(summary["active_channels"]) is int and 0 <= summary["active_channels"] <= 400,
                "Invalid Conv2 first-crossing geometry or count")
        result = dict(index=index, noise_level=row["noise_level"], jpeg_sha256=row["jpeg_sha256"],
                      exact_conv3=exact, observed_conv3=observed, archived_conv3=archived)
        if exact:
            exact_rows += 1
            claim = row["conv2_epoch_regional"]
            filename = f"conv2_{index:03d}.npz"
            name = OUTPUT_ROOT + filename
            artifact = actual_artifacts[name]
            require(claim["file"] == filename and claim["sha256"] == artifact["artifact"]["sha256"]
                    and claim["array"] == artifact["array"]
                    and artifact["maximum_total_events"] <= summary["total_events"] + .01,
                    "Reported and independently loaded Conv2 NPZ identities differ")
            declared.add(name)
            result["conv2_artifact"] = artifact
        else:
            require("conv2_epoch_regional" not in row, "Conv2 artifact on a non-parity row")
        reviewed.append(result)

    all_exact = len(rows) == exact_rows == forwards == 5
    pass_worker = report["status"] == "verified_exact_cuda_canary"
    mismatch = report["status"] == "CUDA_feature_mismatch"
    require(report["all_rows_bit_exact"] is all_exact and pass_worker == all_exact
            and (status == "COMPLETE") == pass_worker
            and set(actual_artifacts) >= declared, "Canary parity, report or terminal status contradicts the evidence")
    error = None
    if pass_worker or mismatch:
        require(len(rows) == forwards == 5 and set(actual_artifacts) == declared
                and cuda and report["weights_and_activation_unchanged"] is True,
                "Full forward report lacks complete parity/weight records")
        classification = "exact_cuda_conv3_parity_verified" if pass_worker else "cuda_conv3_feature_mismatch"
    else:
        if report["status"] == "execution_failed":
            require(isinstance(report["error_type"], str) and isinstance(report["error"], str),
                    "Failed worker has no explicit failure receipt")
            error = dict(type=report["error_type"], message=report["error"])
            classification = "technical_failure_before_forward" if forwards == 0 else "technical_failure_after_forward"
        else:
            require(report["status"] in {"starting", "running"} and status != "COMPLETE",
                    "Unrecognized terminal worker report")
            classification = "worker_interrupted_before_forward" if forwards == 0 else "worker_interrupted_after_forward"
        if error == dict(type="AttributeError", message="'str' object has no attribute 'open'"):
            log_text = "\n".join(Path(item["path"]).read_text(encoding="utf-8") for key, item in logs.items()
                                 if key != "live_log_manifest")
            require(forwards == 0 and "digest_path(original.path)" in log_text and error["message"] in log_text,
                    "Path type failure is missing corroboration in retained exact-version logs")
            error["site"] = "digest_path(original.path)"
    return dict(classification=classification, published_worker_report=True, runtime_cuda_verified=cuda,
                runtime=runtime, forwards_completed=forwards, rows_saved=len(rows), exact_rows=exact_rows,
                rows=reviewed, elapsed_worker_seconds=report["elapsed_seconds"], worker_failure=error,
                published_conv2_artifacts=len(actual_artifacts),
                unreferenced_conv2_artifacts={name: actual_artifacts[name] for name in sorted(set(actual_artifacts) - declared)},
                fixture_passed=pass_worker, frozen_model_bound=reached_model,
                worker_report=bind(inventory.get(report_name)))


def review(jobs, state, output, *, builder_snapshot=None):
    jobs, state = (Path(path).resolve(strict=True) for path in (jobs, state))
    output = Path(output).resolve()
    require(output.parent == state.parent and not output.exists(),
            "Use a new review file beside the exact run deployment")
    job, saved, fixture, refs = provenance(jobs, state, builder_snapshot)
    inventory, inv_ref, logs = preserve_inventory(state, job, saved)
    result = review_worker(inventory, job, saved, fixture, logs)
    published = dict(files=len(inventory.verified), bytes=inventory.value["downloaded_bytes"],
                     logs=logs, inventory=inv_ref)
    record = dict(schema="goal40_k4_lower_layer_cuda_canary_review_v1", **result,
                  run_id=job["run_id"], ref=job["kernel_slug"], version=1, terminal_status=saved["status"],
                  published_backup=published, provenance=refs, reviewer=bind(__file__),
                  five_expected_Conv3_rows_rehashed=True, human_outcomes_opened=False, human_fit_accepted=False,
                  neural_decision_runs=0, scientific_feature_bank_created=False)
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return dict(classification=result["classification"], runtime_cuda_verified=result["runtime_cuda_verified"],
                forwards_completed=result["forwards_completed"], exact_rows=result["exact_rows"],
                fixture_passed=result["fixture_passed"], review=bind(output))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for field in ("jobs", "state", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--builder-snapshot", type=Path)
    args = parser.parse_args()
    print(json.dumps(review(args.jobs, args.state, args.output, builder_snapshot=args.builder_snapshot), indent=2))

