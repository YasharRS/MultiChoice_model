"""Verify the full K4 source_0 Conv2 bank without reading human responses."""
from argparse import ArgumentParser
import ast
import base64
from collections import Counter
import json
import math
from pathlib import Path, PurePosixPath
import re
import zlib

import numpy as np

from tools.collect_kaggle_wang_results import Inventory
from tools.kaggle_parallel_vision import notebook_fingerprint
from tools.review_goal40_k4_lower_layer_cuda_canary import (
    DATA_PINS, DOCKER, PREPROCESSING, SOURCE_SHA, TRAINED_KERNEL, VENDOR_SHA,
    array_identity, bind, canonical_digest, checked, read, require, review_runtime,
)


JOB = "vision-g40-k4-conv2-source0"
SCHEMA = "goal40_k4_lower_layer_source0_cuda_v1"
ROOT = "goal40_k4_lower_layer_extraction/"
ASSAY_SHA = "2959d1d0c36fe088847874483494127dcda0a912bafbfed11003002ad11b367e"
FIELDS = ("source_id", "label", "noise_level")
NOISE = (.68, .74, .8, .86, .92)
IMAGES = 560
CHUNK = 20


def notebook_fixture(job, cold, canary, expected_ref):
    path = checked(cold["notebook"], expected=job["notebook_sha256"])
    metadata = read(checked(cold["metadata"]))
    require(path == Path(job["directory"]).resolve() / metadata["code_file"]
            and metadata["id"] == expected_ref and metadata["is_private"] is True
            and metadata["enable_gpu"] is True and metadata["enable_internet"] is False
            and metadata["machine_shape"] == "NvidiaTeslaT4"
            and metadata["docker_image"] == DOCKER and metadata["docker_image_pinning_type"] == "original"
            and metadata["kernel_sources"] == [TRAINED_KERNEL]
            and metadata["dataset_sources"] == [f"{pin['owner']}/{name}" for name, pin in DATA_PINS.items()],
            "Notebook metadata differs from the private original-runtime registration")
    text = path.read_text(encoding="utf-8")
    notebook = json.loads(text)
    code = "".join(notebook["cells"][1]["source"])
    constants = {}
    for assignment in ast.parse(code).body[:4]:
        target, = assignment.targets
        constants[target.id] = ast.literal_eval(assignment.value)
    fixture = read(checked(cold["fixture"]))
    embedded = json.loads(zlib.decompress(base64.b64decode(constants["FIXTURE_ZLIB"], validate=True)))
    require(set(constants) == {"JOB", "FIXTURE_ZLIB", "SOURCE", "VENDOR"}
            and constants["JOB"] == {key: value for key, value in job.items() if key != "notebook_sha256"}
            and embedded == fixture and fixture["schema"] == SCHEMA
            and canonical_digest(fixture) == cold["canonical_fixture_sha256"] == job["fixture_sha256"],
            "Submitted embedded fixture or job bytes differ")
    anchor = read(checked(canary["provenance"]["cold_build"]))
    for key, name, digest in (("SOURCE", "source.zip", SOURCE_SHA), ("VENDOR", "vendor.zip", VENDOR_SHA)):
        original = checked(anchor["exact_original_" + key.lower()], expected=digest)
        require(cold["exact_original_" + key.lower() + "_sha256"] == digest, "Build archive hash differs")
        require(base64.b64decode(constants[key], validate=True) == original.read_bytes()
                == (path.parent.parent / name).read_bytes(), "Embedded original source or vendor differs")
    return fixture, notebook_fingerprint(text)


def review_archive(fixture, cold, canary):
    links = cold["exact_bound_references"]
    protocol, frozen, pixels, lock = (read(checked(links[key])) for key in
                                      ("protocol", "frozen", "pixels", "registration"))
    fold = protocol["tasks"]["4class"]["folds"]["source"][0]
    case = lock["cases"]["4class"]
    require(case["frozen_conv3_manifest"] == links["frozen"] and lock["protocol"] == links["protocol"]
            and case["original_JPEG_manifest"] == links["pixels"] and case["model"] == fixture["model"]
            and fixture["epochs"] == lock["epochs"] == [[0, 5], [5, 15], [15, 30]]
            and fold["train_rows"] == 11200 and not set(fold["train_ids"]) & set(fold["validation_ids"]),
            "Original fold or frozen model bindings differ")
    ordered = fixture["rows"]
    wanted = {row["index"]: row for row in ordered}
    jpeg = {row["index"]: row for row in pixels["rows"]}
    first = [row["index"] for row in canary["rows"]]
    require(len(ordered) == len(wanted) == len(jpeg) == IMAGES and wanted.keys() == jpeg.keys()
            and len(first) == 5 and [row["index"] for row in ordered] == first + sorted(wanted.keys() - set(first))
            and {row["source_id"] for row in ordered} == set(fold["train_ids"])
            and len(fold["train_ids"]) == 112
            and all(len({row["label"] for row in ordered if row["source_id"] == source}) == 1
                    and sorted(row["noise_level"] for row in ordered if row["source_id"] == source) == list(NOISE)
                    for source in fold["train_ids"])
            and Counter((row["label"], row["noise_level"]) for row in ordered)
            == {(label, noise): 28 for label in range(4) for noise in NOISE},
            "Incomplete, foreign or reordered ownTRAIN inputs")
    seen = set()
    for chunk in frozen["chunks"]:
        rows = read(checked(dict(path=chunk["rows_path"], sha256=chunk["rows_sha256"])))
        selected = [(offset, row) for offset, row in enumerate(rows)
                    if row["split"] == "test_noisy" and row["row_index"] in wanted]
        if not selected:
            continue
        with np.load(checked(dict(path=chunk["array_path"], sha256=chunk["sha256"])), allow_pickle=False) as data:
            global_sum, regional_sum = data["trained__global_sum"], data["trained__regional_sum"]
        require(global_sum.shape == (len(rows), 30, 400) and global_sum.dtype == np.uint16
                and regional_sum.shape == (len(rows), 30, 400, 3, 3) and regional_sum.dtype == np.uint8,
                "Archived Conv3 geometry or dtype differs")
        for offset, old in selected:
            index = old["row_index"]
            row, pixel = wanted[index], jpeg[index]
            archived = old["input"]
            require(index not in seen and all(row[key] == old[key] == pixel[key] for key in FIELDS)
                    and archived["kind"] == "original_TEST_file"
                    and row["relative_path"] == archived["relative_path"]
                    and PurePosixPath(pixel["relative_path"])
                    == PurePosixPath("4-class/4-class/test_noisy") / row["relative_path"]
                    and row["jpeg_sha256"] == archived["image_sha256"] == pixel["sha256"]
                    and row["expected_conv3"] == {"global_sum": array_identity(global_sum[offset]),
                                                  "regional_sum": array_identity(regional_sum[offset])},
                    "Original JPEG identity or per-row Conv3 hashes differ")
            checked(dict(path=pixel["path"], sha256=pixel["sha256"]))
            seen.add(index)
    require(seen == wanted.keys(), "Original archived Conv3 rows incomplete")
    for row, sample in zip(ordered[:5], canary["rows"], strict=True):
        require(row["index"] == sample["index"] and row["jpeg_sha256"] == sample["jpeg_sha256"]
                and row["expected_conv3"] == sample["observed_conv3"] and sample["exact_conv3"] is True,
                "Five-image GPU anchor differs")


def review_worker(inventory, fixture, job, canary):
    report = inventory.json(ROOT + "report.json")
    require(report["schema"] == SCHEMA and report["status"] == "verified_exact_cuda_source0_extraction"
            and report["ref"] == job["kernel_slug"] and report["version_number"] == 1
            and report["fixture_sha256"] == job["fixture_sha256"] and report["source_sha256"] == SOURCE_SHA
            and report["vendor_sha256"] == VENDOR_SHA and report["images_planned"] == report["forwards_completed"] == IMAGES
            and report["all_rows_bit_exact"] is True and report["weights_and_activation_unchanged"] is True
            and report["identity"] == fixture["model"] and report["preprocessing"] == PREPROCESSING
            and report["original_order_sha256"] == fixture["sample_order_sha256"]
            and report["neural_decision_runs"] == 0 and math.isfinite(report["elapsed_seconds"])
            and report["elapsed_seconds"] >= 0
            and all(report[key] is False for key in ("human_outcomes_opened", "human_data_uploaded",
                                                     "snn_training", "full_maps_saved")),
            "Successful complete frozen-extraction report required")
    runtime = report["runtime"]
    require(review_runtime(runtime, fixture, reached_model=True) and fixture["runtime_gate"]
            and all(runtime[key] == val == canary["runtime"][key] for key, val in fixture["runtime_gate"].items()),
            "Runtime differs from the verified five-image GPU anchor")
    rows, output = report["rows"], []
    names = {ROOT + "report.json"}
    require(len(rows) == IMAGES and len(report["chunks"]) == IMAGES // CHUNK, "Incomplete saved Conv2 coverage")
    for number, chunk in enumerate(report["chunks"]):
        filename = f"conv2_chunk_{number:03d}.npz"
        name = ROOT + filename
        start = number * CHUNK
        planned = fixture["rows"][start:start + CHUNK]
        indices = [row["index"] for row in planned]
        require(chunk["file"] == filename and chunk["n"] == CHUNK and chunk["indices"] == indices,
                "Unexpected output chunk order or coverage")
        path = inventory.bound(name, chunk)
        names.add(name)
        with np.load(path, allow_pickle=False) as data:
            require(set(data.files) == {"indices", "conv2_epoch_regional"}, "Unexpected Conv2 chunk members")
            saved_indices, array = data["indices"], data["conv2_epoch_regional"]
        require(saved_indices.shape == (CHUNK,) and saved_indices.dtype == np.int32
                and saved_indices.tolist() == indices and array.shape == (CHUNK, 3, 400, 3, 3)
                and array.dtype == np.float32 and np.isfinite(array).all()
                and (array >= 0).all() and (array <= 100).all() and (np.diff(array, axis=1) >= 0).all(),
                "Invalid indexed Conv2 cumulative first-event summaries")
        for offset, (row, expect) in enumerate(zip(rows[start:start + CHUNK], planned, strict=True)):
            stats = row["conv2_first_crossings"]
            require(all(row[key] == expect[key] for key in ("index", "noise_level", "jpeg_sha256"))
                    and row["observed_conv3"] == row["archived_conv3"] == expect["expected_conv3"]
                    and row["exact_conv3"] is True and row["conv2_epoch_regional"] == array_identity(array[offset])
                    and math.isfinite(row["seconds"]) and row["seconds"] >= 0
                    and stats["shape"] == [30, 400, 30, 30] and stats["x_edges"] == stats["y_edges"] == [0, 10, 20, 30]
                    and re.fullmatch(r"[0-9a-f]{64}", stats["full_first_event_sha256"])
                    and 0 <= stats["active_channels"] <= 400 and 0 <= stats["total_events"] <= 360000,
                    "Conv2 summary or original Conv3 parity differs for a saved stimulus")
        output.append(dict(artifact=bind(path), rows=[{key: row[key] for key in
                           ("index", *FIELDS, "jpeg_sha256")} for row in planned]))
    require(set(inventory.verified) == names, "Missing or unreferenced published output")
    return report, output


def review(jobs, state, registration, output):
    require(not output.exists(), "Preserve prior independent reviews")
    manifest, deployment, assay = read(jobs), read(state), read(registration)
    require(bind(registration)["sha256"] == ASSAY_SHA and assay["held_outcomes_allowed"] is False,
            "Prospectively locked layer assay required")
    job, = manifest["jobs"]
    saved = deployment["jobs"][JOB]
    run = manifest["run_id"]
    ref = f"yasharrshahir/{JOB}-{run.removeprefix('goal40-k4-lower-layer-extract-')}"
    require(run == deployment["run_id"] == state.parent.name and job["job"] == saved["job"] == JOB
            and job["account"] == saved["account"] == "yasharrshahir" and job["profile"] == saved["profile"] == "personal"
            and job["expected_version_number"] == saved["version_number"] == 1 and job["kernel_slug"] == saved["ref"] == ref
            and job["expected_input_versions"] == DATA_PINS and job["exact_trained_kernel_input"] == TRAINED_KERNEL
            and job["bundle_sha256"] == SOURCE_SHA and job["vendor_sha256"] == VENDOR_SHA and job["chunk_size"] == CHUNK
            and manifest["raw_human_upload"] is False and job["human_data_uploaded"] is False
            and saved["preflight"]["ok"] is True and saved["status"] == "COMPLETE",
            "Exact submitted and complete source_0 extraction required")
    cold_path = state.parent / "cold_source_preflight.json"
    official_path = state.parent / "server_submission_validation_01.json"
    docker_path = state.parent / "server_docker_pin_validation_01.json"
    cold, official, docker = read(cold_path), read(official_path), read(docker_path)
    require(bind(jobs)["sha256"] == cold["jobs"]["sha256"] == official["jobs_manifest_sha256"]
            and cold["parent_canary_review"] == assay["observed_parent"] and cold["code_compiles"] is True
            and cold["human_outcomes_opened"] is False, "Build/registration proof differs")
    canary = read(checked(assay["observed_parent"]))
    fixture, fingerprint = notebook_fixture(job, cold, canary, ref)
    server, = official["jobs"]
    require(official["status"] == "verified" and server["ref"] == docker["ref"] == ref
            and server["version"] == docker["version"] == 1 and server["is_private"] is docker["private"] is True
            and server["enable_gpu"] is True and server["requested_machine"] == docker["gpu_request"] == "NvidiaTeslaT4"
            and docker["status"] == "verified_official_docker_and_source" and docker["docker_image"] == DOCKER
            and all(proof["source_fingerprint"] == fingerprint for proof in (cold, saved, server, docker)),
            "Official exact private GPU submission evidence differs")
    review_archive(fixture, cold, canary)
    inv_path = state.parent / "artifact_inventory" / f"{JOB}.json"
    inventory = Inventory(inv_path, job, saved, state.parent)
    value = inventory.value
    require(value["session_status"] == "COMPLETE" and value["listing_stale"] is False and value["backup_complete"] is True
            and value["currently_published_files"] == value["downloaded_files"] == len(inventory.files) == 29
            and not inventory.unavailable and all(item["currently_published"] is True for item in inventory.files.values()),
            "Complete exact-version backup required")
    logs = {}
    for key in ("log_backup", "live_log_backup"):
        item = value.get(key, {})
        if "local_path" in item:
            path = checked(dict(path=item["local_path"], sha256=item["sha256"]))
            require(path.parent == Path(value["local_directory"]).resolve()
                    and path.stat().st_size == item["bytes"], "Log backup path or length differs")
            logs[key] = bind(path)
    require(logs, "Preserved exact-version worker logs required")
    report, chunks = review_worker(inventory, fixture, job, canary)
    result = dict(schema="goal40_K4_conv2_bank_review_v1", status="verified_exact_cuda_conv2_bank",
                  registration=bind(registration), observed_parent=assay["observed_parent"],
                  checkpoint_sha256=fixture["model"]["checkpoint_sha256"],
                  original_order_sha256=report["original_order_sha256"], epochs=fixture["epochs"],
                  images=IMAGES, exact_conv3_rows=IMAGES, held_outcomes_opened=False,
                  raw_human_uploaded=False, human_fit_accepted=False, chunks=chunks,
                  worker_seconds=report["elapsed_seconds"], runtime=report["runtime"],
                  ref=ref, version=1, published_files_rehashed=len(inventory.verified),
                  provenance=dict(jobs=bind(jobs), terminal_state=bind(state), cold_build=bind(cold_path),
                                  official_source=bind(official_path), official_docker=bind(docker_path),
                                  inventory=bind(inv_path), logs=logs, reviewer=bind(__file__),
                                  worker_report=bind(inventory.get(ROOT + "report.json"))))
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for option in ("jobs", "state", "registration", "output"):
        parser.add_argument("--" + option, required=True, type=Path)
    result = review(**vars(parser.parse_args()))
    print(json.dumps({key: result[key] for key in ("status", "images", "exact_conv3_rows", "worker_seconds")}))
