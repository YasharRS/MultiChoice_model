"""Independently validate complete exact-version K3 Conv2 and the five-image GPU gate."""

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

from tools import build_goal42_k3_lower_layer_extraction as build
from tools.collect_kaggle_wang_results import Inventory
from tools.kaggle_parallel_vision import notebook_fingerprint
from tools.review_goal40_k4_lower_layer_cuda_canary import PREPROCESSING, array_identity, review_runtime
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


SCHEMA = "goal42_K3_conv2_bank_review_v1"
ASSAY = "goal42_K3_prospective_conv2_increment_v1"
ROOT = build.REPORT_ROOT
N, CHUNK = build.IMAGES, build.CHUNK


def notebook_fixture(job, cold):
    path = checked(cold["notebook"])
    metadata = read(checked(cold["metadata"]))
    require(cold["notebook"]["sha256"] == job["notebook_sha256"]
            and path == Path(job["directory"]).resolve() / metadata["code_file"]
            and metadata["id"] == job["kernel_slug"] and metadata["is_private"] is True
            and metadata["enable_gpu"] is True and metadata["enable_internet"] is False
            and metadata["machine_shape"] == "NvidiaTeslaT4"
            and metadata["docker_image"] == build.DOCKER and metadata["docker_image_pinning_type"] == "original"
            and metadata["kernel_sources"] == [build.TRAINED_KERNEL]
            and metadata["dataset_sources"] == [f"{pin['owner']}/{name}" for name,pin in build.DATA_PINS.items()],
            "Exact private notebook metadata differs")
    text = path.read_text(encoding="utf-8")
    code = "".join(json.loads(text)["cells"][1]["source"])
    constants = {}
    for assignment in ast.parse(code).body[:4]:
        target, = assignment.targets
        constants[target.id] = ast.literal_eval(assignment.value)
    fixture = read(checked(cold["fixture"]))
    packed = zlib.decompress(base64.b64decode(constants["FIXTURE_ZLIB"], validate=True))
    require(set(constants) == {"JOB","FIXTURE_ZLIB","SOURCE","VENDOR"}
            and constants["JOB"] == {k:v for k,v in job.items() if k != "notebook_sha256"}
            and json.loads(packed) == fixture and packed == build.canonical(fixture)
            and fixture["schema"] == build.SCHEMA
            and build.sha256(packed).hexdigest() == job["fixture_sha256"] == cold["canonical_fixture_sha256"]
            and code.split("\n", 4)[4] == build.worker_source(),
            "Submitted notebook or embedded K3 fixture changed")
    for key,name,digest in (("SOURCE","source",build.SOURCE_SHA),("VENDOR","vendor",build.VENDOR_SHA)):
        original_ref = cold["original_source"][f"exact_original_{name}"]
        saved = path.parent.parent / f"{name}.zip"
        require(original_ref["sha256"] == digest and bind(saved)["sha256"] == digest
                and base64.b64decode(constants[key], validate=True) == saved.read_bytes()
                == checked(original_ref).read_bytes(), "Embedded original source or vendor differs")
    return fixture, notebook_fingerprint(text)


def review_archive(fixture, cold):
    links = cold["exact_bound_references"]
    require(links["pixels"]["sha256"] == build.PIXEL_SHA and links["frozen"]["sha256"] == build.FROZEN_SHA
            and links["protocol"]["sha256"] == build.PROTOCOL_SHA
            and links["fixture_registration"]["sha256"] == build.archived.FIXTURE_SHA,
            "Original frozen input bindings differ")
    protocol, frozen, pixels, lock = (read(checked(links[key])) for key in
                                      ("protocol","frozen","pixels","fixture_registration"))
    fold = protocol["tasks"][build.TASK]["folds"]["source"][0]
    case = lock["cases"][build.TASK]
    order = [row["index"] for row in case["rows"]]
    original_manifest = read(checked(cold["original_source"]["manifest"]))
    old, = original_manifest["jobs"]
    old_order = old["reference_test"]["test_noisy"]
    require(case["frozen_conv3_manifest"] == links["frozen"] and case["original_JPEG_manifest"] == links["pixels"]
            and lock["protocol"] == links["protocol"] == pixels["protocol"] and lock["epochs"] == build.EPOCHS
            and frozen["cases"]["trained"] == case["model"] == fixture["model"]
            and fixture["model"]["checkpoint_sha256"] == build.CHECKPOINT_SHA
            and fixture["sample_order_sha256"] == old_order["sample_order_sha256"]
            and fixture["gate_indices"] == order and fixture["epochs"] == build.EPOCHS
            and fold["train_rows"] == 8400 and fold["train_signature"] == build.SIGNATURE
            and not set(fold["train_ids"]) & set(fold["validation_ids"]),
            "Original K3 model, epoch or ownTRAIN bindings differ")
    ordered = fixture["rows"]
    wanted = {row["index"]:row for row in ordered}
    images = {row["index"]:row for row in pixels["rows"]}
    require(len(ordered) == len(wanted) == len(images) == N and wanted.keys() == images.keys()
            and [row["index"] for row in ordered] == order + sorted(wanted.keys() - set(order))
            and {row["source_id"] for row in ordered} == set(fold["train_ids"])
            and Counter((r["source_id"],r["noise_level"]) for r in ordered)
            == Counter({(s,n):1 for s in fold["train_ids"] for n in build.LEVELS})
            and Counter((r["label"],r["noise_level"]) for r in ordered)
            == Counter({(i,n):28 for i in range(3) for n in build.LEVELS}),
            "Incomplete, foreign or reordered ownTRAIN rows")
    seen = set()
    for chunk in frozen["chunks"]:
        rows = read(checked(dict(path=chunk["rows_path"],sha256=chunk["rows_sha256"])))
        selected = [(i,row) for i,row in enumerate(rows) if row["split"] == "test_noisy" and row["row_index"] in wanted]
        if not selected:
            continue
        with np.load(checked(dict(path=chunk["array_path"],sha256=chunk["sha256"])), allow_pickle=False) as data:
            global_sum, regional_sum = data["trained__global_sum"], data["trained__regional_sum"]
        require(global_sum.shape == (len(rows),30,400) and global_sum.dtype == np.uint16
                and regional_sum.shape == (len(rows),30,400,3,3) and regional_sum.dtype == np.uint8,
                "Original archived Conv3 geometry or dtype differs")
        for i, archived in selected:
            idx = archived["row_index"]
            row, image = wanted[idx], images[idx]
            origin = archived["input"]
            require(idx not in seen and all(row[k] == archived[k] == image[k] for k in build.IDENTITY_FIELDS)
                    and origin["kind"] == "original_TEST_file"
                    and row["relative_path"] == origin["relative_path"]
                    and PurePosixPath(image["relative_path"]) == build.PIXEL_ROOT / row["relative_path"]
                    and row["jpeg_sha256"] == origin["image_sha256"] == image["sha256"] == old_order["image_sha256"][idx]
                    and row["expected_conv3"] == dict(global_sum=array_identity(global_sum[i]),
                                                      regional_sum=array_identity(regional_sum[i])),
                    "Original K3 JPEG identity or Conv3 parity digest differs")
            checked(dict(path=image["path"], sha256=image["sha256"]))
            seen.add(idx)
    require(seen == wanted.keys(), "Original 420 archived Conv3 rows not independently reproduced")


def review_gate(gate, report, fixture, gate_sha256, job):
    require(gate["status"] == "verified_exact_cuda_canary" and gate["ref"] == job["kernel_slug"]
            and gate["version_number"] == 1 and gate["fixture_sha256"] == job["fixture_sha256"]
            and gate["forwards_completed"] == build.CANARY_ROWS == len(gate["rows"])
            and gate["indices"] == fixture["gate_indices"] == [r["index"] for r in gate["rows"]]
            and gate["rows"] == report["rows"][:build.CANARY_ROWS] and gate["runtime"] == report["runtime"]
            and report["canary_passed"] is True and report["canary_gate_sha256"] == gate_sha256
            and 0. <= gate["elapsed_seconds"] <= report["elapsed_seconds"]
            and all(row["exact_conv3"] is True and row["observed_conv3"] == plan["expected_conv3"]
                    for row,plan in zip(gate["rows"],fixture["rows"][:build.CANARY_ROWS],strict=True)),
            "No complete exact five-image parity before full extraction")


def review_worker(inventory, fixture, job):
    report_name, gate_name = ROOT+"report.json", ROOT+"canary_gate.json"
    report = inventory.json(report_name)
    gate_path = inventory.get(gate_name)
    require(report["schema"] == build.SCHEMA and report["status"] == "verified_exact_cuda_source0_extraction"
            and report["ref"] == job["kernel_slug"] and report["version_number"] == 1
            and report["fixture_sha256"] == job["fixture_sha256"] and report["source_sha256"] == build.SOURCE_SHA
            and report["vendor_sha256"] == build.VENDOR_SHA and report["images_planned"] == report["forwards_completed"] == N
            and report["all_rows_bit_exact"] is True and report["weights_and_activation_unchanged"] is True
            and report["identity"] == fixture["model"] and report["preprocessing"] == PREPROCESSING
            and report["original_order_sha256"] == fixture["sample_order_sha256"]
            and report["neural_decision_runs"] == 0 and math.isfinite(report["elapsed_seconds"])
            and report["elapsed_seconds"] >= 0
            and all(report[k] is False for k in ("human_outcomes_opened","human_data_uploaded","snn_training","full_maps_saved")),
            "Successful complete exact K3 frozen extraction required")
    review_runtime(report["runtime"], fixture, reached_model=True)
    gate_ref = bind(gate_path)
    review_gate(inventory.json(gate_name), report, fixture, gate_ref["sha256"], job)
    rows, chunks = report["rows"], report["chunks"]
    require(len(rows) == N and len(chunks) == N//CHUNK, "Incomplete K3 report coverage")
    output, names = [], {report_name,gate_name}
    for number, chunk in enumerate(chunks):
        filename = f"conv2_chunk_{number:03d}.npz"
        name = ROOT+filename
        start = number*CHUNK
        planned = fixture["rows"][start:start+CHUNK]
        indices = [row["index"] for row in planned]
        require(chunk["file"] == filename and chunk["n"] == CHUNK and chunk["indices"] == indices,
                "K3 output chunk order or coverage differs")
        path = inventory.bound(name, chunk)
        names.add(name)
        with np.load(path, allow_pickle=False) as data:
            require(set(data.files) == {"indices","conv2_epoch_regional"}, "Unexpected K3 Conv2 archive members")
            ids, array = data["indices"],data["conv2_epoch_regional"]
        require(ids.shape == (CHUNK,) and ids.dtype == np.int32 and ids.tolist() == indices
                and array.shape == (CHUNK,3,400,3,3) and array.dtype == np.float32
                and np.isfinite(array).all() and (array >= 0).all() and (array <= 100).all()
                and (np.diff(array,axis=1) >= 0).all(), "Invalid K3 Conv2 first-event epoch array")
        for offset,(row,expect) in enumerate(zip(rows[start:start+CHUNK], planned, strict=True)):
            stats = row["conv2_first_crossings"]
            require(all(row[k] == expect[k] for k in ("index","noise_level","jpeg_sha256"))
                    and row["observed_conv3"] == row["archived_conv3"] == expect["expected_conv3"]
                    and row["exact_conv3"] is True and row["conv2_epoch_regional"] == array_identity(array[offset])
                    and math.isfinite(row["seconds"]) and row["seconds"] >= 0
                    and stats["shape"] == [30,400,30,30] and stats["x_edges"] == stats["y_edges"] == [0,10,20,30]
                    and re.fullmatch(r"[0-9a-f]{64}",stats["full_first_event_sha256"])
                    and 0 <= stats["active_channels"] <= 400 and 0 <= stats["total_events"] <= 360000,
                    "K3 summary or original Conv3 parity differs")
        output.append(dict(artifact=bind(path), rows=[{k:row[k] for k in
                      ("index",*build.IDENTITY_FIELDS,"jpeg_sha256")} for row in planned]))
    require(set(inventory.verified) == names, "Missing or unreferenced K3 published artifacts")
    return report, output, gate_ref


def review(jobs, state, registration, output, registration_sha256=None):
    require(not output.exists(), "Preserve previous independent reviews")
    reg_ref = bind(registration)
    assay = read(checked(reg_ref))
    require((registration_sha256 is None or reg_ref["sha256"] == registration_sha256)
            and assay["schema"] == ASSAY and assay["status"] == "locked_before_conv2_bank_or_ownTRAIN_targets",
            "A prospectively locked K3 lower-layer assay is required")
    manifest, deployment = read(jobs), read(state)
    job, = manifest["jobs"]
    saved = deployment["jobs"][build.NAME]
    run_id = manifest["run_id"]
    ref = f"{job['account']}/{build.NAME}-{run_id.removeprefix(build.PREFIX)}"
    require(run_id == deployment["run_id"] == state.parent.name and manifest["stage"] == build.STAGE
            and run_id.startswith(build.PREFIX) and job["job"] == saved["job"] == build.NAME
            and job["account"] == saved["account"] and job["profile"] == saved["profile"]
            and job["expected_version_number"] == saved["version_number"] == 1
            and job["kernel_slug"] == saved["ref"] == ref and saved["preflight"]["ok"] is True
            and job["expected_input_versions"] == build.DATA_PINS and job["exact_trained_kernel_input"] == build.TRAINED_KERNEL
            and job["expected_checkpoint_sha256"] == {build.TASK:build.CHECKPOINT_SHA}
            and job["bundle_sha256"] == build.SOURCE_SHA and job["vendor_sha256"] == build.VENDOR_SHA
            and job["chunk_size"] == CHUNK and saved["status"] == "COMPLETE"
            and manifest["raw_human_upload"] is False and job["human_data_uploaded"] is False,
            "Exact submitted and complete K3 extraction required")
    cold_path = state.parent/"cold_source_preflight.json"
    official_path = state.parent/"server_submission_validation_01.json"
    docker_path = state.parent/"server_docker_pin_validation_01.json"
    cold, official, docker = (read(path) for path in (cold_path,official_path,docker_path))
    require(bind(jobs)["sha256"] == cold["jobs"]["sha256"] == official["jobs_manifest_sha256"]
            and cold["schema"] == build.SCHEMA and cold["run_id"] == run_id and cold["fixture_rows"] == N
            and cold["gate_rows"] == build.CANARY_ROWS and cold["code_compiles"] is True
            and cold["human_outcomes_opened"] is False, "Prepared K3 exact-source evidence differs")
    fixture, fingerprint = notebook_fixture(job,cold)
    server, = official["jobs"]
    require(official["status"] == "verified" and server["ref"] == docker["ref"] == ref
            and server["version"] == docker["version"] == 1 and server["is_private"] is docker["private"] is True
            and server["enable_gpu"] is True and server["requested_machine"] == docker["gpu_request"] == "NvidiaTeslaT4"
            and docker["status"] == "verified_official_docker_and_source" and docker["docker_image"] == build.DOCKER
            and all(r["source_fingerprint"] == fingerprint for r in (cold,saved,server,docker)),
            "Official exact private GPU submission evidence differs")
    review_archive(fixture, cold)
    inventory_path = state.parent/"artifact_inventory"/f"{build.NAME}.json"
    inventory = Inventory(inventory_path,job,saved,state.parent)
    value = inventory.value
    require(value["session_status"] == "COMPLETE" and value["listing_stale"] is False and value["backup_complete"] is True
            and value["currently_published_files"] == value["downloaded_files"] == len(inventory.files) == N//CHUNK+2
            and not inventory.unavailable and all(row["currently_published"] is True for row in inventory.files.values()),
            "Require complete exact-version K3 artifact backup")
    logs = {}
    for key in ("log_backup","live_log_backup"):
        item = value.get(key,{})
        if "local_path" in item:
            path = checked(dict(path=item["local_path"],sha256=item["sha256"]))
            require(path.parent == Path(value["local_directory"]).resolve() and path.stat().st_size == item["bytes"],
                    "K3 exact-version log backup differs")
            logs[key] = bind(path)
    require(logs, "Preserve exact-version K3 logs before independent verification")
    report, chunks, gate = review_worker(inventory,fixture,job)
    result = dict(schema=SCHEMA, status="verified_exact_cuda_conv2_bank", registration=reg_ref,
                  checkpoint_sha256=build.CHECKPOINT_SHA, original_order_sha256=report["original_order_sha256"],
                  epochs=fixture["epochs"], images=N, exact_conv3_rows=N, canary_rows=build.CANARY_ROWS,
                  held_outcomes_opened=False, raw_human_uploaded=False, human_fit_accepted=False,
                  chunks=chunks, worker_seconds=report["elapsed_seconds"], runtime=report["runtime"], ref=ref, version=1,
                  published_files_rehashed=len(inventory.verified),
                  provenance=dict(jobs=bind(jobs), terminal_state=bind(state), cold_build=bind(cold_path),
                                  official_source=bind(official_path), official_docker=bind(docker_path),
                                  inventory=bind(inventory_path), logs=logs, reviewer=bind(__file__),
                                  worker_report=bind(inventory.get(ROOT+"report.json")), parity_gate=gate))
    return build.archived.json_write(output,result)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for option in ("jobs","state","registration","output"):
        parser.add_argument("--"+option, required=True, type=Path)
    parser.add_argument("--registration-sha256")
    print(json.dumps(review(**vars(parser.parse_args())), indent=2))
