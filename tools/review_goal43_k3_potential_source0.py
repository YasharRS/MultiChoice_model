"""Independently verify the full exact target-free K3 early-potential bank."""

from argparse import ArgumentParser
import ast
import base64
import json
from pathlib import Path
import zlib

import numpy as np

from tools import build_goal43_k3_potential_source0 as builder
from tools.collect_kaggle_wang_results import Inventory
from tools.kaggle_parallel_vision import prepare_job
from tools.protected_kinetic_api import bind, read
from tools.review_goal40_k4_lower_layer_cuda_canary import PREPROCESSING, array_identity, review_runtime
from tools.validate_goal38_reporting_folds import checked, require


SCHEMA = "goal43_K3_t11_early_potential_source0_independent_review_v1"
STATUS = "verified_exact_target_free_K3_source0_bank"
PREFIX = builder.REPORT_ROOT
FILES = {PREFIX+name for name in ("report.json","canary_gate.json","early_cues.npz")}


def reviewed_notebook(job,cold):
    note = checked(cold["notebook"])
    metadata = read(checked(cold["metadata"]))
    request,_,fingerprint = prepare_job(job)
    require(metadata == request and bind(note)["sha256"] == job["notebook_sha256"]
            and note == Path(job["directory"]).resolve()/metadata["code_file"]
            and metadata["id"] == job["kernel_slug"] and metadata["is_private"] is True
            and metadata["enable_gpu"] is True and metadata["enable_internet"] is False
            and metadata["machine_shape"] == "NvidiaTeslaT4" and metadata["docker_image"] == builder.prior.DOCKER
            and metadata["docker_image_pinning_type"] == "original"
            and metadata["kernel_sources"] == [builder.prior.TRAINED_KERNEL]
            and metadata["dataset_sources"] == [f"{pin['owner']}/{name}" for name,pin in builder.prior.DATA_PINS.items()],
            "Exact prepared private GPU request differs")
    code = "".join(read(note)["cells"][1]["source"])
    constants = {node.targets[0].id:ast.literal_eval(node.value) for node in ast.parse(code).body[:4]}
    fixture,raw,vendor,proof = builder.fixture_from_archive()
    packed = zlib.decompress(base64.b64decode(constants["FIXTURE_ZLIB"],validate=True))
    require(set(constants) == {"JOB","FIXTURE_ZLIB","SOURCE","VENDOR"}
            and constants["JOB"] == {k:v for k,v in job.items() if k!="notebook_sha256"}
            and fixture == read(checked(cold["fixture"])) == json.loads(packed)
            and packed == builder.prior.canonical(fixture)
            and builder.sha256(packed).hexdigest() == job["fixture_sha256"] == cold["canonical_fixture_sha256"]
            and code.split("\n",4)[4] == builder.worker_source()
            and proof == cold["original"]
            and base64.b64decode(constants["SOURCE"],validate=True) == raw
            and base64.b64decode(constants["VENDOR"],validate=True) == vendor,
            "Exact 420-row fixture, source, vendor or worker differs")
    return fixture,fingerprint,proof["canary_review"]


def review_bank(ids,values,rows,fixture):
    order = [row["index"] for row in fixture["rows"]]
    require(ids.shape == (builder.N,) and ids.dtype == np.int32 and ids.tolist() == sorted(order)
            and values.shape == (builder.N,2,400) and values.dtype == np.float64
            and np.isfinite(values).all() and ((0. <= values)&(values <= 1.)).all()
            and len(set(order)) == builder.N and [row["index"] for row in rows] == order,
            "Invalid sorted cue geometry or archived ownTRAIN coverage")
    offsets = {int(index):offset for offset,index in enumerate(ids)}
    for position,(observed,expected) in enumerate(zip(rows,fixture["rows"],strict=True)):
        value = values[offsets[observed["index"]]]
        require(all(observed[key] == expected[key] for key in ("index","noise_level","jpeg_sha256"))
                and observed["observed_conv3"] == observed["archived_conv3"] == expected["expected_conv3"]
                and observed["exact_conv3"] is True and observed["early_cues"] == array_identity(value)
                and observed["nonzero_channels"] == np.count_nonzero(value,axis=1).tolist()
                and observed["max_cues"] == value.max(axis=1).tolist(),"Per-image input or cue evidence differs")
        if position < builder.GATE:
            require(observed["exact_cue_replay"] is True
                    and observed["early_cues"] == fixture["expected_early_cues"][position],
                    "Exact first seven archived CUDA cue pairs differ")
        else:
            require("exact_cue_replay" not in observed,"Unexpected canary identity")


def review_report(inv,fixture,job):
    report = inv.json(PREFIX+"report.json")
    gate = inv.json(PREFIX+"canary_gate.json")
    gate_ref = bind(inv.get(PREFIX+"canary_gate.json"))
    require(report["schema"] == builder.SCHEMA and report["status"] == "verified_exact_cuda_source0_early_cues"
            and report["ref"] == gate["ref"] == job["kernel_slug"]
            and report["version_number"] == gate["version_number"] == 1
            and report["fixture_sha256"] == gate["fixture_sha256"] == job["fixture_sha256"]
            and report["source_sha256"] == builder.prior.SOURCE_SHA and report["vendor_sha256"] == builder.prior.VENDOR_SHA
            and report["images_planned"] == report["forwards_completed"] == len(report["rows"]) == builder.N
            and report["identity"] == fixture["model"] and report["preprocessing"] == PREPROCESSING
            and report["original_order_sha256"] == fixture["sample_order_sha256"]
            and report["window_overlap_ticks"] == fixture["overlap_ticks"] and report["feature_axis"] == fixture["feature_axis"]
            and report["focal_indices"] == fixture["focal_indices"]
            and report["canary_passed"] is True and report["canary_gate_sha256"] == gate_ref["sha256"]
            and report["all_rows_bit_exact"] is True and report["weights_and_activation_unchanged"] is True
            and report["neural_decision_runs"] == 0 and not any(report[key] for key in
                 ("automatic_expansion","human_data_uploaded","human_outcomes_opened","snn_training","full_maps_saved")),
            "Exact frozen K3 CUDA result identity differs")
    require(gate["status"] == "verified_exact_cuda_cue_replay" and gate["forwards_completed"] == builder.GATE
            and gate["indices"] == fixture["gate_indices"] and gate["rows"] == report["rows"][:builder.GATE]
            and 0. <= gate["elapsed_seconds"] <= report["elapsed_seconds"]
            and gate["runtime"] == report["runtime"] and review_runtime(report["runtime"],fixture,reached_model=True)
            and all(report["runtime"][key] == value for key,value in fixture["runtime_gate"].items()),
            "Seven-image replay or actual GPU runtime differs")
    chunk, = report["chunks"]
    path = inv.bound(PREFIX+"early_cues.npz",chunk)
    require(chunk["file"] == "early_cues.npz" and chunk["n"] == builder.N
            and chunk["indices"] == sorted(row["index"] for row in fixture["rows"]),
            "Expected one sorted 420-row bank")
    with np.load(path,allow_pickle=False) as data:
        require(set(data.files) == {"ids","early_cues"},"Unexpected bank arrays")
        review_bank(data["ids"],data["early_cues"],report["rows"],fixture)
    return report,dict(qualified_cue_bank=bind(path),cue_replay_gate=gate_ref,report=bind(inv.get(PREFIX+"report.json")))


def review(jobs,state,output):
    jobs,state,output = (Path(p).resolve() for p in (jobs,state,output))
    manifest,deployment = read(jobs),read(state)
    job, = manifest["jobs"]
    saved = deployment["jobs"][builder.NAME]
    require(not output.exists() and job["job"] == builder.NAME and job["stage"] == manifest["stage"] == builder.STAGE
            and job["tasks"] == [builder.prior.TASK] and job["account"] == job["profile"] == builder.canary.ACCOUNT
            and job["expected_input_versions"] == builder.prior.DATA_PINS
            and job["expected_checkpoint_sha256"] == {builder.prior.TASK:builder.prior.CHECKPOINT_SHA}
            and job["exact_trained_kernel_input"] == builder.prior.TRAINED_KERNEL
            and manifest["run_id"] == deployment["run_id"] == state.parent.name
            and saved["status"] == "COMPLETE" and saved["version_number"] == 1 and saved["ref"] == job["kernel_slug"]
            and not (manifest["raw_human_upload"] or job["human_data_uploaded"] or job["snn_training"]),
            "Expected a terminal private exact K3 source_0 extraction")
    root = state.parent
    cold_path,official_path,docker_path = (root/name for name in ("cold_source_preflight.json",
                "server_submission_validation_01.json","server_docker_pin_validation_01.json"))
    cold,official,docker = (read(path) for path in (cold_path,official_path,docker_path))
    server, = official["jobs"]
    require(cold["status"] == "offline_prepared_not_submitted" and cold["fixture_rows"] == builder.N
            and cold["gate_rows"] == builder.GATE and cold["code_compiles"]
            and not cold["held_outcomes_opened"] and not cold["human_outcomes_opened"]
            and cold["jobs"] == bind(jobs) and official["jobs_manifest_sha256"] == cold["jobs"]["sha256"],
            "Exact cold package proof differs")
    fixture,fingerprint,canary_review = reviewed_notebook(job,cold)
    require(official["status"] == "verified" and docker["status"] == "verified_official_docker_and_source"
            and server["ref"] == docker["ref"] == saved["ref"]
            and server["version"] == docker["version"] == 1 and server["is_private"] is docker["private"] is True
            and server["enable_gpu"] is True and server["requested_machine"] == docker["gpu_request"] == "NvidiaTeslaT4"
            and docker["docker_image"] == builder.prior.DOCKER
            and all(row["source_fingerprint"] == fingerprint for row in (cold,saved,server,docker)),
            "Official exact private notebook or Docker differs")
    inventory_path = root/"artifact_inventory"/(builder.NAME+".json")
    inv = Inventory(inventory_path,job,saved,root)
    require(inv.value["session_status"] == "COMPLETE" and inv.value["backup_complete"] is True
            and inv.value["listing_stale"] is False and not inv.unavailable and set(inv.files) == FILES
            and all(row["currently_published"] is True for row in inv.files.values()),
            "Preserve all exact-version published artifacts before review")
    logs = {}
    for key in ("log_backup","live_log_backup"):
        item = inv.value.get(key,{})
        if "local_path" in item:
            path = checked(dict(path=item["local_path"],sha256=item["sha256"]))
            require(path.parent == Path(inv.value["local_directory"]).resolve() and path.stat().st_size == item["bytes"],
                    "Exact-version log differs")
            logs[key] = bind(path)
    require(logs,"An archived exact-version log is required")
    report,artifacts = review_report(inv,fixture,job)
    require(set(inv.verified) == FILES,"Output inventory is not fully rehashed")
    return builder.prior.archived.json_write(output,dict(schema=SCHEMA,status=STATUS,
        ref=saved["ref"],version=1,exact_parity_rows=builder.N,cue_replay_rows=builder.GATE,
        protected_checkpoint=fixture["model"]["checkpoint_sha256"],canary_review=canary_review,
        **artifacts,runtime=report["runtime"],worker_seconds=report["elapsed_seconds"],logs=logs,
        preparation=bind(cold_path),terminal_state=bind(state),inventory=bind(inventory_path),
        official=bind(official_path),docker=bind(docker_path),no_automatic_expansion=True,
        human_outcomes_opened=False,held_outcomes_opened=False,new_native_paths=0,human_fit_accepted=False))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("jobs","state","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    print(json.dumps(review(**vars(parser.parse_args())),indent=2))
