"""Independently verify an exact W0 two-bin voltage package or completed extraction."""

from argparse import ArgumentParser
import ast
import base64
from hashlib import sha256
import json
from pathlib import Path
import zlib

from tools import build_goal43_k4_late_potential as builder
from tools import review_goal40_k4_lower_layer_extraction as prior_review
from tools.collect_kaggle_wang_results import Inventory
from tools.kaggle_parallel_vision import now, prepare_job
from tools.protected_kinetic_api import bind, read
from tools.review_goal40_k4_lower_layer_cuda_canary import PREPROCESSING, array_identity, review_runtime
from tools.validate_goal38_reporting_folds import checked, require

import numpy as np


SCHEMA = "goal43_K4_W0_late_cue_verified_bank_v1"
ROOT = builder.REMOTE_FOLDER + "/"
ROWS = 560


def verify_preparation(preparation, digest):
    reference = builder.BASE.sealed(preparation, digest)
    prep = read(checked(reference))
    require(prep["schema"] == builder.SCHEMA and prep["status"] == "offline_prepared_not_submitted"
            and prep["builder"] == bind(builder.__file__) and prep["design"] == builder.DESIGN
            and prep["rows"] == ROWS and prep["exact_canaries"] == 5 and prep["late_bin_edges_ticks"] == builder.EDGE_TICKS
            and prep["gpu_submitted"] is False and prep["local_forwards"] == 0, "Cold preparation scope differs")
    manifest = read(checked(prep["jobs"]))
    job, = manifest["jobs"]
    metadata, _, fingerprint = prepare_job(job)
    require(metadata == read(checked(prep["metadata"])) and fingerprint == prep["source_fingerprint"]
            and metadata["is_private"] is True and metadata["enable_gpu"] is True
            and metadata["enable_internet"] is False and metadata["machine_shape"] == "NvidiaTeslaT4"
            and metadata["docker_image"] == builder.BASE.OLD_DOCKER
            and metadata["kernel_sources"] == [builder.BASE.TRAINED_INPUT]
            and metadata["dataset_sources"] == [f"{pin['owner']}/{name}" for name, pin in builder.BASE.DATA_PINS.items()]
            and job["expected_input_versions"] == builder.BASE.DATA_PINS and job["expected_version_number"] == 1
            and job["account"] == "yasharrshahir" and job["profile"] == "personal",
            "Private pinned request or source identity differs")
    notebook = read(checked(prep["notebook"]))
    code = notebook["cells"][1]["source"]
    payload = {entry.targets[0].id: ast.literal_eval(entry.value) for entry in ast.parse(code).body[:4]}
    fixture = read(checked(prep["fixture"]))
    embedded = json.loads(zlib.decompress(base64.b64decode(payload["FIXTURE_ZLIB"], validate=True)))
    parity, old, canary, _, original, raw, vendor, worker = builder.PREVIOUS.canary()
    require(embedded == fixture and fixture["late_bin_edges_ticks"] == builder.EDGE_TICKS
            and sha256(builder.PREVIOUS.canonical(fixture)).hexdigest() == prep["fixture_sha256"] == job["fixture_sha256"]
            and payload["JOB"] == {key: value for key, value in job.items() if key != "notebook_sha256"}
            and base64.b64decode(payload["SOURCE"], validate=True) == raw
            and base64.b64decode(payload["VENDOR"], validate=True) == vendor
            and (Path(prep["notebook"]["path"]).parent.parent / "source.zip").read_bytes() == raw
            and (Path(prep["notebook"]["path"]).parent.parent / "vendor.zip").read_bytes() == vendor
            and prep["approved_Goal40_canary"] == parity and prep["exact_original_canary_notebook"] == canary
            and "".join(code.splitlines(keepends=True)[4:]).lstrip() == builder.late_worker(worker).lstrip(),
            "Embedded source, immutable fixture or worker changed")
    early_ref, early = builder.previous_bank()
    require(early_ref == prep["early_review"] and early["qualified_cue_bank"] == prep["exact_early_bank"],
            "Early replay reference differs")
    early_identity = {}
    with np.load(checked(prep["exact_early_bank"]), allow_pickle=False) as data:
        for index, cue in zip(data["ids"], data["early_cues"], strict=True):
            early_identity[int(index)] = array_identity(cue)
    expected_early = {row["index"]: row["expected_early_cues"] for row in fixture["rows"]}
    require(early_identity == expected_early and len(expected_early) == ROWS and all(
            {key: value for key, value in late.items() if key != "expected_early_cues"} == first
            for late, first in zip(fixture["rows"][:5], original["rows"], strict=True)),
            "Five canaries or exact early replay hashes changed")
    prior_review.review_archive(fixture, {"exact_bound_references": prep["full_fixture_references"]}, old)
    return reference, prep, job, fixture, old, early


def matched_counts(prep, fixture):
    wanted = {row["index"]: row for row in fixture["rows"]}
    result = {}
    for chunk in prep["full_fixture_archive_chunks"]:
        rows = read(checked(chunk["rows"]))
        selected = [(i, row["row_index"]) for i, row in enumerate(rows)
                    if row["split"] == "test_noisy" and row["row_index"] in wanted]
        offsets, indices = zip(*selected, strict=True)
        require(sorted(indices) == chunk["selected_indices"] and set(indices).isdisjoint(result),
                "Matched spike archive coverage differs")
        with np.load(checked(chunk["array"]), allow_pickle=False) as file:
            rows = file["trained__global_sum"][list(offsets)]
        require(rows.shape == (len(indices), 30, 400) and rows.dtype == np.uint16
                and np.all(rows.sum(1, dtype=np.int64) <= 225), "Invalid matched first-spike archive")
        for index, spikes in zip(indices, rows, strict=True):
            require(array_identity(spikes) == wanted[index]["expected_conv3"]["global_sum"],
                    "Full archived global first-spike digest differs")
            result[index] = np.ascontiguousarray(spikes[8:10])
    require(result.keys() == wanted.keys(), "Incomplete matched two-bin spike control")
    return result


def verify_row(row, expected, values, counts):
    require(all(row[key] == expected[key] for key in ("index", "noise_level", "jpeg_sha256"))
            and row["exact_conv3"] is True and row["exact_early_cues"] is True
            and row["archived_conv3"] == row["observed_conv3"] == expected["expected_conv3"]
            and row["observed_early_cues"] == expected["expected_early_cues"]
            and row["late_voltage"] == array_identity(values)
            and row["late_first_counts"] == array_identity(counts),
            "Per-image JPEG, spike, early replay or late cue digest differs")


def verify_terminal(reference, prep, job, fixture, old, early, terminal):
    root = terminal.parent
    state = read(terminal)
    saved = state["jobs"][job["job"]]
    require(state["run_id"] == prep["run_id"] and saved["status"] == "COMPLETE" and saved["version_number"] == 1
            and saved["ref"] == job["kernel_slug"] and saved["source_fingerprint"] == prep["source_fingerprint"],
            "Official exact v1 completion required")
    official_ref, docker_ref = (bind(root / name) for name in
                                ("server_submission_validation_01.json", "server_docker_pin_validation_01.json"))
    official = read(checked(official_ref))
    docker = read(checked(docker_ref))
    server, = official["jobs"]
    require(official["status"] == "verified" and official["jobs_manifest_sha256"] == prep["jobs"]["sha256"]
            and server["ref"] == saved["ref"] and server["version"] == 1 and server["is_private"] is True
            and server["enable_gpu"] is True and server["requested_machine"] == "NvidiaTeslaT4"
            and server["source_fingerprint"] == prep["source_fingerprint"]
            and docker["status"] == "verified_official_docker_and_source" and docker["ref"] == saved["ref"]
            and docker["version"] == 1 and docker["docker_image"] == builder.BASE.OLD_DOCKER
            and docker["source_fingerprint"] == prep["source_fingerprint"],
            "Official privacy, version, runtime pin or source fingerprint differs")
    inventory_path = root / "artifact_inventory" / (job["job"] + ".json")
    inventory = Inventory(inventory_path, job, saved, root)
    require(inventory.value["backup_complete"] and not inventory.unavailable
            and inventory.value["session_status"] == "COMPLETE" and not inventory.value.get("listing_stale"),
            "Rehash all published files before reviewing")
    report = inventory.json(ROOT + "report.json")
    require(report["schema"] == builder.SCHEMA and report["status"] == "verified_exact_cuda_late_cues"
            and report["ref"] == saved["ref"] and report["version_number"] == 1
            and report["fixture_sha256"] == job["fixture_sha256"]
            and report["source_sha256"] == builder.BASE.SOURCE_SHA and report["vendor_sha256"] == builder.BASE.VENDOR_SHA
            and report["images_planned"] == report["forwards_completed"] == len(report["rows"]) == ROWS
            and report["identity"] == fixture["model"] and report["preprocessing"] == PREPROCESSING
            and report["original_order_sha256"] == fixture["sample_order_sha256"]
            and report["late_bin_edges_ticks"] == fixture["late_bin_edges_ticks"] == builder.EDGE_TICKS
            and report["window_overlap_ticks"] == fixture["overlap_ticks"]
            and report["feature_axis"] == builder.FEATURE_AXIS
            and report["exact_canaries"] and report["all_rows_bit_exact"] and report["weights_and_activation_unchanged"]
            and report["neural_decision_runs"] == 0 and np.isfinite(report["elapsed_seconds"])
            and report["elapsed_seconds"] >= 0. and all(report[key] is False for key in
                  ("human_data_uploaded", "human_outcomes_opened", "snn_training", "full_maps_saved")),
            "Frozen CUDA report or runtime geometry differs")
    runtime = report["runtime"]
    require(review_runtime(runtime, fixture, reached_model=True)
            and all(runtime[key] == val == old["runtime"][key] == early["runtime"][key]
                    for key, val in fixture["runtime_gate"].items()),
            "Actual numerical runtime differs from prior verified replays")
    counts = matched_counts(prep, fixture)
    offset, blocks = 0, []
    named = {ROOT + "report.json"}
    for number, chunk in enumerate(report["chunks"]):
        n = 5 if number == 0 else min(job["chunk_size"], ROWS - offset)
        basename = f"late_voltage_{number:03d}.npz"
        name = ROOT + basename
        planned = fixture["rows"][offset:offset + n]
        expected_indices = [row["index"] for row in planned]
        require(n > 0 and chunk["n"] == n and chunk["file"] == basename and chunk["indices"] == expected_indices,
                "Unexpected two-bin output order")
        with np.load(inventory.bound(name, chunk), allow_pickle=False) as data:
            require(set(data.files) == {"indices", "late_voltage"}, "Unexpected worker cue payload")
            indices, voltage = data["indices"], data["late_voltage"]
        require(indices.shape == (n,) and indices.dtype == np.int32 and indices.tolist() == expected_indices
                and voltage.shape == (n, 2, 400) and voltage.dtype == np.float64
                and np.isfinite(voltage).all() and ((0. <= voltage) & (voltage <= 1.)).all(),
                "Invalid two-bin cue values or data order")
        spike = np.stack([counts[index] for index in expected_indices])
        for row, expected, values, matched in zip(report["rows"][offset:offset+n], planned, voltage, spike, strict=True):
            verify_row(row, expected, values, matched)
        blocks.append(np.stack((voltage, spike / 225.), axis=1))
        named.add(name)
        offset += n
    require(offset == ROWS and named <= inventory.verified.keys(), "Complete late cue archive required")
    pairs = np.concatenate(blocks)
    focal = {}
    for label, name in ((2, "cup"), (3, "pear")):
        mask = [row["label"] == label and row["noise_level"] == .92 for row in fixture["rows"]]
        value = pairs[mask]
        require(len(value) == 28, "Both high-noise focal sets must contain 28 images")
        focal[name] = dict(images=28, unique_voltage_vectors=len(np.unique(value[:, 0].reshape(28, -1), axis=0)),
                           nonzero_voltage_vectors=int(np.any(value[:, 0] > 0., axis=(1, 2)).sum()),
                           unique_spike_vectors=len(np.unique(value[:, 1].reshape(28, -1), axis=0)))
    variation = all(item["unique_voltage_vectors"] > 1 and item["nonzero_voltage_vectors"] > 0
                    and item["unique_spike_vectors"] > 1 for item in focal.values())
    bank = None
    if variation:
        indices = np.array([row["index"] for row in fixture["rows"]], dtype=np.int32)
        order = np.argsort(indices)
        bank_path = root / "verified_source0_late_cues_01.npz"
        with bank_path.open("xb") as stream:
            np.savez_compressed(stream, ids=indices[order], late_cues=pairs[order])
        bank = bind(bank_path)
    return builder.BASE.json_write(root / "independent_terminal_review_01.json", dict(
        schema=SCHEMA, status="verified_target_free_bank", ref=saved["ref"], version=1,
        preregistration=reference, terminal_deployment=bind(terminal), official=official_ref, docker=docker_ref,
        inventory=bind(inventory_path), early_review=prep["early_review"], exact_early_bank=prep["exact_early_bank"],
        rows=ROWS, canaries=5, early_cue_replays=ROWS, late_bin_edges_ticks=builder.EDGE_TICKS,
        cue_axis=builder.FEATURE_AXIS, target_free_variation_gate=variation, focal_high_noise=focal,
        qualified_cue_bank=bank, published_files_rehashed=len(inventory.verified), runtime=runtime,
        worker_seconds=report["elapsed_seconds"], human_outcomes_opened=False, held_outcomes_opened=False,
        model_promoted=False, native_paths=0, recorded_at=now()))


def verify(preparation, digest, terminal=None):
    proof = verify_preparation(preparation, digest)
    if terminal is None:
        return dict(status="exact_two_bin_scope_and_early_replay_bindings_verified",
                    preparation=proof[0], rows=ROWS, canaries=5, late_bin_edges_ticks=builder.EDGE_TICKS,
                    held_outcomes_opened=False, human_outcomes_opened=False, gpu_submitted=False)
    return verify_terminal(*proof, terminal.resolve())


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--preparation", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--terminal", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.preparation, args.sha256, args.terminal), indent=2))
