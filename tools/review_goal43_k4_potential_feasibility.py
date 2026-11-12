"""Validate prepared and published exact K4 early-cue records locally."""

import argparse
from pathlib import Path

import numpy as np

from tools import build_goal43_k4_potential_feasibility as builder
from tools import review_goal40_k4_lower_layer_extraction as prior_review
from tools.collect_kaggle_wang_results import Inventory
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.review_goal40_k4_lower_layer_cuda_canary import PREPROCESSING, array_identity, review_runtime
from tools.validate_goal38_reporting_folds import checked, require


PREFIX = "goal43_k4_potential_feasibility/"


def review_outputs(cold, job, saved, root, fixture, old):
    inventory_path = root / "artifact_inventory" / (job["job"] + ".json")
    inventory = Inventory(inventory_path, job, saved, root)
    require(inventory.value["backup_complete"] and not inventory.unavailable, "Incomplete published backup")
    report = inventory.json(PREFIX + "report.json")
    require(report["schema"] == builder.SCHEMA and report["status"] == "verified_exact_cuda_early_cues"
            and report["ref"] == job["kernel_slug"] and report["version_number"] == 1
            and report["fixture_sha256"] == job["fixture_sha256"]
            and report["source_sha256"] == builder.base.SOURCE_SHA and report["vendor_sha256"] == builder.base.VENDOR_SHA
            and report["images_planned"] == report["forwards_completed"] == len(report["rows"]) == len(fixture["rows"]) == 560
            and report["identity"] == fixture["model"] and report["preprocessing"] == PREPROCESSING
            and report["original_order_sha256"] == fixture["sample_order_sha256"]
            and report["window_overlap_ticks"] == fixture["overlap_ticks"]
            and report["feature_axis"] == fixture["feature_axis"]
            and report["exact_canaries"] and report["all_rows_bit_exact"] and report["weights_and_activation_unchanged"]
            and report["neural_decision_runs"] == 0 and not any(report[key] for key in
                ("human_data_uploaded", "human_outcomes_opened", "snn_training", "full_maps_saved")),
            "Exact frozen CUDA bank report failed")
    runtime = report["runtime"]
    require(review_runtime(runtime, fixture, reached_model=True)
            and all(runtime[key] == val == old["runtime"][key] for key, val in fixture["runtime_gate"].items()),
            "Actual protected runtime differs")
    offset, matrices = 0, []
    names = {PREFIX + "report.json"}
    for i, chunk in enumerate(report["chunks"]):
        n = 5 if i == 0 else min(20, 560-offset)
        expected_name = f"early_cues_{i:03d}.npz"
        name = PREFIX + expected_name
        plan = fixture["rows"][offset:offset + n]
        rows = report["rows"][offset:offset + n]
        indices = [row["index"] for row in plan]
        require(n > 0 and chunk["file"] == expected_name and chunk["n"] == n and chunk["indices"] == indices,
                "Cue chunk lost image order")
        names.add(name)
        with np.load(inventory.bound(name, chunk), allow_pickle=False) as data:
            require(set(data.files) == {"indices", "early_cues"}, "Unexpected cue chunk arrays")
            ids, values = data["indices"], data["early_cues"]
        require(ids.dtype == np.int32 and ids.shape == (n,) and ids.tolist() == indices
                and values.dtype == np.float64 and values.shape == (n, 2, 400)
                and np.isfinite(values).all() and ((0. <= values) & (values <= 1.)).all(), "Invalid cue geometry")
        for observed, expected, value in zip(rows, plan, values, strict=True):
            require(all(observed[key] == expected[key] for key in ("index", "noise_level", "jpeg_sha256"))
                    and observed["archived_conv3"] == observed["observed_conv3"] == expected["expected_conv3"]
                    and observed["exact_conv3"] is True and observed["early_cues"] == array_identity(value)
                    and observed["nonzero_channels"] == np.count_nonzero(value, axis=1).tolist()
                    and observed["max_cues"] == value.max(axis=1).tolist(), "Per-image cue or exact spike binding failed")
        matrices.append(values)
        offset += n
    require(offset == 560 and names <= inventory.verified.keys(), "Expected 560 exact cue rows and complete backup")
    cues = np.concatenate(matrices)
    focal = {}
    for label, name in ((2, "cup"), (3, "pear")):
        selected = cues[[row["label"] == label and row["noise_level"] == .92 for row in fixture["rows"]]]
        require(len(selected) == 28, "Expected 28 original high-noise focal images")
        focal[name] = dict(images=28, unique_voltage_vectors=len(np.unique(selected[:, 0], axis=0)),
                           nonzero_voltage_vectors=int(np.count_nonzero(np.any(selected[:, 0] > 0., axis=1))),
                           unique_spike_vectors=len(np.unique(selected[:, 1], axis=0)))
    target_free_ready = all(row["unique_voltage_vectors"] > 1 and row["nonzero_voltage_vectors"] > 0
                            for row in focal.values())
    bank = None
    if target_free_ready:
        indices = np.array([row["index"] for row in fixture["rows"]], dtype=np.int32)
        order = np.argsort(indices)
        bank_path = root / "verified_source0_early_cues_01.npz"
        with bank_path.open("xb") as stream:
            np.savez_compressed(stream, ids=indices[order], early_cues=cues[order])
        bank = bind(bank_path)
    return builder.base.json_write(root / "independent_terminal_review_01.json", dict(
        schema="goal43_K4_W0_early_cue_verified_bank_v1", status="verified_target_free_bank",
        ref=job["kernel_slug"], version=1, preregistration=cold,
        terminal_deployment=bind(root / "terminal_deployment_01.json"),
        inventory=bind(inventory_path), runtime=runtime, worker_seconds=report["elapsed_seconds"],
        rows=offset, published_files_rehashed=len(inventory.verified), focal_high_noise=focal,
        canaries=5, target_free_variation_gate=target_free_ready, qualified_cue_bank=bank,
        cue_axis=fixture["feature_axis"], window_overlap_ticks=fixture["overlap_ticks"],
        human_outcomes_opened=False,
        held_outcomes_opened=False, model_promoted=False, native_paths=0, recorded_at=now()))



def verify(preparation, digest, terminal=None):
    ref = builder.base.sealed(preparation, digest)
    prep = read(checked(ref))
    job, = read(checked(prep["jobs"]))["jobs"]
    fixture = read(checked(prep["fixture"]))
    old = read(checked(prep["approved_Goal40_canary"]))
    prior_review.review_archive(fixture, {"exact_bound_references": prep["full_fixture_references"]}, old)
    if terminal is None:
        return dict(status="exact_JPEG_and_W0_spike_scope_verified", rows=len(fixture["rows"]),
                    raw_human_data_read=False, held_human_outcomes_read=False)
    deployment = read(terminal)
    saved = deployment["jobs"][job["job"]]
    require(saved["status"] == "COMPLETE" and saved["version_number"] == 1 and saved["ref"] == job["kernel_slug"],
            "The registered exact v1 must be COMPLETE")
    return review_outputs(ref, job, saved, terminal.parent, fixture, old)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preparation", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--terminal", type=Path)
    args = parser.parse_args()
    print(verify(args.preparation, args.sha256, args.terminal))
