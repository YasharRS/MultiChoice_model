"""Verify the K4 paired composition pilot from saved exact-version raw outputs."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import sys
import time
import zipfile

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from behavioral.pilot.common import THRESHOLDS
from behavioral.research.case_locked_readout import apply_policy
from behavioral.research.class_shared_coupling_input import compare_fixed_parent
from behavioral.research.control_eligibility import preferred_response
from behavioral.research.dual_gpu import native_equal
from behavioral.research.paired_sensory_native_gpu import merge_worker_results, validate_counts
from behavioral.research.paired_sensory_native_input import (
    ANCHOR_READOUT_MEMBER, ANCHOR_READOUT_SHA256, DATA_PHASE, EXACT_ANCHOR_PHASE,
    MASKED_ANCHOR_PHASE, MASKED_ANCHOR_SLOTS, independent_batch_input, metadata_capsule,
)
from behavioral.research.paired_sensory_native_plan import (
    BACKEND, BASELINE_SHA256, CIRCUIT_VARIANT, CURRENT_PHASE, FIXTURE, NATIVE_SEED, STAGE,
    PARENT_PHASE, READOUT, TECHNICAL_BATCHES, check_owntrain_sources, dispatch, load_capsule,
    native_seed_for_job, validate_cached_baseline,
)
from decision.config import WangConfig
from decision.protected_kinetic_validation import load_index
from decision.readout import causal_rates, threshold_readout
from tools.collect_connected_wang_results import verify_rasters
from tools.collect_goal37_temporal_contrast import (
    OUTPUT, arrays, cpu_cuda_gate, endpoint_rows, require, same_arrays,
)
from tools.kaggle_parallel_vision import prepare_job, write_json
from tools.protected_kinetic_api import bind, read, sha
from tools.review_synaptic_precision_readback import verify_receipt as verify_arguments
from tools.verify_paired_parallel_native import concurrent_interval, replay_equal
from tools.verify_private_gpu_submission import verify_pinned_worker
from tools.vision_artifacts import _io_path
from tools.windows_artifact_inventory import WindowsArtifactInventory

BANK_SCHEMA = "verified_goal37_k4_sensory_composition_native_R0_v1"
EXPECTED_IMAGES = 200
EXPECTED_SOURCES = 40
ANCHORS = {
    PARENT_PHASE: ("parent_anchor", "fixed_parent_verification.json"),
    CURRENT_PHASE: ("precision_input_anchor", "current_a1_verification.json"),
    EXACT_ANCHOR_PHASE: ("exact_a1p5_anchor", "exact_a1p5_R0_verification.json"),
}
NUMERICAL_SOURCES = (
    "behavioral/research/paired_sensory_composition.py",
    "behavioral/research/paired_sensory_native_input.py",
    "behavioral/research/paired_sensory_native_plan.py",
    "behavioral/research/paired_sensory_native_gpu.py",
    "behavioral/research/incumbent_precision_input.py",
    "behavioral/research/incumbent_precision_plan.py",
    "behavioral/research/class_shared_coupling_input.py",
    "behavioral/research/class_shared_coupling_plan.py",
    "behavioral/research/control_eligibility.py",
    "behavioral/research/case_parallel_gpu.py",
    "behavioral/research/case_locked_readout.py",
    "behavioral/research/dual_gpu.py",
    "bridge/class_shared_coupling_capsule.py",
    "bridge/schedule.py",
    "decision/protected_kinetic_validation.py",
    "decision/cuda_toolchain.py",
    "decision/readout.py",
    "decision/synaptic_precision.py",
)


def checked(spec):
    path = Path(spec["path"]).resolve(strict=True)
    require(bind(path) == spec, "Registered input changed: " + path.name)
    return path


def verified_source(inv, job):
    bundle = Path(job["bundle_path"]).resolve(strict=True)
    require(sha(bundle) == job["bundle_sha256"], "Source bundle bytes changed")
    cap = Path(job["evidence_origin_manifest"]).resolve(strict=True)
    directory = PurePosixPath(job["evidence_capsule"]["relative_directory"])
    require(not directory.is_absolute() and directory.parts and ".." not in directory.parts,
            "Unsafe evidence-capsule directory")
    source_root = cap.parents[len(directory.parts)]
    member = str(directory / "manifest.json")
    require((source_root / member).resolve() == cap, "Evidence manifest path differs")
    prefix = "wang_code/" + job["bundle_sha256"][:16] + "/"
    with zipfile.ZipFile(bundle) as archive:
        names = archive.namelist()
        data = archive.read("source_manifest.json")
        manifest = json.loads(data)
        require(len(names) == len(set(names)) and set(names) == set(manifest["files"]) | {"source_manifest.json"}
                and all(manifest.get(key) is False for key in (
                    "contains_human_data", "human_outcomes_included", "human_response_targets_included",
                    "contains_vision_weights", "raw_human_records_included",
                )), "Explicit private source safety and inventory required")
        require(manifest["files"][member] == job["evidence_capsule"]["manifest_sha256"]
                == job["evidence_origin_manifest_sha256"]
                and (source_root / "source_manifest.json").read_bytes() == data
                and hashlib.sha256(data).hexdigest() == job["source_manifest_sha256"],
                "Original local source manifest differs")
        require(job["source_publication_policy"] == dict(mode="full_published_immutable_source", receipt=None)
                and prefix + "source_manifest.json" in inv.verified
                and inv.get(prefix + "source_manifest.json").read_bytes() == data,
                "Complete published immutable source required")
        for name, digest in manifest["files"].items():
            path = (source_root / name).resolve()
            member_name = PurePosixPath(name)
            require(path.is_relative_to(source_root) and not member_name.is_absolute()
                    and chr(92) not in name and all(":" not in part and part != ".."
                                                    for part in member_name.parts),
                    "Unsafe registered source member")
            with archive.open(name) as stream:
                require(hashlib.file_digest(stream, "sha256").hexdigest() == digest,
                        "Immutable archive member changed: " + name)
            require(sha(_io_path(path)) == digest and sha(inv.get(prefix + name)) == digest,
                    "Local or published immutable source changed: " + name)
        require(all(sha(ROOT / name) == manifest["files"][name] for name in NUMERICAL_SOURCES),
                "Submitted and replayed numerical source differ")
    return source_root, cap.parent, dict(status="verified", source_files=len(manifest["files"]),
                                        source_manifest_sha256=job["source_manifest_sha256"],
                                        source_bundle_sha256=job["bundle_sha256"])


def frozen_checkpoint(inv, job, run_root):
    weights = inv.value["input_weights"]
    require(weights["backup_complete"] is True and weights["role"] == "frozen_input"
            and weights["generated"] is False and weights["checkpoint_sha256"] == job["expected_checkpoint_sha256"]
            and len(weights["files"]) == 1, "Exact preserved frozen checkpoint required")
    item, = weights["files"]
    path = Path(item["local_path"]).resolve()
    require(path.is_relative_to(run_root / "input_weights") and item["task"] == "4class"
            and item["role"] == "frozen_input" and item["generated"] is False
            and item["backup_status"] == "verified" and item["sha256"] == weights["checkpoint_sha256"]["4class"]
            and _io_path(path).stat().st_size == item["size_bytes"]
            and sha(_io_path(path)) == item["sha256"], "Frozen checkpoint bytes or ownership differ")
    return dict(path=str(path), sha256=item["sha256"])


def check_masked_anchor(inv, job, raw, decoded, evidence, gain, slots, source_root, folder):
    spec = job["exact_a1p5_anchor"]
    raw_path = (source_root / spec["relative_path"]).resolve()
    readout_path = (source_root / ANCHOR_READOUT_MEMBER).resolve()
    require(spec == FIXTURE and raw_path.is_relative_to(source_root)
            and readout_path.is_relative_to(source_root) and sha(raw_path) == spec["sha256"]
            and sha(readout_path) == ANCHOR_READOUT_SHA256, "Masked replay inputs differ from original a1.5 R0")
    reference, original = arrays(raw_path), arrays(readout_path)
    mask = [slot for slot in range(20) if slot not in slots]
    require(tuple(slots) == MASKED_ANCHOR_SLOTS
            and np.array_equal(reference["input_evidence"][slots], evidence[slots])
            and not np.any(evidence[mask]) and np.array_equal(reference["gain_hz"], np.asarray(gain)),
            "Masked anchor changed an original sensory schedule or retained slot")
    require(replay_equal(reference, reference, 4)["passed"], "Original a1.5 raw replay invalid")
    equality = native_equal(dict(reference, pool_counts=reference["pool_counts"][slots]),
                            dict(raw, pool_counts=raw["pool_counts"][slots]))
    rates = causal_rates(reference["pool_counts"], dt_ms=.1, pool_size=240, window_ms=50.)
    rebuilt = apply_policy(rates, reference["time_ms"], READOUT, window_ms=1000.)
    require(set(original) == set(rebuilt) == set(decoded)
            and all(original[name].dtype == value.dtype
                    and np.array_equal(original[name], value, equal_nan=True)
                    for name, value in rebuilt.items()), "Old masked baseline readout is not independently reproducible")
    readout_checks = {name: bool(value.shape == original[name].shape and value.dtype == original[name].dtype
                                and np.array_equal(value[slots], original[name][slots], equal_nan=True))
                      for name, value in decoded.items()}
    require(equality["passed"] and all(readout_checks.values()),
            "Retained spikes, slot-zero rasters or selected decisions changed when masking other circuits")
    proof = dict(status="verified", anchor_sha256=spec["sha256"], checks=equality,
                 anchor_selected_readout_sha256=ANCHOR_READOUT_SHA256, selected_readout_checks=readout_checks,
                 source_ref=spec["ref"], source_version=1, source_batch=spec["batch"],
                 retained_slots=slots, masked_slots=mask, raster_slot=0,
                 technical_anchor_not_a_scored_new_trial=True)
    require(inv.json(folder + "masked_a1p5_R0_verification.json") == proof,
            "Independent retained-slot replay does not match the worker receipt")
    return proof


def verify_batch(inv, job, batch, cfg, capsule, source_root, folder):
    metadata = inv.json(folder + "batch.json")
    require(all(metadata[key] == batch[key] for key in ("index", "items", "setting", "phase")),
            "Batch image, slot or parameter plan differs")
    evidence, gain, slots, physical, schedule, audit = independent_batch_input(capsule, batch, cfg)
    require(metadata["valid_slots"] == slots
            and metadata["padded_slots"] == [slot for slot in range(20) if slot not in slots]
            and metadata["circuit_parameters"] == physical.to_dict()
            and metadata["native_seed"] == cfg.seed
            and metadata["decision_readout_policy"] == READOUT
            and metadata["selected_readout_backend"] == "exact_case_locked_policy_v1"
            and metadata["model_sha256"] == metadata_capsule(capsule, batch).cases[
                batch["setting"]["evidence_case"]]["mapping_sha256"]
            and inv.json(folder + "human_bridge.json") == audit
            and metadata["human_bridge_spec"] == audit["spec"]
            and sha(inv.get(folder + "human_bridge.json")) == metadata["human_bridge_sha256"],
            "Independent sensory schedule or full-model provenance differs")
    receipt = metadata["runtime_argument_receipt"]
    receipt_path = OUTPUT + receipt["relative_path"]
    require(sha(inv.get(receipt_path)) == receipt["sha256"], "Runtime device arguments differ")
    verify_arguments(inv, receipt_path, [physical.to_dict()] * 20, schedule)
    for name, spec in metadata["artifacts"].items():
        inv.bound(folder + name, spec)
    raw = arrays(inv.get(folder + "activity.npz"))
    validate_counts(raw, cfg.n_choices)
    counts, clock = raw["pool_counts"], raw["time_ms"]
    verify_rasters(raw, counts, cfg.n_choices)
    require(np.array_equal(raw["input_evidence"], evidence)
            and np.array_equal(raw["gain_hz"], np.asarray(gain)),
            "Archived evidence or absolute gain differs")
    proof = None
    if batch["phase"] in ANCHORS:
        key, report = ANCHORS[batch["phase"]]
        spec = job[key]
        anchor = (source_root / spec["relative_path"]).resolve()
        require(anchor.is_relative_to(source_root) and spec["version"] == 1 and sha(anchor) == spec["sha256"],
                "Exact historical replay anchor differs")
        proof = dict(status="verified", anchor_sha256=spec["sha256"],
                     source_ref=spec["ref"], source_version=spec["version"], source_batch=spec["batch"],
                     checks=compare_fixed_parent(arrays(anchor), raw, evidence, gain),
                     technical_anchor_not_a_scored_new_trial=True)
        require(inv.json(folder + report) == proof, "Historical actual-input replay proof differs")
    rates = causal_rates(counts, dt_ms=.1, pool_size=240, window_ms=50.)
    selected = apply_policy(rates, clock, READOUT, window_ms=batch["setting"]["window_ms"])
    require(same_arrays(arrays(inv.get(folder + "selected_readout.npz")), selected),
            "Independent selected readout from full raw spikes differs")
    diagnostics = {
        f"h{threshold:g}_{key}": value for threshold in THRESHOLDS
        for key, value in threshold_readout(rates, clock, threshold_hz=threshold, stimulus_on_ms=50.).items()
    }
    require(same_arrays(arrays(inv.get(folder + "readout.npz")), diagnostics),
            "Independent diagnostic readout from full raw spikes differs")
    if batch["phase"] == MASKED_ANCHOR_PHASE:
        proof = check_masked_anchor(inv, job, raw, selected, evidence, gain, slots, source_root, folder)
    return slots, selected, proof, schedule


def check_copied_batch(inv, canonical, replay):
    for name in ("activity.npz", "readout.npz", "selected_readout.npz", "human_bridge.json", "batch.json"):
        require(sha(inv.get(canonical + name)) == sha(inv.get(replay + name)),
                "Canonical batch differs from the original device replay")


def verify_parallel(inv, job, plan, cfg, source_root, report):
    allocation = dispatch(plan)
    execution = inv.json(OUTPUT + "parallel_execution.json")
    result = inv.json(OUTPUT + "result.json")
    require(job["required_GPU_workers"] == 2 and execution["schema"] == BACKEND
            and execution["status"] == result["status"] == "complete"
            and execution["actual_extra_replay_paths_used_as_data"] == 0
            and execution["dispatch"] == allocation == inv.json(OUTPUT + "parallel_dispatch.json")
            and result == report["result"] and result["native_plan_sha256"] == plan["plan_sha256"]
            and result["full_neurons_per_replica"] == 2000 and result["human_rows_used"] is False,
            "Complete exact two-device execution required")
    workers = execution["workers"]
    canonical = merge_worker_results(plan, workers, complete=True)
    require(canonical == result["batches"] and result["trial_count"] == sum(row["n"] for row in canonical),
            "Canonical batch union differs")
    fixture_root = (source_root / job["synaptic_CPU_reference"]["relative_directory"]).resolve()
    require(fixture_root.is_relative_to(source_root), "CPU fixture root escaped source")
    index, task = load_index(fixture_root, cfg.n_choices)
    require(sha(fixture_root / "index.json") == job["CPU_portable_index_sha256"]
            and index["original_report"]["sha256"] == job["synaptic_CPU_reference"]["manifest_sha256"],
            "Original portable CPU fixture ownership differs")
    reference = (fixture_root, index, task, None)
    serial = arrays(inv.get(OUTPUT + "parallel_workers/gpu0/replay_serial/activity.npz"))
    devices, checks, intervals = [], {}, []
    for gpu, worker in enumerate(workers):
        folder = OUTPUT + f"parallel_workers/gpu{gpu}/"
        compiled = inv.json(folder + "compiled.json")
        gate_path = "gpu_validation" if gpu == 0 else f"parallel_workers/gpu{gpu}/gpu_validation"
        require(worker == inv.json(folder + "result.json") and worker["config"] == cfg.to_dict()
                == compiled["config"] and worker["physical_pci"] == compiled["physical_pci"]
                and compiled["visible_devices"] == str(gpu)
                and compiled["gate_path"] == worker["gate_path"] == gate_path,
                "Physical device/compiler identity differs")
        compiler = compiled["compile_check"]
        require(compiler["passed"] is True and compiler["nvcc_cxx17_switches"] == 2
                and compiler["cxx11_switches"] == 0, "Effective C++17 proof required")
        devices.append(worker["physical_pci"])
        cpu_cuda_gate(inv, job, worker, compiled, reference)
        interval = inv.json(folder + "replay_parallel.json")
        require(interval["index"] == allocation["replay_batch_index"], "Concurrent replay batch changed")
        intervals.append(interval)
        parallel = arrays(inv.get(folder + "replay_parallel/activity.npz"))
        replay_equal(serial, parallel, cfg.n_choices)
        checks[str(gpu)] = native_equal(serial, parallel)
    require(all(isinstance(device, str) and device for device in devices) and len(set(devices)) == 2,
            "Distinct physical PCI devices required")
    approval_path = OUTPUT + "parallel_replay_approved.json"
    approval = inv.json(approval_path)
    require(sha(inv.get(approval_path)) == execution["replay_proof_sha256"]
            and approval["status"] == "verified" and approval["checks"] == checks
            and approval["physical_devices"] == devices
            and approval["actual_input_batch"] == allocation["replay_batch_index"]
            and approval["replay_paths_not_counted_as_extra_repetitions"] is True,
            "Concurrent replay approval differs")
    spec = job["baseline_anchor"]
    path = (source_root / spec["relative_path"]).resolve()
    require(path.is_relative_to(source_root) and spec["version"] == 1 and sha(path) == spec["sha256"],
            "Old verified control anchor bytes changed")
    old = arrays(path)
    replay_equal(old, serial, cfg.n_choices)
    old_proof = dict(status="verified", anchor_sha256=spec["sha256"], checks=native_equal(old, serial),
                     source_ref=spec["ref"], source_version=spec["version"], source_batch=spec["batch"],
                     technical_anchor_not_a_scored_new_trial=True)
    require(inv.json(OUTPUT + "parallel_workers/gpu0/baseline_anchor_verification.json") == old_proof,
            "Historical control replay proof differs")
    index = allocation["replay_batch_index"]
    check_copied_batch(inv, OUTPUT + f"batches/batch_{index:04d}/",
                       OUTPUT + f"parallel_workers/gpu{allocation['replay_owner']}/replay_parallel/")
    return result, workers, dict(physical_devices=devices, canonical_batches=len(canonical),
                                 overlap_seconds=concurrent_interval(intervals), replay_checks=checks,
                                 old_anchor=old_proof)


def pair_rows(job, batch, slots, decoded, schedule, comparator):
    for row in endpoint_rows(job, "4class", batch, slots, decoded, NATIVE_SEED):
        reference = comparator[row["index"]]
        physical = reference["physical_native_path"]
        require(batch["archived_baseline_batch"] == physical["batch"] and row["slot"] == physical["slot"]
                and row["repeat"] == reference["repeat"] == 0
                and row["native_seed"] == reference["native_seed"] == NATIVE_SEED
                and all(row[key] == reference[key] for key in ("source_id", "label", "noise_level")),
                "Actual physical stream or matched archived baseline differs")
        row["input_mean_hz"] = np.mean(schedule[500:10500, row["slot"], :], axis=0).tolist()
        row["paired_baseline_native_path"] = physical
        yield row


def write_rows(path, rows):
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
    return bind(path)


def review_job(inv, job, source_root, cap_root, protocol, baseline):
    plan = job["native_plan"]
    allocation = dispatch(plan)
    check_owntrain_sources(protocol, plan["selected_source_ids"])
    require(plan == inv.json(OUTPUT + "native_plan.json")
            and plan["stage"] == STAGE and plan["coverage"]["native_data_paths"] == 100
            and plan["coverage"]["source_counts_by_class"] == {str(label): 5 for label in range(4)}
            and job["new_native_image_paths"] == plan["coverage"]["native_data_paths"]
            and job["exact_a1p5_anchor"] == FIXTURE and job["stimulus_envelope_ms"] == 1050.,
            "Registered exact K4 paired plan differs")
    comparator = validate_cached_baseline(plan, baseline)
    cfg = WangConfig(4, batch_size=20, seed=native_seed_for_job(job), stim_on_ms=50., stim_off_ms=1050.)
    capsule = load_capsule(cap_root, job["evidence_capsule"]["manifest_sha256"],
                           "4class", job["expected_checkpoint_sha256"]["4class"])
    report = inv.json(OUTPUT + "report.json")
    require(report["status"] == "complete" and report["worker_exit_code"] == 0
            and report["config"] == cfg.to_dict() and report["native_execution"] == BACKEND
            and report["circuit_variant"] == CIRCUIT_VARIANT
            and all(report[key] is False for key in (
                "cpu_fallback", "human_fitting", "human_data_uploaded", "snn_training",
                "recurrent_fitting", "coupling_fitting",
            ))
            and report["job"] == inv.json("remote_job_manifest.json")
            == {key: value for key, value in job.items() if key != "notebook_sha256"},
            "Completed published worker job differs")
    names = {name[len(OUTPUT):] for name in inv.files if name.startswith(OUTPUT)
             and PurePosixPath(name).name != "report.json"}
    require(set(report["artifacts"]) == names, "Published worker artifact inventory incomplete")
    for relative, spec in report["artifacts"].items():
        inv.bound(OUTPUT + relative, spec)
    result, workers, parallel = verify_parallel(inv, job, plan, cfg, source_root, report)
    execution = inv.json(OUTPUT + "parallel_execution.json")
    nominal, anchors, rows = {}, {}, []
    for record in result["batches"]:
        batch = plan["batches"][record["index"]]
        folder = OUTPUT + f"batches/batch_{batch['index']:04d}/"
        slots, decoded, proof, schedule = verify_batch(inv, job, batch, cfg, capsule, source_root, folder)
        phase = batch["phase"]
        if phase in ANCHORS or phase == MASKED_ANCHOR_PHASE:
            require(phase not in anchors and proof is not None, "One canonical copy of each anchor required")
            anchors[phase] = proof
        if phase == DATA_PHASE:
            rows.extend(pair_rows(job, batch, slots, decoded, schedule, comparator))
        if batch["index"] in (4, 5):
            gpu = batch["index"] - 4
            require(len(slots) == 20 and phase == ("background_control", "rotating_control")[gpu],
                    "Exact candidate nominal control geometry required")
            values = (dict(background_crossings=int(np.count_nonzero(~decoded["timeout"]))) if gpu == 0
                      else dict(preferred=preferred_response(batch["items"], decoded["choice"], 4)))
            worker_root = OUTPUT + f"parallel_workers/gpu{gpu}/"
            require(values == inv.json(worker_root + "nominal_a1p5_gate.json")
                    and record["nominal_precheck_reused"] is True,
                    "Nominal control decision differs from independent raw replay")
            check_copied_batch(inv, folder, worker_root + "nominal_a1p5_control/")
            nominal.update(values)
    require(set(anchors) == {*ANCHORS, MASKED_ANCHOR_PHASE}
            and set(nominal) == {"background_crossings", "preferred"},
            "All actual historical anchors and both nominal controls required")
    for index_key, replay in (("exact_a1p5_anchor_index", "replay_exact_a1p5_R0"),
                              ("masked_a1p5_anchor_index", "replay_masked_a1p5_R0")):
        index = allocation[index_key]
        batch = plan["batches"][index]
        check_copied_batch(inv, OUTPUT + f"batches/batch_{index:04d}/",
                           OUTPUT + f"parallel_workers/gpu{index % 2}/{replay}/")
        for gpu in (0, 1):
            root = OUTPUT + f"parallel_workers/gpu{gpu}/{replay}"
            require(inv.json(root + ".json")["index"] == index,
                    "Exact or masked a1.5 historical replay missing on a physical device")
            if batch["phase"] == MASKED_ANCHOR_PHASE:
                path = root + "/masked_a1p5_R0_verification.json"
                require(execution["masked_replay_proof_sha256"][str(gpu)] == sha(inv.get(path)),
                        "Two-device execution did not bind this masked historical replay")
            _, _, proof, _ = verify_batch(inv, job, batch, cfg, capsule, source_root, root + "/")
            require(proof == anchors[batch["phase"]], "Exact or masked a1.5 replay differs across devices")
    eligible = nominal["background_crossings"] <= 1 and nominal["preferred"]["eligible"]
    require(all(worker["nominal_controls"] == nominal and worker["scientific_nominal_ineligible"] is not eligible
                for worker in workers)
            and result["scientific_nominal_ineligible"] is not eligible
            and report["scientific_status"] == ("native_paths_complete" if eligible else "native_control_infeasible"),
            "Nominal scientific status differs")
    require(result["actual_native_image_paths"] == len(rows)
            and [row["index"] for row in sorted(rows, key=lambda row: row["index"])]
            == (sorted(comparator) if eligible else [])
            and len(result["batches"]) == (len(plan["batches"]) if eligible else TECHNICAL_BATCHES),
            "Technical replays or incomplete image paths cannot enter scientific coverage")
    return rows, comparator, eligible, dict(nominal=nominal, anchors=anchors, parallel=parallel)


def collect(jobs_path, state_path, output, server_path=None):
    started, cpu = time.monotonic(), time.process_time()
    jobs_path, state_path, output = (Path(path).resolve() for path in (jobs_path, state_path, output))
    require(not output.exists(), "Preserve all existing collection receipts")
    manifest, deployment = read(jobs_path), read(state_path)
    design_path = checked(manifest["native_measurement_design"])
    design = read(design_path)
    protocol = checked(design["protocol"])
    registration = checked(design["registration"])
    jobs = manifest["jobs"]
    names = {job["job"] for job in jobs}
    require(len(jobs) == len(names) == 2 and names == set(design["jobs"]) == set(deployment["jobs"])
            and manifest["stage"] == design["stage"] == STAGE
            and manifest["registration_sha256"] == design["registration"]["sha256"]
            and {(job["account"], job["profile"]) for job in jobs}
            == {("ibrainbytes", "ibrainbytes"), ("yasharrshahir", "personal")}
            and manifest["run_id"] == design["run_id"] == deployment["run_id"], "Exact registered run differs")
    server_path = Path(server_path or state_path.parent / "server_submission_validation_01.json").resolve()
    server = read(server_path)
    proofs = {record["ref"]: record for record in server["jobs"]}
    require(server["status"] == "verified" and server["jobs_manifest_sha256"] == sha(jobs_path)
            and len(proofs) == len(server["jobs"]) == len(jobs)
            and set(proofs) == {job["kernel_slug"] for job in jobs}, "Exact official private notebook proof required")
    reviewed, rows_by_job, all_baseline, all_sources = [], {}, {}, set()
    for job in jobs:
        name = job["job"]
        saved, proof = deployment["jobs"][name], proofs[job["kernel_slug"]]
        fingerprint = prepare_job(job)[2]
        source = job["bundle_input"]
        source_proof = saved["preflight"]["datasets"][source["ref"].split("/")[-1]]
        require(job["tasks"] == ["4class"] and job["n_choices"] == 4 and job["run_id"] == manifest["run_id"]
                and job["stage"] == STAGE and job["registration_sha256"] == manifest["registration_sha256"]
                and job["native_execution"] == BACKEND and job["expected_version_number"] == 1
                and saved["status"] == "COMPLETE" and saved["ref"] == job["kernel_slug"]
                and saved["version_number"] == proof["version"] == 1
                and proof["is_private"] is True and proof["enable_gpu"] is True
                and proof["requested_machine"] == "NvidiaTeslaT4"
                and proof["source_fingerprint"] == saved["source_fingerprint"] == fingerprint
                and source["is_private"] is True and source["version"] == 1
                and source["sha256"] == job["bundle_sha256"] and source["ref"].split("/")[0] == job["account"]
                and saved["preflight"]["ok"] is True and source_proof["is_private"] is True
                and source_proof["version"] == 1 and source_proof["access"] == "ok"
                and job["raw_human_records_included"] is False and job["human_data_uploaded"] is False
                and job["snn_training"] is False and job["recurrent_fitting"] is False,
                "Original official exact-version submission differs")
        registered = design["jobs"][name]
        plan = job["native_plan"]
        require(registered["native_plan_sha256"] == plan["plan_sha256"]
                and registered["selected_source_ids"] == plan["selected_source_ids"]
                and registered["cached_baseline_endpoints"]["sha256"] == BASELINE_SHA256,
                "Prospective pilot plan or cached comparator binding differs")
        baseline = checked(registered["cached_baseline_endpoints"])
        inv = WindowsArtifactInventory(state_path.parent / "artifact_inventory" / f"{name}.json",
                                       job, saved, state_path.parent)
        require(inv.value["backup_complete"] is True and inv.value["session_status"] == "COMPLETE"
                and not inv.value.get("listing_stale") and not inv.unavailable and bool(inv.files),
                "Complete fresh published exact-version artifact inventory required")
        weights = frozen_checkpoint(inv, job, state_path.parent)
        runtime = verify_pinned_worker(job, proof, inv)
        source_root, cap_root, receipt = verified_source(inv, job)
        rows, comparator, eligible, technical = review_job(inv, job, source_root, cap_root, protocol, baseline)
        require(not (all_sources & set(plan["selected_source_ids"]))
                and not (set(all_baseline) & set(comparator)), "Pilot shards duplicate selected sources")
        all_sources.update(plan["selected_source_ids"])
        all_baseline.update(comparator)
        rows_by_job[name] = (rows, comparator)
        reviewed.append(dict(job=name, status="verified", inventory=bind(inv.path), frozen_checkpoint=weights,
                             cached_baseline=registered["cached_baseline_endpoints"], pinned_runtime=runtime,
                             source_receipt=receipt, readout_eligible=eligible,
                             native_paths=len(rows), published_files=len(inv.files), **technical))
    labels = Counter({label: 0 for label in range(4)})
    labels.update(row["label"] for row in all_baseline.values())
    require(len(all_sources) == EXPECTED_SOURCES and len(all_baseline) == EXPECTED_IMAGES
            and labels == Counter({label: 50 for label in range(4)}), "Full balanced 200-image pilot required")
    decisions = {item["readout_eligible"] for item in reviewed}
    eligible = decisions == {True}
    native_paths = sum(len(rows) for rows, _ in rows_by_job.values())
    require(native_paths == 100 * sum(item["readout_eligible"] for item in reviewed),
            "Native shard coverage differs from its verified nominal gate")
    output.mkdir(parents=True, exist_ok=False)
    candidates = []
    for item in reviewed:
        name = item["job"]
        rows, comparator = rows_by_job[name]
        shard_eligible = item["readout_eligible"]
        candidate_file, baseline_file = None, None
        if shard_eligible:
            candidate_file = write_rows(output / f"{name}_endpoints.jsonl", sorted(rows, key=lambda row: row["index"]))
            baseline_file = write_rows(output / f"{name}_baseline_endpoints.jsonl",
                                       [comparator[index] for index in sorted(comparator)])
        candidates.append(dict(job=name, task="4class", context="source_0", readout_eligible=shard_eligible,
                               endpoint=candidate_file, baseline_endpoint=baseline_file,
                               native_paths=len(rows), cached_baseline=item["cached_baseline"],
                               cached_baseline_paths=len(comparator), image_indices=sorted(comparator),
                               native_repeats_per_image=int(shard_eligible), full_presented_stimulus_coverage=False,
                               final_R10_confirmation=False))
    result = dict(schema=BANK_SCHEMA, status="verified",
                  scientific_status="native_paths_complete" if eligible else "native_control_infeasible",
                  jobs_manifest=bind(jobs_path), terminal_state=bind(state_path), design=bind(design_path),
                  official_submission=bind(server_path), protocol=bind(protocol), collector=bind(__file__),
                  registration=bind(registration),
                  jobs=reviewed, candidates=candidates, native_data_paths=native_paths,
                  paired_baseline_paths=native_paths, scoreable_native_paths=native_paths if eligible else 0,
                  pilot_scope_images=EXPECTED_IMAGES,
                  held_human_outcomes_read=False, new_human_fits=0, human_fit_accepted=False, goal_complete=False,
                  actual_process_seconds=time.process_time() - cpu, wall_seconds=time.monotonic() - started)
    write_json(output / "comparison.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("jobs", "state", "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--server", type=Path)
    args = parser.parse_args()
    result = collect(args.jobs, args.state, args.output, args.server)
    print(json.dumps({key: result[key] for key in ("status", "scientific_status", "native_data_paths")}))


if __name__ == "__main__":
    main()
