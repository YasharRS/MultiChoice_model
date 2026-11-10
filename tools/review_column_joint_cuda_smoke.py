"""Audit the exact Wang C++17 smoke before any candidate wave can advance."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shlex
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from behavioral.research.column_joint_cuda_smoke import (
    decision_arrays, reference_input, schedule_sha256,
)
from behavioral.research.dual_gpu import native_equal
from decision.config import WangConfig
from decision.cuda_toolchain import inspect_generated_makefile
from decision.validation import compare_snapshots
from tools.collect_class_column_native import complete_inventory
from tools.kaggle_parallel_vision import prepare_job, write_json
from tools.protected_kinetic_api import bind, read, sha
from tools.review_synaptic_precision_readback import verify_receipt
from tools.verify_private_gpu_submission import verify_pinned_worker
from tools.vision_artifacts import _io_path
from tools.windows_artifact_inventory import WindowsArtifactInventory

PREFIX = "human_outputs/"


def require(value, reason):
    if not value:
        raise ValueError(reason)


def arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def verify_server_proof(path, jobs_path, job, saved):
    audit = read(path)
    record, = audit["jobs"]
    require(audit["schema"] == "official_private_GPU_exact_submission_review_v1"
            and audit["status"] == "verified"
            and audit["jobs_manifest_sha256"] == sha(jobs_path)
            and record["ref"] == job["kernel_slug"] == saved["ref"]
            and record["version"] == saved["version_number"] == 1
            and record["is_private"] is True and record["enable_gpu"] is True
            and record["requested_machine"] == "NvidiaTeslaT4"
            and record["source_fingerprint"] == saved["source_fingerprint"],
            "Exact private smoke server audit differs")
    return bind(path)


def matching_arrays(left, right):
    return left.keys() == right.keys() and all(
        np.array_equal(left[name], right[name], equal_nan=True) for name in left
    )


def source_proof(inv, job, deployment):
    require(sha(job["bundle_path"]) == job["bundle_sha256"], "Local source bundle changed")
    _, _, fingerprint = prepare_job(job)
    require(fingerprint == deployment["source_fingerprint"], "Submitted notebook fingerprint differs")
    embedded = {name: value for name, value in job.items() if name != "notebook_sha256"}
    require(inv.json("remote_job_manifest.json") == embedded, "Remote job metadata differs")
    prefix = "wang_code/" + job["bundle_sha256"][:16] + "/"
    with zipfile.ZipFile(job["bundle_path"]) as archive:
        raw = archive.read("source_manifest.json")
        source = json.loads(raw)
        require(hashlib.sha256(raw).hexdigest() == job["source_manifest_sha256"],
                "Local source manifest changed")
        require(sha(inv.get(prefix + "source_manifest.json")) == job["source_manifest_sha256"],
                "Worker source manifest changed")
        require(all(source.get(key) is False for key in (
            "contains_human_data", "human_outcomes_included", "human_response_targets_included",
            "contains_vision_weights", "raw_human_records_included", "Ax_points_included",
        )), "The smoke data scope differs")
        require(set(archive.namelist()) == set(source["files"]) | {"source_manifest.json"},
                "Source inventory contains undeclared members")
        for name, digest in source["files"].items():
            require(hashlib.sha256(archive.read(name)).hexdigest() == digest
                    and sha(inv.get(prefix + name)) == digest, "Worker source differs: " + name)
    return prefix, source["files"]


def compiler_proof(path, setup):
    check = inspect_generated_makefile(path)
    flags = next(line for line in path.read_text(encoding="utf-8").splitlines()
                 if line.startswith("NVCCFLAGS =")).partition("=")[2]
    switches = shlex.split(flags)
    host_switch = switches.index("-Xcompiler")
    require(switches.count("-Xcompiler") == 1, "Expected one host compiler flag group")
    host = shlex.split(switches.pop(host_switch + 1))
    standards = lambda items: [flag for flag in items if re.match(r"^--?std(?:=|$)", flag)]
    require(standards(switches) == standards(host) == ["-std=c++17"],
            "CUDA and host compiler flags must independently specify C++17")
    require(setup["brian2_version"] == "2.10.1" and setup["brian2cuda_version"] == "1.0b1"
            and standards(setup["host_compile_args_gcc"]) == ["-std=c++17"]
            and not standards(setup["extra_compile_args_nvcc"])
            and not standards(shlex.split(setup["nvcc_prepend_flags"]))
            and not standards(shlex.split(setup["nvcc_append_flags"])),
            "Pinned compiler setup disagrees with the repaired Makefile")
    return check


def check_cpu_gate(inv, prefix, job):
    root = prefix + job["synaptic_CPU_reference"]["relative_directory"] + "/"
    index_name = root + "index.json"
    index = inv.json(index_name)
    gate = inv.json(PREFIX + "gpu_validation/report.json")
    require(gate["passed"] is True and gate["full_neurons_per_replica"] == 2000
            and gate["batch_size"] == 2 and gate["actual_argument_readback_required"] is True
            and gate["source_hashes"] == index["source_hashes"]
            and gate["portable_index_sha256"] == sha(inv.get(index_name)),
            "Saved protected CPU/CUDA gate failed or changed")
    original = index["original_report"]
    require(sha(inv.get(root + original["relative_path"])) == original["sha256"]
            and gate["CPU_reference_sha256"] == original["sha256"],
            "Original protected CPU report changed")
    task = index["tasks"]["3"]
    fixture = task["fixture"]
    input_path = inv.get(root + fixture["relative_path"])
    require(sha(input_path) == fixture["sha256"], "Original CPU inputs changed")
    rates = arrays(input_path)["rates"]
    require(gate["cases"].keys() == task["cases"].keys(), "Protected CPU case coverage differs")
    reports = {}
    for name, case in task["cases"].items():
        snapshot = case["snapshot"]
        expected = inv.get(root + snapshot["relative_path"])
        require(sha(expected) == snapshot["sha256"], "Original CPU snapshot changed")
        actual = inv.get(PREFIX + "gpu_validation/" + name + ".npz")
        check = compare_snapshots(arrays(expected), arrays(actual))
        require(check["passed"] and gate["cases"][name] == check, "CPU/CUDA parity failed for " + name)
        receipt = PREFIX + "gpu_validation/" + name + "_arguments.json"
        reports[name] = dict(comparison=check, arguments=verify_receipt(inv, receipt, case["parameters"], rates))
    flags = compiler_proof(inv.get(PREFIX + "gate_makefile.txt"), gate["compiler_setup"])
    return dict(passed=True, cases=reports, makefile=flags, report_sha256=sha(
        inv.get(PREFIX + "gpu_validation/report.json")))


def check_anchors(inv, prefix, job):
    config = WangConfig(**job["smoke_config"])
    # The inventory renames stored local files. Rebuild from exact individually
    # checked archive bytes and the frozen window used by each original batch.
    references = {}
    reported = inv.json(PREFIX + "smoke_replays.json")
    for reference in job["smoke_references"]:
        name = reference["id"]
        path = inv.get(prefix + reference["relative_path"])
        check_reference = dict(reference, relative_path=path.name)
        expected, parameters, rates = reference_input(path.parent, check_reference, config)
        require(schedule_sha256(rates) == reference["schedule_sha256"], "Stored anchor schedule changed")
        activity = inv.get(PREFIX + name + "_activity.npz")
        actual = arrays(activity)
        spikes = native_equal(expected, actual)
        require(spikes["passed"]
                and np.array_equal(actual["input_evidence"], expected["input_evidence"])
                and np.array_equal(actual["gain_hz"], expected["gain_hz"]), "Stored anchor spike/input replay failed")
        decisions = inv.get(PREFIX + name + "_decisions.npz")
        reconstructed = decision_arrays(actual["pool_counts"], actual["time_ms"], job, reference)
        prior = decision_arrays(expected["pool_counts"], expected["time_ms"], job, reference)
        require(matching_arrays(reconstructed, prior) and matching_arrays(reconstructed, arrays(decisions)),
                "Locked decisions failed to reproduce for " + name)
        arguments = PREFIX + name + "_arguments.json"
        require(reported[name] == dict(
            passed=True, spikes=spikes, locked_readout_equal=True, reference_sha256=reference["sha256"],
            schedule_sha256=reference["schedule_sha256"], activity_sha256=sha(activity),
            argument_receipt_sha256=sha(inv.get(arguments)), selected_readout_sha256=sha(decisions),
        ), "Producer replay proof differs")
        transport = verify_receipt(inv, arguments, [parameters.to_dict()] * config.batch_size, rates)
        references[name] = dict(spikes=spikes, locked_readout_equal=True, arguments=transport,
                                original_ref=reference["ref"], original_version=reference["version"],
                                original_batch=reference["batch"], source_sha256=reference["sha256"])
    require(set(references) == set(reported) == {"baseline", "parent"}, "Both technical anchors are required")
    return references


def diagnostic(inv):
    if PREFIX + "compiled.json" in inv.verified:
        stage = "saved_reference_replay"
    elif PREFIX + "gpu_validation/report.json" in inv.verified:
        stage = "protected_parity_or_full_compile"
    elif PREFIX + "gate.log" in inv.verified:
        stage = "protected_cpu_cuda_gate"
    elif PREFIX + "gpu_preflight.json" in inv.verified:
        stage = "worker_setup_before_protected_gate"
    else:
        stage = "setup_or_dependency_install"
    logs = [(name, inv.get(name)) for name in (PREFIX + "gate.log", "dependency_install.log")
            if name in inv.verified]
    for name in ("log_backup", "live_log_backup"):
        info = inv.value.get(name) or {}
        if not info.get("local_path"):
            continue
        path = Path(info["local_path"]).resolve()
        require(path.is_relative_to(Path(inv.value["local_directory"]).resolve()),
                "Kernel log escaped its exact-version backup directory")
        source = _io_path(path)
        require(source.stat().st_size == info.get("bytes") and sha(source) == info.get("sha256"),
                "Preserved kernel log size or digest differs")
        logs.append((name, source))
    errors = []
    for name, path in logs:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        for line in lines:
            if re.search(r"fatal error:|error:|RuntimeError:|Error:|requires at least", line, re.IGNORECASE):
                line = re.sub(r"https?://\S+|KGAT_[A-Za-z0-9]+", "[redacted]", line.strip())
                errors.append(dict(artifact=name, line=line[:350]))
                if len(errors) >= 5:
                    return dict(stage=stage, first_preserved_errors=errors)
    return dict(stage=stage, first_preserved_errors=errors)


def review(jobs_path, state_path, output):
    jobs_path, state_path, output = (Path(path).resolve() for path in (jobs_path, state_path, output))
    if output.exists():
        raise FileExistsError("Keep each technical review immutable")
    manifest, deployment = read(jobs_path), read(state_path)
    require(manifest["run_id"] == deployment["run_id"] and len(manifest["jobs"]) == 1,
            "The exact one-account smoke is required")
    job = manifest["jobs"][0]
    saved = deployment["jobs"][job["job"]]
    require(job["account"] == job["profile"] == "yasharrs"
            and job["stage"] == "column_joint_cuda_reference_smoke" and job["new_native_image_paths"] == 0
            and saved["ref"] == job["kernel_slug"] and saved["version_number"] == 1
            and saved["status"] in ("COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED"), "Exact terminal smoke v1 required")
    work = state_path.parent
    result = dict(
        schema="independent_Wang_CXX17_smoke_review_v1", reviewed_at=datetime.now(timezone.utc).isoformat(),
        ref=job["kernel_slug"], version=1, kaggle_status=saved["status"], jobs=bind(jobs_path),
        deployment=bind(state_path), rollout_eligible=False, new_candidate_measurements=0, Ax_observations=0,
    )
    inv = None
    try:
        result["server"] = verify_server_proof(
            work / "server_submission_validation_01.json", jobs_path, job, saved,
        )
        inventory = work / "artifact_inventory" / (job["job"] + ".json")
        inv = WindowsArtifactInventory(inventory, job, saved, work)
        result["artifact_inventory"] = bind(inventory)
        result["artifact_files_verified"] = len(inv.verified)
        require(inv.value.get("backup_complete") is True and inv.value.get("listing_stale") is not True
                and inv.value.get("session_status") == saved["status"] and not inv.unavailable,
                "Finish exact-version artifact backup before terminal review")
        if saved["status"] != "COMPLETE":
            result.update(status="technical_failure_preserved", diagnostics=diagnostic(inv))
        else:
            complete_inventory(inv)
            runtime = verify_pinned_worker(job, read(result["server"]["path"])["jobs"][0], inv)
            if runtime is not None:
                result["pinned_worker_environment"] = runtime
            prefix, source_files = source_proof(inv, job, saved)
            result["verified_source_files"] = len(source_files)
            gate = check_cpu_gate(inv, prefix, job)
            result["protected_cpu_cuda_gate"] = gate
            compiled = inv.json(PREFIX + "compiled.json")
            flags = compiler_proof(inv.get(PREFIX + "native_makefile.txt"), compiled["compiler_setup"])
            require(flags == compiled["compile_check"] and compiled["gate_report_sha256"] == gate["report_sha256"]
                    and compiled["config"] == WangConfig(**job["smoke_config"]).to_dict()
                    and re.fullmatch(r"[0-9a-fA-F]{4,8}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]", compiled["physical_pci"]),
                    "Full CUDA compile, clock, and actual physical device proof required")
            result["native_compile"] = flags
            result["anchors"] = check_anchors(inv, prefix, job)
            worker = inv.json(PREFIX + "result.json")
            require(worker["schema"] == "column_joint_cuda_reference_smoke_result_v1"
                    and worker["status"] == "complete" and worker["full_wang_compile_passed"] is True
                    and worker["protected_cpu_cuda_gate_passed"] is True
                    and worker["physical_pci"] == compiled["physical_pci"]
                    and worker["replays"] == inv.json(PREFIX + "smoke_replays.json")
                    and worker["native_candidate_batches"] == worker["Ax_observations"] == 0
                    and worker["human_fit_accepted"] is False, "Worker's final technical status is inconsistent")
            result.update(status="technical_smoke_verified", rollout_eligible=True)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, AssertionError) as exc:
        result.update(status="proof_incomplete_rollout_blocked", error=type(exc).__name__ + ": " + str(exc))
        if inv is not None:
            result["diagnostics"] = diagnostic(inv)
    write_json(output, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("jobs", "state", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = review(args.jobs, args.state, args.output)
    print(json.dumps({key: result.get(key) for key in (
        "ref", "kaggle_status", "status", "rollout_eligible", "error", "diagnostics",
    )}))
    raise SystemExit(0 if result["rollout_eligible"] else 2)
