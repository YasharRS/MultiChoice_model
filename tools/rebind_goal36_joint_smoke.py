"""Issue a fresh offline joint proof after the exact technical smoke changes."""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.column_joint_source import verify_notebook_job
from tools.continue_goal36_after_smoke import checked, compiler_bytes, read
from tools.kaggle_parallel_vision import prepare_job
from tools.run_goal36_reserved_joint import COMPILER_FILES, binding, require, rows_by

MATCHED_RUN = "column-joint-matched-20261110t134231z"
JOINT_RUN = "column-joint-20261110t125616z"
SMOKE_WORKER = "behavioral/research/column_joint_cuda_smoke.py"
JOINT_WORKER = "behavioral/research/column_joint_gpu.py"


def compiler_map(job):
    return dict(zip(COMPILER_FILES, compiler_bytes(job), strict=True))


def worker_helpers(source):
    return [ast.dump(node) for node in ast.parse(source).body
            if isinstance(node, ast.FunctionDef) and node.name in {"physical_device", "validate_counts"}]


def smoke_delta(previous, current):
    with zipfile.ZipFile(previous["bundle_path"]) as old, zipfile.ZipFile(current["bundle_path"]) as new:
        a, b = (json.loads(archive.read("source_manifest.json")) for archive in (old, new))
        old_files, new_files = a.pop("files"), b.pop("files")
        require(a == b and set(old_files) == set(new_files), "Smoke source inventory changed beyond the repair")
        changes = {name: new_files[name] for name in new_files if new_files[name] != old_files[name]}
        require(set(changes) == {SMOKE_WORKER}, "Unexpected smoke source change")
        line = b'tempfile.TemporaryDirectory(prefix="wang-cxx17-smoke-", dir="/kaggle/temp")'
        source = old.read(SMOKE_WORKER)
        require(source.count(line) == 1 and source.replace(line, line.replace(b', dir="/kaggle/temp"', b''))
                == new.read(SMOKE_WORKER), "The smoke-specific code change must only fix scratch creation")
        helpers = worker_helpers(new.read(JOINT_WORKER))
        require(len(helpers) == 2 and old.read(JOINT_WORKER) == new.read(JOINT_WORKER),
                "The smoke's frozen joint worker changed")
        return changes, helpers


def untouched_state(path, manifest):
    saved = read(path)
    jobs = rows_by(manifest["jobs"], "job")
    require(saved["run_id"] == manifest["run_id"] and set(saved["jobs"]) == set(jobs)
            and all(row["status"] == "PREPARED_NOT_SUBMITTED" and row["version_number"] is None
                    and row["ref"] == jobs[name]["kernel_slug"] for name, row in saved["jobs"].items())
            and all(not (path.parent / name).exists() for name in ("submission_intents", "private_sources",
                    "source_uploads", "source_upload_controller.json", "server_submission_validation_01.json")),
            "The retained or replacement lane already has a local upload or submission attempt")


def rebind(prior_path, smoke_work, matched_prep, matched_audit, output):
    prior = read(prior_path)
    original = read(checked(prior["original_execution"]))
    joint_path = checked(prior["jobs_manifest"])
    joint = read(joint_path)
    joint_state = Path(prior["state"]).resolve()
    prior_audit = checked(prior["independent_preflight"])
    proof = read(prior_audit)
    require(prior["schema"] == "goal36_offline_joint_execution_v1" and prior["run_id"] == joint["run_id"] == JOINT_RUN
            and proof["schema"] == "goal36_offline_joint_preflight_audit_v1"
            and proof["status"] == "prepared_for_later_gate_review" and not proof["executable_spec_failures"]
            and proof["new_jobs"] == prior["jobs_manifest"] and proof["deployment"] == binding(joint_state)
            and proof["smoke_jobs"] == original["smoke"]["jobs"]
            and proof["smoke_server_audit"] == original["smoke"]["server_submission"]
            and proof["matched_preparation"] == original["matched"]["preparation"]
            and proof["new_submissions"] == proof["new_uploads"] == proof["scores_created"] == 0
            and proof["human_outcome_files_read"] is proof["held_human_outcomes_read"] is False
            and proof["exact_reserved_requests"] == 12 and proof["planned_native_r1_paths"] == 2100,
            "The prior independent proof is unrelated to the untouched reserved wave")
    untouched_state(joint_state, joint)
    require(not (joint_state.parent / "joint_controller.json").exists(), "Reconcile any joint controller first")
    checked(proof["source"])
    checked(proof["input_preflight"])
    checked(proof["design"])
    old_smoke, = read(checked(proof["smoke_jobs"]))["jobs"]
    checked(proof["smoke_server_audit"])
    old_smoke_review = Path(original["smoke"]["finite_controller"]).parent / "independent_smoke_review_01.json"
    failure = read(old_smoke_review)
    require(failure["status"] == "technical_failure_preserved" and failure["rollout_eligible"] is False
            and failure["jobs"] == proof["smoke_jobs"] and failure["server"] == proof["smoke_server_audit"]
            and failure["kaggle_status"] == "ERROR" and failure["ref"] == old_smoke["kernel_slug"],
            "Exact preserved prior technical failure required")
    checked(failure["deployment"])
    checked(failure["artifact_inventory"])
    smoke_prep = read(smoke_work / "preparation.json")
    smoke_jobs = checked(smoke_prep["jobs_manifest"])
    smoke_server = smoke_work / "server_submission_validation_01.json"
    smoke_manifest = read(smoke_jobs)
    new_smoke, = smoke_manifest["jobs"]
    _, _, fingerprint = prepare_job(new_smoke)
    verify_notebook_job(Path(new_smoke["directory"]) / "compile_reference.ipynb", new_smoke)
    server = read(smoke_server)
    official, = server["jobs"]
    stamp = smoke_work.name.removeprefix("column-cxx17-smoke-")
    require(re.fullmatch(r"\d{8}t\d{6}z", stamp) and smoke_work.name == smoke_manifest["run_id"] == smoke_prep["run_id"]
            and Path(smoke_prep["state"]).resolve() == smoke_work / "deployment.json"
            and smoke_prep["source_bundle"] == binding(Path(new_smoke["bundle_path"]))
            and new_smoke["expected_version_number"] == official["version"] == 1
            and new_smoke["kernel_slug"] == official["ref"] == "yasharrs/wang-cxx17-smoke-" + stamp
            and server["schema"] == "official_private_GPU_exact_submission_review_v1" and server["status"] == "verified"
            and server["jobs_manifest_sha256"] == binding(smoke_jobs)["sha256"]
            and official["is_private"] is official["enable_gpu"] is True and official["runtime_CUDA_verified"] is False
            and official["requested_machine"] == "NvidiaTeslaT4" and official["source_fingerprint"] == fingerprint
            and all(new_smoke[key] == old_smoke[key] for key in ("smoke_config", "smoke_references", "decision_readout",
                        "synaptic_CPU_reference", "required_GPU_workers", "native_anchor_paths", "new_native_image_paths")),
            "Exact official private smoke submission and unchanged science fixture required")
    compilers = compiler_map(new_smoke)
    require(compilers == compiler_map(old_smoke) == proof["smoke_compiler_hashes"], "Compiler repair differs")
    changes, smoke_helpers = smoke_delta(old_smoke, new_smoke)

    old_matched = read(checked(original["matched"]["manifest"]))
    old_matched_state = Path(read(checked(proof["matched_preparation"]))["state"]).resolve()
    archived_matched = read(checked(original["matched"]["independent_preflight"]))
    untouched_state(old_matched_state, old_matched)
    old_controller = old_matched_state.parent / "goal36_continuation.json"
    controller = read(old_controller)
    require(archived_matched["state"] == binding(old_matched_state)
            and controller["registration_sha256"] == prior["original_execution"]["sha256"]
            and controller["status"] == "smoke_review_blocks_rollout", "Prior matched controller must be terminal before submit")
    prep, audit = read(matched_prep), read(matched_audit)
    checked(audit["source"])
    matched = read(checked(prep["jobs_manifest"]))
    matched_state = Path(prep["state"]).resolve()
    untouched_state(matched_state, matched)
    require(matched["run_id"] == MATCHED_RUN and prep["status"] == "prepared_not_submitted"
            and audit["status"] == "offline_contract_verified" and audit["state"] == binding(matched_state)
            and audit["manifest"] == prep["jobs_manifest"] and audit["preparation"] == binding(matched_prep)
            and audit["new_uploads"] == audit["new_submissions"] == 0,
            "Fresh independent matched preparation is required")
    prior_lanes = rows_by(old_matched["jobs"], "account")
    lane_keys = ("tasks", "profile", "operation", "column_joint_requests", "native_plan", "column_joint_spec",
                 "decision_readout", "baseline_anchor", "parent_anchor", "evidence_capsule", "expected_checkpoint_sha256")
    for job in matched["jobs"]:
        before = prior_lanes[job["account"]]
        require(all(job[name] == before[name] for name in lane_keys)
                and len(job["column_joint_requests"]) == 2 and compiler_map(job) == compilers
                and all(row["trial_index"] is None and row["eligible_for_Ax_tell"] is False
                        for row in job["column_joint_requests"]), "Matched physical inputs or controls changed")
        verify_notebook_job(Path(job["directory"]) / "native_images.ipynb", job)
    require(len(matched["jobs"]) == len(prior_lanes) == 2, "Two exact matched lanes required")

    rows = rows_by(proof["checked_jobs"], "job")
    reserved = {task: read(checked(spec))["records"] for task, spec in proof["reservations"].items()}
    for job in joint["jobs"]:
        row = rows[job["job"]]
        require(row["bundle"] == binding(Path(job["bundle_path"])) and compiler_map(job) == compilers,
                "Immutable joint bundle or compiler changed")
        verify_notebook_job(Path(job["directory"]) / "native_images.ipynb", job)
        with zipfile.ZipFile(job["bundle_path"]) as archive:
            require(worker_helpers(archive.read(JOINT_WORKER)) == smoke_helpers,
                    "Smoke device and spike-count helper differs from the unchanged joint wave")
    for task, arms in reserved.items():
        requests = [point for job in joint["jobs"] if job["tasks"] == [task] for point in job["column_joint_requests"]]
        require(len(arms) == 6 and rows_by(arms, "evaluation_key") == rows_by(requests, "evaluation_key")
                and all(row["status"] == "pending" for row in arms), "Original Ax reservations changed")

    storage = proof["storage"]
    free = shutil.disk_usage(joint_state.parent).free
    total = prep["forecast_total_including_reserve"] + storage["joint_output_forecast_bytes"] + storage["extra_contingency_bytes"]
    storage.update(free_bytes=free, matched_with_reserve_bytes=prep["forecast_total_including_reserve"],
                   combined_required_bytes=total, headroom_bytes=free-total, currently_passes=free >= total)
    proof.update(audited_at=datetime.now(timezone.utc).isoformat(), source=binding(Path(__file__)),
                 prior_joint_execution=binding(prior_path), prior_independent_preflight=binding(prior_audit),
                 prior_failed_smoke_review=binding(old_smoke_review), prior_terminal_matched_controller=binding(old_controller),
                 smoke_jobs=binding(smoke_jobs), smoke_server_audit=binding(smoke_server), smoke_compiler_hashes=compilers,
                 smoke_runtime_verified=False, smoke_changed_source_members=changes,
                 matched_preparation=binding(matched_prep), matched_independent_preflight=binding(matched_audit),
                 same_joint_manifest_and_state=True, same_matched_request_and_physical_plan=True)
    require(output.parent == joint_state.parent, "Keep the new receipt beside the untouched joint deployment")
    with output.open("x", encoding="utf-8") as stream:
        json.dump(proof, stream, indent=2)
        stream.write("\n")
    return binding(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prior", "new-smoke-work", "matched-preparation", "matched-audit", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(rebind(*(path.resolve() for path in vars(args).values()))))
