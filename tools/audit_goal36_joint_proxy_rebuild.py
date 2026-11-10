"""Independently verify the offline Goal 36 joint rebuild after the proxy fix."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from behavioral.research.column_joint import BACKEND, DATA_PHASE, EvidenceCapsule, batch_input, make_plan
from decision.config import WangConfig
from tools.collect_column_joint_native import PROTOCOL, PROTOCOL_SHA, design_requests, physical_reference
from tools.column_joint_source import verify_notebook_job
from tools.continue_goal36_after_smoke import WORK, checked, compiler_bytes, read, sha
from tools.ingest_goal36_joint_ax import reservations
from tools.kaggle_parallel_vision import prepare_job
from tools.run_goal36_reserved_joint import COMPILER_FILES, binding, require, rows_by
from tools.upload_private_wang_bundles import validate as validate_private_bundle

STAGES = WORK / "kaggle_parallel_vision"
RUN = STAGES / "column-joint-20261110t153437z"
SMOKE = STAGES / "column-cxx17-smoke-20261110t153435z"
MATCHED = STAGES / "column-joint-matched-20261110t153436z"
PREVIOUS = ROOT / "research/GOAL36_JOINT_SCREEN_EXECUTION_20261110_02.json"
TOOLCHAIN = "decision/cuda_toolchain.py"
TASKS = ("3class", "4class")


def compiler_map(job):
    return dict(zip(COMPILER_FILES, compiler_bytes(job), strict=True))


def check_unsubmitted(state_path, manifest):
    state = read(state_path)
    jobs = rows_by(manifest["jobs"], "job")
    require(state["run_id"] == manifest["run_id"] == state_path.parent.name
            and set(state["jobs"]) == set(jobs)
            and all(row["status"] == "PREPARED_NOT_SUBMITTED" and row["version_number"] is None
                    and row["ref"] == jobs[name]["kernel_slug"] for name, row in state["jobs"].items())
            and all(not (state_path.parent / name).exists() for name in ("submission_intents", "private_sources",
                    "source_uploads", "source_upload_controller.json", "server_submission_validation_01.json",
                    "terminal_deployment_01.json", "joint_controller.json")), "Local dispatch state is not untouched")
    return jobs


def check_bundle(job, old_job, compilers):
    path, source = validate_private_bundle(job)
    require(source["ref"] == job["account"] + "/cj-src-" + job["bundle_sha256"][:12]
            and sha(old_job["bundle_path"]) == old_job["bundle_sha256"], "Immutable source identity differs")
    local = Path(job["evidence_origin_manifest"]).resolve().parent.parent
    require(local.is_relative_to(RUN / "sources"), "Prepared portable tree escaped this run")
    with zipfile.ZipFile(path) as archive, zipfile.ZipFile(old_job["bundle_path"]) as prior:
        manifest = json.loads(archive.read("source_manifest.json"))
        previous = json.loads(prior.read("source_manifest.json"))
        files, prior_files = manifest.pop("files"), previous.pop("files")
        require(manifest == previous and set(files) == set(prior_files)
                and all(files[name] == digest for name, digest in compilers.items())
                and all(manifest[flag] is False for flag in ("contains_human_data", "human_outcomes_included",
                    "human_response_targets_included", "contains_vision_weights")), "Private archive contract differs")
        changes = {name: dict(previous=prior_files[name], rebuilt=digest)
                   for name, digest in files.items() if digest != prior_files[name]}
        require(set(changes) == {TOOLCHAIN} and changes[TOOLCHAIN]["rebuilt"] == sha(ROOT / TOOLCHAIN),
                "Only the reviewed concrete-device toolchain change is allowed")
        for name, digest in files.items():
            member = (local / name).resolve()
            require(member.is_relative_to(local) and sha(member) == digest, "Portable member differs from ZIP: " + name)
    return path, local, changes, len(files)


def same_bits(left, right):
    return (left.dtype == right.dtype == np.float64 and left.shape == right.shape
            and np.array_equal(left.view(np.uint64), right.view(np.uint64)))


def audit(output):
    previous = read(PREVIOUS)
    old_manifest = checked(previous["jobs_manifest"])
    old_state = Path(previous["state"]).resolve()
    old_proof = read(checked(previous["independent_preflight"]))
    require(old_proof["status"] == "prepared_for_later_gate_review"
            and old_proof["new_jobs"] == previous["jobs_manifest"] and old_proof["deployment"] == binding(old_state)
            and old_proof["new_submissions"] == 0 and not old_proof["executable_spec_failures"],
            "Previous joint wave lacks its unchanged offline proof")
    old_jobs = check_unsubmitted(old_state, read(old_manifest))
    waiter = old_state.parent / "joint_dispatch_wait_01.json"
    if waiter.exists():
        require(read(waiter)["dispatch_attempted"] is False, "Previous joint dispatch needs reconciliation")

    smoke_prep = read(SMOKE / "preparation.json")
    smoke_jobs = checked(smoke_prep["jobs_manifest"])
    smoke, = read(smoke_jobs)["jobs"]
    official_path = SMOKE / "server_submission_validation_01.json"
    official = read(official_path)
    exact, = official["jobs"]
    require(read(smoke_jobs)["run_id"] == SMOKE.name and smoke["kernel_slug"] == exact["ref"]
            == "yasharrs/wang-cxx17-smoke-20261110t153435z"
            and official["schema"] == "official_private_GPU_exact_submission_review_v1" and official["status"] == "verified"
            and official["jobs_manifest_sha256"] == sha(smoke_jobs) and exact["version"] == 1
            and exact["is_private"] is exact["enable_gpu"] is True and exact["requested_machine"] == "NvidiaTeslaT4"
            and exact["source_fingerprint"] == prepare_job(smoke)[2], "Exact official replacement smoke required")
    compilers = compiler_map(smoke)
    require({name for name in compilers if compilers[name] != old_proof["smoke_compiler_hashes"][name]} == {TOOLCHAIN},
            "The concrete-device fix must be the only compiler member change")

    preparation = read(RUN / "preparation.json")
    jobs_path = checked(preparation["jobs_manifest"])
    preflight_path = checked(preparation["proof"])
    preflight = read(preflight_path)
    state_path = Path(preparation["state"]).resolve()
    manifest = read(jobs_path)
    design_path = checked(manifest["native_measurement_design"])
    design = read(design_path)
    jobs = check_unsubmitted(state_path, manifest)
    require(preparation["status"] == "prepared_not_submitted" and state_path == RUN / "deployment.json"
            and preflight["jobs_manifest"] == preparation["jobs_manifest"] and preflight["new_remote_submissions"] == 0
            and preflight["all_frozen_physical_sources_retained"] is preflight["all_input_schedules_valid"] is True
            and len(jobs) == 6 and set(jobs) == set(old_jobs) == set(design["jobs"]), "Exact six-job preparation differs")
    require(sha(PROTOCOL) == PROTOCOL_SHA, "Original ownTRAIN protocol changed")
    protocol = read(PROTOCOL)
    reserved = {task: reservations(task) for task in TASKS}
    seen = {task: {} for task in TASKS}
    checks = []
    paths = batches = 0
    for name, job in jobs.items():
        old = old_jobs[name]
        task, = job["tasks"]
        same_fields = ("tasks", "account", "profile", "column_joint_requests", "column_joint_spec", "native_plan",
                       "evidence_capsule", "expected_checkpoint_sha256", "decision_readout", "baseline_anchor",
                       "parent_anchor", "synaptic_CPU_reference", "required_GPU_workers")
        require(all(job[key] == old[key] for key in same_fields) and job["native_execution"] == BACKEND
                and job["operation"] == "actual_native_Ax_evaluation" and job["expected_version_number"] == 1
                and design["jobs"][name] == dict(spec=job["column_joint_spec"], point_requests=job["column_joint_requests"]),
                "Prepared point, physical plan or input anchor differs")
        metadata, _, fingerprint = prepare_job(job)
        verify_notebook_job(Path(job["directory"]) / metadata["code_file"], job)
        ref = job["bundle_input"]["ref"]
        require(metadata["enable_gpu"] is True and metadata["machine_shape"] == "NvidiaTeslaT4"
                and metadata["dataset_sources"] == [ref] and metadata["kernel_sources"] == metadata["competition_sources"] == []
                and job["expected_input_versions"] == {ref.split("/")[1]: dict(owner=job["account"], version=1)}
                and all(job[key] is False for key in ("human_fitting", "human_data_uploaded", "raw_human_records_included",
                                                    "snn_training", "recurrent_fitting")), "Private execution contract differs")
        bundle, portable, changes, members = check_bundle(job, old, compilers)
        capsules = [EvidenceCapsule(Path(row["evidence_origin_manifest"]).parent,
                     row["evidence_capsule"]["manifest_sha256"], task, row["expected_checkpoint_sha256"][task])
                    for row in (old, job)]
        plan = make_plan(capsules[1], task, job["column_joint_spec"])
        require(plan == job["native_plan"] and capsules[1].manifest["context"] == "source_0", "OwnTRAIN plan differs")
        cfg = WangConfig(int(task[0]), batch_size=20, seed=plan["neural_seed"], stim_on_ms=50, stim_off_ms=1050)
        _, _, _, supplemental = physical_reference(job, plan, cfg, portable)
        requests = design_requests(job, capsules[1], plan, protocol["tasks"][task]["folds"]["source"][0])
        for request in requests.values():
            key = request["evaluation_key"]
            require(key not in seen[task] and request == reserved[task][2][key], "Ax reservation changed")
            seen[task][key] = request
        maximum, job_paths = 0., 0
        digest = hashlib.sha256()
        for batch in plan["batches"]:
            a, ag, aslots, ap, ar, _ = batch_input(capsules[0], batch, cfg)
            b, bg, bslots, bp, br, _ = batch_input(capsules[1], batch, cfg)
            require(same_bits(a, b) and np.float64(ag).tobytes() == np.float64(bg).tobytes()
                    and aslots == bslots and ap == bp and bp.to_dict() == batch["setting"]["circuit"]
                    and same_bits(ar, br) and br.flags.c_contiguous and np.isfinite(br).all() and br.min() >= 0,
                    "Native input schedule or physical slots changed")
            digest.update(memoryview(br).cast("B"))
            maximum = max(maximum, float(br.max()))
            job_paths += len(bslots) if batch["phase"] == DATA_PHASE else 0
        cold, = [row for row in preflight["checked"] if row["job"] == name]
        require(maximum == cold["maximum_input_Hz"] and job_paths == cold["native_data_paths"]
                == job["new_native_image_paths"], "Schedule max or data path recount differs")
        paths += job_paths
        batches += len(plan["batches"])
        checks.append(dict(job=name, task=task, owner=job["account"], profile=job["profile"], private_notebook=job["kernel_slug"],
                           private_source=ref, bundle=binding(bundle), bundle_bytes=bundle.stat().st_size,
                           bundle_members_verified=members, changed_code_hashes=changes, notebook_fingerprint=fingerprint,
                           maximum_input_hz=maximum, planned_r1_paths=job_paths, batches=len(plan["batches"]),
                           schedules_bit_exact=True, concatenated_rate_schedule_sha256=digest.hexdigest(),
                           supplemental_physics=supplemental,
                           pilot_source_table_sha256=job["column_joint_spec"]["pilot_selection"]["table_sha256"]))
    require(paths == 2100 and batches == 222 and all(seen[t] == reserved[t][2] for t in TASKS), "Exact joint coverage differs")

    matched_path = MATCHED / "matched_preflight_02.json"
    matched = read(matched_path)
    require(read(checked(matched["jobs_manifest"]))["run_id"] == MATCHED.name
            and matched["status"] == "prepared_not_submitted", "Replacement matched preparation differs")
    matched_design = read(checked(matched["registration"]))
    joint_output = matched_design["forecast_new_output_bytes"] * paths // 700
    reserve = 50 * 2**20
    required = matched["forecast_total_including_reserve"] + joint_output + reserve
    free = shutil.disk_usage(RUN).free
    report = dict(schema="goal36_offline_joint_preflight_audit_v1", audited_at=datetime.now(timezone.utc).isoformat(),
                  status="prepared_for_later_gate_review", run_id=RUN.name, source=binding(Path(__file__)),
                  new_jobs=binding(jobs_path), deployment=binding(state_path), design=binding(design_path),
                  input_preflight=binding(preflight_path), prior_plan=binding(old_manifest), protocol=binding(PROTOCOL),
                  prior_offline_joint_execution=binding(PREVIOUS), prior_unsubmitted_state=binding(old_state),
                  prior_dispatch_waiter=binding(waiter) if waiter.exists() else None,
                  smoke_jobs=binding(smoke_jobs), smoke_server_audit=binding(official_path), smoke_compiler_hashes=compilers,
                  smoke_runtime_verified=False, matched_preparation=binding(matched_path),
                  reservations={task: reserved[task][1] for task in TASKS}, exact_reserved_requests=12,
                  planned_native_r1_paths=paths, registered_batches=batches, prepared_not_submitted=6,
                  human_outcome_files_read=False, held_human_outcomes_read=False, scores_created=0, new_uploads=0,
                  new_submissions=0, checked_jobs=checks, executable_spec_failures=[],
                  storage=dict(free_bytes=free, matched_with_reserve_bytes=matched["forecast_total_including_reserve"],
                               joint_output_forecast_bytes=joint_output, extra_contingency_bytes=reserve,
                               combined_required_bytes=required, headroom_bytes=free-required, currently_passes=free >= required,
                               estimation="Three times registered matched output per planned path, plus 50 MiB."),
                  gate="Independent terminal CUDA and matched TRAIN reviews, then fresh quota, storage and absence checks")
    require(output.parent == RUN, "Write the fresh proof beside the new deployment")
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    return binding(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(json.dumps(audit(parser.parse_args().output.resolve())))
