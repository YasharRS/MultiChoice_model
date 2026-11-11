"""Stage one immutable K4 oracle serializer correction, with no remote actions."""

from argparse import ArgumentParser
import ast
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import re
from shutil import disk_usage
from zipfile import ZipFile

from tools import build_goal38_k4_image_oracle as parent
from tools.build_goal37_recurrence_jobs import parent_job
from tools.column_joint_source import verify_notebook_job
from tools.kaggle_parallel_vision import now, prepare_job, state_lock, write_json
from tools.protected_kinetic_api import bind, read, sha
from tools.upload_private_wang_bundles import validate


FAILED_PREPARATION_SHA = "39063286fd5bcc79b2e45ead0484fcc019266713ae9c64b8179586298b807ad9"
FAILED_ARCHIVE_SHA = "bbfbfd8db5ff0b137e23ddd67a4a1bd4184624ff05b0ef7a7576be13a7a3f8f4"
ORIGINAL_WORKER_SHA = "fec02dff4f298ff94d62dc38f41749e16202ad0b024b393b9e93d3da52ace3c6"
FAILED_REF = "yasharrs/wang-g38-oracle-4c-20261111t073553z"
MANIFEST = "source_manifest.json"
DISPATCH_FIELDS = {
    "directory", "run_id", "kernel_slug", "bundle_path", "bundle_sha256",
    "source_manifest_sha256", "bundle_input", "expected_input_versions", "notebook_sha256",
}
require, checked = parent.require, parent.checked


def replace_worker(original, corrected, expected_worker_sha, repair_hashes):
    """Reopen and verify every member, retaining exact bytes outside the worker and manifest."""
    stream = BytesIO()
    with ZipFile(BytesIO(original)) as prior:
        old_bytes = prior.read(MANIFEST)
        old_manifest = json.loads(old_bytes)
        require(old_manifest["schema"] == parent.SOURCE_SCHEMA and old_manifest["task"] == parent.TASK
                and all(old_manifest.get(flag) is False for flag in parent.SOURCE_FLAGS)
                and old_manifest["derived_coarse_behavior_conditioned_rates"] is True,
                "Exact private K4 oracle source manifest required")
        files = old_manifest["files"]
        names = prior.namelist()
        require(len(names) == len(set(names)) and set(names) == set(files) | {MANIFEST}
                and files[parent.MODULE] == expected_worker_sha and parent.MEMBERS.issubset(files),
                "Original portable archive inventory or worker identity differs")
        require(sha256(corrected).hexdigest() != expected_worker_sha, "Worker correction must change the source")
        ast.parse(corrected, filename=parent.MODULE)
        additions = {}
        updated = dict(files)
        updated[parent.MODULE] = sha256(corrected).hexdigest()
        new_manifest = dict(old_manifest, files=updated, serializer_repair_sha256=repair_hashes["proof_sha256"],
                            serializer_repair=repair_hashes)
        raw_manifest = json.dumps(new_manifest, sort_keys=True).encode("utf-8")
        with ZipFile(stream, "w") as archive:
            for name, digest in sorted(files.items()):
                path = PurePosixPath(name)
                require(not path.is_absolute() and ".." not in path.parts and "\\" not in name,
                        "Unsafe portable archive member")
                data = prior.read(name)
                require(sha256(data).hexdigest() == digest, "Archived source member SHA256 differs: " + name)
                parent.put(archive, name, corrected if name == parent.MODULE else data)
                if name in parent.MEMBERS:
                    additions[name] = data
            parent.put(archive, MANIFEST, raw_manifest)
        with ZipFile(stream) as archive:
            require(archive.testzip() is None and set(archive.namelist()) == set(names)
                    and all(archive.read(name) == prior.read(name) for name in files if name != parent.MODULE)
                    and archive.read(parent.MODULE) == corrected,
                    "Corrected ZIP differs outside its declared worker and manifest")
    return stream.getvalue(), sha256(raw_manifest).hexdigest(), additions


def verified_inputs(failed_preparation, failed_sha, proof_path, proof_sha):
    require(failed_sha == FAILED_PREPARATION_SHA, "Use the exact failed K4 preparation")
    failed_ref = dict(path=str(failed_preparation.resolve(strict=True)), sha256=failed_sha)
    failed_path = checked(failed_ref, parent.WORK / "kaggle_parallel_vision")
    failed = read(failed_path)
    require(failed["schema"] == parent.SCHEMA and failed["expected_kernel_ref"] == FAILED_REF
            and failed["expected_version"] == 1 and failed["source_bundle"]["sha256"] == FAILED_ARCHIVE_SHA
            and failed["input_preparation"]["sha256"] == parent.PREPARATION_SHA
            and failed["offline_worker_verification"]["sha256"] == parent.RUNTIME_PROOF_SHA,
            "Exact prior K4 scientific and source scope required")
    directory = failed_path.parent
    old_job, = read(checked(failed["jobs_manifest"], parent.ROOT))["jobs"]
    terminal_path = directory / "terminal_deployment_01.json"
    terminal_ref = bind(terminal_path)
    terminal = read(terminal_path)["jobs"][parent.KEY]
    inventory_path = directory / "artifact_inventory" / (parent.KEY + ".json")
    inventory_ref = bind(inventory_path)
    inventory = read(inventory_path)
    require(terminal["status"] == "ERROR" and terminal["version_number"] == 1 and terminal["ref"] == FAILED_REF
            and inventory["ref"] == FAILED_REF and inventory["version_number"] == 1
            and inventory["session_status"] == "ERROR" and inventory["backup_complete"] is True
            and inventory["available_files"] == inventory["downloaded_files"] == 463,
            "Preserve the exact failed Kaggle attempt before staging any correction")

    proof_ref = dict(path=str(proof_path.resolve(strict=True)), sha256=proof_sha)
    proof = read(checked(proof_ref, parent.WORK))
    require(proof["schema"] == "goal38_K4_oracle_serializer_retry_proof_v1"
            and proof["status"] == "verified_offline_no_remote_actions"
            and proof["failed_preparation"] == failed_ref
            and proof["original_worker_sha256"] == ORIGINAL_WORKER_SHA
            and proof["serializer_tested_actual_anchor"] is True
            and proof["exact_native_and_archived_metadata"] is True
            and proof["locked_guard_failure_reproduced"] is True
            and proof["new_native_paths"] == proof["new_fits"] == proof["remote_actions"] == 0,
            "Require the independently tested serializer-only repair")
    checked(proof["source"], parent.ROOT)
    worker_path = checked(proof["worker_source"], parent.WORK)
    failure = proof["failure"]
    failure_path = Path(failure["path"]).resolve(strict=True)
    checked(failure, parent.WORK if failure_path.is_relative_to(parent.WORK) else parent.ROOT)
    raw_original = checked(failed["source_bundle"], parent.WORK).read_bytes()
    with ZipFile(BytesIO(raw_original)) as archive:
        require(sha256(archive.read(MANIFEST)).hexdigest() == failed["source_manifest_sha256"],
                "Original portable source manifest SHA256 differs")
    repair_hashes = dict(original_archive_sha256=FAILED_ARCHIVE_SHA, proof_sha256=proof_sha,
                         original_worker_sha256=ORIGINAL_WORKER_SHA,
                         source_sha256=proof["source"]["sha256"],
                         failure_review_sha256=failure["sha256"])
    payload, manifest_sha, additions = replace_worker(raw_original, worker_path.read_bytes(),
                                                        ORIGINAL_WORKER_SHA, repair_hashes)
    repair = dict(failed_preparation=failed_ref, failed_terminal=terminal_ref,
                  failed_inventory=inventory_ref, failure_review=failure, repair_proof=proof_ref,
                  worker_source=proof["worker_source"], source_repair=repair_hashes,
                  changed_source_members=[parent.MODULE], all_other_members_byte_exact=True)
    return failed, old_job, payload, manifest_sha, additions, repair


def build(failed_preparation, failed_sha, proof, proof_sha, stamp, stage):
    require(re.fullmatch(r"\d{8}t\d{6}z", stamp) is not None, "Use a fresh UTC run stamp")
    failed, old_job, payload, manifest_sha, additions, repair = verified_inputs(
        failed_preparation, failed_sha, proof, proof_sha
    )
    base, prior = parent_job(parent.TASK)
    require(bind(prior) == failed["pinned_parent"], "Original pinned bootstrap parent changed")
    inputs = read(checked(failed["input_preparation"], parent.WORK))
    checked(failed["offline_worker_verification"], parent.WORK)
    fixture_index_sha = base["CPU_portable_index_sha256"]
    audit = parent.audit_archive(payload, additions, fixture_index_sha)
    work, dist, job = parent.planned_job(base, inputs, additions, manifest_sha, payload, stamp)
    require(job["kernel_slug"] != FAILED_REF and not work.exists() and not dist.exists(),
            "Use a fresh immutable run directory and notebook ref")
    require({k: v for k, v in job.items() if k not in DISPATCH_FIELDS}
            == {k: v for k, v in old_job.items() if k not in DISPATCH_FIELDS},
            "Corrective dispatch changed a scientific or runtime input")
    doc = parent.notebook(base, job)

    stage_bytes = len(payload) + parent.LOCAL_METADATA_ALLOWANCE
    peak = parent.RESERVE + max(stage_bytes, audit["import_scratch_bytes"] + parent.LOCAL_METADATA_ALLOWANCE)
    output_bytes = parent.OUTPUT_ALLOWANCE + parent.JOURNAL_ALLOWANCE
    future = parent.RESERVE + stage_bytes + output_bytes
    available = disk_usage(parent.WORK).free
    forecast = dict(package_bytes=len(payload), package_sha256=job["bundle_sha256"],
                    minimum_free_bytes_for_local_stage=peak, minimum_free_bytes_with_future_K4_outputs=future,
                    protected_existing_bytes_including_shared_reserve=parent.RESERVE,
                    current_free_bytes=available, staging_headroom_bytes=available-peak,
                    future_run_headroom_bytes=available-future,
                    future_K4_outputs_and_journal_bytes=output_bytes,
                    archive_manifest_audited=True, new_remote_submissions=0, source_uploads=0)
    if not stage or available < peak:
        return dict(status="forecast_only", **forecast, serializer_repair=repair)

    imports = parent.package_import(payload, fixture_index_sha)
    if disk_usage(parent.WORK).free < parent.RESERVE + stage_bytes:
        return dict(status="forecast_only_storage_changed", **forecast, serializer_repair=repair)
    with state_lock(work.with_suffix(".lock")):
        require(not work.exists() and not dist.exists(), "Use a fresh immutable run directory")
        work.mkdir()
        directory = Path(job["directory"])
        directory.mkdir(parents=True)
        bundle = Path(job["bundle_path"])
        with bundle.open("xb") as stream:
            stream.write(payload)
        notebook_path = directory / "native_images.ipynb"
        write_json(notebook_path, doc)
        job["notebook_sha256"] = sha(notebook_path)
        metadata, _, _ = prepare_job(old_job)
        metadata.update(id=job["kernel_slug"], title=job["kernel_slug"].split("/")[1],
                        code_file=notebook_path.name, dataset_sources=[job["bundle_input"]["ref"]])
        require(metadata["is_private"] is True and metadata["enable_gpu"] is True
                and metadata["machine_shape"] == "NvidiaTeslaT4"
                and metadata["docker_image"] == job["required_docker_image"]
                and metadata["docker_image_pinning_type"] == "original"
                and metadata["kernel_sources"] == metadata["competition_sources"] == [],
                "Pinned private GPU metadata changed")
        metadata_path = directory / "kernel-metadata.json"
        write_json(metadata_path, metadata)
        write_json(directory / "job-spec.json", job)
        verify_notebook_job(notebook_path, job)
        validate(job)
        _, _, fingerprint = prepare_job(job)
        jobs = dist / "jobs_manifest.json"
        write_json(jobs, dict(schema="parallel_vision_jobs_v1", run_id=job["run_id"], round_id=parent.ROUND,
                              stage=parent.STAGE, jobs=[job]))
        state = work / "deployment.json"
        write_json(state, dict(schema="parallel_vision_deployment_v1", run_id=job["run_id"], jobs_manifest=str(jobs),
                               jobs={parent.KEY: dict(ref=job["kernel_slug"], account=parent.ACCOUNT,
                                                      profile=parent.ACCOUNT, version_number=None,
                                                      status="PREPARED_NOT_SUBMITTED")}))
        remaining = disk_usage(parent.WORK).free
        require(remaining >= parent.RESERVE, "Save reserve no longer available")
        preparation = work / "preparation.json"
        validation = work / "package_validation_01.json"
        write_json(preparation, dict(schema=parent.SCHEMA, task=parent.TASK, status="prepared_not_submitted",
                                     builder=bind(__file__), recorded_at=now(),
                                     input_preparation=failed["input_preparation"],
                                     offline_worker_verification=failed["offline_worker_verification"],
                                     pinned_parent=failed["pinned_parent"], jobs_manifest=bind(jobs),
                                     state=bind(state), initial_state=bind(state), notebook=bind(notebook_path),
                                     kernel_metadata={parent.KEY: bind(metadata_path)}, source_bundle=bind(bundle),
                                     source_manifest_sha256=manifest_sha, notebook_source_fingerprint=fingerprint,
                                     native_paths_planned=80, technical_packed_batches=8, native_candidate_batches=8,
                                     remaining_forecast_bytes_including_512MiB_save_reserve=parent.RESERVE+output_bytes,
                                     source_ref=job["bundle_input"]["ref"], expected_kernel_ref=job["kernel_slug"],
                                     expected_version=1, package_validation_path=str(validation), free_after_bytes=remaining,
                                     future_launch_storage_check_required=True, actual_packed_cuda_parity="pending_hard_gate",
                                     raw_human_data_included=False, derived_coarse_behavior_included=True, goal_complete=False,
                                     serializer_repair=repair["repair_proof"], corrective_dispatch=repair, **forecast))
        write_json(validation, dict(schema="goal38_K4_image_oracle_package_validation_v1",
                                    status="verified_offline_not_submitted", preparation=bind(preparation),
                                    archive=bind(bundle), notebook=bind(notebook_path),
                                    prior_offline_verification=failed["offline_worker_verification"],
                                    source_manifest_sha256=manifest_sha, raw_human_data_included=False,
                                    derived_coarse_behavior_included=True, actual_packed_cuda_parity=False,
                                    remote_actions=0, serializer_repair=repair["repair_proof"],
                                    corrective_dispatch=repair, **audit, **imports))
    return dict(status="prepared_not_submitted", preparation=bind(preparation), package_validation=bind(validation),
                expected_ref=job["kernel_slug"], **forecast)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--failed-preparation", type=Path, required=True)
    parser.add_argument("--failed-preparation-sha256", required=True)
    parser.add_argument("--proof", type=Path, required=True)
    parser.add_argument("--proof-sha256", required=True)
    parser.add_argument("--stamp", required=True)
    parser.add_argument("--stage-if-safe", action="store_true")
    args = parser.parse_args()
    print(json.dumps(build(args.failed_preparation, args.failed_preparation_sha256, args.proof,
                           args.proof_sha256, args.stamp, args.stage_if_safe)))


if __name__ == "__main__":
    main()
