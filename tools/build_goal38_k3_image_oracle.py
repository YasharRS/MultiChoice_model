"""Package a private, pinned K3 image-oracle notebook locally without submitting."""

from argparse import ArgumentParser
import ast
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import re
from shutil import disk_usage
from zipfile import ZIP_DEFLATED, ZipFile

from behavioral.research.goal38_k3_image_oracle_gpu import BACKEND, DATA_PHASE
from tools.build_goal37_recurrence_jobs import parent_job
from tools.build_goal38_descriptive_native import bootstrap_notebook
from tools.column_joint_source import verify_notebook_job
from tools.kaggle_parallel_vision import prepare_job, state_lock, write_json
from tools.protected_kinetic_api import bind, read, sha
from tools.upload_private_wang_bundles import validate


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent / "work"
ACCOUNT = "yasharrs"
KEY = "wang-g38-oracle-3c"
ROUND = "20261031t201300z"
SCHEMA = "goal38_K3_image_oracle_notebook_preparation_v1"
PREFLIGHT_SHA = "cf8c0f338d6f020610284405673c3eeba159f0382b4a9b97b9e761e38804ddc7"
BASE_SHA = "c9db65a2e0f0d2f91f103829fedf51a2319282aa8c2445b75a68b21f85c5eac4"
MEMBERS = {"oracle_input/manifest.json", "oracle_input/plan.json", "oracle_input/schedules.npz",
           "oracle_anchor/activity.npz", "oracle_anchor/selected_readout.npz"}
BASE_ROOTS = {"behavioral", "bridge", "decision", "tools", "validation_evidence"}
MIB = 2**20
RESERVE = 512*MIB
OUTPUT_ALLOWANCE = 30*MIB
JOURNAL_ALLOWANCE = 5*MIB
LOCAL_METADATA_ALLOWANCE = 2*MIB


def require(test, message):
    if not test:
        raise ValueError(message)


def checked(ref, root):
    path = Path(ref["path"]).resolve(strict=True)
    require(path.is_relative_to(root.resolve()) and bind(path) == ref, "Bound source changed: " + path.name)
    return path


def protected_pending(path):
    """Protect pending backup of the explicitly registered existing full-corpus run."""
    if path is None:
        return 0, None
    path = path.resolve(strict=True)
    require(path.is_relative_to(WORK.resolve()), "Existing protected run must be in project work")
    prep = read(path)
    jobs = read(checked(prep["jobs_manifest"], ROOT))["jobs"]
    require(prep["schema"] == "goal38_descriptive_native_preparation_v1" and prep["task"] == "4class"
            and len(jobs) == 1 and jobs[0]["account"] == ACCOUNT, "Expected the existing K4 Goal38 run")
    job, = jobs
    state = Path(prep["state"]["path"]).resolve(strict=True)
    require(state.parent == path.parent, "Active protected deployment state escaped its run")
    row = read(state)["jobs"][job["job"]]
    require(row["ref"] == job["kernel_slug"] and row["version_number"] == 1,
            "The explicitly protected existing job must be an exact submitted v1")
    forecast = prep["remaining_forecast_bytes_including_512MiB_save_reserve"] - RESERVE
    require(forecast == 53*MIB, "Unexpected existing full-corpus storage forecast")
    inv = path.parent / "artifact_inventory" / (job["job"] + ".json")
    saved = 0
    if inv.is_file():
        data = read(inv)
        require(data["ref"] == row["ref"] and data["version_number"] == 1, "Existing protected inventory identity differs")
        saved = sum(x["downloaded_bytes"] for x in data["files"]
                    if x.get("backup_status") in ("downloaded", "verified")
                    and Path(x["local_path"]).is_file())
        if data["backup_complete"]:
            forecast = JOURNAL_ALLOWANCE
            saved = 0
    remaining = max(0, forecast-saved)
    return remaining, dict(preparation=bind(path), state_at_preparation=bind(state),
                           ref=row["ref"], exact_version=1, observed_status=row["status"],
                           inventory_bytes_already_on_disk=saved, protected_remaining_bytes=remaining)


def portable_archive(base, preflight, preflight_ref):
    parent = checked({"path": base["bundle_path"], "sha256": base["bundle_sha256"]}, WORK)
    require(base["bundle_sha256"] == BASE_SHA, "Wrong pinned K3 execution source")
    source = {name: checked(ref, ROOT).read_bytes() for name, ref in preflight["required_source_members"].items()}
    portable = {name: checked(ref, WORK).read_bytes() for name, ref in preflight["required_portable_members"].items()}
    require(set(portable) == MEMBERS and len(source) == 4 and len(portable) == 5 and not set(source)&set(portable),
            "Exactly the verified oracle runtime sources, rates and anchor inputs are permitted")
    stage = read(checked(preflight["preparation"], WORK))
    identities = {name: ref["sha256"] for name, ref in stage["exact_graph_sources"].items()}
    stream = BytesIO()
    with ZipFile(parent) as original, ZipFile(stream, "w", compression=ZIP_DEFLATED, compresslevel=6) as output:
        manifest = json.loads(original.read("source_manifest.json"))
        require(len(original.namelist()) == len(set(original.namelist()))
                and set(original.namelist()) == set(manifest["files"]) | {"source_manifest.json"}
                and all(manifest.get(key) is False for key in (
                    "contains_human_data", "human_outcomes_included", "contains_vision_weights", "human_response_targets_included"))
                and all(manifest["files"].get(name) == digest for name, digest in identities.items()),
                "Pinned parent does not reproduce the exact archived t11 graph and source metadata")
        retained = {}
        for name, digest in sorted(manifest["files"].items()):
            member = PurePosixPath(name)
            require(not member.is_absolute() and ".." not in member.parts and "\\" not in name,
                    "Unsafe member in the pinned K3 archive")
            if member.parts[0] not in BASE_ROOTS:
                continue
            require(name not in source and name not in portable and
                    (member.suffix == ".py" or member.parts[0] == "validation_evidence" and member.suffix in (".json", ".npz")),
                    "Unexpected private experiment data, bytecode, or duplicate source")
            data = original.read(name)
            require(sha256(data).hexdigest() == digest, "Pinned parent source member changed")
            output.writestr(name, data)
            retained[name] = digest
        for name, data in sorted({**source, **portable}.items()):
            output.writestr(name, data)
            retained[name] = sha256(data).hexdigest()
        new = dict(schema="goal38_K3_image_oracle_immutable_source_v1", files=retained,
                   original_input_review_sha256=preflight_ref["sha256"], pinned_parent_sha256=BASE_SHA,
                   exact_archived_t11_graph=identities, derived_coarse_behavior_conditioned_rates=True,
                   contains_human_data=False, human_outcomes_included=False, contains_vision_weights=False,
                   human_response_targets_included=False)
        manifest_bytes = json.dumps(new, sort_keys=True).encode("utf-8")
        output.writestr("source_manifest.json", manifest_bytes)
    payload = stream.getvalue()
    with ZipFile(BytesIO(payload)) as archived:
        require(archived.testzip() is None and len(archived.namelist()) == len(retained)+1
                and all(sha256(archived.read(n)).hexdigest() == digest for n, digest in retained.items()),
                "Reopened immutable source did not match its full inventory")
    return payload, sha256(manifest_bytes).hexdigest(), len(retained)


def oracle_notebook(base, job):
    doc = bootstrap_notebook(base, job)
    cell, = (row for row in doc["cells"] if row["cell_type"] == "code")
    original = "import behavioral.research.goal38_descriptive_native_gpu as worker"
    updated = "import behavioral.research.goal38_k3_image_oracle_gpu as worker"
    require(cell["source"].count(original) == 1 and updated not in cell["source"],
            "Only the exact inherited pinned K3 worker import may change")
    cell["source"] = cell["source"].replace(original, updated)
    ast.parse(cell["source"])
    return doc


def build(preflight_path, digest, stamp, active_preparation=None):
    preflight_path = preflight_path.resolve(strict=True)
    require(digest == PREFLIGHT_SHA and sha(preflight_path) == digest
            and preflight_path.is_relative_to(WORK.resolve()) and re.fullmatch(r"\d{8}t\d{6}z", stamp),
            "Choose the verified original preflight and a fresh UTC stamp")
    preflight_ref = bind(preflight_path)
    preflight = read(preflight_path)
    require(preflight["schema"] == "goal38_K3_image_oracle_runtime_preflight_v1"
            and preflight["status"] == "verified_inputs_not_submitted" and preflight["original_archived_slots_reverified"] == 60
            and preflight["packed_candidate_batches"] == preflight["packed_neutral_batches"] == 6
            and preflight["no_candidate_before_all_packed_and_full_replays"] is True
            and preflight["actual_packed_cuda_parity"] == "pending_remote_hard_gate",
            "Use only the preflight that independently reconstructed all archived inputs")
    base, parent_proof = parent_job("3class")
    payload, manifest_sha, source_members = portable_archive(base, preflight, preflight_ref)
    oracle_pending = RESERVE + OUTPUT_ALLOWANCE + JOURNAL_ALLOWANCE
    active_pending, other = protected_pending(active_preparation)
    local_required = len(payload) + LOCAL_METADATA_ALLOWANCE + RESERVE + active_pending
    before = disk_usage(WORK).free
    require(before >= local_required,
            f"Need {local_required:,} bytes including current output commitments, have {before:,}")
    run_id = "goal38-oracle-k3-" + stamp
    work = WORK / "kaggle_parallel_vision" / run_id
    dist = ROOT / "dist/kaggle_parallel_vision" / run_id
    with state_lock(work.with_suffix(".lock")):
        require(not work.exists() and not dist.exists(), "Use a fresh immutable oracle run ID")
        work.mkdir()
        directory = dist/KEY
        directory.mkdir(parents=True)
        source = work/"source.zip"
        with source.open("xb") as stream:
            stream.write(payload)
        bundle = bind(source)
        require(bundle["sha256"] == sha256(payload).hexdigest(), "Local archive write changed its bytes")
        slug = "g38-oracle-src-" + bundle["sha256"][:12]
        keep = ("profiles", "packages", "gpu_required", "requested_machine_shape",
                "synaptic_CPU_reference", "CPU_portable_index_sha256", "execution_time_authorization")
        job = {key: base[key] for key in keep}
        plan = read(checked(preflight["required_portable_members"]["oracle_input/plan.json"], WORK))
        job.update(preflight["job_fields"])
        job.update(job=KEY, account=ACCOUNT, profile=ACCOUNT, directory=str(directory), run_id=run_id,
                   round_id=ROUND, stage=DATA_PHASE, kernel_slug=f"{ACCOUNT}/{KEY}-{stamp}",
                   native_execution=BACKEND, native_plan=plan, expected_version_number=1,
                   operation="paired_K3_image_oracle_R0", family="Goal38 K3 target-informed input diagnostic",
                   sensory_kind="prepared_image_oracle_rates", new_native_image_paths=60,
                   native_technical_packed_paths=60, native_full_anchor_replays=3, human_fitting=False,
                   coupling_fitting=False, connector_weights_changed=False, preselected_shared_connector_unchanged=True,
                   same_cohort_target_informed=True, contains_coarse_aggregate_behavior=True,
                   candidate_eligible_as_final_model=False, no_automatic_next_stage=True, no_automatic_retry=True,
                   software_gpu_account_cap_seconds=None, software_notebook_cap_seconds=None,
                   platform_notebook_limit_seconds=43200, bundle_path=bundle["path"], bundle_sha256=bundle["sha256"],
                   source_manifest_sha256=manifest_sha,
                   bundle_input=dict(ref=f"{ACCOUNT}/{slug}", file_name="goal38_K3_image_oracle_source.bin",
                                     sha256=bundle["sha256"], is_private=True, version=1),
                   expected_input_versions={slug: dict(owner=ACCOUNT, version=1)})
        notebook = directory/"native_images.ipynb"
        write_json(notebook, oracle_notebook(base, job))
        job["notebook_sha256"] = sha(notebook)
        metadata, _, _ = prepare_job(base)
        metadata.update(id=job["kernel_slug"], title=job["kernel_slug"].split("/")[1], code_file=notebook.name,
                        dataset_sources=[job["bundle_input"]["ref"]])
        require(metadata["is_private"] is True and metadata["enable_gpu"] is True
                and metadata["machine_shape"] == "NvidiaTeslaT4" and metadata["docker_image"] == job["required_docker_image"]
                and metadata["kernel_sources"] == metadata["competition_sources"] == [],
                "Only the pinned private notebook and its exact source dataset are permitted")
        metadata_path = directory/"kernel-metadata.json"
        write_json(metadata_path, metadata)
        write_json(directory/"job-spec.json", job)
        verify_notebook_job(notebook, job)
        validate(job)
        _, _, fingerprint = prepare_job(job)
        jobs = dist/"jobs_manifest.json"
        write_json(jobs, dict(schema="parallel_vision_jobs_v1", run_id=run_id, round_id=ROUND, stage=DATA_PHASE, jobs=[job]))
        state = work/"deployment.json"
        write_json(state, dict(schema="parallel_vision_deployment_v1", run_id=run_id, jobs_manifest=str(jobs),
                               jobs={KEY: dict(ref=job["kernel_slug"], account=ACCOUNT, profile=ACCOUNT,
                                               version_number=None, status="PREPARED_NOT_SUBMITTED")}))
        remaining_active, _ = protected_pending(active_preparation)
        after = disk_usage(work).free
        require(after >= RESERVE + remaining_active, "Local construction consumed the existing active-run allowance")
        forecast_headroom = after - remaining_active - oracle_pending
        proof = work/"preparation.json"
        write_json(proof, dict(schema=SCHEMA, status="prepared_not_submitted", recorded_at=datetime.now(timezone.utc).isoformat(),
                    task="3class", builder=bind(__file__), preflight=preflight_ref, pinned_parent=bind(parent_proof),
                    protected_existing_run=other, goal=bind(ROOT/"research/HUMAN_FIT_GOAL_20261111_v38.json"),
                    jobs_manifest=bind(jobs), state=bind(state), initial_state=bind(state), notebook=bind(notebook),
                    kernel_metadata={KEY:bind(metadata_path)}, source_bundle=bundle, source_manifest_sha256=manifest_sha,
                    immutable_source_members=source_members, notebook_source_fingerprint=fingerprint,
                    native_paths_planned=60, technical_packed_batches=6, native_candidate_batches=6,
                    source_ref=job["bundle_input"]["ref"], expected_kernel_ref=job["kernel_slug"], expected_version=1,
                    remaining_forecast_bytes_including_512MiB_save_reserve=oracle_pending,
                    current_existing_run_additional_forecast_bytes=remaining_active,
                    free_before_bytes=before, free_after_bytes=after, current_total_forecast_bytes=local_required,
                    projected_post_existing_backup_headroom_for_submission_bytes=forecast_headroom,
                    projected_future_shortfall_bytes=max(0, -forecast_headroom),
                    fresh_storage_check_before_submit_required=True, validation_before_submit_required=True,
                    no_raw_human_data_or_exact_targets_included=True,
                    new_remote_submissions=0, source_uploads=0, goal_complete=False))
    return bind(proof)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--stamp", required=True)
    parser.add_argument("--active-preparation", type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.preflight, args.sha256, args.stamp, args.active_preparation)))
