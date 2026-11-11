"""Package the verified 200-image K4 connector pilot for the pinned Kaggle runtime."""

from argparse import ArgumentParser
from datetime import datetime, timezone
import json
from pathlib import Path, PurePosixPath
import re
import shutil
from zipfile import ZIP_DEFLATED, ZipFile

from tools.build_goal37_recurrence_jobs import parent_job
from tools.build_goal37_sensory_composition_jobs import notebook
from tools.column_joint_source import verify_notebook_job
from tools.kaggle_parallel_vision import prepare_job, state_lock, write_json
from tools.protected_kinetic_api import bind, read, sha
from tools.review_goal37_k4_constrained_pilot import checked, require
from tools.upload_private_wang_bundles import validate as validate_private_source
from tools.verify_private_gpu_submission import pinned_runtime


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent / "work"
WORKER = "behavioral/research/constrained_brier_native_gpu.py"
CAPSULE = "bridge/constrained_brier_capsule.py"
EXCLUDED_ROOTS = {"column_joint_evidence", "class_shared_evidence", "input_anchor"}
SCHEMA = "goal37_k4_constrained_native_preparation_v1"
ROUND = "20261031t201300z"
SOURCE_NAME = "goal37_k4_constrained_source.bin"
ACCOUNT_PROFILES = {"ibrainbytes": "ibrainbytes", "yasharrshahir": "personal", "barekati77": "barekati77"}
RESERVE = 512 * 2**20
PUBLISHED_ALLOWANCE = 48 * 2**20
JOURNAL_ALLOWANCE = 5 * 2**20


def bind_contents(review, prep, pinned):
    members = {
        WORKER: ROOT / WORKER, CAPSULE: ROOT / CAPSULE,
        "constrained_evidence/manifest.json": checked(prep["capsule"]),
        "constrained_evidence/evidence.npz": checked(prep["evidence"]),
        "protected_connector_anchor/activity.npz": checked(dict(path=prep["fixture"]["raw"]["local_path"],
                                                            sha256=prep["fixture"]["raw"]["sha256"])),
        "protected_connector_anchor/selected_readout.npz": checked(prep["fixture"]["readout"]),
    }
    require(all(path.is_file() for path in members.values()), "New native worker source and exact inputs are required")
    parent = Path(pinned["bundle_path"])
    require(sha(parent) == pinned["bundle_sha256"], "Pinned source archive changed")
    with ZipFile(parent) as archive:
        manifest = json.loads(archive.read("source_manifest.json"))
        require(len(archive.namelist()) == len(set(archive.namelist()))
                and set(archive.namelist()) == set(manifest["files"]) | {"source_manifest.json"}
                and all(manifest[key] is False for key in ("contains_human_data", "human_outcomes_included",
                                                          "contains_vision_weights", "human_response_targets_included")),
                "Pinned base contains unexpected members or data")
        retained = {name: digest for name, digest in manifest["files"].items()
                    if PurePosixPath(name).parts[0] not in EXCLUDED_ROOTS}
        require(not set(members) & set(retained)
                and retained["evidence_inputs/manifest.json"] == "8886b21926b73ea1868c22f4dfdcc9501a3025f82f243f1f204bd6f26e2705e6",
                "Original visual capsule may not be replaced")
        source_bytes = sum(archive.getinfo(name).file_size for name in retained)
    return parent, retained, members, source_bytes


def stage_source(bundle, parent, retained, members, review):
    from hashlib import sha256

    content = dict(retained)
    content.update({name: sha(path) for name, path in members.items()})
    manifest = dict(schema="goal37_k4_constrained_connector_immutable_source_v1",
                    files=dict(sorted(content.items())), parent_bundle_sha256=sha(parent),
                    independent_input_review_sha256=sha(review), contains_human_TRAIN_learned_evidence=True,
                    contains_human_data=False, human_outcomes_included=False, contains_vision_weights=False,
                    human_response_targets_included=False)
    with ZipFile(parent) as original, ZipFile(bundle, "x", compression=ZIP_DEFLATED, compresslevel=6) as target:
        for name, digest in sorted(retained.items()):
            p = PurePosixPath(name)
            require(not p.is_absolute() and ".." not in p.parts, "Unsafe immutable parent member")
            payload = original.read(name)
            require(sha256(payload).hexdigest() == digest, f"Retained parent member changed: {name}")
            target.writestr(name, payload)
        for name, path in sorted(members.items()):
            target.write(path, name)
        target.writestr("source_manifest.json", json.dumps(manifest, sort_keys=True))
    with ZipFile(bundle) as target:
        require(target.testzip() is None, "Pinned candidate source archive failed CRC")
        manifest_sha = sha256(target.read("source_manifest.json")).hexdigest()
    return bind(bundle), manifest_sha


def prepare(review_path, digest, stamp, account):
    require(re.fullmatch(r"\d{8}t\d{6}z", stamp) is not None and account in ACCOUNT_PROFILES,
            "Choose a fresh UTC stamp and one authorized K4 account")
    require(sha(review_path) == digest, "Independent input review changed")
    review = read(review_path)
    require(review["status"] == "verified" and review["schema"] == "goal37_k4_constrained_pilot_input_review_v1"
            and review["actual_protected_pairs"] == 200 and review["native_data_batches"] == 36
            and review["technical_batches"] == 4 and review["held_human_outcomes_read"] is False
            and review["raw_human_rows_opened"] is False, "Exact independently verified pilot required")
    prep = read(checked(review["preparation"]))
    plan = read(checked(review["native_plan"]))
    pinned, pinned_proof = parent_job("4class")
    parent, retained, members, source_bytes = bind_contents(review, prep, pinned)
    bundle_upper = source_bytes + sum(p.stat().st_size for p in members.values()) + 2**20
    remaining = RESERVE + PUBLISHED_ALLOWANCE + JOURNAL_ALLOWANCE
    total = remaining + bundle_upper
    require(shutil.disk_usage(WORK).free >= total, f"Need {total:,} bytes to package and preserve all outputs")

    run_id = "goal37-k4-constrained-" + stamp
    work = WORK / "kaggle_parallel_vision" / run_id
    dist = ROOT / "dist/kaggle_parallel_vision" / run_id
    with state_lock(work.with_suffix(".lock")):
        require(not work.exists() and not dist.exists(), "Never overwrite an immutable preparation")
        work.mkdir()
        dist.mkdir()
        bundle, source_manifest_sha = stage_source(work / "k4_constrained_source.zip", parent, retained, members, review_path)
        slug = "g37-k4b-src-" + bundle["sha256"][:12]
        name = "wang-g37-k4b"
        directory = dist / name
        directory.mkdir()
        keep = ("n_choices", "tasks", "profiles", "expected_checkpoint_sha256", "packages", "gpu_required",
                "required_docker_image", "required_nvcc_version", "requested_machine_shape", "synaptic_CPU_reference",
                "CPU_portable_index_sha256", "execution_time_authorization")
        job = {key: pinned[key] for key in keep}
        fixture = prep["fixture"]
        raw = {key: fixture["raw"][key] for key in ("sha256", "ref", "version", "batch")}
        raw["relative_path"] = "protected_connector_anchor/activity.npz"
        selected = dict(relative_path="protected_connector_anchor/selected_readout.npz", sha256=fixture["readout"]["sha256"])
        job.update(job=name, account=account, profile=ACCOUNT_PROFILES[account], directory=str(directory), run_id=run_id,
                   round_id=ROUND, stage=plan["stage"], kernel_slug=f"{account}/{name}-{stamp}",
                   operation="paired_native_K4_constrained_connector", family="Goal37: four-choice constrained connector",
                   circuit_variant="fixed_protected_default_k4_constrained_connector_v1",
                   native_execution=plan["native_execution"], native_plan=plan, native_seed=plan["neural_seed"],
                   decision_readout=prep["readout"], required_GPU_workers=2, new_native_image_paths=200,
                   native_control_paths=sum(sum(item is not None for item in b["items"]) for b in plan["batches"][:2]),
                   native_anchor_paths=sum(sum(item is not None for item in b["items"]) for b in plan["batches"][2:4]),
                   expected_version_number=1, stimulus_envelope_ms=1050., sensory_kind="prepared_evidence_capsule",
                   evidence_capsule=dict(relative_directory="evidence_inputs", manifest_sha256=retained["evidence_inputs/manifest.json"]),
                   constrained_evidence=dict(relative_directory="constrained_evidence", manifest_sha256=prep["capsule"]["sha256"]),
                   protected_anchor=dict(raw=raw, readout=selected, retained_slots=fixture["retained_slots"]),
                   human_supervised_connector=True, connector_weights_changed=True, varied_sensory_parameters=["constrained_head"],
                   recurrent_fitting=False, coupling_fitting=False, snn_training=False, human_fitting=False,
                   human_data_uploaded=False, raw_human_records_included=False, no_automatic_next_stage=True,
                   software_gpu_account_cap_seconds=None, software_notebook_cap_seconds=None, platform_notebook_limit_seconds=43200,
                   bundle_path=bundle["path"], bundle_sha256=bundle["sha256"], source_manifest_sha256=source_manifest_sha,
                   bundle_input=dict(ref=f"{account}/{slug}", file_name=SOURCE_NAME, sha256=bundle["sha256"], is_private=True, version=1),
                   expected_input_versions={slug: dict(owner=account, version=1)})
        document = notebook(pinned, job)
        cell, = (entry for entry in document["cells"] if entry["cell_type"] == "code")
        old_import = "import behavioral.research.paired_sensory_native_gpu as worker"
        require(cell["source"].count(old_import) == 1, "Unexpected pinned bootstrap import")
        cell["source"] = cell["source"].replace(old_import, "import behavioral.research.constrained_brier_native_gpu as worker")
        notebook_path = directory / "native_images.ipynb"
        write_json(notebook_path, document)
        job["notebook_sha256"] = sha(notebook_path)
        metadata, _, _ = prepare_job(pinned)
        metadata.update(id=job["kernel_slug"], title=job["kernel_slug"].split("/")[1], code_file=notebook_path.name,
                        dataset_sources=[job["bundle_input"]["ref"]])
        require(metadata["is_private"] is True and metadata["enable_gpu"] is True
                and metadata["docker_image"] == pinned_runtime(job)["requested_docker_image"], "Pinned private GPU runtime changed")
        write_json(directory / "kernel-metadata.json", metadata)
        write_json(directory / "job-spec.json", job)
        verify_notebook_job(notebook_path, job)
        validate_private_source(job)
        prepare_job(job)
        jobs = dist / "jobs_manifest.json"
        write_json(jobs, dict(schema="parallel_vision_jobs_v1", run_id=run_id, round_id=ROUND, stage=plan["stage"], jobs=[job]))
        state = work / "deployment.json"
        write_json(state, dict(schema="parallel_vision_deployment_v1", run_id=run_id, jobs_manifest=str(jobs),
                               jobs={name: dict(ref=job["kernel_slug"], account=account, profile=job["profile"],
                                               version_number=None, status="PREPARED_NOT_SUBMITTED")}))
        result = work / "preparation.json"
        write_json(result, dict(schema=SCHEMA, status="prepared_not_submitted", recorded_at=datetime.now(timezone.utc).isoformat(),
                    source=bind(Path(__file__)), jobs_manifest=bind(jobs), initial_state=bind(state), state=bind(state),
                    pinned_parent=bind(pinned_proof), input_review=bind(review_path), source_bundle=bundle,
                    kernel_metadata={name: bind(directory / "kernel-metadata.json")}, notebook=bind(notebook_path),
                    prior_costs=review["prior_costs"], new_native_paths_planned=200,
                    remaining_forecast_bytes_including_512MiB_save_reserve=remaining, total_forecast_bytes=total,
                    source_uploads=0, notebook_submissions=0, held_human_outcomes_read=False))
    return bind(result)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--stamp", required=True)
    parser.add_argument("--account", choices=ACCOUNT_PROFILES, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.review, args.sha256, args.stamp, args.account)))


if __name__ == "__main__":
    main()

