"""Build a private, pinned Goal38 native notebook for one full task."""

from argparse import ArgumentParser
import ast
import base64
import lzma
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re
import shutil
from zipfile import ZIP_DEFLATED, ZipFile

from behavioral.research.descriptive_native_contract import BACKEND, CIRCUIT_VARIANT, PROTECTED, dispatch
from tools.build_goal37_recurrence_jobs import parent_job
from tools.column_joint_source import verify_notebook_job
from tools.goal38_native_worker_source import MODULE, render
from tools.kaggle_parallel_vision import prepare_job, state_lock, write_json
from tools.protected_kinetic_api import bind, read, sha
from tools.upload_private_wang_bundles import validate


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent / "work"
ROUND = "20261031t201300z"
SCHEMA = "goal38_descriptive_native_preparation_v1"
ACCOUNT = "yasharrs"
SOURCE_NAME = "goal38_descriptive_native_source.bin"
RESERVE = 512 * 2**20
JOURNAL_ALLOWANCE = 5 * 2**20
OUTPUT_ALLOWANCE = {"3class": 41 * 2**20, "4class": 48 * 2**20}
LOCAL_SOURCE = ("behavioral/research/descriptive_native_contract.py", "bridge/descriptive_native_capsule.py")
DROP_EXPERIMENT_DATA = {"column_joint_evidence", "class_shared_evidence", "input_anchor", "evidence_inputs",
                        "constrained_evidence", "protected_connector_anchor"}


def require(test, message):
    if not test:
        raise ValueError(message)


def checked(spec):
    path = Path(spec["path"]).resolve(strict=True)
    require(bind(path) == spec, f"Bound source changed: {path.name}")
    return path


def write_archive(destination, base, selected, review, task):
    parent = Path(base["bundle_path"])
    require(sha(parent) == base["bundle_sha256"], "Pinned parent bundle changed")
    additions = {
        MODULE: render(),
        **{name: (ROOT / name).read_bytes() for name in LOCAL_SOURCE},
        "descriptive_evidence/manifest.json": checked(selected["manifest"]).read_bytes(),
        "descriptive_evidence/evidence.npz": checked(selected["evidence"]).read_bytes(),
        selected["protected_anchor"]["raw"]["relative_path"]: checked(selected["anchor_sources"]["raw"]).read_bytes(),
        selected["protected_anchor"]["readout"]["relative_path"]: checked(selected["anchor_sources"]["readout"]).read_bytes(),
    }
    with ZipFile(parent) as original, ZipFile(destination, "x", compression=ZIP_DEFLATED, compresslevel=6) as out:
        manifest = json.loads(original.read("source_manifest.json"))
        require(len(original.namelist()) == len(set(original.namelist()))
                and set(original.namelist()) == set(manifest["files"]) | {"source_manifest.json"}
                and all(manifest.get(flag) is False for flag in
                    ("contains_human_data", "human_outcomes_included", "contains_vision_weights", "human_response_targets_included")),
                "Pinned parent archive has unexpected inputs")
        entries = {}
        for name, digest in sorted(manifest["files"].items()):
            path = PurePosixPath(name)
            require(not path.is_absolute() and ".." not in path.parts, "Unsafe pinned source path")
            if path.parts[0] in DROP_EXPERIMENT_DATA:
                continue
            data = original.read(name)
            require(sha256(data).hexdigest() == digest and name not in additions, f"Pinned member changed: {name}")
            out.writestr(name, data)
            entries[name] = digest
        for name, data in sorted(additions.items()):
            path = PurePosixPath(name)
            require(not path.is_absolute() and ".." not in path.parts, "Unsafe new member")
            out.writestr(name, data)
            entries[name] = sha256(data).hexdigest()
        spec = dict(schema="goal38_descriptive_native_source_v1", task=task, files=entries,
                    pinned_parent_sha256=base["bundle_sha256"], input_review=review["sha256"],
                    full_corpus_descriptive_scope=True, contains_human_data=False, human_outcomes_included=False,
                    contains_vision_weights=False, human_response_targets_included=False)
        manifest_bytes = json.dumps(spec, sort_keys=True).encode("utf-8")
        out.writestr("source_manifest.json", manifest_bytes)
    with ZipFile(destination) as source:
        require(source.testzip() is None, "Immutable package CRC mismatch")
    return bind(destination), sha256(manifest_bytes).hexdigest()


def bootstrap_notebook(base, job):
    metadata, _, _ = prepare_job(base)
    parent = Path(base["directory"]) / metadata["code_file"]
    verify_notebook_job(parent, base)
    doc = read(parent)
    cell, = (row for row in doc["cells"] if row["cell_type"] == "code")
    code = "".join(cell["source"])
    assignment, = (node for node in ast.parse(code).body if isinstance(node, ast.Assign)
                    and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                    and node.targets[0].id == "JOB")
    module = {"3class": "temporal_contrast_gpu", "4class": "column_joint_gpu"}[job["tasks"][0]]
    old = f"import behavioral.research.{module} as worker"
    require(code.count(old) == 1 and "pinned_cuda_environment.json" in code
            and "code/'validation_evidence/protected_kinetics'" in code,
            "Exact task-specific pinned bootstrap required")
    payload = base64.b64encode(lzma.compress(json.dumps(job, sort_keys=True, separators=(",", ":")).encode())).decode()
    lines = code.splitlines(keepends=True)
    updated = ("".join(lines[:assignment.lineno-1]) + f"JOB=json.loads(lzma.decompress(base64.b64decode({payload!r})))\n"
               + "".join(lines[assignment.end_lineno:]))
    cell["source"] = updated.replace(old, "import behavioral.research.goal38_descriptive_native_gpu as worker")
    ast.parse(cell["source"])
    return doc


def build(inputs_path, digest, task, stamp):
    require(sha(inputs_path) == digest and re.fullmatch(r"\d{8}t\d{6}z", stamp) is not None,
            "Bind exact inputs and choose a fresh UTC stamp")
    inputs = read(inputs_path)
    require(inputs["schema"] == "goal38_descriptive_native_inputs_v1"
            and inputs["status"] == "inputs_verified_not_submitted", "Verified native inputs required")
    prepared = inputs["tasks"][task]
    plan = read(checked(prepared["plan"]))
    dispatch(plan)
    require(plan["task"] == task and prepared["paths"] == PROTECTED[task]["images"]
            and len(plan["batches"]) == prepared["canonical_batches"], "Full task coverage changed")
    base, parent_proof = parent_job(task)
    pending_bytes = RESERVE + OUTPUT_ALLOWANCE[task] + JOURNAL_ALLOWANCE
    require(shutil.disk_usage(WORK).free >= pending_bytes + 12*2**20, "Insufficient source and output storage")
    run_id = "goal38-native-" + task + "-" + stamp
    work = WORK / "kaggle_parallel_vision" / run_id
    dist = ROOT / "dist/kaggle_parallel_vision" / run_id
    with state_lock(work.with_suffix(".lock")):
        require(not work.exists() and not dist.exists(), "Use a fresh immutable run ID")
        work.mkdir()
        dist.mkdir()
        review = bind(checked(prepared["input_review"]))
        bundle, manifest_sha = write_archive(work/"source.zip", base, prepared, review, task)
        require(shutil.disk_usage(work).free >= pending_bytes, "Source consumed the output reserve")
        key = "wang-g38-" + task[0] + "c"
        directory = dist / key
        directory.mkdir()
        slug = "g38-src-" + bundle["sha256"][:12]
        fields = ("n_choices", "tasks", "profiles", "expected_checkpoint_sha256", "packages", "gpu_required",
                  "required_docker_image", "required_nvcc_version", "requested_machine_shape",
                  "synaptic_CPU_reference", "CPU_portable_index_sha256", "execution_time_authorization")
        job = {field: base[field] for field in fields}
        readout = dict(rule="gated_sustained_same_winner", threshold_hz=20., margin_hz=0., dwell_ms=50.,
                       gate_fraction=PROTECTED[task]["gate"])
        job.update(job=key, account=ACCOUNT, profile=ACCOUNT, directory=str(directory), run_id=run_id,
                   round_id=ROUND, stage=plan["stage"], kernel_slug=f"{ACCOUNT}/{key}-{stamp}",
                   family="Goal38 shared-connector descriptive full-corpus pilot",
                   operation="paired_native_head_transfer_R0", circuit_variant=CIRCUIT_VARIANT,
                   native_execution=BACKEND, native_plan=plan, native_seed=plan["neural_seed"], decision_readout=readout,
                   required_GPU_workers=2, new_native_image_paths=prepared["paths"], native_control_paths=40,
                   native_anchor_paths=30, expected_version_number=1, stimulus_envelope_ms=1050.,
                   sensory_kind="prepared_evidence_capsule", protected_anchor=prepared["protected_anchor"],
                   descriptive_evidence=dict(relative_directory="descriptive_evidence", manifest_sha256=prepared["manifest"]["sha256"]),
                   human_supervised_connector=True, full_corpus_descriptive_scope=True, connector_weights_changed=True,
                   varied_sensory_parameters=["descriptive_head"], human_data_uploaded=False, raw_human_records_included=False,
                   recurrent_fitting=False, coupling_fitting=False, snn_training=False, human_fitting=False,
                   no_automatic_next_stage=True, software_gpu_account_cap_seconds=None, software_notebook_cap_seconds=None,
                   platform_notebook_limit_seconds=43200, bundle_path=bundle["path"], bundle_sha256=bundle["sha256"],
                   source_manifest_sha256=manifest_sha, bundle_input=dict(ref=f"{ACCOUNT}/{slug}", file_name=SOURCE_NAME,
                   sha256=bundle["sha256"], is_private=True, version=1), expected_input_versions={slug:dict(owner=ACCOUNT, version=1)})
        doc = bootstrap_notebook(base, job)
        nb = directory/"native_images.ipynb"
        write_json(nb, doc)
        job["notebook_sha256"] = sha(nb)
        metadata, _, _ = prepare_job(base)
        metadata.update(id=job["kernel_slug"], title=job["kernel_slug"].split("/")[1], code_file=nb.name,
                        dataset_sources=[job["bundle_input"]["ref"]])
        require(metadata["is_private"] is True and metadata["enable_gpu"] is True
                and metadata["docker_image"] == job["required_docker_image"], "Pinned private GPU metadata differs")
        metadata_path = directory/"kernel-metadata.json"
        write_json(metadata_path, metadata)
        write_json(directory/"job-spec.json", job)
        verify_notebook_job(nb, job)
        validate(job)
        prepare_job(job)
        jobs = dist/"jobs_manifest.json"
        write_json(jobs, dict(schema="parallel_vision_jobs_v1", run_id=run_id, round_id=ROUND, stage=plan["stage"], jobs=[job]))
        state = work/"deployment.json"
        write_json(state, dict(schema="parallel_vision_deployment_v1", run_id=run_id, jobs_manifest=str(jobs),
                               jobs={key: dict(ref=job["kernel_slug"], account=ACCOUNT, profile=ACCOUNT,
                                               version_number=None, status="PREPARED_NOT_SUBMITTED")}))
        proof = work/"preparation.json"
        write_json(proof, dict(schema=SCHEMA, status="prepared_not_submitted", task=task,
                    recorded_at=datetime.now(timezone.utc).isoformat(), builder=bind(Path(__file__)),
                    worker_generator=bind(ROOT/"tools/goal38_native_worker_source.py"),
                    goal=bind(ROOT/"research/HUMAN_FIT_GOAL_20261111_v38.json"), pinned_parent=bind(parent_proof),
                    input_preparation=bind(inputs_path), input_review=review, native_plan=prepared["plan"],
                    jobs_manifest=bind(jobs), state=bind(state), initial_state=bind(state), notebook=bind(nb),
                    source_bundle=bundle, kernel_metadata={key:bind(metadata_path)},
                    native_paths_planned=prepared["paths"], control_and_replay_batches=4,
                    remaining_forecast_bytes_including_512MiB_save_reserve=pending_bytes,
                    prior_costs=[bind(ROOT/"research/GOAL38_NATIVE_READINESS_20261111.json")],
                    new_remote_submissions=0, human_data_uploaded=False, goal_complete=False))
    return bind(proof)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--input-preparation", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--task", choices=PROTECTED, required=True)
    parser.add_argument("--stamp", required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.input_preparation, args.sha256, args.task, args.stamp)))


if __name__ == "__main__":
    main()

