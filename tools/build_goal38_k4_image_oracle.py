"""Audit and optionally stage one private K4 image oracle, entirely offline."""

from argparse import ArgumentParser
import ast
import base64
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import lzma
from pathlib import Path, PurePosixPath
import re
from shutil import disk_usage
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from tools.build_goal37_recurrence_jobs import parent_job
from tools.build_goal38_descriptive_native import LOCAL_SOURCE, bootstrap_notebook
from tools.build_goal38_k3_image_oracle import (
    ACCOUNT, BASE_ROOTS, JOURNAL_ALLOWANCE, LOCAL_METADATA_ALLOWANCE, MEMBERS, RESERVE, ROUND,
    ROOT, WORK, checked, require,
)
from tools.column_joint_source import verify_notebook_job
from tools.goal38_k4_oracle_worker_source import HELPER, MODULE, render
from tools.kaggle_parallel_vision import prepare_job, state_lock, write_json
from tools.protected_kinetic_api import bind, read, sha
from tools.upload_private_wang_bundles import validate


TASK = "4class"
KEY = "wang-g38-oracle-4c"
STAGE = "goal38_K4_image_oracle_coarse_share_R0"
BACKEND = "two_gpu_goal38_K4_image_oracle_R0_v1"
SCHEMA = "goal38_K4_image_oracle_notebook_preparation_v1"
SOURCE_SCHEMA = "goal38_K4_image_oracle_immutable_source_v1"
BASE_SHA = "3951846634cc9750a8ff44af2b5613f9ceb8890d8feea7789936491802430f9b"
PREPARATION_SHA = "40dac898ad255afd7e9f7fdd7977ebcca6f42d66bcba6ec53c562f8abd3cabc2"
RUNTIME_PROOF_SHA = "4ce54d480aa1bcc62b6d852137e18e29f1be2e15a087b6fcdb4990c4350bf566"
PROTECTED_EXISTING_BYTES = 573_571_072
OUTPUT_ALLOWANCE = 38 * 2**20
FIXTURES = "validation_evidence/protected_kinetics/"
SOURCE_FLAGS = ("contains_human_data", "human_outcomes_included", "contains_vision_weights",
                "human_response_targets_included")


def inputs(path, proof_path):
    prep_ref = dict(path=str(path.resolve()), sha256=PREPARATION_SHA)
    proof_ref = dict(path=str(proof_path.resolve()), sha256=RUNTIME_PROOF_SHA)
    prep, proof = read(checked(prep_ref, WORK)), read(checked(proof_ref, WORK))
    worker = render()
    require(prep["schema"] == "goal38_K4_image_oracle_offline_preparation_v1"
            and prep["status"] == "prepared_not_submitted" and prep["packed_groups"] == 8
            and prep["original_groups"] == 32 and prep["planned_candidate_paths"] == 80
            and proof["preparation"] == prep_ref and proof["status"] == "verified_offline_not_submitted"
            and proof["rendered_module"] == MODULE and proof["rendered_worker_sha256"] == sha256(worker).hexdigest()
            and proof["exact_schedule_paths"] == 80 and proof["paired_batches"] == 8
            and proof["synthetic_partial_and_tampered_gate_rejected"] is True
            and proof["actual_CUDA_packed_parity"] is False and proof["remote_actions"] == 0,
            "Use the exact local input and independently verified worker")
    require(checked(proof["generator"], ROOT).name == "goal38_k4_oracle_worker_source.py"
            and all(checked(ref, ROOT).is_file() for ref in proof["pinned_source"]),
            "The verified source inputs changed")
    anchor = prep["protected_anchor"]
    portable = {"oracle_input/" + Path(ref["path"]).name: ref for ref in prep["portable_files"]}
    portable.update({"oracle_anchor/activity.npz": anchor["raw"], "oracle_anchor/selected_readout.npz": anchor["readout"]})
    require(set(portable) == MEMBERS, "Portable inputs must be the five explicit oracle members")
    new = {name: checked(ref, WORK).read_bytes() for name, ref in portable.items()}
    new.update({name: (ROOT / name).read_bytes() for name in (*LOCAL_SOURCE, HELPER)})
    new[MODULE] = worker
    return prep_ref, prep, proof_ref, new


def fixture_member(name):
    return name in (FIXTURES + "index.json", FIXTURES + "report.json") or name.startswith(FIXTURES + "4class/")


def put(archive, name, data):
    archive.writestr(ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0)), data,
                     compress_type=ZIP_DEFLATED, compresslevel=6)


def make_archive(base, additions, prep_ref, proof_ref):
    parent = checked(dict(path=base["bundle_path"], sha256=BASE_SHA), WORK)
    require(base["bundle_sha256"] == BASE_SHA, "Wrong exact K4 pinned source")
    stream = BytesIO()
    retained = {}
    with ZipFile(parent) as original, ZipFile(stream, "w") as archive:
        prior = json.loads(original.read("source_manifest.json"))
        names = original.namelist()
        require(len(names) == len(set(names)) and set(names) == set(prior["files"]) | {"source_manifest.json"}
                and all(prior.get(flag) is False for flag in SOURCE_FLAGS), "Unsafe prior source inventory")
        for name, digest in sorted(prior["files"].items()):
            member = PurePosixPath(name)
            require(not member.is_absolute() and ".." not in member.parts and "\\" not in name,
                    "Unsafe member in verified source")
            if member.parts[0] not in BASE_ROOTS or not (member.suffix == ".py" or fixture_member(name)):
                continue
            raw = original.read(name)
            require(sha256(raw).hexdigest() == digest and name not in additions, "Pinned source byte mismatch")
            put(archive, name, raw)
            retained[name] = digest
        for name, raw in sorted(additions.items()):
            put(archive, name, raw)
            retained[name] = sha256(raw).hexdigest()
        manifest = dict(schema=SOURCE_SCHEMA, task=TASK, files=retained, pinned_parent_sha256=BASE_SHA,
                        local_input_preparation_sha256=prep_ref["sha256"], offline_worker_proof_sha256=proof_ref["sha256"],
                        derived_coarse_behavior_conditioned_rates=True,
                        **dict.fromkeys(SOURCE_FLAGS, False))
        raw = json.dumps(manifest, sort_keys=True).encode()
        put(archive, "source_manifest.json", raw)
    return stream.getvalue(), sha256(raw).hexdigest()


def audit_archive(payload, additions, fixture_index_sha):
    with ZipFile(BytesIO(payload)) as archive:
        entries = archive.infolist()
        manifest = json.loads(archive.read("source_manifest.json"))
        require(archive.testzip() is None and len(entries) == 1 + len(manifest["files"])
                and set(archive.namelist()) == set(manifest["files"]) | {"source_manifest.json"}
                and all(sha256(archive.read(name)).hexdigest() == digest for name, digest in manifest["files"].items())
                and all(archive.read(name) == raw for name, raw in additions.items())
                and all(manifest.get(flag) is False for flag in SOURCE_FLAGS), "Reopened ZIP differs from its manifest")
        non_code = {entry.filename for entry in entries if not entry.filename.endswith(".py")}
        require(non_code - {"source_manifest.json"} - MEMBERS == {name for name in non_code if fixture_member(name)}
                and manifest["files"][FIXTURES + "index.json"] == fixture_index_sha,
                "Only whitelisted fixture and oracle data may be included")
        return dict(members=len(entries), non_code_members=sorted(non_code), source_hashes_verified=True,
                    import_scratch_bytes=sum(entry.file_size for entry in entries))


def notebook(base, job):
    doc = bootstrap_notebook(base, job)
    cell, = (row for row in doc["cells"] if row["cell_type"] == "code")
    previous = "import behavioral.research.goal38_descriptive_native_gpu as worker"
    requested = "import " + MODULE.removesuffix(".py").replace("/", ".") + " as worker"
    require(cell["source"].count(previous) == 1 and requested not in cell["source"], "Pinned K4 bootstrap differs")
    cell["source"] = cell["source"].replace(previous, requested)
    declaration, = (node for node in ast.parse(cell["source"]).body if isinstance(node, ast.Assign)
                    and len(node.targets) == 1 and getattr(node.targets[0], "id", None) == "JOB")
    literal, = (call.args[0].value for call in ast.walk(declaration.value) if isinstance(call, ast.Call)
                and isinstance(call.func, ast.Attribute) and call.func.attr == "b64decode")
    require(json.loads(lzma.decompress(base64.b64decode(literal, validate=True))) == job,
            "Actual embedded notebook job is not the planned immutable contract")
    return doc


def package_import(payload, fixture_index_sha):
    """Import only from an extracted copy and load the exact CPU fixture index."""
    with TemporaryDirectory(prefix="goal38-k4-zip-audit-", dir=WORK) as tmp:
        root = Path(tmp).resolve(strict=True)
        require(root.is_relative_to(WORK.resolve()), "Isolated package scratch escaped project work")
        with ZipFile(BytesIO(payload)) as archive:
            for name in archive.namelist():
                target = (root / name).resolve()
                require(target.is_relative_to(root), "Archive path escaped the isolated package")
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as stream:
                    stream.write(archive.read(name))
        script = '''from pathlib import Path
from hashlib import sha256
import sys
root = Path(sys.argv[1])
sys.path.insert(0, str(root))
from behavioral.research import goal38_k4_image_oracle_gpu as worker
from decision.protected_kinetic_validation import load_index
assert Path(worker.__file__).is_relative_to(root)
assert worker.PATHS == 80 and worker.PACKS == 8 and worker.configuration().n_choices == 4
ref = root/'validation_evidence/protected_kinetics'
assert sha256((ref/'index.json').read_bytes()).hexdigest() == sys.argv[2]
_, k4 = load_index(ref, 4)
print(len(k4['cases']))
'''
        result = subprocess.run([sys.executable, "-I", "-B", "-c", script, str(root), fixture_index_sha],
                                cwd=root, capture_output=True, text=True, timeout=30, check=False)
        require(result.returncode == 0 and result.stdout.strip() == "3",
                "Extracted source or archived K4 fixtures did not import: " + result.stderr[-1600:])
    return dict(portable_imports=True, cpu_fixture_cases=3, isolated_zip_import=True, actual_cuda_checked=False)


def planned_job(base, prep, additions, manifest_sha, payload, stamp):
    run_id = "goal38-oracle-k4-" + stamp
    work = WORK / "kaggle_parallel_vision" / run_id
    dist = ROOT / "dist/kaggle_parallel_vision" / run_id
    directory = dist / KEY
    bundle = work / "source.zip"
    digest = sha256(payload).hexdigest()
    slug = "g38-oracle-k4-src-" + digest[:12]
    keep = ("profiles", "packages", "gpu_required", "requested_machine_shape", "expected_checkpoint_sha256",
            "synaptic_CPU_reference", "CPU_portable_index_sha256", "execution_time_authorization",
            "required_docker_image", "required_nvcc_version")
    job = {key: base[key] for key in keep}
    plan = json.loads(additions["oracle_input/plan.json"])
    anchor, scope = prep["protected_anchor"], plan["scope"]
    raw = dict(relative_path="oracle_anchor/activity.npz", sha256=anchor["raw"]["sha256"],
               ref=anchor["archived_ref"], version=anchor["archived_version"], batch=anchor["archived_batch"])
    job.update(job=KEY, account=ACCOUNT, profile=ACCOUNT, directory=str(directory), run_id=run_id,
               round_id=ROUND, stage=STAGE, kernel_slug=f"{ACCOUNT}/{KEY}-{stamp}", tasks=[TASK], n_choices=4,
               native_execution=BACKEND, native_plan=plan, native_seed=scope["neural_seed"],
               circuit_variant=scope["circuit_variant"], decision_readout=scope["decision_readout"],
               required_GPU_workers=2, expected_version_number=1, stimulus_envelope_ms=1050.,
               operation="paired_K4_image_oracle_R0", family="Goal38 K4 target-informed input diagnostic",
               sensory_kind="prepared_image_oracle_rates", new_native_image_paths=80,
               native_technical_packed_paths=80, native_full_anchor_replays=3,
               image_oracle=dict(relative_directory="oracle_input", manifest_sha256=sha256(additions["oracle_input/manifest.json"]).hexdigest()),
               protected_anchor=dict(raw=raw, readout=dict(relative_path="oracle_anchor/selected_readout.npz",
                                                           sha256=anchor["readout"]["sha256"]), items=anchor["items"]),
               human_data_uploaded=False, raw_human_records_included=False, human_fitting=False, recurrent_fitting=False,
               coupling_fitting=False, snn_training=False, connector_weights_changed=False, same_cohort_target_informed=True,
               contains_coarse_aggregate_behavior=True, candidate_eligible_as_final_model=False,
               no_automatic_next_stage=True, no_automatic_retry=True, software_gpu_account_cap_seconds=None,
               software_notebook_cap_seconds=None, platform_notebook_limit_seconds=43200,
               bundle_path=str(bundle), bundle_sha256=digest, source_manifest_sha256=manifest_sha,
               bundle_input=dict(ref=f"{ACCOUNT}/{slug}", file_name="goal38_K4_image_oracle_source.bin",
                                 sha256=digest, is_private=True, version=1),
               expected_input_versions={slug: dict(owner=ACCOUNT, version=1)})
    return work, dist, job


def build(input_path, proof_path, stamp, stage):
    require(re.fullmatch(r"\d{8}t\d{6}z", stamp), "Use a fresh UTC run stamp")
    prep_ref, prep, proof_ref, additions = inputs(input_path, proof_path)
    base, prior = parent_job(TASK)
    payload, manifest_sha = make_archive(base, additions, prep_ref, proof_ref)
    fixture_index_sha = base["CPU_portable_index_sha256"]
    audit = audit_archive(payload, additions, fixture_index_sha)
    work, dist, job = planned_job(base, prep, additions, manifest_sha, payload, stamp)
    doc = notebook(base, job)
    staged_bytes = len(payload) + LOCAL_METADATA_ALLOWANCE
    peak = PROTECTED_EXISTING_BYTES + max(staged_bytes, audit["import_scratch_bytes"] + LOCAL_METADATA_ALLOWANCE)
    future = PROTECTED_EXISTING_BYTES + staged_bytes + OUTPUT_ALLOWANCE + JOURNAL_ALLOWANCE
    available = disk_usage(WORK).free
    forecast = dict(package_bytes=len(payload), package_sha256=job["bundle_sha256"],
                    protected_existing_bytes_including_shared_reserve=PROTECTED_EXISTING_BYTES,
                    minimum_free_bytes_for_local_stage=peak, minimum_free_bytes_with_future_K4_outputs=future,
                    current_free_bytes=available, staging_headroom_bytes=available-peak,
                    future_run_headroom_bytes=available-future, future_K4_outputs_and_journal_bytes=OUTPUT_ALLOWANCE+JOURNAL_ALLOWANCE,
                    archive_manifest_audited=True, new_remote_submissions=0, source_uploads=0)
    if not stage or available < peak:
        return dict(status="forecast_only", **forecast)
    import_proof = package_import(payload, fixture_index_sha)
    require(not work.exists() and not dist.exists(), "Use a fresh run directory")
    if disk_usage(WORK).free < PROTECTED_EXISTING_BYTES + staged_bytes:
        return dict(status="forecast_only_storage_changed", **forecast)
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
        metadata, _, _ = prepare_job(base)
        metadata.update(id=job["kernel_slug"], title=job["kernel_slug"].split("/")[1], code_file=notebook_path.name,
                        dataset_sources=[job["bundle_input"]["ref"]])
        require(metadata["is_private"] is True and metadata["enable_gpu"] is True
                and metadata["machine_shape"] == "NvidiaTeslaT4" and metadata["docker_image"] == job["required_docker_image"]
                and metadata["docker_image_pinning_type"] == "original"
                and metadata["kernel_sources"] == metadata["competition_sources"] == [], "Pinned private GPU metadata changed")
        metadata_path = directory / "kernel-metadata.json"
        write_json(metadata_path, metadata)
        write_json(directory / "job-spec.json", job)
        verify_notebook_job(notebook_path, job)
        validate(job)
        _, _, fingerprint = prepare_job(job)
        jobs = dist / "jobs_manifest.json"
        write_json(jobs, dict(schema="parallel_vision_jobs_v1", run_id=job["run_id"], round_id=ROUND, stage=STAGE, jobs=[job]))
        state = work / "deployment.json"
        write_json(state, dict(schema="parallel_vision_deployment_v1", run_id=job["run_id"], jobs_manifest=str(jobs),
                               jobs={KEY: dict(ref=job["kernel_slug"], account=ACCOUNT, profile=ACCOUNT, version_number=None,
                                               status="PREPARED_NOT_SUBMITTED")}))
        remaining = disk_usage(WORK).free
        require(remaining >= PROTECTED_EXISTING_BYTES, "Existing-run backup reservation no longer available")
        record = work / "preparation.json"
        validation = work / "package_validation_01.json"
        write_json(record, dict(schema=SCHEMA, task=TASK, status="prepared_not_submitted", builder=bind(__file__),
                               recorded_at=datetime.now(timezone.utc).isoformat(), input_preparation=prep_ref,
                               offline_worker_verification=proof_ref, pinned_parent=bind(prior), jobs_manifest=bind(jobs),
                               state=bind(state), initial_state=bind(state), notebook=bind(notebook_path),
                               kernel_metadata={KEY: bind(metadata_path)}, source_bundle=bind(bundle),
                               source_manifest_sha256=manifest_sha, notebook_source_fingerprint=fingerprint,
                               native_paths_planned=80, technical_packed_batches=8, native_candidate_batches=8,
                               remaining_forecast_bytes_including_512MiB_save_reserve=RESERVE+OUTPUT_ALLOWANCE+JOURNAL_ALLOWANCE,
                               source_ref=job["bundle_input"]["ref"], expected_kernel_ref=job["kernel_slug"], expected_version=1,
                               package_validation_path=str(validation), free_after_bytes=remaining,
                               future_launch_storage_check_required=True, actual_packed_cuda_parity="pending_hard_gate",
                               raw_human_data_included=False, derived_coarse_behavior_included=True, goal_complete=False,
                               **forecast))
        write_json(validation, dict(schema="goal38_K4_image_oracle_package_validation_v1", status="verified_offline_not_submitted",
                                    preparation=bind(record), archive=bind(bundle), notebook=bind(notebook_path),
                                    prior_offline_verification=proof_ref, source_manifest_sha256=manifest_sha,
                                    raw_human_data_included=False, derived_coarse_behavior_included=True,
                                    actual_packed_cuda_parity=False, remote_actions=0, **audit, **import_proof))
    return dict(status="prepared_not_submitted", preparation=bind(record), package_validation=bind(validation), **forecast)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--input-preparation", type=Path, required=True)
    parser.add_argument("--offline-proof", type=Path, required=True)
    parser.add_argument("--stamp", required=True)
    parser.add_argument("--stage-if-safe", action="store_true")
    args = parser.parse_args()
    print(json.dumps(build(args.input_preparation, args.offline_proof, args.stamp, args.stage_if_safe)))
