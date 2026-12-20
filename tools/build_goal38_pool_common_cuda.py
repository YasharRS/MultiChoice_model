"""Build an immutable, local-only K3 pool-common CUDA canary package."""
from argparse import ArgumentParser
import ast
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import re
from shutil import disk_usage
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from behavioral.research.descriptive_native_contract import physical_parameters
from tools.build_goal37_recurrence_jobs import parent_job
from tools.build_goal38_descriptive_native import bootstrap_notebook
from tools.column_joint_source import verify_notebook_job
from tools.kaggle_parallel_vision import prepare_job, state_lock, write_json
from tools.protected_kinetic_api import bind, read, sha
from tools.upload_private_wang_bundles import validate


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent / "work"
PARALLEL = WORK / "kaggle_parallel_vision"
PRIOR = PARALLEL / "goal38-oracle-k3-20261111t063724z"
PRIOR_ARCHIVE_SHA = "0ead57e600ebd90b8eeb3eccbd504bdca9dab602519bac667345c8de97d66015"
PRIOR_REVIEW_SHA = "4b1d2fb69bfc2d8ab0596865ebd14afc980415060612f894ef22d740d527ef43"
CPU_RESULT = WORK / "pooled_human_fit_20261111_v38/K3_pool_common_native_cpu_02.json"
CPU_RESULT_SHA = "16373d97f1407958fa63adb06be06db17e24e9569af27e087e26e2281e33c83d"
WORKER = "behavioral/research/goal38_pool_common_cuda.py"
MODE_HOOK = "decision/goal38_pool_common_sensory.py"
BACKEND = "goal38_k3_pool_common_cuda_canary_v1"
ACCOUNT = "yasharrs"
KEY = "wang-g38-pool-3c"
ROUND = "20261031t201300z"
RAW = {"relative_path": "oracle_anchor/activity.npz",
       "sha256": "d9da3c7bde398c9e4e1e7d441324a3430158d2d1df0502addbe4f6bf2bf39914",
       "ref": "aahm18766/wang-g33ax-3c-t11-20261104t233000z", "version": 1, "batch": 5}
READOUT = {"relative_path": "oracle_anchor/selected_readout.npz",
           "sha256": "59037acfe28be24f1dee290e03e095a18ac632bb28116446a12c19bf075094e7"}
ANCHOR = {"raw": RAW, "readout": READOUT}
PRIVATE_FLAGS = ("contains_human_data", "human_outcomes_included",
                 "human_response_targets_included", "contains_vision_weights")
SOURCE_ROOTS = {"behavioral", "bridge", "decision", "tools"}
MIB = 2**20
LOCAL_METADATA = 2 * MIB
SAVE_RESERVE = 512 * MIB
PUBLISHED_OUTPUTS = 12 * MIB
JOURNAL = 5 * MIB


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check(ref, root):
    path = Path(ref["path"]).resolve(strict=True)
    require(path.is_relative_to(root.resolve()) and bind(path) == ref,
            "Changed or out-of-scope input " + path.name)
    return path


def allowed(name):
    member = PurePosixPath(name)
    require(not member.is_absolute() and member.as_posix() == name and "\\" not in name
            and ".." not in member.parts and "." not in member.parts and ":" not in name,
            "Unsafe member in the immutable source")
    if member.parts[0] in SOURCE_ROOTS:
        return member.suffix == ".py"
    if name in (RAW["relative_path"], READOUT["relative_path"]):
        return True
    kinetic = "validation_evidence/protected_kinetics/"
    return (name in (kinetic + "index.json", kinetic + "report.json")
            or member.parent.as_posix() == kinetic + "3class" and member.suffix == ".npz")


def parent_archive():
    path = PRIOR / "source.zip"
    archive_ref = {"path": str(path), "sha256": PRIOR_ARCHIVE_SHA}
    proof_ref = {"path": str(PRIOR / "package_validation_01.json"), "sha256": PRIOR_REVIEW_SHA}
    check(archive_ref, WORK)
    proof = read(check(proof_ref, WORK))
    require(proof["archive"] == archive_ref and proof["zip_CRC_verified"] is True
            and proof["portable_worker_preflight_replayed"] is True,
            "Expected the independently verified exact K3 oracle archive")
    return path, archive_ref, proof_ref, proof["manifest_sha256"]


def cpu_proof():
    proof_ref = {"path": str(CPU_RESULT), "sha256": CPU_RESULT_SHA}
    result = read(check(proof_ref, WORK))
    registration = read(check(result["registration"], WORK))
    mode = [ref for ref in registration["sources"] if Path(ref["path"]) == ROOT / MODE_HOOK]
    require(result["status"] == "verified_full_circuit_cpu_fixture" and result["native_gpu_paths"] == 0
            and result["human_outcomes_read"] is False and registration["rho"] == "1/239"
            and len(mode) == 1 and result["measurements"]["forced_volley_events"] == 240
            and all(result["measurements"][name] for name in (
                "zero_mode_exact", "non_target_input_exact", "unaffected_replica_exact")),
            "Use the exact full-circuit CPU transport proof and hook")
    check(mode[0], ROOT)
    return proof_ref, mode[0]


def packed_source(archive_path, parent_manifest_sha, mode_ref):
    with ZipFile(archive_path) as original:
        raw_manifest = original.read("source_manifest.json")
        manifest = json.loads(raw_manifest)
        hashes = manifest["files"]
        require(sha256(raw_manifest).hexdigest() == parent_manifest_sha
                and len(original.namelist()) == len(set(original.namelist()))
                and set(original.namelist()) == set(hashes) | {"source_manifest.json"}
                and all(manifest.get(key) is False for key in PRIVATE_FLAGS),
                "Parent inventory or scope changed")

        def get(name):
            data = original.read(name)
            require(sha256(data).hexdigest() == hashes[name], "Immutable parent member differs: " + name)
            return data

        scope = json.loads(get("oracle_input/plan.json"))["scope"]
        require(scope["task"] == "3class" and scope["neural_seed"] == 2026110201
                and scope["rate_window_ms"] == [50.0, 1050.0] and scope["simulation_ms"] == 3000.0
                and scope["dt_ms"] == .1 and scope["method"] == "Euler" and scope["dtype"] == "float64"
                and scope["full_neurons_per_replica"] == 2000 and scope["replicas_per_device"] == 20,
                "Protected K3 temporal or physical identity changed")
        physical_parameters({"task": "3class", "batches": [{"setting": scope["original_parent_setting"]}]})
        require(all(hashes[spec["relative_path"]] == spec["sha256"] for spec in ANCHOR.values())
                and all(hashes[name] == value for name, value in manifest["exact_archived_t11_graph"].items()),
                "Archived anchor or protected source graph differs")
        files = {name: get(name) for name in hashes if allowed(name)}
    require(all(spec["relative_path"] in files for spec in ANCHOR.values())
            and all(name in files for name in manifest["exact_archived_t11_graph"])
            and MODE_HOOK not in files and WORKER not in files,
            "New modules and every pinned graph and anchor file are required")
    files[MODE_HOOK] = check(mode_ref, ROOT).read_bytes()
    files[WORKER] = (ROOT / WORKER).read_bytes()
    ast.parse(files[WORKER], filename=WORKER)
    inventory = {name: sha256(value).hexdigest() for name, value in sorted(files.items())}
    source_manifest = dict(schema="goal38_K3_pool_common_cuda_source_v1", files=inventory,
                           pinned_parent_sha256=PRIOR_ARCHIVE_SHA,
                           **{name: False for name in PRIVATE_FLAGS})
    raw_manifest = json.dumps(source_manifest, sort_keys=True).encode("utf-8")
    stream = BytesIO()
    with ZipFile(stream, "w", compression=ZIP_DEFLATED, compresslevel=6) as output:
        for name, data in sorted({**files, "source_manifest.json": raw_manifest}.items()):
            output.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED, compresslevel=6)
    payload = stream.getvalue()
    with ZipFile(BytesIO(payload)) as reopened:
        require(reopened.testzip() is None and set(reopened.namelist()) == set(inventory) | {"source_manifest.json"}
                and reopened.read("source_manifest.json") == raw_manifest
                and all(sha256(reopened.read(name)).hexdigest() == digest for name, digest in inventory.items()),
                "Reopened package CRC, bytes, or inventory differs")
    return payload, sha256(raw_manifest).hexdigest(), inventory, scope


def notebook(parent, job):
    document = bootstrap_notebook(parent, job)
    cell, = (row for row in document["cells"] if row["cell_type"] == "code")
    heading, = (row for row in document["cells"] if row["cell_type"] == "markdown")
    heading["source"] = ("# Goal38 three-choice CUDA transport test\n"
                         "Replay the original 20-circuit anchor and verify a sensory event in two full circuits. "
                         "This technical test uses no human responses and produces no new behavioral paths.")
    source = cell["source"]
    old_import = "import behavioral.research.goal38_descriptive_native_gpu as worker"
    old_root = "code=root/'wang_code'/JOB['bundle_sha256'][:16]"
    require(source.count(old_import) == source.count(old_root) == 1,
            "Only the verified pinned notebook import and temporary extraction path may change")
    source = source.replace(old_import, "import behavioral.research.goal38_pool_common_cuda as worker")
    source = source.replace(old_root, "code=Path('/kaggle/temp')/'wang_code'/JOB['bundle_sha256'][:16]")
    ast.parse(source)
    cell["source"] = source
    return document


def portable_cpu_preflight(source, job, directory):
    """Run the exact packaged preflight with no imports from the local checkout."""
    script = """
import json
from pathlib import Path
import sys

code = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(code))
from behavioral.research import goal38_pool_common_cuda as worker
from decision import protected_kinetic_validation as kinetics
job = json.loads(Path(sys.argv[2]).read_bytes())
assert Path(worker.__file__).resolve().is_relative_to(code)
assert Path(kinetics.__file__).resolve().is_relative_to(code)
physical, anchor = worker.preflight(job, code)
index, task = kinetics.load_index(code / 'validation_evidence/protected_kinetics', 3)
assert anchor['pool_counts'].shape == (20, 3, 30000)
assert task['config']['batch_size'] == 2
print(json.dumps(dict(archived_anchor_slots=20, protected_CPU_cases=len(task['cases']),
                      physical_circuit=physical.to_dict(), actual_CUDA=False)))
"""
    with TemporaryDirectory(prefix="k3-pool-preflight-", dir=directory) as temporary:
        root = Path(temporary).resolve(strict=True)
        require(root.parent == directory.resolve(), "Temporary validation directory escaped its local run")
        with ZipFile(source) as archive:
            for name in archive.namelist():
                target = (root / name).resolve()
                require(target.is_relative_to(root) and (name == "source_manifest.json" or allowed(name)),
                        "Portable validation source escaped its inventory")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(archive.read(name))
        spec = root / "local_validation_job.json"
        spec.write_text(json.dumps(job), encoding="utf-8")
        process = subprocess.run([sys.executable, "-I", "-B", "-X", "utf8", "-c", script, str(root), str(spec)],
                                 cwd=root, capture_output=True, encoding="utf-8", check=False, timeout=60)
        if process.returncode:
            raise ValueError("Packaged worker preflight failed:\n" + process.stderr[-4000:])
    result = json.loads(process.stdout)
    require(result["archived_anchor_slots"] == 20 and result["protected_CPU_cases"] == 5
            and result["physical_circuit"] == job["physical_setting"]["circuit"]
            and result["actual_CUDA"] is False, "Portable preflight verification result differs")
    return result


def build(stamp):
    require(re.fullmatch(r"\d{8}t\d{6}z", stamp), "Use a fresh UTC stamp")
    archive, archive_ref, archive_proof, manifest_sha = parent_archive()
    cpu_result, mode_ref = cpu_proof()
    parent, pinned_parent = parent_job("3class")
    payload, new_manifest_sha, members, scope = packed_source(archive, manifest_sha, mode_ref)
    with ZipFile(BytesIO(payload)) as archived:
        preflight_scratch = sum(info.file_size for info in archived.infolist()) + LOCAL_METADATA
    local_required = len(payload) + preflight_scratch + LOCAL_METADATA
    pending = SAVE_RESERVE + PUBLISHED_OUTPUTS + JOURNAL
    free_before = disk_usage(WORK).free
    require(free_before >= local_required,
            f"Local package requires {local_required:,} bytes; free space is {free_before:,}")
    run_id = "goal38-pool-common-k3-" + stamp
    work = PARALLEL / run_id
    dist = ROOT / "dist/kaggle_parallel_vision" / run_id
    directory = dist / KEY
    with state_lock(work.with_suffix(".lock")):
        require(not work.exists() and not dist.exists(), "Use a fresh immutable run ID")
        work.mkdir()
        directory.mkdir(parents=True)
        source = work / "source.zip"
        with source.open("xb") as stream:
            stream.write(payload)
        bundle = bind(source)
        require(bundle["sha256"] == sha256(payload).hexdigest(), "Source ZIP write changed bytes")
        slug = "g38-pool-src-" + bundle["sha256"][:12]
        keep = ("n_choices", "tasks", "profiles", "packages", "gpu_required", "requested_machine_shape",
                "required_docker_image", "required_nvcc_version", "expected_checkpoint_sha256",
                "synaptic_CPU_reference", "CPU_portable_index_sha256", "execution_time_authorization")
        job = {field: parent[field] for field in keep}
        job.update(job=KEY, account=ACCOUNT, profile=ACCOUNT, directory=str(directory),
                   run_id=run_id, round_id=ROUND, stage=BACKEND, native_execution=BACKEND,
                   kernel_slug=f"{ACCOUNT}/{KEY}-{stamp}", family="Goal38 K3 CUDA sensory transport canary",
                   operation="protected_neutral_anchor_and_synthetic_transport", required_GPU_workers=1,
                   expected_version_number=1, native_seed=scope["neural_seed"],
                   protected_anchor=ANCHOR, physical_setting=scope["original_parent_setting"],
                   decision_readout=scope["decision_readout"], circuit_variant=scope["circuit_variant"],
                   stimulus_envelope_ms=1050., new_native_image_paths=0,
                   native_full_anchor_replays=1, human_data_uploaded=False, raw_human_records_included=False,
                   human_fitting=False, snn_training=False, recurrent_fitting=False, coupling_fitting=False,
                   candidate_eligible_as_final_model=False, no_automatic_next_stage=True,
                   bundle_path=bundle["path"], bundle_sha256=bundle["sha256"],
                   source_manifest_sha256=new_manifest_sha, platform_notebook_limit_seconds=43200,
                   bundle_input=dict(ref=f"{ACCOUNT}/{slug}", file_name="goal38_K3_pool_common_cuda_source.bin",
                                     sha256=bundle["sha256"], is_private=True, version=1),
                   expected_input_versions={slug: dict(owner=ACCOUNT, version=1)})
        nb = directory / "cuda_canary.ipynb"
        write_json(nb, notebook(parent, job))
        job["notebook_sha256"] = sha(nb)
        metadata, _, _ = prepare_job(parent)
        metadata.update(id=job["kernel_slug"], title=job["kernel_slug"].split("/")[1],
                        code_file=nb.name, dataset_sources=[job["bundle_input"]["ref"]])
        require(metadata["is_private"] is True and metadata["enable_gpu"] is True
                and metadata["machine_shape"] == "NvidiaTeslaT4"
                and metadata["docker_image"] == job["required_docker_image"]
                and metadata["docker_image_pinning_type"] == "original"
                and metadata["kernel_sources"] == metadata["competition_sources"] == []
                and job["required_nvcc_version"] == "12.8.93",
                "Pinned private T4 metadata or exact source changed")
        metadata_path = directory / "kernel-metadata.json"
        write_json(metadata_path, metadata)
        write_json(directory / "job-spec.json", job)
        verify_notebook_job(nb, job)
        validate(job)
        preflight = portable_cpu_preflight(source, job, work)
        _, _, fingerprint = prepare_job(job)
        jobs = dist / "jobs_manifest.json"
        write_json(jobs, dict(schema="parallel_vision_jobs_v1", run_id=run_id, round_id=ROUND,
                              stage=BACKEND, jobs=[job]))
        state = work / "deployment.json"
        write_json(state, dict(schema="parallel_vision_deployment_v1", run_id=run_id, jobs_manifest=str(jobs),
                              jobs={KEY: dict(ref=job["kernel_slug"], account=ACCOUNT, profile=ACCOUNT,
                                              version_number=None, status="PREPARED_NOT_SUBMITTED")}))
        free_after = disk_usage(work).free
        proof = work / "preparation.json"
        write_json(proof, dict(
            schema="goal38_K3_pool_common_cuda_preparation_v1", status="prepared_not_submitted",
            recorded_at=datetime.now(timezone.utc).isoformat(), task="3class", builder=bind(__file__),
            goal=bind(ROOT / "research/HUMAN_FIT_GOAL_20261111_v38.json"),
            original_archive=archive_ref, original_archive_validation=archive_proof, pinned_parent=bind(pinned_parent),
            CPU_transport_proof=cpu_result, source_bundle=bundle, source_manifest_sha256=new_manifest_sha,
            portable_local_preflight=preflight,
            immutable_source_members=len(members), runtime_sources={name: members[name] for name in (WORKER, MODE_HOOK)},
            source_bundle_bytes=len(payload), jobs_manifest=bind(jobs), initial_state=bind(state), state=bind(state),
            notebook=bind(nb), kernel_metadata={KEY: bind(metadata_path)}, notebook_source_fingerprint=fingerprint,
            source_ref=job["bundle_input"]["ref"], expected_kernel_ref=job["kernel_slug"], expected_version=1,
            native_paths_planned=0, technical_full_anchor_replays=1, new_human_fits=0,
            raw_human_records_included=False, human_targets_included=False, new_remote_submissions=0,
            free_before_bytes=free_before, free_after_bytes=free_after, local_preparation_forecast_bytes=local_required,
            transient_preflight_scratch_forecast_bytes=preflight_scratch,
            remaining_forecast_bytes_including_512MiB_save_reserve=pending,
            save_reserve_bytes=SAVE_RESERVE, published_output_allowance_bytes=PUBLISHED_OUTPUTS,
            journal_allowance_bytes=JOURNAL, submission_storage_ready_at_preparation=free_after >= pending,
            submission_storage_shortfall_bytes=max(0, pending-free_after),
            fresh_storage_and_independent_validation_before_submit_required=True,
            new_GPU_paths=0, goal_complete=False))
    return bind(proof)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--stamp", required=True)
    print(json.dumps(build(parser.parse_args().stamp)))
