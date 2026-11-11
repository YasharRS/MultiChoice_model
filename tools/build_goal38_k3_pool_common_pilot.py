"""Build three private protected-t11 pool-common shards without remote writes."""

from argparse import ArgumentParser
import ast
import base64
from hashlib import sha256
import json
import lzma
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from behavioral.research.goal38_k3_pool_common_pilot_input import (
    BACKEND, CHECKPOINT, CIRCUIT_VARIANT, GAIN_HZ, SEED, STAGE,
    FrozenBatches, require,
)
from tools.column_joint_source import verify_notebook_job
from tools.goal38_k3_pool_common_pilot_worker_source import (
    ARCHIVED_TRANSPORT, ARCHIVED_TRANSPORT_SHA256, MODULE, render,
)
from tools.kaggle_parallel_vision import now, prepare_job, state_lock, write_json
from tools.protected_kinetic_api import bind, read, sha
from tools.upload_private_wang_bundles import validate
from tools.verify_private_gpu_submission import pinned_runtime


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent / "work"
RUN_PREFIX = "goal38-k3-t11-pool-common-"
REGISTRATION = "goal38_K3_t11_pool_common_pilot_registration_v1"
SCHEMA = "goal38_K3_t11_pool_common_private_pilot_v1"
CONTRACT = "behavioral/research/goal38_k3_pool_common_pilot_input.py"
SUPPORT = "behavioral/research/paired_recurrence_bank.py"
ACCOUNTS = ("yasharrs", "yshahir", "aahm18766")
SOURCE_FILE = "goal38_K3_t11_pool_common_pilot.bin"
ORACLE = WORK / "kaggle_parallel_vision/goal38-oracle-k3-20261111t063724z"
POOL = WORK / "kaggle_parallel_vision/goal38-pool-common-k3-20261111t115646z"
ORACLE_PREP_SHA = "09f5f0506d9891ceeaf5157b9a898b74a4de81c5381059b5058e0edc39dfe962"
POOL_ARCHIVE_SHA = "f7aadeb9c6a25e45545b695ece5798ec30ad3d1d1aaa379f1f189ef48e2c5178"
ORACLE_SERVER_SHA = "bae7e6a334976435466bf85133c0e69eb88d942a9e46d0102547d776888e2f80"
ORACLE_TERMINAL_SHA = "cca0475152aa6076fc042d674398d42e8f80a09a0416d558fec2c9aadc68992a"
RESERVE = (512 + 375 + 48) * 2**20
FLAGS = ("contains_human_data", "human_outcomes_included", "human_response_targets_included",
         "contains_vision_weights")


def checked(ref, directory=WORK):
    path = Path(ref["path"]).resolve(strict=True)
    require(path.is_relative_to(directory.resolve()) and bind(path) == ref,
            "Immutable file binding or source directory differs")
    return path


def protected_bootstrap():
    prep_path = ORACLE / "preparation.json"
    server_path = ORACLE / "server_submission_validation_01.json"
    terminal_path = ORACLE / "terminal_deployment_01.json"
    require(sha(prep_path) == ORACLE_PREP_SHA and sha(server_path) == ORACLE_SERVER_SHA
            and sha(terminal_path) == ORACLE_TERMINAL_SHA, "Protected pinned K3 submission provenance changed")
    prep, official, terminal = (read(path) for path in (prep_path, server_path, terminal_path))
    manifest = checked(prep["jobs_manifest"], ROOT.parent)
    parent, = read(manifest)["jobs"]
    terminal_row = terminal["jobs"][parent["job"]]
    server, = official["jobs"]
    meta, _, fingerprint = prepare_job(parent)
    pin = pinned_runtime(parent)
    require(official["status"] == "verified" and official["jobs_manifest_sha256"] == sha(manifest)
            and terminal_row["status"] == "COMPLETE" and terminal_row["version_number"] == server["version"] == 1
            and server["ref"] == terminal_row["ref"] == parent["kernel_slug"]
            and server["source_fingerprint"] == fingerprint and pin["required_nvcc_version"] == "12.8.93"
            and meta["docker_image"] == server["requested_docker_image"] == pin["requested_docker_image"],
            "A completed private pinned K3 notebook is required")
    return parent, meta, bind(prep_path), bind(server_path)


def notebook(parent, metadata, job):
    doc = read(Path(parent["directory"]) / metadata["code_file"])
    cell, = [row for row in doc["cells"] if row["cell_type"] == "code"]
    source = "".join(cell["source"])
    assignment, = [n for n in ast.parse(source).body if isinstance(n, ast.Assign) and len(n.targets) == 1
                   and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "JOB"]
    old = "import behavioral.research.goal38_k3_image_oracle_gpu as worker"
    new = "import behavioral.research." + Path(MODULE).stem + " as worker"
    require(source.count(old) == 1 and "pinned_cuda_environment.json" in source,
            "Exact pinned protected K3 bootstrap required")
    payload = lzma.compress(json.dumps(job, sort_keys=True, separators=(",", ":")).encode())
    token = base64.b64encode(payload).decode("ascii")
    lines = source.splitlines(keepends=True)
    source = ("".join(lines[:assignment.lineno - 1])
              + f"JOB=json.loads(lzma.decompress(base64.b64decode({token!r})))\n"
              + "".join(lines[assignment.end_lineno:])).replace(old, new)
    ast.parse(source)
    cell["source"] = source
    doc["cells"] = [dict(cell_type="markdown", metadata={},
                         source="# Protected K3 t11 same-mean pool-common pilot"), cell]
    return doc


def private_source(destination, additions):
    archived = POOL / "source.zip"
    require(sha(archived) == POOL_ARCHIVE_SHA, "Prior validated pool-common CUDA source changed")
    with ZipFile(archived) as source, ZipFile(destination, "x", ZIP_DEFLATED, compresslevel=5) as target:
        manifest = json.loads(source.read("source_manifest.json"))
        members = manifest["files"]
        require(len(source.namelist()) == len(members) + 1
                and set(source.namelist()) == set(members) | {"source_manifest.json"}
                and all(manifest[key] is False for key in FLAGS)
                and members[ARCHIVED_TRANSPORT] == ARCHIVED_TRANSPORT_SHA256,
                "Archived source inventory, data scope or verified transport differs")
        files = {}
        for name, digest in sorted(members.items()):
            member = PurePosixPath(name)
            require(not member.is_absolute() and ".." not in member.parts and "\\" not in name,
                    "Unsafe archive member")
            python = member.suffix == ".py" and member.parts[0] in {"behavioral", "bridge", "decision", "tools"}
            reference = member.parts[:2] == ("validation_evidence", "protected_kinetics")
            if not (python or reference):
                continue
            value = source.read(name)
            require(sha256(value).hexdigest() == digest, "Archived source member changed: " + name)
            target.writestr(name, value)
            files[name] = digest
        for name, value in sorted(additions.items()):
            require(name not in files, "Pilot source must not change a protected member")
            target.writestr(name, value)
            files[name] = sha256(value).hexdigest()
        encoded = json.dumps(dict(schema=SCHEMA, files=files, retained_parent_sha256=POOL_ARCHIVE_SHA,
                                  **{key: False for key in FLAGS}), sort_keys=True).encode()
        target.writestr("source_manifest.json", encoded)
    with ZipFile(destination) as saved:
        require(saved.testzip() is None, "New source capsule CRC check failed")
    return bind(destination), sha256(encoded).hexdigest()


COLD = """
import json
from pathlib import Path
import sys
import numpy as np
source, job_path, module = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
sys.path.insert(0, str(source))
from importlib import import_module
worker = import_module(module)
from behavioral.research import goal38_pool_common_cuda as archived
from behavioral.research.goal38_k3_pool_common_pilot_input import FrozenBatches
from decision.config import WangConfig
from decision.inputs import RateSchedule
from decision.goal38_pool_common_sensory import FORCE_EVENT
job = json.loads(job_path.read_text(encoding='utf-8'))
assert all(Path(m.__file__).resolve().is_relative_to(source) for m in (worker, archived))
cfg = WangConfig(3, batch_size=20, seed=job['native_seed'], stim_on_ms=50., stim_off_ms=1050.)
capsule = FrozenBatches(source/job['evidence_capsule']['relative_directory'], job)
anchor, gain, _, _, schedule, _ = capsule.batch_input(job['native_plan']['batches'][0], cfg)
with np.load(source/job['baseline_anchor']['relative_path'], allow_pickle=False) as previous:
    assert np.array_equal(previous['input_evidence'], anchor) and float(previous['gain_hz']) == gain
neutral = worker.mode_table(cfg, RateSchedule(schedule), 0.)
assert not neutral.any()
data = capsule.batch_input(job['native_plan']['batches'][1], cfg)
rates = RateSchedule(data[4])
mode = worker.mode_table(cfg, rates, worker.RHO)
assert mode.any() and not np.any((mode == FORCE_EVENT) & (rates.packed(cfg) == 0.))
print(json.dumps(dict(repeat=job['native_plan']['repeat'], scheduled_paths=150,
                      compiled_or_launched=False, archived_anchor_and_mode_inputs=True)))
"""


def cold_check(source, job_path, foreign):
    module = MODULE.removesuffix(".py").replace("/", ".")
    with TemporaryDirectory(dir=WORK, prefix="g38pc-cold-") as scratch:
        root = Path(scratch).resolve()
        with ZipFile(source) as archive:
            archive.extractall(root)
        child = subprocess.run(
            [str(WORK/"vision_runtime/Scripts/python.exe"), "-I", "-B", "-X", "utf8", "-c", COLD,
             str(root), str(job_path), module],
            cwd=foreign, capture_output=True, text=True, encoding="utf-8", timeout=90,
        )
    return child


def build(registration_path, run_id, technical_proof=None):
    registration_path = registration_path.resolve(strict=True)
    registration = read(registration_path)
    require(registration_path.is_relative_to(WORK.resolve()) and registration["schema"] == REGISTRATION
            and registration["status"] == "verified_archived_TRAIN_input_only"
            and set(registration["shards"]) == {"0", "1", "2"} and registration["gain_hz"] == GAIN_HZ,
            "Verified original protected 150-image TRAIN support and all three repeats required")
    require(re.fullmatch(RUN_PREFIX + r"\d{8}t\d{6}z", run_id), "Use a fresh UTC pilot run ID")
    proof = None
    if technical_proof is not None:
        technical_proof = technical_proof.resolve(strict=True)
        candidate = read(technical_proof)
        require(technical_proof.is_relative_to(WORK.resolve()) and candidate["status"] == "verified_fixture_transport"
                and candidate["new_behavioral_paths"] == 0
                and candidate["runtime"]["observed_nvcc_version"] == "12.8.93"
                and "repeat_voltage" in candidate["measured"], "A verified exact voltage transport proof is required")
        proof = bind(technical_proof)
    require(shutil.disk_usage(WORK).free >= RESERVE, "Insufficient source, output and preservation reserve")
    parent, metadata, parent_preparation, parent_server = protected_bootstrap()
    stamp = run_id.removeprefix(RUN_PREFIX)
    work = WORK / "kaggle_parallel_vision" / run_id
    dist = ROOT / "dist/kaggle_parallel_vision" / run_id
    with state_lock(work.with_suffix(".lock")):
        require(not work.exists() and not dist.exists(), "Never overwrite an existing preparation")
        work.mkdir()
        dist.mkdir(parents=True)
        foreign = work / "foreign"
        foreign.mkdir()
        jobs, proofs = [], {}
        worker_source = render()
        for repeat, account in enumerate(ACCOUNTS):
            shard = registration["shards"][str(repeat)]
            folder = registration_path.parent / f"r{repeat}"
            plan = read(checked(shard["plan"], folder))
            require(plan["repeat"] == repeat and plan["coverage"]["native_data_paths"] == 150,
                    "A different archived repeat was assigned")
            name = f"wang-g38-pool3-r{repeat}"
            directory = dist / name
            directory.mkdir()
            paths = {
                "pool_inputs/manifest.json": checked(shard["input_manifest"], folder),
                "pool_inputs/plan.json": checked(shard["plan"], folder),
                f"pool_inputs/repeat_{repeat}.npz": checked(shard["input_array"], folder),
                "input_anchor/activity.npz": checked(shard["anchor_file"], folder),
            }
            anchor = shard["anchor"]
            require(anchor["sha256"] == shard["anchor_file"]["sha256"] and anchor["version"] == 1
                    and anchor["relative_path"] == "input_anchor/activity.npz", "Protected full anchor changed")
            additions = {name: path.read_bytes() for name, path in paths.items()}
            additions.update({MODULE: worker_source, CONTRACT: (ROOT/CONTRACT).read_bytes(),
                              SUPPORT: (ROOT/SUPPORT).read_bytes()})
            source, manifest_hash = private_source(work/f"source_r{repeat}.zip", additions)
            slug = "g38-t11-pool-src-" + source["sha256"][:12]
            job = dict(
                job=name, account=account, profile=account, directory=str(directory),
                kernel_slug=f"{account}/{name}-{stamp}", run_id=run_id, round_id=parent["round_id"],
                stage=STAGE, n_choices=3, tasks=["3class"], profiles=parent["profiles"],
                family=f"Goal38 K3 t11 same-mean pool-common R{repeat}", operation="same_mean_pool_common_native_probe",
                native_execution=BACKEND, circuit_variant=CIRCUIT_VARIANT, native_plan=plan,
                native_seed=SEED, stimulus_envelope_ms=1050., gain_hz=GAIN_HZ, new_native_image_paths=150,
                required_GPU_workers=2, gpu_required=True, requested_machine_shape="NvidiaTeslaT4",
                expected_version_number=1, required_docker_image=parent["required_docker_image"],
                required_nvcc_version=parent["required_nvcc_version"],
                expected_checkpoint_sha256={"3class": CHECKPOINT}, baseline_anchor=anchor,
                decision_readout=parent["decision_readout"], synaptic_CPU_reference=parent["synaptic_CPU_reference"],
                evidence_capsule=dict(relative_directory="pool_inputs", manifest_sha256=shard["input_manifest"]["sha256"]),
                recurrent_fitting=False, human_data_uploaded=False, raw_human_records_included=False,
                human_fitting=False, snn_training=False, fixed_vision_and_connector=True,
                changed_parameters=["pool_common_rho"], no_automatic_next_stage=True,
                bundle_path=source["path"], bundle_sha256=source["sha256"],
                bundle_input=dict(ref=f"{account}/{slug}", version=1, is_private=True,
                                  file_name=SOURCE_FILE, sha256=source["sha256"]),
                expected_input_versions={slug: dict(owner=account, version=1)},
            )
            FrozenBatches(folder, job)
            notebook_path = directory / "native_images.ipynb"
            write_json(notebook_path, notebook(parent, metadata, job))
            job["notebook_sha256"] = sha(notebook_path)
            kernel_meta = dict(metadata, id=job["kernel_slug"], title=job["kernel_slug"].split("/")[-1],
                               code_file=notebook_path.name, dataset_sources=[job["bundle_input"]["ref"]])
            require(kernel_meta["is_private"] is True and kernel_meta["enable_gpu"] is True
                    and kernel_meta["kernel_sources"] == kernel_meta["competition_sources"] == [],
                    "Keep private T4 and exact own-account dataset only")
            write_json(directory/"kernel-metadata.json", kernel_meta)
            job_path = directory / "job-spec.json"
            write_json(job_path, job)
            verify_notebook_job(notebook_path, job)
            validate(job)
            _, _, fingerprint = prepare_job(job)
            check = cold_check(Path(source["path"]), job_path, foreign)
            (work/f"cold_r{repeat}.log").write_text(check.stdout+check.stderr, encoding="utf-8")
            require(check.returncode == 0, "Cold source validation failed; inspect the preserved operation log")
            proofs[name] = dict(source=source, notebook=bind(notebook_path), fingerprint=fingerprint,
                                cold=json.loads(check.stdout.strip().splitlines()[-1]))
            jobs.append(job)
        manifest = dict(schema="parallel_vision_jobs_v1", run_id=run_id, round_id=parent["round_id"], stage=STAGE, jobs=jobs)
        manifest_path = dist / "jobs_manifest.json"
        state = dict(schema="parallel_vision_deployment_v1", run_id=run_id, jobs_manifest=str(manifest_path),
                     jobs={job["job"]: dict(ref=job["kernel_slug"], account=job["account"], profile=job["profile"],
                                            version_number=None, status="PREPARED_NOT_SUBMITTED") for job in jobs})
        state_path = work / "deployment.json"
        write_json(manifest_path, manifest)
        write_json(state_path, state)
        cold_receipt = work / "cold_source_preflight.json"
        write_json(cold_receipt, dict(schema=SCHEMA, status="verified_offline_before_submission",
                                     recorded_at=now(), jobs_manifest=bind(manifest_path), shards=proofs,
                                     planned_native_image_paths=450, remote_CUDA_verified=False))
        preparation = work / "preparation.json"
        write_json(preparation, dict(schema=SCHEMA, status="prepared_not_submitted", recorded_at=now(),
                   run_id=run_id, source=bind(__file__), input_registration=bind(registration_path),
                   parent_preparation=parent_preparation, parent_server=parent_server,
                   technical_fixture_transport=proof, technical_proof_required_before_dispatch=True,
                   jobs_manifest=bind(manifest_path), deployment=bind(state_path), shards=proofs,
                   cold_preflight=bind(cold_receipt),
                   planned_native_image_paths=450, planned_new_remote_submissions=0, raw_human_data_uploaded=False))
        return bind(preparation)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--technical-proof", type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.registration, args.run_id, args.technical_proof)), flush=True)
