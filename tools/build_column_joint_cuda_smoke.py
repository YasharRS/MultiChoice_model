"""Prepare, hash and locally check one private Wang C++17 technical smoke."""
from __future__ import annotations

import argparse
import ast
import base64
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import lzma
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from behavioral.research.column_joint import batch_input, load_capsule
from behavioral.research.column_joint_cuda_smoke import reference_input, schedule_sha256
from decision.config import WangConfig
from decision.protected_kinetic_validation import load_index
from tools.build_nmda_charge_image_jobs import BOOT as PARENT_BOOT
from tools.column_joint_source import verify as verify_native_worker
from tools.kaggle_parallel_vision import prepare_job, write_json
from tools.protected_kinetic_api import bind, read, sha
from tools.upload_private_wang_bundles import validate as validate_upload

WORK = ROOT.parent / "work"
OLD_RUN = "column-joint-20261106t160106z"
OLD_JOBS = ROOT / "dist/kaggle_parallel_vision" / OLD_RUN / "jobs_manifest.json"
REFERENCE_DIR = "validation_evidence/protected_kinetics"
WORKER = "behavioral/research/column_joint_cuda_smoke.py"
TOOLCHAIN = "decision/cuda_toolchain.py"
FIXED_SOURCES = {
    WORKER,
    "behavioral/research/column_joint_gpu.py",
    TOOLCHAIN,
    "decision/protected_kinetic_validation.py",
}
ACCOUNT = "yasharrs"
STAGE = "column_joint_cuda_reference_smoke"
JOB = "wang-cxx17-smoke"


def write_bundle(destination, parent, retained_source, references, fixed_sources):
    """Copy original code and technical arrays, and replace only compile hooks."""
    with zipfile.ZipFile(parent["bundle_path"]) as original:
        old_manifest = json.loads(original.read("source_manifest.json"))
        original_files = old_manifest["files"]
        if len(original.namelist()) != len(set(original.namelist())) or set(original.namelist()) != (
            set(original_files) | {"source_manifest.json"}
        ):
            raise ValueError("The original source inventory differs")
        if any(old_manifest[key] for key in (
            "contains_human_data", "human_outcomes_included",
            "human_response_targets_included", "contains_vision_weights",
        )):
            raise ValueError("Private subjects or visual weights cannot enter this smoke")
        allowed_arrays = {ref["relative_path"] for ref in references}
        old_names = [
            name for name in original_files if name not in FIXED_SOURCES and (
                (name.startswith(("decision/", "bridge/", "behavioral/")) and name.endswith(".py"))
                or name.startswith(REFERENCE_DIR + "/") or name in allowed_arrays
            )
        ]
        hashes = {}
        with zipfile.ZipFile(destination, "x", compression=zipfile.ZIP_DEFLATED) as capsule:
            for name in sorted(old_names):
                relative = PurePosixPath(name)
                if relative.is_absolute() or ".." in relative.parts or "\\" in name:
                    raise ValueError("Unsafe retained source member")
                if name.startswith(REFERENCE_DIR + "/") and relative.suffix not in (".npz", ".json"):
                    raise ValueError("Unexpected CPU fixture member")
                raw = original.read(name)
                digest = hashlib.sha256(raw).hexdigest()
                if digest != original_files[name] or digest != sha(retained_source / name):
                    raise ValueError("Retained immutable source differs: " + name)
                if name.endswith(".py") and re.search(rb"KGAT_[A-Za-z0-9]{24,}", raw):
                    raise ValueError("Credential-like text is forbidden in the capsule")
                capsule.writestr(name, raw)
                hashes[name] = digest
            for name, raw in sorted(fixed_sources.items()):
                ast.parse(raw)
                capsule.writestr(name, raw)
                hashes[name] = hashlib.sha256(raw).hexdigest()
            for ref in references:
                if hashes[ref["relative_path"]] != ref["sha256"]:
                    raise ValueError("Frozen anchor hash differs")
            source = dict(
                schema="private_Wang_CXX17_technical_smoke_source_v1", files=hashes,
                retained_parent_bundle_sha256=parent["bundle_sha256"],
                contains_human_data=False, human_outcomes_included=False,
                contains_vision_weights=False, human_response_targets_included=False,
                raw_human_records_included=False, Ax_points_included=False,
            )
            capsule.writestr("source_manifest.json", json.dumps(source, sort_keys=True))
    return source


def build(stamp, retry_from=None, *, refresh_toolchain=False):
    if not re.fullmatch(r"\d{8}t\d{6}z", stamp):
        raise ValueError("Use a fresh canonical UTC stamp")
    verify_native_worker(ROOT)
    fixed_sources = {name: (ROOT / name).read_bytes() for name in FIXED_SOURCES}
    if refresh_toolchain and retry_from is None:
        raise ValueError("A toolchain repair needs its exact previous smoke manifest")
    if retry_from is not None:
        original, = read(retry_from)["jobs"]
        if original["stage"] != STAGE or original["account"] != ACCOUNT or sha(original["bundle_path"]) != original["bundle_sha256"]:
            raise ValueError("Use the retained exact technical smoke source for a retry")
        refreshed = {TOOLCHAIN} if refresh_toolchain else {WORKER}
        with zipfile.ZipFile(original["bundle_path"]) as archive:
            for name in FIXED_SOURCES - refreshed:
                fixed_sources[name] = archive.read(name)
    prior = next(job for job in read(OLD_JOBS)["jobs"] if job["account"] == ACCOUNT)
    if sha(prior["bundle_path"]) != prior["bundle_sha256"]:
        raise ValueError("The exact prior Wang capsule changed")
    retained = Path(prior["evidence_origin_manifest"]).resolve().parent.parent
    source_binding = prior["synaptic_CPU_reference"]
    cpu_reference = retained / source_binding["relative_directory"]
    if source_binding["relative_directory"] != REFERENCE_DIR:
        raise ValueError("Protected CPU reference path differs")
    load_index(cpu_reference, 3)
    config = WangConfig(3, seed=prior["native_seed"], stim_off_ms=prior["stimulus_envelope_ms"])
    evidence = prior["evidence_capsule"]
    capsule = load_capsule(
        retained / evidence["relative_directory"], evidence["manifest_sha256"],
        "3class", prior["expected_checkpoint_sha256"]["3class"],
    )
    references = []
    for name, binding, batch_index in (("baseline", "baseline_anchor", 2), ("parent", "parent_anchor", 3)):
        batch = prior["native_plan"]["batches"][batch_index]
        reference = dict(
            prior[binding], id=name, window_ms=batch["setting"]["window_ms"],
            circuit=batch["setting"]["circuit"], previous_wave_batch_index=batch_index,
        )
        expected, circuit, schedule = reference_input(retained, reference, config)
        e, gain, slots, original_circuit, original_schedule, _ = batch_input(capsule, batch, config)
        if not (
            np.array_equal(e, expected["input_evidence"]) and gain == float(expected["gain_hz"])
            and circuit == original_circuit and np.array_equal(schedule, original_schedule)
            and slots == [i for i, item in enumerate(batch["items"]) if item is not None]
        ):
            raise ValueError("The stored reference does not reconstruct the original science schedule")
        reference["schedule_sha256"] = schedule_sha256(schedule)
        references.append(reference)

    run = "column-cxx17-smoke-" + stamp
    dist = ROOT / "dist/kaggle_parallel_vision" / run
    work = WORK / "kaggle_parallel_vision" / run
    free = shutil.disk_usage(WORK).free
    storage = dict(bundle_and_metadata_allowance_bytes=16 * 1024**2,
                   complete_output_allowance_bytes=80 * 1024**2, save_reserve_bytes=512 * 1024**2)
    storage["required_bytes"] = sum(storage.values())
    if free < storage["required_bytes"]:
        raise OSError("The complete smoke outputs and reserve do not fit")
    if dist.exists() or work.exists():
        raise FileExistsError("Preserve each previous preparation")
    directory = dist / JOB
    directory.mkdir(parents=True)
    work.mkdir(parents=True)
    bundle = work / "smoke_source.zip"
    source = write_bundle(bundle, prior, retained, references, fixed_sources)
    bundle_hash = sha(bundle)
    dataset = ACCOUNT + "/wang-cxx17-src-" + bundle_hash[:12]
    job = dict(
        job=JOB, run_id=run, round_id=prior["round_id"], stage=STAGE,
        account=ACCOUNT, profile=ACCOUNT, kernel_slug=ACCOUNT + "/" + JOB + "-" + stamp,
        directory=str(directory), tasks=["3class"], n_choices=3, gpu_required=True,
        requested_machine_shape="NvidiaTeslaT4", required_GPU_workers=1, expected_version_number=1,
        bundle_path=str(bundle), bundle_sha256=bundle_hash,
        bundle_input=dict(ref=dataset, file_name="wang_cxx17_smoke_source.bin", sha256=bundle_hash,
                          version=1, is_private=True),
        expected_input_versions={dataset.split("/")[1]: dict(owner=ACCOUNT, version=1)},
        smoke_config=asdict(config), smoke_references=references, decision_readout=prior["decision_readout"],
        expected_checkpoint_sha256=prior["expected_checkpoint_sha256"], wall_seconds=3000,
        native_control_paths=0, native_anchor_paths=40, new_native_image_paths=0, human_fitting=False,
        snn_training=False, coupling_fitting=False, recurrent_fitting=False, human_data_uploaded=False,
        raw_human_records_included=False, no_automatic_retry=True, no_automatic_next_stage=True,
        prior_failed_wave_manifest_sha256=sha(OLD_JOBS),
        synaptic_CPU_reference=source_binding,
        source_manifest_sha256=hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest(),
    )
    boot = PARENT_BOOT.replace(
        "behavioral.research.nmda_charge_image_gpu", "behavioral.research.column_joint_cuda_smoke"
    ).replace("validation_evidence/nmda_charge", REFERENCE_DIR).replace(
        "time.monotonic()+43200", "time.monotonic()+JOB['wall_seconds']"
    )
    encoded = base64.b64encode(lzma.compress(json.dumps(job, sort_keys=True).encode())).decode()
    body = boot.replace("JOB_LITERAL", repr(encoded))
    ast.parse(body)
    notebook = directory / "compile_reference.ipynb"
    write_json(notebook, dict(
        nbformat=4, nbformat_minor=5,
        metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3")),
        cells=[dict(cell_type="code", metadata={}, source=body, execution_count=None, outputs=[])],
    ))
    job["notebook_sha256"] = sha(notebook)
    write_json(directory / "kernel-metadata.json", dict(
        id=job["kernel_slug"], title=job["kernel_slug"].split("/")[1], code_file=notebook.name,
        language="python", kernel_type="notebook", is_private=True, enable_gpu=True, enable_tpu=False,
        enable_internet=True, dataset_sources=[dataset], kernel_sources=[], competition_sources=[],
        machine_shape="NvidiaTeslaT4",
    ))
    write_json(directory / "job-spec.json", job)
    manifest = dist / "jobs_manifest.json"
    state = work / "deployment.json"
    write_json(manifest, dict(
        schema="parallel_vision_jobs_v1", run_id=run, round_id=job["round_id"], stage=STAGE, jobs=[job],
    ))
    write_json(state, dict(
        schema="parallel_vision_deployment_v1", run_id=run, jobs_manifest=str(manifest),
        jobs={JOB: dict(ref=job["kernel_slug"], account=ACCOUNT, profile=ACCOUNT,
                        status="PREPARED_NOT_SUBMITTED", version_number=None)},
    ))
    _, _, fingerprint = prepare_job(job)
    validate_upload(job)
    with zipfile.ZipFile(bundle) as archive:
        if sha(bundle) != bundle_hash or json.loads(archive.read("source_manifest.json")) != source:
            raise ValueError("Prepared archive hash or inventory changed")
    if bundle.stat().st_size + notebook.stat().st_size > storage["bundle_and_metadata_allowance_bytes"]:
        raise OSError("Source and metadata exceeded the prepared bound")
    result = dict(
        status="verified_not_submitted", run_id=run, jobs_manifest=bind(manifest), state=str(state),
        source_bundle=bind(bundle), source_fingerprint=fingerprint, source_files=len(source["files"]),
        reference_schedules_bit_exact=True, original_CPU_fixture_bindings_verified=True,
        exact_pinned_native_executor_source_verified=True, raw_human_data_uploaded=False,
        available_before_bytes=free, storage=storage, source_archive_bytes=bundle.stat().st_size,
        new_native_image_paths=0, Ax_observations=0, notebook_submissions=0,
        prepared_at=datetime.now(timezone.utc).isoformat(),
    )
    write_json(work / "preparation.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stamp", required=True)
    parser.add_argument("--retry-from", type=Path, help="Retain the other fixed source members from this smoke manifest")
    parser.add_argument("--refresh-toolchain", action="store_true", help="Refresh only the toolchain source for a retry")
    args = parser.parse_args()
    print(json.dumps(build(args.stamp, args.retry_from, refresh_toolchain=args.refresh_toolchain)))
