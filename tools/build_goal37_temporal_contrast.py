"""Prepare one paired K3 temporal intervention, without upload or submission."""
import argparse
import ast
import base64
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import lzma
from pathlib import Path
import re
import shutil
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np

from behavioral.pilot.common import fingerprint
from behavioral.research.temporal_contrast import (
    SCHEMA, BACKEND, DATA_PHASE, EvidenceCapsule, make_plan, batch_input, independent_batch_input,
)
from decision.config import WangConfig
from tools.column_joint_source import verify_notebook_job
from tools.goal37_temporal_source import verify as verify_sources
from tools.kaggle_parallel_vision import prepare_job, write_json
from tools.protected_kinetic_api import bind, read, sha
from tools.verify_private_gpu_submission import pinned_runtime

WORK = ROOT.parent / "work"
PARENT = ROOT / "dist/kaggle_parallel_vision/column-joint-matched-20261110t171700z/jobs_manifest.json"
PROTOCOL = WORK / "pooled_human_fit_20261101/protocol_01.json"
ACCOUNTS = (("yasharrs", "yasharrs"), ("yshahir", "yshahir"), ("aahm18766", "aahm18766"))
BLOCKS = ((0, 3), (1, 4), (2,))
ADDITIONS = (
    "behavioral/research/temporal_contrast.py",
    "behavioral/research/temporal_contrast_input.py",
    "behavioral/research/temporal_contrast_plan.py",
    "behavioral/research/temporal_contrast_gpu.py",
)


def checked_registration(path):
    value = read(path)
    if (value["schema"] != "goal37_temporal_contrast_registration_v1"
            or value["task"] != "3class" or value["context"] != "source_0"
            or value["early_elapsed_ms"] != 300.0 or value["early_multipliers"] != [1.0, 0.5]
            or value["parent_jobs"] != bind(PARENT) or value["protocol"] != bind(PROTOCOL)
            or value["raw_human_uploads"] is not False):
        raise ValueError("Prospective exact two-arm Goal37 registration required")
    expected = {ROOT / name for name in (
        *ADDITIONS, "tools/build_goal37_temporal_contrast.py",
        "tools/collect_goal37_temporal_contrast.py", "tools/goal37_temporal_source.py")}
    bindings = value.get("source_bindings", [])
    observed = [Path(item["path"]).resolve() for item in bindings]
    if len(observed) != len(set(observed)) or set(observed) != expected:
        raise ValueError("Complete unique registered Goal37 source bindings required")
    if any(bind(item["path"]) != item for item in bindings):
        raise ValueError("Registered Goal37 source bytes changed")
    return value


def selected_shard(selection, blocks):
    value = deepcopy(selection)
    value["rows"] = [row for row in value["rows"] if row["inner_source_block"] in blocks]
    sources = {row["source_id"] for row in value["rows"]}
    value["image_indices"] = [row["index"] for row in value["rows"]]
    value["selected_source_ids"] = [source for source in selection["selected_source_ids"] if source in sources]
    value["table_sha256"] = fingerprint(value["rows"])
    value["source_images"] = len(sources)
    value["pilot_noisy_images"] = len(value["rows"])
    value["shard_inner_source_blocks"] = sorted(set(blocks))
    value["shard_source_ids_sha256"] = fingerprint(sorted(sources))
    value["shard_class_source_counts"] = {
        str(label): len({row["source_id"] for row in value["rows"] if row["label"] == label})
        for label in sorted({row["label"] for row in value["rows"]})}
    return value


def notebook_source(parent, job):
    metadata, _, _ = prepare_job(parent)
    notebook = read(Path(parent["directory"]) / metadata["code_file"])
    code, = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    source = "".join(code["source"])
    assignment, = [
        node for node in ast.parse(source).body if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "JOB" for target in node.targets)
    ]
    payload = base64.b64encode(lzma.compress(json.dumps(job, sort_keys=True, separators=(",", ":")).encode())).decode()
    lines = source.splitlines(keepends=True)
    source = "".join(lines[:assignment.lineno - 1]) + (
        "JOB=json.loads(lzma.decompress(base64.b64decode(" + repr(payload) + ")))\n"
    ) + "".join(lines[assignment.end_lineno:])
    module = "import behavioral.research.column_joint_gpu as worker"
    if source.count(module) != 1 or "pinned_cuda_environment.json" not in source:
        raise ValueError("Exact pinned native bootstrap required")
    source = source.replace(module, "import behavioral.research.temporal_contrast_gpu as worker")
    ast.parse(source)
    return dict(
        nbformat=4, nbformat_minor=5,
        metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3")),
        cells=[
            dict(cell_type="markdown", metadata={}, source="# Goal37 paired early sensory contrast\n"
                 "Frozen K3 SNN, connector, circuit and physical streams. No human responses uploaded."),
            dict(cell_type="code", metadata={}, source=source, execution_count=None, outputs=[]),
        ])


def build(stamp, registration, accounts=3):
    registration = Path(registration).resolve()
    checked_registration(registration)
    verify_sources(ROOT)
    if not re.fullmatch(r"\d{8}t\d{6}z", stamp) or accounts not in (1, 3):
        raise ValueError("Fresh timestamp and one or three K3 accounts required")
    parent = next(job for job in read(PARENT)["jobs"] if job["tasks"] == ["3class"])
    parent_work = WORK / "kaggle_parallel_vision" / read(PARENT)["run_id"]
    native = read(parent_work / "verified_01/comparison.json")
    if (native["status"] != "verified" or native["jobs_manifest"] != bind(PARENT)
            or sha(parent["bundle_path"]) != parent["bundle_sha256"]
            or native["native_data_paths"] != 700):
        raise ValueError("Independently verified pinned parent bank required")
    if (pinned_runtime(parent)["required_nvcc_version"] != "12.8.93"
            or not any(p["job"] == parent["job"] and p["pinned_worker_environment"]["observed_nvcc_version"] == "12.8.93"
                       for p in native["jobs"])):
        raise ValueError("Actual pinned parent CUDA environment proof required")
    run = "goal37-temporal-contrast-" + stamp
    target = ROOT / "dist/kaggle_parallel_vision" / run
    work = WORK / "kaggle_parallel_vision" / run
    if target.exists() or work.exists():
        raise FileExistsError("Preserve all immutable preparation attempts")
    with zipfile.ZipFile(parent["bundle_path"]) as archive:
        old = json.loads(archive.read("source_manifest.json"))
        if (set(archive.namelist()) != set(old["files"]) | {"source_manifest.json"}
                or any(old.get(key, False) for key in (
                    "contains_human_data", "human_outcomes_included", "human_response_targets_included",
                    "contains_vision_weights"))):
            raise ValueError("Frozen parent source inventory or privacy differs")
        staging = sum(archive.getinfo(name).file_size for name in old["files"] if not name.startswith("wheelhouse/"))
    forecast = staging + 2 * Path(parent["bundle_path"]).stat().st_size + 256 * 2**20 + 512 * 2**20
    free = shutil.disk_usage(ROOT.anchor).free
    if free < forecast:
        raise OSError("Need source staging, 256MiB output forecast and 512MiB save reserve")
    target.mkdir(parents=True)
    work.mkdir(parents=True)
    portable = work / "source"
    portable.mkdir()
    with zipfile.ZipFile(parent["bundle_path"]) as archive:
        for name, digest in old["files"].items():
            if name.startswith("wheelhouse/"):
                continue
            destination = (portable / name).resolve()
            if not destination.is_relative_to(portable):
                raise ValueError("Source member escaped immutable staging")
            destination.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(name) as source, destination.open("xb") as output:
                shutil.copyfileobj(source, output, 1024 * 1024)
            if sha(destination) != digest:
                raise ValueError("Frozen parent source bytes changed")
    for name in ADDITIONS:
        destination = portable / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((ROOT / name).read_bytes())
    prior = read(portable / "column_joint_evidence/manifest.json")
    original_selection = parent["column_joint_spec"]["pilot_selection"]
    if len(original_selection["image_indices"]) != 150:
        raise ValueError("Exact original 150-image source_0 pilot required")
    protocol = read(PROTOCOL)
    allowed = set(protocol["tasks"]["3class"]["folds"]["source"][0]["train_ids"])
    if not set(original_selection["selected_source_ids"]).issubset(allowed):
        raise ValueError("Pilot escaped original source_0 TRAIN")
    jobs, designs, proofs = [], {}, []
    seen = set()
    for shard, (account, profile) in enumerate(ACCOUNTS[:accounts]):
        selection = selected_shard(original_selection, BLOCKS[shard] if accounts == 3 else range(5))
        indices = selection["image_indices"]
        if seen.intersection(indices):
            raise ValueError("Source shards overlap")
        seen.update(indices)
        points, requests = {}, []
        for multiplier, role in ((1.0, "temporal_baseline"), (0.5, "early_contrast_half")):
            parameters = dict(early_multiplier=multiplier)
            key = fingerprint(dict(schema=SCHEMA, task="3class", context="source_0",
                                   parameters=parameters, support=selection["table_sha256"]))
            name = "tc-" + key[:14]
            points[name] = dict(parameters=parameters, evaluation_key=key, Ax_trial_index=None,
                                mapping_sha256=prior["parent"]["mapping_sha256"])
            requests.append(dict(evaluation_key=key, parameters=parameters, trial_index=None, role=role,
                                 model_identity=fingerprint(dict(parent=prior["parent"], early_multiplier=multiplier))))
        folder = portable / ("temporal_evidence_" + str(shard))
        folder.mkdir()
        manifest = dict(
            schema=SCHEMA, task="3class", classes=prior["classes"], context="source_0",
            identity=prior["identity"], parent=prior["parent"], points=points, early_elapsed_ms=300.0,
            TRAIN_signature=selection["TRAIN_signature"], raw_human_records_included=False,
            human_response_targets_included=False, SNN_training=False, per_image_normalization=False,
            probabilities_are_sensory_input=False)
        write_json(folder / "manifest.json", manifest)
        capsule = EvidenceCapsule(folder, sha(folder / "manifest.json"), "3class",
                                  parent["expected_checkpoint_sha256"]["3class"])
        spec = deepcopy(parent["column_joint_spec"])
        spec.update(pilot_selection=selection, repeats=1)
        plan = make_plan(capsule, "3class", spec)
        cfg = WangConfig(3, batch_size=20, seed=plan["neural_seed"], stim_on_ms=50, stim_off_ms=1050)
        maximum, maximum_total_error, input_paths = 0.0, 0.0, 0
        for batch in plan["batches"]:
            result = independent_batch_input(capsule, batch, cfg)
            rates = result[4]
            maximum = max(maximum, float(rates.max()))
            if batch["phase"] == DATA_PHASE:
                input_paths += len(result[2])
                from behavioral.research.temporal_contrast import parent_input
                old_rates = parent_input(capsule, batch, cfg)[4]
                maximum_total_error = max(maximum_total_error, float(np.abs(
                    rates.sum(axis=-1) - old_rates.sum(axis=-1)).max()))
        directory = target / account
        directory.mkdir()
        job = deepcopy(parent)
        job.pop("notebook_sha256", None)
        for name in list(job):
            if name.startswith(("column_joint", "Ax_")) or name == "matched_registration":
                job.pop(name)
        name = "wang-g37tc-3c-s" + str(shard)
        job.update(
            job=name, account=account, profile=profile, kernel_slug=account + "/" + name + "-" + stamp,
            directory=str(directory), run_id=run, round_id="20261031t201300z",
            stage="research_goal37_temporal_contrast", family="Goal37: paired early-only K3 sensory contrast",
            operation="actual_native_temporal_contrast_control", circuit_variant="precontrast_temporal_contrast_fixed_intrinsic_v1",
            native_execution=BACKEND, native_plan=plan, native_seed=plan["neural_seed"],
            temporal_contrast_spec=spec, temporal_contrast_requests=requests,
            evidence_capsule=dict(relative_directory=folder.name, manifest_sha256=sha(folder / "manifest.json")),
            evidence_origin_manifest=str((folder / "manifest.json").resolve()),
            evidence_origin_manifest_sha256=sha(folder / "manifest.json"),
            coupling_fitting=False, recurrent_fitting=False, connector_weights_changed=False,
            human_supervised_connector=True, human_fitting=False, snn_training=False,
            human_data_uploaded=False, raw_human_records_included=False,
            varied_sensory_parameters=["early_temporal_contrast"], changed_parameters=[],
            required_GPU_workers=2, new_native_image_paths=input_paths, expected_version_number=1,
            goal37_registration=bind(registration), no_automatic_next_stage=True)
        jobs.append(job)
        designs[name] = dict(spec=spec, point_requests=requests)
        proofs.append(dict(job=name, ownTRAIN_images=len(indices), native_data_paths=input_paths,
                           maximum_Hz=maximum, maximum_instantaneous_total_Hz_error=maximum_total_error,
                           exact_early_ticks=[500, 3500], first_bins=9, source_selection=selection))
    if seen != set(original_selection["image_indices"]):
        raise ValueError("Shards do not cover the original 150 images")
    files = {p.relative_to(portable).as_posix(): sha(p) for p in portable.rglob("*")
             if p.is_file() and p.name != "source_manifest.json"}
    source_manifest = dict(
        schema="goal37_immutable_temporal_source_v1", files=files,
        parent_bundle_sha256=parent["bundle_sha256"], actual_parent_native_bank=bind(parent_work / "verified_01/comparison.json"),
        contains_human_data=False, human_outcomes_included=False, human_response_targets_included=False,
        contains_vision_weights=False, contains_frozen_human_TRAIN_head=True,
        fixed_SNN_and_connector=True, frozen_neural_graph_and_control_sources=True,
        new_input_modules=list(ADDITIONS))
    write_json(portable / "source_manifest.json", source_manifest)
    bundle = work / "temporal_source.zip"
    with zipfile.ZipFile(bundle, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as output:
        for name in [*sorted(files), "source_manifest.json"]:
            output.write(portable / name, name)
    for job in jobs:
        job.update(bundle_path=str(bundle), bundle_sha256=sha(bundle),
                   source_manifest_sha256=sha(portable / "source_manifest.json"),
                   bundle_input=dict(ref=job["account"] + "/g37tc-src-" + sha(bundle)[:12],
                                     file_name="goal37_temporal_source.bin", sha256=sha(bundle), is_private=True, version=1))
        job["expected_input_versions"] = {job["bundle_input"]["ref"].split("/")[1]:
                                          dict(owner=job["account"], version=1)}
        path = Path(job["directory"]) / "native_images.ipynb"
        write_json(path, notebook_source(parent, job))
        job["notebook_sha256"] = sha(path)
        verify_notebook_job(path, job)
        metadata = read(Path(parent["directory"]) / "kernel-metadata.json")
        metadata.update(id=job["kernel_slug"], title=job["kernel_slug"].split("/")[1],
                        code_file=path.name, dataset_sources=[job["bundle_input"]["ref"]])
        write_json(Path(job["directory"]) / "kernel-metadata.json", metadata)
        write_json(Path(job["directory"]) / "job-spec.json", job)
        prepare_job(job)
    design = work / "native_measurement_design.json"
    write_json(design, dict(schema="goal37_temporal_native_design_v1", run_id=run, jobs=designs,
                           registration=bind(registration), parent_jobs=bind(PARENT), protocol=bind(PROTOCOL),
                           original_selection=original_selection, early_elapsed_ms=300.0,
                           raw_human_uploads=False, changed_neural_graph=False,
                           source_sha256={name: sha(ROOT / name) for name in ADDITIONS}))
    jobs_path = target / "jobs_manifest.json"
    write_json(jobs_path, dict(schema="parallel_vision_jobs_v1", run_id=run, round_id="20261031t201300z",
                              stage="research_goal37_temporal_contrast",
                              native_measurement_design=bind(design), jobs=jobs))
    state = work / "deployment.json"
    write_json(state, dict(schema="parallel_vision_deployment_v1", run_id=run, jobs_manifest=str(jobs_path),
                          jobs={job["job"]: dict(ref=job["kernel_slug"], account=job["account"],
                                                profile=job["profile"], version_number=None,
                                                status="PREPARED_NOT_SUBMITTED") for job in jobs}))
    result = dict(schema="goal37_temporal_offline_preparation_v1", status="prepared_not_submitted",
                  recorded_at=datetime.now(timezone.utc).isoformat(), jobs_manifest=bind(jobs_path), state=bind(state),
                  registration=bind(registration), parent_verified_bank=bind(parent_work / "verified_01/comparison.json"),
                  checks=proofs, ownTRAIN_images=150, new_native_paths=300, source_bundle=bind(bundle),
                  forecast_bytes_including_512MiB_save_reserve=forecast,
                  free_before_bytes=free, free_after_bytes=shutil.disk_usage(ROOT.anchor).free,
                  source_uploads=0, notebook_submissions=0, held_human_outcomes_read=False,
                  collector=dict(path=str(ROOT / "tools/collect_goal37_temporal_contrast.py"),
                                 sha256=sha(ROOT / "tools/collect_goal37_temporal_contrast.py")))
    write_json(work / "preparation.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stamp", required=True)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--accounts", type=int, default=3, choices=(1, 3))
    args = parser.parse_args()
    print(json.dumps(build(args.stamp, args.registration, args.accounts)))
