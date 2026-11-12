"""Prepare exact K3 t11 ownTRAIN focal repeat work without remote writes."""

from argparse import ArgumentParser
import ast
import base64
from collections import defaultdict
from hashlib import sha256
import json
import lzma
from pathlib import Path, PurePosixPath
import re
from shutil import disk_usage
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from behavioral.pilot.common import fingerprint
from behavioral.research import goal41_k3_t11_focal_r10_gpu as worker
from tools.build_goal38_k3_pool_common_pilot import protected_bootstrap
from tools.column_joint_source import verify_notebook_job
from tools.kaggle_parallel_vision import now, prepare_job, state_lock, write_json
from tools.protected_kinetic_api import bind, read, sha
from tools.upload_private_wang_bundles import validate
from tools.verify_private_gpu_submission import pinned_runtime


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent / "work"
PREFIX = "goal41-k3-t11-focal-r10-"
SCHEMA = "goal41_k3_t11_focal_r10_preparation_v1"
MODULE = "behavioral/research/goal41_k3_t11_focal_r10_gpu.py"
PARENT_WORKER = "behavioral/research/joint_intrinsic_image_gpu.py"
PARENT_WORKER_SHA = "4694b0d6e338de72d9cd76e553500ba90252589d6b276181606812d22fc022a7"
PRIOR = WORK / "pooled_human_fit_20261112_v40/k3_early_directional_conflict_03.json"
PRIOR_SHA = "bbba1cee3485809bc56aec9a5413e78fc6c1754346220fe382049827657a016f"
T11 = WORK / "kaggle_parallel_vision/goal33-Ax-native-20261104t233000z"
ENDPOINT_SHA = "bd1a5fbe0b9d77ca490781701b73b1bdef5a01834224890d36a79bf24c58e9ca"
ARCHIVE_SHA = "a39006efd27c5041b2838da7de01f481dc74e128636d2e285e452bf4bee3de07"
ANCHOR_SHA = "d9da3c7bde398c9e4e1e7d441324a3430158d2d1df0502addbe4f6bf2bf39914"
ANCHOR_INDEX = 5
SOURCE_FILE = "goal41_k3_t11_focal_r10.bin"
FLAGS = ("contains_human_data", "human_outcomes_included", "contains_vision_weights",
         "human_response_targets_included")
require = worker.require


def checked(ref, expected=None):
    actual = bind(Path(ref["path"]))
    require(actual == ref and (expected is None or actual["sha256"] == expected), "Bound file or expected digest changed")
    return Path(actual["path"])


def lines(path):
    with path.open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def archive_artifact(inventory, name):
    match, = (row for row in inventory["files"] if row["name"] == name)
    path = checked(dict(path=match["local_path"], sha256=match["sha256"]))
    require(match["backup_status"] == "verified" and path.is_relative_to(Path(inventory["local_directory"]).resolve())
            and path.stat().st_size == match["downloaded_bytes"], "Exact backed-up archive artifact required")
    return path


def activity(inventory, batch):
    prefix = f"human_outputs/batches/batch_{batch:04d}/"
    meta = archive_artifact(inventory, prefix + "batch.json")
    raw = archive_artifact(inventory, prefix + "activity.npz")
    with np.load(raw, allow_pickle=False) as archive:
        evidence = archive["input_evidence"]
        require(evidence.shape == (20, 30, 3) and evidence.dtype == np.float64
                and float(archive["gain_hz"]) == worker.GAIN, "Original physical input differs")
    return read(meta), evidence, bind(raw), bind(meta)


def archived_inputs():
    lock_ref = bind(PRIOR)
    previous = read(checked(lock_ref, PRIOR_SHA))
    prior = read(checked(previous["registration"]))
    archive = prior["inputs"]["archive"]
    require(previous["covered_native_paths"] == 450 and previous["covered_images"] == 150
            and previous["held_outcomes_read"] is False, "Exact archived ownTRAIN t11 R3 required")
    protocol_ref = archive["protocol"]
    protocol = read(checked(protocol_ref))
    fold = protocol["tasks"][worker.TASK]["folds"]["source"][0]
    require(len(fold["train_ids"]) == 84 and not set(fold["train_ids"]) & set(fold["validation_ids"]),
            "Original ownTRAIN source split changed")
    neutral_ref = archive["neutral_endpoints"]
    repeat_rows = lines(checked(neutral_ref))
    focal = [row for row in repeat_rows if row["label"] == 0 and row["noise_level"] == .92]
    grouped = defaultdict(list)
    for row in focal:
        grouped[row["index"]].append(row)
    require(len(focal) == 30 and len(grouped) == len({row["source_id"] for row in focal}) == 10
            and {row["source_id"] for row in focal} <= set(fold["train_ids"])
            and all(len({row["slot"] for row in rows}) == 3 and sorted(row["repeat"] for row in rows) == [0, 1, 2]
                    and {row["native_seed"] for row in rows} == {worker.OLD_SEED}
                    and len({row["source_id"] for row in rows}) == 1 for rows in grouped.values()),
            "Expected the exact ten Cow92 images with three archived paths each")
    manifest_ref = archive["t11_jobs"]
    manifest = read(checked(manifest_ref))
    parent, = (job for job in manifest["jobs"] if job["job"] == "wang-g33ax-3c-t11")
    inventory_ref = archive["t11_inventory"]
    inventory = read(checked(inventory_ref))
    require(inventory["ref"] == parent["kernel_slug"] and inventory["version_number"] == 1
            and inventory["backup_complete"] and inventory["session_status"] == "COMPLETE"
            and parent["decision_readout"] == worker.POLICY and parent["native_plan"]["neural_seed"] == worker.OLD_SEED,
            "Original t11 worker inventory or readout differs")
    report_path = archive_artifact(inventory, "human_outputs/report.json")
    original_report = read(report_path)
    require(original_report["config"] == worker.config(worker.OLD_SEED).to_dict()
            and original_report["gpu_validation"]["passed"] and original_report["status"] == "complete"
            and original_report["gpu_preflight"]["versions"] == {"brian2": "2.10.1", "Brian2CUDA": "1.0b1"}
            and "V12.8.93" in original_report["gpu_preflight"]["nvcc"], "Historical t11 native runtime is not exact")
    endpoint_ref = bind(T11 / "verified_native_01/wang-g33ax-3c-t11_endpoints.jsonl")
    old_r0 = {row["index"]: row for row in lines(checked(endpoint_ref, ENDPOINT_SHA)) if row["index"] in grouped}
    require(set(old_r0) == set(grouped), "The focal R0 endpoint is not in exact Goal33 t11")
    anchor_meta, anchor_evidence, anchor_ref, anchor_meta_ref = activity(inventory, ANCHOR_INDEX)
    setting = anchor_meta["setting"]
    require(anchor_ref["sha256"] == ANCHOR_SHA and anchor_meta["valid_slots"] == list(range(20))
            and setting["mapping_sha256"] == worker.MAPPING and anchor_meta["native_seed"] == worker.OLD_SEED
            and anchor_meta["decision_readout_policy"] == worker.POLICY
            and anchor_meta["input_window_ms"] == [50, 1050.0]
            and parent["native_plan"]["batches"][ANCHOR_INDEX]["setting"] == setting,
            "Original t11 native anchor does not bind the requested physical setting")
    frozen_ref = archive["frozen_inputs"]
    with np.load(checked(frozen_ref), allow_pickle=False) as frozen:
        expected_hz = dict(zip(frozen["index"], frozen["physical_additional_rates_Hz"], strict=True))
    supports, inputs, metadata = {}, {}, {}
    known = {ANCHOR_INDEX: (anchor_meta, anchor_evidence, anchor_ref, anchor_meta_ref)}
    for index, rows in sorted(grouped.items()):
        row = old_r0[index]
        before, = (x for x in rows if x["repeat"] == 0)
        require((row["source_id"], row["label"], row["noise_level"], row["slot"]) ==
                (before["source_id"], before["label"], before["noise_level"], before["slot"])
                and all(row[name] == before[name] for name in ("choice", "tie", "timeout"))
                and row["setting"] == setting and row["native_seed"] == worker.OLD_SEED
                and all(x["setting"]["circuit"] == setting["circuit"] for x in rows),
                "Goal35 neutral repeats differ from protected exact t11 R0")
        batch = row["batch"]
        if batch not in known:
            known[batch] = activity(inventory, batch)
        meta, values, _, _ = known[batch]
        item = meta["items"][row["slot"]]
        require(meta["setting"] == setting and meta["native_seed"] == worker.OLD_SEED
                and meta["input_window_ms"] == [50, 1050.0]
                and all(item[key] == row[key] for key in ("index", "source_id", "label", "noise_level", "repeat", "expected_slot"))
                and np.array_equal(values[row["slot"]] * worker.GAIN, expected_hz[index]),
                "Frozen physical focal evidence differs")
        inputs[index] = values[row["slot"]]
        supports[index] = {value["slot"] for value in rows}
        metadata[index] = dict(index=index, source_id=row["source_id"], label=row["label"], noise_level=row["noise_level"],
                               archived_native=[value["physical_native_path"] for value in sorted(rows, key=lambda x: x["repeat"])])
    bound = dict(prior_t11_R3=lock_ref, previous_registration=previous["registration"], protocol=protocol_ref,
                 original_t11_jobs=manifest_ref, original_t11_inventory=inventory_ref, original_t11_report=bind(report_path),
                 original_t11_R0_endpoints=endpoint_ref, original_neutral_R3_endpoints=neutral_ref,
                 exact_original_rates=frozen_ref, original_batches=[dict(batch=b, activity=a, metadata=m)
                                                                    for b, (_, _, a, m) in sorted(known.items())])
    return parent, anchor_meta, anchor_evidence, anchor_ref, inputs, supports, metadata, bound


def item(index, repeat, slot):
    return dict(index=index, repeat=repeat, expected_slot=slot, split="test_noisy")


def make_plan(anchor_meta, anchor_evidence, inputs, supports):
    setting = anchor_meta["setting"]
    anchor = [item(row["index"], 0, slot) for slot, row in enumerate(anchor_meta["items"])]
    batches = [dict(index=0, phase=worker.REPLAY_PHASE, setting=setting, items=anchor, native_seed=worker.OLD_SEED,
                    technical_replay=True)]
    evidence = np.zeros((8, 20, 30, 3))
    evidence[0] = anchor_evidence
    local = []
    for repeat, seed in worker.SEEDS.items():
        index = repeat - 2
        slots = [None] * 20
        for position, image in enumerate(sorted(inputs)):
            origin = (2 * position + 3 * (repeat - 3)) % 20
            slot = next((origin + delta) % 20 for delta in range(20)
                        if slots[(origin + delta) % 20] is None and (origin + delta) % 20 not in supports[image])
            slots[slot] = item(image, repeat, slot)
            supports[image].add(slot)
            evidence[index, slot] = inputs[image]
            local.append(dict(index=image, repeat=repeat, slot=slot, seed=seed, batch=index))
        batches.append(dict(index=index, phase=worker.DATA_PHASE, setting=setting, items=slots, native_seed=seed,
                            technical_replay=False))
    require(all(len(positions) == 10 for positions in supports.values()), "Archived and fresh slots must be distinct per image")
    plan = dict(schema="human_pilot_native_plan_v1", stage=worker.STAGE, task=worker.TASK, seed=1729,
                neural_seed=worker.OLD_SEED, batch_size=20, native_execution=worker.BACKEND, batches=batches,
                human_outcomes_included=False, raw_human_records_included=False,
                coverage=dict(image_indices=sorted(inputs), native_data_paths=70, scope="source_0_Cow92_focal_only",
                              focal_images=10, new_repeats_per_image=7, archived_repeats_per_image=3,
                              full_presented_noisy_coverage=False))
    plan["plan_sha256"] = fingerprint(plan)
    return plan, evidence, local


def bundle(destination, original, additions):
    with ZipFile(original) as prior, ZipFile(destination, "x", ZIP_DEFLATED, compresslevel=5) as out:
        source = json.loads(prior.read("source_manifest.json"))
        require(len(prior.namelist()) == len(source["files"]) + 1
                and set(prior.namelist()) == set(source["files"]) | {"source_manifest.json"}
                and all(source[key] is False for key in FLAGS)
                and source["files"][PARENT_WORKER] == PARENT_WORKER_SHA, "Original native source inventory differs")
        files = {}
        for name, digest in sorted(source["files"].items()):
            path = PurePosixPath(name)
            require(not path.is_absolute() and ".." not in path.parts and "\\" not in name, "Unsafe archived member")
            if not ((path.suffix == ".py" and path.parts[0] in {"behavioral", "bridge", "decision", "tools"})
                    or path.parts[:2] == ("validation_evidence", "protected_kinetics")):
                continue
            data = prior.read(name)
            require(sha256(data).hexdigest() == digest, "Changed original source member " + name)
            out.writestr(name, data)
            files[name] = digest
        for name, path in sorted(additions.items()):
            require(name not in files, "Must never replace an original graph or fixture")
            out.writestr(name, path.read_bytes())
            files[name] = sha(path)
        encoded = json.dumps(dict(schema="goal41_K3_t11_focal_source_v1", files=files, original_bundle_sha256=ARCHIVE_SHA,
                                  **{name: False for name in FLAGS}), sort_keys=True).encode()
        out.writestr("source_manifest.json", encoded)
    with ZipFile(destination) as saved:
        require(saved.testzip() is None, "Exact capsule CRC check failed")
    return bind(destination), sha256(encoded).hexdigest()


def notebook(parent, metadata, job):
    doc = read(Path(parent["directory"]) / metadata["code_file"])
    cell, = [row for row in doc["cells"] if row["cell_type"] == "code"]
    source = "".join(cell["source"])
    assignment, = [node for node in ast.parse(source).body if isinstance(node, ast.Assign) and len(node.targets) == 1
                   and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "JOB"]
    old = "import behavioral.research.goal38_k3_image_oracle_gpu as worker"
    new = "import behavioral.research." + Path(MODULE).stem + " as worker"
    deadline = "time.monotonic()+43200"
    require(source.count(old) == source.count(deadline) == 1 and "pinned_cuda_environment.json" in source,
            "Exact previously submitted CUDA bootstrap changed")
    token = base64.b64encode(lzma.compress(json.dumps(job, sort_keys=True, separators=(",", ":")).encode())).decode()
    lines = source.splitlines(keepends=True)
    source = ("".join(lines[:assignment.lineno - 1]) + f"JOB=json.loads(lzma.decompress(base64.b64decode({token!r})))\n"
              + "".join(lines[assignment.end_lineno:]))
    source = source.replace(old, new).replace(deadline, "time.monotonic()+JOB['wall_seconds']")
    ast.parse(source)
    cell["source"] = source
    doc["cells"] = [dict(cell_type="markdown", metadata={}, source="# Protected t11 ownTRAIN focal repeat extension"), cell]
    return doc


COLD = """
import json, sys
from pathlib import Path
import numpy as np
root, job_path = (Path(v).resolve() for v in sys.argv[1:])
sys.path.insert(0, str(root))
from behavioral.research import goal41_k3_t11_focal_r10_gpu as worker
from behavioral.research import joint_intrinsic_image_gpu as parent
from decision import synaptic_precision_graph as graph
assert all(Path(m.__file__).resolve().is_relative_to(root) for m in (worker, parent, graph))
with worker.worker_scratch(0) as scratch:
    trial = Path(scratch) / "write_probe"
    trial.write_bytes(b"writable temporary directory")
    assert trial.read_bytes() == b"writable temporary directory"
job = json.loads(job_path.read_text(encoding="utf-8"))
capsule = worker.Frozen(job, root/"focal_inputs")
with np.load(root/job["baseline_anchor"]["relative_path"], allow_pickle=False) as old:
    assert np.array_equal(old["input_evidence"], capsule.evidence[0])
    assert parent.verify_old_anchor({key: old[key] for key in old.files}, job)["status"] == "verified"
for index in range(8):
    batch, evidence, valid, parameters, schedule = capsule.batch_input(index)
    assert batch["native_seed"] == worker.config(batch["native_seed"]).seed
    assert schedule.shape == (30000,20,3) and not schedule[:500].any() and not schedule[10500:].any()
    assert len(valid) == (10 if index else 20)
print("G41_K3_FOCAL_NATIVE_COLD_OK")
"""


def prepare(run_id):
    require(re.fullmatch(PREFIX + r"\d{8}t\d{6}z", run_id), "Fresh UTC run identifier required")
    require(disk_usage(WORK).free >= 900 * 2**20, "Preserve output, source and local save reserve")
    original, anchor_meta, anchor_evidence, anchor, values, old_slots, metadata, references = archived_inputs()
    plan, evidence, identities = make_plan(anchor_meta, anchor_evidence, values, old_slots)
    source_parent = checked(dict(path=original["bundle_path"], sha256=original["bundle_sha256"]), ARCHIVE_SHA)
    parent, remote_meta, parent_preparation, parent_server = protected_bootstrap()
    root = WORK / "kaggle_parallel_vision" / run_id
    dist = ROOT / "dist/kaggle_parallel_vision" / run_id
    with state_lock(root.with_suffix(".lock")):
        require(not root.exists() and not dist.exists(), "Never overwrite an existing preparation")
        root.mkdir()
        dist.mkdir(parents=True)
        inputs = root / "focal_inputs"
        inputs.mkdir()
        array = inputs / "evidence.npz"
        np.savez_compressed(array, input_evidence=evidence)
        evidence_manifest = inputs / "manifest.json"
        write_json(evidence_manifest, dict(schema=worker.SCHEMA, gain_hz=worker.GAIN, file=array.name, sha256=sha(array),
                                          checkpoint_sha256=worker.CHECKPOINT, mapping_sha256=worker.MAPPING,
                                          plan_sha256=plan["plan_sha256"]))
        source, source_manifest = bundle(root / "source.zip", source_parent, {
            "focal_inputs/manifest.json": evidence_manifest, "focal_inputs/evidence.npz": array,
            "input_anchor/activity.npz": checked(anchor, ANCHOR_SHA), MODULE: ROOT / MODULE,
        })
        name, account = "wang-g41-k3-t11-r10", "yasharrs"
        directory = dist / name
        directory.mkdir()
        source_slug = "g41-t11-r10-src-" + source["sha256"][:12]
        exact_anchor = dict(relative_path="input_anchor/activity.npz", sha256=anchor["sha256"],
                            ref=original["kernel_slug"], version=1, batch=ANCHOR_INDEX, source_job=original["job"],
                            source_inventory_sha256=references["original_t11_inventory"]["sha256"])
        job = dict(job=name, account=account, profile=account, directory=str(directory), run_id=run_id,
                   round_id=original["round_id"], stage=worker.STAGE, tasks=[worker.TASK], n_choices=3,
                   profiles=original["profiles"], kernel_slug=f"{account}/{name}-{run_id.removeprefix(PREFIX)}",
                   family="Goal41 fixed t11 ownTRAIN focal seven fresh streams", operation="focal_t11_repeat_confirmation",
                   native_execution=worker.BACKEND, native_seed=worker.OLD_SEED, native_plan=plan,
                   stimulus_envelope_ms=1050.0, gain_hz=worker.GAIN, new_native_image_paths=70,
                   expected_version_number=1, requested_machine_shape="NvidiaTeslaT4", gpu_required=True,
                   required_GPU_workers=2, required_docker_image=parent["required_docker_image"],
                   required_nvcc_version=parent["required_nvcc_version"], wall_seconds=3600, save_reserve_seconds=300,
                   expected_checkpoint_sha256={worker.TASK: worker.CHECKPOINT}, baseline_anchor=exact_anchor,
                   decision_readout=worker.POLICY, synaptic_CPU_reference=original["synaptic_CPU_reference"],
                   evidence_capsule=dict(relative_directory="focal_inputs", manifest_sha256=sha(evidence_manifest)),
                   recurrent_fitting=False, human_data_uploaded=False, raw_human_records_included=False,
                   human_fitting=False, snn_training=False, fixed_vision_and_connector=True, changed_parameters=[],
                   no_automatic_next_stage=True, bundle_path=source["path"], bundle_sha256=source["sha256"],
                   bundle_input=dict(ref=f"{account}/{source_slug}", version=1, is_private=True, file_name=SOURCE_FILE,
                                     sha256=source["sha256"]),
                   expected_input_versions={source_slug: dict(owner=account, version=1)})
        worker.Frozen(job, inputs)
        note_path = directory / "native_images.ipynb"
        write_json(note_path, notebook(parent, remote_meta, job))
        job["notebook_sha256"] = sha(note_path)
        meta = dict(remote_meta, id=job["kernel_slug"], title=job["kernel_slug"].split("/")[-1],
                    code_file=note_path.name, dataset_sources=[job["bundle_input"]["ref"]])
        require(meta["is_private"] is True and meta["enable_gpu"] is True and meta["machine_shape"] == "NvidiaTeslaT4"
                and meta["docker_image"] == job["required_docker_image"], "Exact private pinned runtime required")
        write_json(directory / "kernel-metadata.json", meta)
        job_path = directory / "job-spec.json"
        write_json(job_path, job)
        verify_notebook_job(note_path, job)
        prepare_job(job)
        validate(job)
        pinned_runtime(job)
        jobs_path, deployment = dist / "jobs_manifest.json", root / "deployment.json"
        write_json(jobs_path, dict(schema="parallel_vision_jobs_v1", run_id=run_id, stage=worker.STAGE,
                                   round_id=original["round_id"], jobs=[job], raw_human_upload=False))
        write_json(deployment, dict(schema="parallel_vision_deployment_v1", run_id=run_id, jobs_manifest=str(jobs_path),
                                   jobs={name: dict(job=name, ref=job["kernel_slug"], account=account, profile=account,
                                                    status="PREPARED_NOT_SUBMITTED", version_number=None)}))
        with TemporaryDirectory(dir=WORK, prefix="g41t11-cold-") as scratch:
            extracted = Path(scratch) / "source"
            with ZipFile(source["path"]) as archive:
                archive.extractall(extracted)
            process = subprocess.run(
                [str(WORK / "vision_runtime/Scripts/python.exe"), "-I", "-B", "-X", "utf8", "-c", COLD,
                 str(extracted), str(job_path)], cwd=scratch, text=True, capture_output=True, encoding="utf-8", timeout=90)
        cold_log = root / "cold_source_preflight.log"
        cold_log.write_text(process.stdout + process.stderr, encoding="utf-8")
        require(process.returncode == 0 and "G41_K3_FOCAL_NATIVE_COLD_OK" in process.stdout,
                "Exact isolated archive source or schedule preflight failed")
        registration = root / "focal_repeat_registration.json"
        write_json(registration, dict(schema="goal41_K3_t11_focal_repeat_registration_v1",
                                      status="registered_before_fresh_native_paths", source=bind(__file__),
                                      protected_original=references, old_anchor=exact_anchor, old_anchor_artifact=anchor,
                                      fixed_setting=anchor_meta["setting"], locked_readout=worker.POLICY,
                                      original_train_context="source_0", stimuli=list(metadata.values()), fresh_paths=identities,
                                      fresh_seeds={str(k): v for k, v in worker.SEEDS.items()}, planned_new_paths=70,
                                      technical_anchor_is_not_scientific=True, scope="ten original Cow92 ownTRAIN images only",
                                      aim="Distinguish finite-repeat scarcity from persistent native Dog-choice deficit",
                                      raw_human_uploaded=False, targets_opened=False, held_outcomes_allowed=False,
                                      new_fits=0, new_native_paths=0, recorded_at=now()))
        cold = root / "cold_source_preflight.json"
        write_json(cold, dict(schema="goal41_K3_t11_focal_repeat_cold_v1", status="verified_offline_before_submission",
                             jobs_manifest=bind(jobs_path), registration=bind(registration), code_log=bind(cold_log),
                             exact_original_schedules=True, actual_GPU_paths_verified=False, technical_anchor_batches=1,
                             fresh_seed_count=7, new_native_image_paths=70, source_target_rows_included=False,
                             input_tensor=bind(array), packed_source=source, source_manifest_sha256=source_manifest))
        prep = root / "preparation.json"
        write_json(prep, dict(schema=SCHEMA, status="prepared_offline_not_submitted", run_id=run_id, builder=bind(__file__),
                              source_bundle=source, source_manifest_sha256=source_manifest, worker_source=bind(ROOT / MODULE),
                              jobs_manifest=bind(jobs_path), deployment=str(deployment), initial_deployment=bind(deployment),
                              registration=bind(registration), cold_source_preflight=bind(cold),
                              pinned_parent_preparation=parent_preparation, pinned_parent_server=parent_server,
                              new_native_image_paths=70, new_remote_submissions=0, raw_human_data_uploaded=False,
                              expected_ref=job["kernel_slug"], expected_version=1, recorded_at=now()))
    return bind(prep)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    print(json.dumps(prepare(parser.parse_args().run_id), indent=2))
