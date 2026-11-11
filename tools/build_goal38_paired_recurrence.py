"""Prepare an exact-input, full-Wang recurrence attribution pilot over six private shards."""

from argparse import ArgumentParser
import ast
import base64
from collections import defaultdict, Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
import lzma
from pathlib import Path, PurePosixPath
import re
import shutil
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from behavioral.pilot.common import fingerprint
from decision.recurrence_ablation import RecurrenceCircuit
from tools.build_goal37_recurrence_jobs import PARENTS
from tools.column_joint_source import verify_notebook_job
from tools.kaggle_parallel_vision import prepare_job, write_json
from tools.goal38_paired_recurrence_worker_source import MODULE, render
from tools.protected_kinetic_api import bind, read, sha
from tools.replay_goal38_fixed_reporting_repeats import Archive, rows
from tools.upload_private_wang_bundles import validate
from tools.validate_goal38_reporting_folds import checked, load_registration, require


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent / "work"
STATE = ROOT / "research/GOAL38_DESCRIPTIVE_READOUT_RESUMPTION_20261111.json"
OVERLAP = WORK / "coupled_column_wang_20261106/goal36_attribution_cache_overlap_20261110_01.json"
OVERLAP_SHA = "fd9b602cf0ac2964d4b394b29ad5974c6980a7edc3bd2cdee8b694d7fd896b56"
STAGE = "goal38_paired_recurrence_R3"
DATA_PHASE = "goal38_paired_recurrence_OFF_images"
BACKEND = "two_gpu_paired_recurrence_OFF_goal38_v1"
SEED = 2026110201
ACCOUNTS = {
    "3class": (("yasharrs", "yasharrs"), ("yshahir", "yshahir"), ("aahm18766", "aahm18766")),
    "4class": (("yasharrshahir", "personal"), ("ibrainbytes", "ibrainbytes"), ("barekati77", "barekati77")),
}
SIZES = {"3class": 540, "4class": 720}
WORKER_FILES = ("behavioral/research/paired_recurrence_bank.py", "tools/goal38_paired_recurrence_worker_source.py")
SOURCE_FILE = "paired_wang_source.bin"
ROUND = "20261031t201300z"
ON = RecurrenceCircuit().to_dict()
OFF = RecurrenceCircuit(recurrent_E_switch=0., recurrent_I_switch=0.).to_dict()


def load_trace(meta, activity, ref, batch, task):
    meta = read(meta)
    require(meta["index"] == batch and meta["native_seed"] == SEED
            and meta["input_window_ms"] == [50, 1050.], "Archived clock, seed or batch differs")
    with np.load(activity, allow_pickle=False) as data:
        evidence = data["input_evidence"]
        gain = float(data["gain_hz"])
        count_shape = data["pool_counts"].shape
        clock = data["time_ms"]
    require(evidence.shape == (20, 30, int(task[0])) and evidence.dtype == np.float64
            and np.isfinite(evidence).all() and np.min(evidence) >= 0 and np.isfinite(gain) and gain > 0
            and float(np.max(evidence)) * gain <= 10000
            and count_shape == (20, int(task[0]), 30000)
            and np.allclose(clock, np.arange(30000) * .1, atol=1e-8, rtol=0)
            and meta["valid_slots"] == [i for i, item in enumerate(meta["items"]) if item is not None],
            f"Invalid archived evidence or native output shape: {ref}/{batch}")
    return meta, evidence, gain


def verify_path(row, trace, ref, batch, mode):
    meta, evidence, gain = trace
    native = row["physical_native_path"]
    slot = native["slot"]
    item = meta["items"][slot]
    require(native == dict(ref=ref, version=1, batch=batch, slot=slot, seed=SEED)
            and meta["setting"] == row["setting"]
            and item is not None and item["expected_slot"] == slot
            and all(item[k] == row[k] for k in ("index", "repeat", "label", "source_id", "noise_level", "split"))
            and item["split"] == "test_noisy", "Archived physical stimulus binding differs")
    circuit = row["setting"]["circuit"]
    if mode == "ON":
        require(all(ON[k] == v for k, v in circuit.items())
                and ON["recurrent_E_switch"] == ON["recurrent_I_switch"] == 1., "Original ON circuit differs")
    else:
        require(circuit == OFF, "Original OFF circuit differs")
    return evidence[slot], gain


def archived_inputs(task, state, plan, old):
    spec = plan["tasks"][task]
    original_rows = [row for row in rows(spec["endpoints"]) if row["repeat"] in (0, 1, 2)]
    by_pair = {(row["index"], row["repeat"]): row for row in original_rows}
    require(len(original_rows) == len(by_pair) == 3 * SIZES[task]
            and set(by_pair) == {(index, repeat) for index in range(SIZES[task]) for repeat in range(3)},
            "Expected exactly the original physical repeats 0, 1, 2 of every noisy image")
    lock = read(checked(state["original_fold_TRAIN_locks"][task]))["rehashed_native_files"]
    jobs = {job["kernel_slug"]: job for job in read(checked(plan["jobs"]))["jobs"] if job["tasks"] == [task]}
    on_archive = Archive(spec["inventories"], jobs, task)
    require(set(jobs) == set(spec["refs"]), "Original submitted jobs differ")

    def on_trace(ref, batch):
        prefix = f"human_outputs/batches/batch_{batch:04d}/"
        names = [prefix + leaf for leaf in ("batch.json", "activity.npz")]
        paths = [on_archive.get(ref, name) for name in names]
        require(all(on_archive.used[f"{ref}/1/{name}"] == lock[f"{ref}/1/{name}"] for name in names),
                "Archived ON trace differs from the independently rehashed record")
        return load_trace(*paths, ref, batch, task), on_archive.used[f"{ref}/1/{names[1]}"]

    groups = defaultdict(list)
    for key, row in by_pair.items():
        physical = row["physical_native_path"]
        groups[physical["ref"], physical["batch"]].append((key, row))
    programs, bindings = {}, {}
    for (ref, batch), group in sorted(groups.items()):
        trace, source = on_trace(ref, batch)
        for key, row in group:
            e, gain = verify_path(row, trace, ref, batch, "ON")
            programs[key] = e.copy(), gain
            bindings[key] = dict(index=row["index"], repeat=row["repeat"], source_id=row["source_id"],
                                 label=row["label"], noise_level=row["noise_level"],
                                 original_ON=row["physical_native_path"], original_ON_activity=source)
    setting = original_rows[0]["setting"]
    keys = ("gain", "contrast", "window_ms", "evidence_case", "mapping_sha256")
    require(all(all(row["setting"][k] == setting[k] for k in keys) for row in original_rows)
            and setting["contrast"] == 1 and setting["window_ms"] == 1000
            and setting["evidence_case"] == "causal-kernel"
            and setting["gain"] == {"3class": 16., "4class": 8.}[task]
            and len({v[1] for v in programs.values()}) == 1,
            "The stimulus connector or numerical gain varies within task")
    for index in range(SIZES[task]):
        require(len({by_pair[index, r]["physical_native_path"]["slot"] for r in range(3)}) == 3,
                "Repeat streams are not physically distinct")

    anchor_ref = sorted(jobs)[0]
    anchor, anchor_source = on_trace(anchor_ref, 2)
    require(anchor[0]["setting"] == setting and len(anchor[0]["valid_slots"]) == 20, "Original anchor input identity differs")
    reused = {}
    if task == "4class":
        archive_plan = read(checked(old["old_off_bank"]))
        off_job, = [job for job in read(checked(archive_plan["jobs_manifest"]))["jobs"] if job["job"] == "wang-off-4c"]
        proof, = [proof for proof in archive_plan["jobs"] if proof["job"] == off_job["job"]]
        off_spec = old["k4_reference_off"]
        require(proof["status"] == "verified" and proof["old_anchor"]["actual_spike_checks"]["passed"]
                and proof["inventory"] == off_spec["inventory"], "No complete original OFF anchor and archive")
        off_archive = Archive([off_spec["inventory"]], {off_job["kernel_slug"]: off_job}, task)
        groups = defaultdict(list)
        for row in rows(off_spec["endpoints"]):
            physical = row["physical_native_path"]
            groups[physical["ref"], physical["batch"]].append(row)
        for (ref, batch), group in sorted(groups.items()):
            prefix = f"human_outputs/batches/batch_{batch:04d}/"
            names = [prefix + leaf for leaf in ("batch.json", "activity.npz")]
            paths = [off_archive.get(ref, name) for name in names]
            independently_hashed = off_spec["hashed_activity_archives"].get(names[1])
            if independently_hashed is not None:
                require(off_archive.used[f"{ref}/1/{names[1]}"]["sha256"] == independently_hashed["sha256"],
                        "OFF raw activity is not the independently hashed file")
            trace = load_trace(*paths, ref, batch, task)
            for row in group:
                key = row["index"], row["repeat"]
                orig = by_pair[key]
                original, original_gain = programs[key]
                archived, archived_gain = verify_path(row, trace, ref, batch, "OFF")
                require(key not in reused
                        and all(orig[k] == row[k] for k in ("index", "repeat", "label", "source_id", "noise_level", "split"))
                        and all(orig["setting"][k] == row["setting"][k] for k in keys)
                        and orig["physical_native_path"]["slot"] == row["physical_native_path"]["slot"]
                        and original_gain == archived_gain
                        and np.array_equal(original * original_gain, archived * archived_gain),
                        "OFF cache does not match the original physical stimulus and random stream")
                reused[key] = dict(physical_path=row["physical_native_path"],
                                   activity=off_archive.used[f"{ref}/1/{names[1]}"])
        require(len(reused) == 600 and Counter(repeat for _, repeat in reused) == {0:200, 1:200, 2:200},
                "Expected 600 independently matched K4 OFF cached trajectories")
    return jobs, setting, programs, bindings, (anchor_ref, anchor, anchor_source), reused


def safe_item(item, slot):
    return dict(index=item["index"], repeat=item["repeat"], expected_slot=slot, split="test_noisy")


def shard(task, repeat, setting, programs, bindings, anchor, reused):
    meta, anchor_evidence, anchor_gain = anchor[1]
    k = int(task[0])
    buckets = [[] for _ in range(20)]
    for key, trace in sorted(programs.items()):
        if key[1] != repeat or key in reused:
            continue
        binding = bindings[key]
        buckets[binding["original_ON"]["slot"]].append((key, trace))
    batches = [dict(index=0, phase="baseline_anchor", setting=dict(setting, circuit=ON),
                    items=[safe_item(item, slot) for slot, item in enumerate(meta["items"])])]
    arrays = [anchor_evidence]
    indices = []
    for offset in range(max(map(len, buckets))):
        index = len(batches)
        evidence = np.zeros((20, 30, k))
        items = [None] * 20
        for slot, bucket in enumerate(buckets):
            if offset >= len(bucket):
                continue
            key, (rates, gain) = bucket[offset]
            require(gain == anchor_gain, "Archived ON gain changes within a matched task")
            evidence[slot] = rates
            items[slot] = safe_item(bindings[key], slot)
            bindings[key]["new_OFF"] = dict(batch=index, slot=slot, repeat=repeat, seed=SEED)
            indices.append(key[0])
        arrays.append(evidence)
        batches.append(dict(index=index, phase=DATA_PHASE, setting=dict(setting, circuit=OFF), items=items))
    require(len(indices) == SIZES[task] - sum(r == repeat for _, r in reused)
            and len(indices) == len(set(indices)), "Scored shard lost or duplicated physical paths")
    plan = dict(schema="human_pilot_native_plan_v1", stage=STAGE, task=task, repeat=repeat,
                seed=1729, neural_seed=SEED, batch_size=20, native_execution=BACKEND,
                human_outcomes_included=False, raw_human_records_included=False, batches=batches,
                coverage=dict(image_indices=sorted(indices), native_data_paths=len(indices)))
    plan["plan_sha256"] = fingerprint(plan)
    return plan, np.stack(arrays), anchor_gain


def pinned_parent(task):
    root = Path(read(STATE)["original_repository"])
    manifest = root / PARENTS[task].relative_to(ROOT)
    value = read(manifest)
    job = next(j for j in value["jobs"] if j["tasks"] == [task])
    proof_path = WORK / "kaggle_parallel_vision" / value["run_id"] / "verified_01/comparison.json"
    proof = read(proof_path)
    require(proof["status"] == "verified" and proof["jobs_manifest"] == bind(manifest)
            and sha(job["bundle_path"]) == job["bundle_sha256"]
            and job["required_nvcc_version"] == "12.8.93"
            and any(p["job"] == job["job"] and p["pinned_worker_environment"]["observed_nvcc_version"] == "12.8.93"
                    for p in proof["jobs"]), "Exact verified CUDA 12.8.93 parent required")
    return job, proof_path


def pinned_notebook(parent, job):
    metadata, _, _ = prepare_job(parent)
    path = Path(parent["directory"]) / metadata["code_file"]
    verify_notebook_job(path, parent)
    doc = read(path)
    cell, = [cell for cell in doc["cells"] if cell["cell_type"] == "code"]
    code = "".join(cell["source"])
    assignment, = [node for node in ast.parse(code).body if isinstance(node, ast.Assign)
                   and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "JOB"]
    module = {"3class": "temporal_contrast_gpu", "4class": "column_joint_gpu"}[job["tasks"][0]]
    old = f"import behavioral.research.{module} as worker"
    old_fixture = "code/'validation_evidence/protected_kinetics'"
    require(code.count(old) == code.count(old_fixture) == 1 and "pinned_cuda_environment.json" in code,
            "Exact pinned dual-device parent bootstrap required")
    token = base64.b64encode(lzma.compress(json.dumps(job, sort_keys=True, separators=(",", ":")).encode())).decode()
    lines = code.splitlines(keepends=True)
    source = ("".join(lines[:assignment.lineno-1]) + f"JOB=json.loads(lzma.decompress(base64.b64decode({token!r})))\n"
              + "".join(lines[assignment.end_lineno:]))
    source = source.replace(old, "import behavioral.research.paired_recurrence_gpu as worker")
    source = source.replace(old_fixture, "code/'validation_evidence/recurrence'")
    ast.parse(source)
    cell["source"] = source
    doc["cells"] = [dict(cell_type="markdown", metadata={}, source="# Exact-input Wang recurrence attribution pilot"), cell]
    return doc, metadata


def source_zip(old_job, source, folder, anchor):
    original = checked(dict(path=old_job["bundle_path"], sha256=old_job["bundle_sha256"]))
    excluded = {"input_anchor", "evidence_inputs", "wheelhouse"}
    additions = {WORKER_FILES[0]: ROOT / WORKER_FILES[0]}
    additions.update({"paired_inputs/" + p.name: p for p in folder.iterdir() if p.suffix in (".npz", ".json")})
    additions["input_anchor/activity.npz"] = checked(anchor[2])
    with ZipFile(original) as prior, ZipFile(source, "x", compression=ZIP_DEFLATED, compresslevel=5) as out:
        prior_spec = json.loads(prior.read("source_manifest.json"))
        require(set(prior.namelist()) == set(prior_spec["files"]) | {"source_manifest.json"}, "Original source inventory differs")
        files = {}
        for name, digest in sorted(prior_spec["files"].items()):
            path = PurePosixPath(name)
            require(not path.is_absolute() and ".." not in path.parts, "Unsafe historical source member")
            if path.parts[0] in excluded or name in additions or name == MODULE:
                continue
            if path.suffix != ".py" and path.parts[:2] != ("validation_evidence", "recurrence"):
                continue
            data = prior.read(name)
            require(sha256(data).hexdigest() == digest, "Archived recurrence source bytes differ")
            out.writestr(name, data)
            files[name] = digest
        for name, path in sorted(additions.items()):
            out.write(path, name)
            files[name] = sha(path)
        worker = render()
        out.writestr(MODULE, worker)
        files[MODULE] = sha256(worker).hexdigest()
        spec = dict(schema="goal38_paired_recurrence_source_v1", files=files,
                    retained_parent_sha256=old_job["bundle_sha256"], contains_human_data=False,
                    human_outcomes_included=False, human_response_targets_included=False, contains_vision_weights=False)
        out.writestr("source_manifest.json", json.dumps(spec, sort_keys=True))
    with ZipFile(source) as archive:
        require(archive.testzip() is None, "Source capsule CRC check failed")
    return bind(source)


def prepare(run_id, *, inputs_only=False):
    require(re.fullmatch(r"goal38-paired-recurrence-\d{8}t\d{6}z", run_id) is not None, "Fresh UTC run identifier required")
    stamp = run_id.removeprefix("goal38-paired-recurrence-")
    work = WORK / "kaggle_parallel_vision" / run_id
    dist = ROOT / "dist/kaggle_parallel_vision" / run_id
    require(not (work / "preparation.json").exists() and not dist.exists(), "Run already prepared")
    require(shutil.disk_usage(WORK).free >= (512 + 350) * 2**20, "Preserve at least 350 MiB for outputs plus 512 MiB reserve")
    work.mkdir(exist_ok=True)
    state = read(STATE)
    original = state["original_fold_registration"]
    plan = load_registration(checked(original), original["sha256"])
    require(sha(OVERLAP) == OVERLAP_SHA, "Independently verified original cache overlap changed")
    overlap = read(OVERLAP)
    old_bank = read(checked(overlap["old_off_bank"]))
    old_job, = [j for j in read(checked(old_bank["jobs_manifest"]))["jobs"] if j["job"] == "wang-off-4c"]
    for task in ACCOUNTS:
        print(f"Verifying exact {task} ON inputs and OFF cache", flush=True)
        folder = work / task
        require(not folder.exists(), "Preserve pre-existing staged task data")
        folder.mkdir()
        jobs, setting, programs, pairs, anchor, reused = archived_inputs(task, state, plan, overlap)
        checkpoint_hashes = {j["expected_checkpoint_sha256"][task] for j in jobs.values()}
        checkpoint, = checkpoint_hashes
        manifest = dict(schema="goal38_paired_recurrence_inputs_v1", task=task, checkpoint_sha256=checkpoint,
                        mapping_sha256=setting["mapping_sha256"], gain_hz=anchor[1][2], shards={})
        for repeat in range(3):
            native, values, gain = shard(task, repeat, setting, programs, pairs, anchor, reused)
            path = folder / f"repeat_{repeat}.npz"
            np.savez_compressed(path, input_evidence=values)
            manifest["shards"][str(repeat)] = dict(file=path.name, sha256=sha(path), plan_sha256=native["plan_sha256"])
            require(gain == manifest["gain_hz"], "Archive gain differs across shards")
            write_json(work / f"{task}_plan_{repeat}.json", native)
        write_json(folder / "manifest.json", manifest)
        pair_path = work / f"{task}_local_pair_map.json"
        for key, item in reused.items():
            pairs[key]["reused_OFF"] = item
        write_json(pair_path, dict(task=task, original_noise_paths=len(programs), verified_cache_reuse=len(reused),
                                   pairs=[pairs[k] for k in sorted(pairs)], original_endpoint=plan["tasks"][task]["endpoints"]))
        write_json(work / f"{task}_local_source.json", dict(checkpoint_sha256=checkpoint, gain_hz=manifest["gain_hz"],
                   anchor_ref=anchor[0], anchor_batch=anchor[1][0]["index"], anchor_archive=anchor[2],
                   new_paths=len(programs)-len(reused), reused_paths=len(reused)))
    if inputs_only:
        print(f"Staged verified numerical inputs: {work}", flush=True)
        return work
    return package(run_id, old_job)


def package(run_id, old_job=None):
    from behavioral.research.paired_recurrence_bank import FrozenBatches, dispatch
    stamp = run_id.removeprefix("goal38-paired-recurrence-")
    work = WORK / "kaggle_parallel_vision" / run_id
    dist = ROOT / "dist/kaggle_parallel_vision" / run_id
    if old_job is None:
        bank = read(checked(read(OVERLAP)["old_off_bank"]))
        old_job, = [j for j in read(checked(bank["jobs_manifest"]))["jobs"] if j["job"] == "wang-off-4c"]
    require(not dist.exists() and not (work / "preparation.json").exists(), "Run already prepared")
    dist.mkdir(parents=True)
    job_specs, proofs = [], {}
    for task, accounts in ACCOUNTS.items():
        folder = work / task
        details = read(work / f"{task}_local_source.json")
        anchor = (details["anchor_ref"], None, details["anchor_archive"])
        parent, parent_proof = pinned_parent(task)
        source = source_zip(old_job, work / f"{task}_source.zip", folder, anchor)
        source_manifest = sha(folder / "manifest.json")
        proofs[task] = dict(source=source, pair_map=bind(work / f"{task}_local_pair_map.json"),
                            parent_environment=bind(parent_proof), anchor=details["anchor_archive"],
                            new_paths=details["new_paths"], reused_paths=details["reused_paths"])
        for repeat, (account, profile) in enumerate(accounts):
            plan = read(work / f"{task}_plan_{repeat}.json")
            dispatch(plan)
            name = f"wang-g38-off-{task[0]}c-r{repeat}"
            directory = dist / name
            directory.mkdir()
            slug = "g38-recurrence-src-" + source["sha256"][:12]
            metadata, _, _ = prepare_job(parent)
            job = dict(job=name, account=account, profile=profile, directory=str(directory),
                       n_choices=int(task[0]), tasks=[task], profiles=parent["profiles"],
                       run_id=run_id, round_id=ROUND, stage=STAGE, kernel_slug=f"{account}/{name}-{stamp}",
                       family=f"Goal38 paired recurrence OFF K{task[0]} R{repeat}",
                       operation="true_recurrence_attribution", native_execution=BACKEND,
                       circuit_variant="true_recurrence_transmission_runtime_v30", native_plan=plan, native_seed=SEED,
                       stimulus_envelope_ms=1050., new_native_image_paths=plan["coverage"]["native_data_paths"],
                       required_GPU_workers=2, gpu_required=True, requested_machine_shape=metadata["machine_shape"],
                       expected_version_number=1, required_docker_image=parent["required_docker_image"],
                       required_nvcc_version=parent["required_nvcc_version"],
                       expected_checkpoint_sha256={task:details["checkpoint_sha256"]},
                       evidence_capsule=dict(relative_directory="paired_inputs", manifest_sha256=source_manifest),
                       baseline_anchor=dict(relative_path="input_anchor/activity.npz", sha256=details["anchor_archive"]["sha256"],
                                            ref=details["anchor_ref"], version=1, batch=details["anchor_batch"]),
                       gain_hz=details["gain_hz"], recurrent_fitting=False, human_data_uploaded=False,
                       human_fitting=False, snn_training=False, fixed_vision_and_connector=True,
                       changed_parameters=["recurrent_E_switch", "recurrent_I_switch"], no_automatic_next_stage=True,
                       bundle_path=source["path"], bundle_sha256=source["sha256"],
                       bundle_input=dict(ref=f"{account}/{slug}", version=1, is_private=True,
                                         file_name=SOURCE_FILE, sha256=source["sha256"]),
                       expected_input_versions={slug:dict(owner=account, version=1)})
            FrozenBatches(folder, job)
            doc, metadata = pinned_notebook(parent, job)
            notebook = directory / "native_images.ipynb"
            write_json(notebook, doc)
            job["notebook_sha256"] = sha(notebook)
            metadata.update(id=job["kernel_slug"], title=job["kernel_slug"].split("/")[-1],
                            code_file=notebook.name, dataset_sources=[job["bundle_input"]["ref"]])
            require(metadata["is_private"] is True and metadata["enable_gpu"] is True
                    and metadata["docker_image"] == job["required_docker_image"], "Pinned private GPU metadata differs")
            write_json(directory / "kernel-metadata.json", metadata)
            write_json(directory / "job-spec.json", job)
            verify_notebook_job(notebook, job)
            prepare_job(job)
            validate(job)
            job_specs.append(job)
    manifest = dist / "jobs_manifest.json"
    state_path = work / "deployment.json"
    write_json(manifest, dict(schema="parallel_vision_jobs_v1", run_id=run_id, stage=STAGE, round_id=ROUND, jobs=job_specs))
    write_json(state_path, dict(schema="parallel_vision_deployment_v1", run_id=run_id, jobs_manifest=str(manifest),
                               jobs={j["job"]:dict(job=j["job"], ref=j["kernel_slug"], account=j["account"], profile=j["profile"],
                                                   status="PREPARED_NOT_SUBMITTED") for j in job_specs}))
    report = work / "preparation.json"
    write_json(report, dict(schema="goal38_paired_recurrence_preparation_v1", status="prepared_not_submitted",
                            run_id=run_id, recorded_at=datetime.now(timezone.utc).isoformat(),
                            builder=bind(__file__), jobs_manifest=bind(manifest), state=str(state_path),
                            original_plan=read(STATE)["original_fold_registration"], archived_overlap=bind(OVERLAP),
                            worker_sources={name:bind(ROOT / name) for name in WORKER_FILES},
                            tasks=proofs, planned_new_paths=sum(v["new_paths"] for v in proofs.values()),
                            archived_off_paths_reused=sum(v["reused_paths"] for v in proofs.values()),
                            final_R10=False, human_outcomes_read=False, new_remote_submissions=0,
                            human_data_uploaded=False, goal_complete=False))
    return report


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--inputs-only", action="store_true")
    modes.add_argument("--package-only", action="store_true")
    args = parser.parse_args()
    print(package(args.run_id) if args.package_only else prepare(args.run_id, inputs_only=args.inputs_only))

