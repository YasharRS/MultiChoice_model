"""Stage three matched native K4 ON shards for the locked dominance candidate."""

from argparse import ArgumentParser
import ast
from collections import defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from behavioral.pilot.common import fingerprint
from decision.config import WangConfig
from tools.audit_goal38_k4_dominant_evidence import (
    SCHEMA as SCREEN_SCHEMA, checked, read_binding, read_rows, redistribute, require, sha,
)
from tools.build_goal38_paired_recurrence import ACCOUNTS, ON, SEED, pinned_notebook, pinned_parent, safe_item
from tools.column_joint_source import verify_notebook_job
from tools.kaggle_parallel_vision import now, prepare_job, write_json
from tools.protected_kinetic_api import bind, read
from tools.upload_private_wang_bundles import validate

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent / "work"
TASK = "4class"
PREFIX = "goal38-k4-dominant-evidence-"
STAGE = "goal38_K4_dominant_evidence_R3"
PHASE = "goal38_K4_dominant_evidence_ON_images"
BACKEND = "two_gpu_goal38_K4_dominant_evidence_ON_v1"
INPUT_SCHEMA = "goal38_K4_dominant_evidence_inputs_v1"
PARENT_RUN = WORK / "kaggle_parallel_vision/goal38-paired-recurrence-20261111t170030z"
PARENT_SOURCE_SHA = "9d6b0ae9dbf2079aa8ced2567f5a168ede7659717f24f06ebd4836b0c3f91848"
SCREEN_SHA = "a06bd3ae7059ddfec6884aa3f654598948c7a367598e0c62a9978c28f410f884"
ADAPTER_OLD = "behavioral/research/paired_recurrence_bank.py"
WORKER_OLD = "behavioral/research/paired_recurrence_gpu.py"
ADAPTER = "behavioral/research/goal38_k4_dominant_evidence_bank.py"
WORKER = "behavioral/research/goal38_k4_dominant_evidence_gpu.py"


def replace(source, pairs):
    for previous, replacement in pairs:
        require(source.count(previous) == 1, f"Frozen runtime text changed at {previous}")
        source = source.replace(previous, replacement)
    ast.parse(source)
    return source.encode("utf-8")


def make_shards(reg, prior_spec, folder, parent_source):
    fold = read_binding(reg["protocol"])["tasks"][TASK]["folds"]["source"][0]
    train = set(fold["train_ids"])
    require(not train & set(fold["validation_ids"]) and fold["train_rows"] == 11200, "Original TRAIN fold differs")
    bank = read_binding(reg["native"])
    data = [p for p in read_rows(bank["tasks"][TASK]["pairs"]) if p["source_id"] in train]
    require(len(data) == 1680, "Expected three actual paired paths for every TRAIN image")
    parent_plan = prior_spec["native_plan"]
    anchor = parent_plan["batches"][0]
    require(anchor["setting"]["circuit"] == ON, "Historical immutable ON anchor differs")
    gain = prior_spec["gain_hz"]
    anchor_ref = read(PARENT_RUN / "preparation.json")["tasks"][TASK]["anchor"]
    with np.load(checked(anchor_ref), allow_pickle=False) as archive:
        anchor_rates = archive["input_evidence"]
        require(float(archive["gain_hz"]) == gain and anchor_rates.shape == (20, 30, 4),
                "Protected anchor gain or geometry differs")
    with ZipFile(parent_source) as archive:
        require(hashlib.sha256(archive.read("input_anchor/activity.npz")).hexdigest() == anchor_ref["sha256"],
                "Notebook anchor does not contain protected original ON activity")
    manifest = dict(schema=INPUT_SCHEMA, task=TASK, checkpoint_sha256=prior_spec["expected_checkpoint_sha256"][TASK],
                    mapping_sha256=anchor["setting"]["mapping_sha256"], gain_hz=gain, shards={})
    plans, local_map, shapes, original_rates, physical_slots = [], [], [], {}, defaultdict(set)
    cfg = WangConfig(4, batch_size=20, seed=SEED, stim_on_ms=50, stim_off_ms=1050)

    @lru_cache(maxsize=48)
    def load_activity(path, digest):
        with np.load(checked(dict(path=path, sha256=digest)), allow_pickle=False) as archive:
            require(float(archive["gain_hz"]) == gain, "Archived gain changed")
            return archive["input_evidence"]

    for repeat in range(3):
        matching = defaultdict(list)
        for row in data:
            if row["repeat"] != repeat:
                continue
            identity = row["original_ON"]
            require(identity["version"] == 1 and identity["seed"] == SEED,
                    "Archived physical repeat is incompatible")
            matching[identity["ref"], identity["batch"]].append(row)
        values, batches, indices = [anchor_rates], [anchor], set()
        for _, pairs in sorted(matching.items()):
            batch_id = len(batches)
            items = [None] * 20
            evidence = np.zeros((20, 30, 4))
            for row in pairs:
                identity, ref = row["original_ON"], row["original_ON_activity"]
                i, slot = row["index"], identity["slot"]
                require(items[slot] is None and i not in indices and slot not in physical_slots[i],
                        "Duplicate archived physical batch or repeat slot")
                original = load_activity(ref["path"], ref["sha256"])[slot]
                if i in original_rates:
                    require(np.array_equal(original_rates[i], original), "Across-repeat evidence changed")
                else:
                    original_rates[i] = original.copy()
                hz = original * gain
                adapted = redistribute(hz)
                evidence[slot] = adapted / gain
                require(np.allclose(evidence[slot] * gain, adapted, rtol=2e-15, atol=1e-12)
                        and np.allclose((evidence[slot] * gain).sum(axis=-1), hz.sum(axis=-1), rtol=2e-15, atol=1e-12),
                        "Serialized normalized evidence changed physical Hz or per-bin total")
                items[slot] = safe_item(row, slot)
                indices.add(i)
                physical_slots[i].add(slot)
                local_map.append(dict(index=i, repeat=repeat, source_id=row["source_id"], label=row["label"],
                                      noise_level=row["noise_level"], baseline=identity, baseline_activity=ref,
                                      candidate=dict(batch=batch_id, slot=slot, repeat=repeat, seed=SEED)))
            values.append(evidence)
            batches.append(dict(index=batch_id, phase=PHASE, setting=anchor["setting"], items=items))
        require(len(indices) == 560, "Original TRAIN shard coverage changed")
        plan = dict(schema="human_pilot_native_plan_v1", stage=STAGE, task=TASK, repeat=repeat, seed=1729,
                    neural_seed=SEED, batch_size=20, native_execution=BACKEND, human_outcomes_included=False,
                    raw_human_records_included=False, batches=batches,
                    coverage=dict(image_indices=sorted(indices), native_data_paths=560, scope="original_source_0_ownTRAIN"))
        plan["plan_sha256"] = fingerprint(plan)
        plans.append(plan)
        path = folder / f"repeat_{repeat}.npz"
        payload = np.stack(values)
        np.savez_compressed(path, input_evidence=payload)
        shapes.append(list(payload.shape))
        manifest["shards"][str(repeat)] = dict(file=path.name, sha256=sha(path), plan_sha256=plan["plan_sha256"])
    require(len(original_rates) == 560 and all(len(s) == 3 for s in physical_slots.values()), "Nonindependent repeat slots")
    write_json(folder / "manifest.json", manifest)
    return plans, local_map, shapes, cfg


def make_source(parent, source, inputs):
    with ZipFile(parent) as archive:
        spec = json.loads(archive.read("source_manifest.json"))
        require(set(archive.namelist()) == set(spec["files"]) | {"source_manifest.json"}, "Source inventory changed")
        adapter = replace(archive.read(ADAPTER_OLD).decode(), (
            ('"goal38_paired_recurrence_R3"', repr(STAGE)),
            ('"goal38_paired_recurrence_OFF_images"', repr(PHASE)),
            ('"two_gpu_paired_recurrence_OFF_goal38_v1"', repr(BACKEND)),
            ('"goal38_paired_recurrence_inputs_v1"', repr(INPUT_SCHEMA)),
            ("OFF path", "dominance-adjusted ON path"),
            ("full_off = RecurrenceCircuit(recurrent_E_switch=0.0, recurrent_I_switch=0.0).to_dict()", "full_off = full_on"),
        ))
        worker = replace(archive.read(WORKER_OLD).decode(), (
            ("same-input OFF", "dominance-adjusted ON"),
            ("from behavioral.research.paired_recurrence_bank import (",
             "from behavioral.research.goal38_k4_dominant_evidence_bank import ("),
        ))
        files = {}
        with ZipFile(source, "x", compression=ZIP_DEFLATED, compresslevel=5) as out:
            def add(name, data):
                require(name not in files, "Duplicate source capsule member")
                out.writestr(name, data)
                files[name] = hashlib.sha256(data).hexdigest()
            for name, digest in sorted(spec["files"].items()):
                old = PurePosixPath(name)
                require(not old.is_absolute() and ".." not in old.parts, "Unsafe source member")
                if old.parts[0] == "paired_inputs":
                    continue
                data = archive.read(name)
                require(hashlib.sha256(data).hexdigest() == digest, "Parent source digest differs")
                add(name, data)
            add(ADAPTER, adapter)
            add(WORKER, worker)
            for path in sorted(inputs.iterdir()):
                add("paired_inputs/" + path.name, path.read_bytes())
            out.writestr("source_manifest.json", json.dumps(dict(
                schema="goal38_k4_dominant_evidence_source_v1", files=files, retained_parent_sha256=sha(parent),
                contains_human_data=False, human_outcomes_included=False, human_response_targets_included=False,
                contains_vision_weights=False), sort_keys=True))
    module = dict(__name__="goal38_k4_cold_source_preflight")
    exec(compile(adapter, ADAPTER, "exec"), module)
    return bind(source), module, hashlib.sha256(worker).hexdigest()


def run(run_id, screen_path):
    require(re.fullmatch(PREFIX + r"\d{8}t\d{6}z", run_id) is not None and sha(screen_path) == SCREEN_SHA,
            "Require fresh named run and exact passed CPU screen")
    screen = read(screen_path)
    require(screen["schema"] == SCREEN_SCHEMA and screen["native_pilot_supported"] is True
            and screen["held_outcomes_read"] is False and screen["ownTRAIN_images"] == 560, "CPU support gate failed")
    lock = read_binding(screen["registration"])
    reg = read_binding(lock["original_scope"])
    prior = read(PARENT_RUN / "preparation.json")
    manifest = read_binding(prior["jobs_manifest"])
    old = next(j for j in manifest["jobs"] if j["tasks"] == [TASK])
    parent_source = checked(prior["tasks"][TASK]["source"])
    require(sha(parent_source) == PARENT_SOURCE_SHA and old["bundle_sha256"] == PARENT_SOURCE_SHA,
            "Qualified paired runtime source differs")
    parent, parent_proof = pinned_parent(TASK)
    out = WORK / "kaggle_parallel_vision" / run_id
    dist = ROOT / "dist/kaggle_parallel_vision" / run_id
    require(not out.exists() and not dist.exists() and shutil.disk_usage(WORK).free >= (512 + 350) * 2**20,
            "Preserve existing files and retain forecast archive and save reserve")
    out.mkdir()
    dist.mkdir(parents=True)
    inputs = out / "paired_inputs"
    inputs.mkdir()
    plans, pairs, shapes, cfg = make_shards(reg, old, inputs, parent_source)
    pair_file = out / "local_pairs.json"
    write_json(pair_file, dict(task=TASK, context="source_0", scope="ownTRAIN", pairs=pairs))
    source, adapter, worker_digest = make_source(parent_source, out / "4class_source.zip", inputs)
    jobs, checks = [], []
    for repeat, (account, profile) in enumerate(ACCOUNTS[TASK]):
        name = f"wang-g38-dom-4c-r{repeat}"
        directory = dist / name
        directory.mkdir()
        slug = "g38-k4-dom-src-" + source["sha256"][:12]
        job = {k: v for k, v in old.items() if k != "notebook_sha256"}
        job.update(job=name, directory=str(directory), account=account, profile=profile, run_id=run_id,
                   stage=STAGE, kernel_slug=f"{account}/{name}-{run_id.removeprefix(PREFIX)}",
                   family=f"Goal38 K4 dominant sensory evidence ON R{repeat}", operation="paired_dominant_sensory_evidence",
                   native_execution=BACKEND, native_plan=plans[repeat], new_native_image_paths=560,
                   evidence_capsule=dict(relative_directory="paired_inputs", manifest_sha256=sha(inputs / "manifest.json")),
                   changed_parameters=["dominant_evidence_redistribution"], bundle_path=source["path"],
                   bundle_sha256=source["sha256"],
                   bundle_input=dict(ref=f"{account}/{slug}", version=1, is_private=True,
                                     file_name="goal38_k4_dominant_evidence.bin", sha256=source["sha256"]),
                   expected_input_versions={slug: dict(owner=account, version=1)})
        capsule = adapter["FrozenBatches"](inputs, job)
        for batch in plans[repeat]["batches"]:
            _, _, valid, physical, schedule, _ = capsule.batch_input(batch, cfg)
            require(physical.to_dict() == ON and schedule.shape == (30000, 20, 4) and not schedule[:500].any() and not schedule[10500:].any()
                    and all(batch["items"][slot] is not None for slot in valid), "Exact native ON plan failed")
        doc, metadata = pinned_notebook(parent, job)
        cell = doc["cells"][1]
        old_import = "import behavioral.research.paired_recurrence_gpu as worker"
        require(cell["source"].count(old_import) == 1, "Boot worker import changed")
        cell["source"] = cell["source"].replace(old_import, "import behavioral.research.goal38_k4_dominant_evidence_gpu as worker")
        doc["cells"][0]["source"] = "# K4 ON fixed dominant sensory evidence redistribution"
        path = directory / "native_images.ipynb"
        write_json(path, doc)
        job["notebook_sha256"] = sha(path)
        metadata.update(id=job["kernel_slug"], title=job["kernel_slug"].split("/")[-1],
                        code_file=path.name, dataset_sources=[job["bundle_input"]["ref"]])
        require(metadata["is_private"] and metadata["enable_gpu"] and metadata["machine_shape"] == "NvidiaTeslaT4"
                and metadata["docker_image"] == job["required_docker_image"] and job["required_nvcc_version"] == "12.8.93",
                "Expected verified exact private GPU environment")
        write_json(directory / "kernel-metadata.json", metadata)
        write_json(directory / "job-spec.json", job)
        verify_notebook_job(path, job)
        prepare_job(job)
        validate(job)
        jobs.append(job)
        checks.append(dict(job=name, repeat=repeat, shapes=shapes[repeat], paired_paths=560,
                           plan_sha256=plans[repeat]["plan_sha256"], notebook=bind(path)))
    jobs_path, state = dist / "jobs_manifest.json", out / "deployment.json"
    write_json(jobs_path, dict(schema="parallel_vision_jobs_v1", run_id=run_id, stage=STAGE,
                               round_id=old["round_id"], jobs=jobs))
    write_json(state, dict(schema="parallel_vision_deployment_v1", run_id=run_id, jobs_manifest=str(jobs_path),
                          jobs={j["job"]: dict(job=j["job"], ref=j["kernel_slug"], account=j["account"],
                                               profile=j["profile"], status="PREPARED_NOT_SUBMITTED") for j in jobs}))
    write_json(out / "cold_source_preflight.json", dict(schema="goal38_k4_dominant_evidence_cold_preflight_v1",
               status="verified_offline_before_submission", jobs_manifest=bind(jobs_path), source=source,
               physical_config=cfg.to_dict(), source_worker_sha256=worker_digest, jobs=checks,
               baseline_anchor=old["baseline_anchor"], pinned_parent_environment=bind(parent_proof),
               paired_ownTRAIN_paths=1680, source_target_rows_included=False, gpu_not_submitted=True))
    result = out / "preparation.json"
    write_json(result, dict(schema="goal38_k4_dominant_evidence_preparation_v1", status="prepared_not_submitted",
               run_id=run_id, recorded_at=now(), jobs_manifest=bind(jobs_path), state=str(state),
               builder=bind(__file__), cold_source_preflight=bind(out / "cold_source_preflight.json"),
               cpu_screen=bind(screen_path), source=source, local_pair_map=bind(pair_file),
               protected_native_bank=reg["native"], original_protocol=reg["protocol"], planned_new_paths=1680,
               scope="source_0_ownTRAIN only", held_outcomes_read=False, final_R10=False, new_remote_submissions=0))
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--screen", type=Path, required=True)
    args = parser.parse_args()
    print(run(args.run_id, args.screen))

