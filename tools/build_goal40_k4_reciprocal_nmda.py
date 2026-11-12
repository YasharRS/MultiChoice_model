"""Build a private, paired K4 reciprocal-NMDA pilot from exact archived W0 inputs."""
from argparse import ArgumentParser
import hashlib
import io
import json
from functools import lru_cache
from pathlib import Path, PurePosixPath
import re
import shutil
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from behavioral.pilot.common import fingerprint
from decision.config import WangConfig
from tools.audit_goal38_k4_dominant_evidence import checked, require, sha
from tools.build_goal38_k4_dominant_evidence import replace
from tools.build_goal38_paired_recurrence import ACCOUNTS, ON, SEED, pinned_notebook, pinned_parent
from tools.column_joint_source import verify_notebook_job
from tools.goal39_k4_archive import BANK_SHA256
from tools.kaggle_parallel_vision import now, prepare_job, write_json
from tools.protected_kinetic_api import bind, read
from tools.upload_private_wang_bundles import validate


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent / "work"
TASK = "4class"
PREFIX = "goal40-k4-reciprocal-nmda-"
STAGE = "goal40_K4_reciprocal_NMDA_R3"
PHASE = "goal40_K4_reciprocal_NMDA_images"
BACKEND = "two_gpu_goal40_K4_reciprocal_NMDA_v1"
VARIANT = "goal40_k4_reciprocal_nmda_v1"
INPUT_SCHEMA = "goal40_K4_reciprocal_NMDA_inputs_v1"
REG_SHA = "b60b523302183e1d620b27f3e255184a6b1c9208f5d6f1319e58dc15db09da83"
PAST = WORK / "kaggle_parallel_vision/goal38-k4-dominant-evidence-20261111t181400z"
PAST_SOURCE_SHA = "d5d27082ef004112359f33887b78e0a3fd2bf70bc79f40e3f801aeae804ec5f3"
PAST_PAIR_SHA = "2ca5c550ee1bcb8700bede5d3ab9b38f91dc03645bdb2d0a01d0fd2b6ad0ab9a"
ADAPTER_OLD = "behavioral/research/goal38_k4_dominant_evidence_bank.py"
WORKER_OLD = "behavioral/research/goal38_k4_dominant_evidence_gpu.py"
ADAPTER = "behavioral/research/goal40_k4_reciprocal_nmda_bank.py"
WORKER = "behavioral/research/goal40_k4_reciprocal_nmda_gpu.py"
FIXTURE = "validation_evidence/goal40_reciprocal_nmda"
CUDA = "decision.goal40_reciprocal_nmda_cuda"


def registered_inputs(registration):
    require(sha(registration) == REG_SHA, "Use the exact preregistered model and amplitude")
    reg = read(registration)
    require(reg["candidate"]["vision_indices"] == [2, 3]
            and reg["candidate"]["reciprocal_NMDA_fraction"] == .25
            and reg["held_outcomes_allowed"] is False, "Registered scientific scope changed")
    engineering = read(checked(reg["engineering_fixture"]))
    require(engineering["status"] == "verified_CPU_fixture" and engineering["passed"] is True
            and len(engineering["checks"]) == 11 and all(x["passed"] for x in engineering["checks"].values())
            and engineering["native_image_paths"] == 0 and engineering["full_neurons_per_replica"] == 2000,
            "Exact CPU qualification is required")
    lock = read(checked(engineering["registration"]))
    for item in lock["source"]:
        checked(item)
    return reg, engineering, lock


def plans_and_inputs(prior, source, folder):
    pair_file = checked(prior["local_pair_map"])
    require(sha(pair_file) == PAST_PAIR_SHA, "Exact prior physical path map differs")
    rows = read(pair_file)["pairs"]
    pairs = {(row["repeat"], row["candidate"]["batch"], row["candidate"]["slot"]): row for row in rows}
    require(len(rows) == len(pairs) == 1680, "Need exactly 1680 protected paired streams")
    fold = read(checked(prior["original_protocol"]))["tasks"][TASK]["folds"]["source"][0]
    require(fold["train_rows"] == 11200 and set(fold["train_ids"]) == {r["source_id"] for r in rows}
            and not set(fold["validation_ids"]) & {r["source_id"] for r in rows},
            "Use the original source_0 ownTRAIN stimuli only")
    original_jobs = read(checked(prior["jobs_manifest"]))["jobs"]
    original_jobs = sorted(original_jobs, key=lambda job: job["native_plan"]["repeat"])
    old = original_jobs[0]
    require(len(original_jobs) == 3 and old["gain_hz"] == 283.06957658674565, "Protected gain or shards changed")
    with ZipFile(source) as archive:
        anchor_bytes = archive.read(old["baseline_anchor"]["relative_path"])
        require(hashlib.sha256(anchor_bytes).hexdigest() == old["baseline_anchor"]["sha256"], "Archived anchor hash differs")
        with np.load(io.BytesIO(anchor_bytes), allow_pickle=False) as data:
            anchor = data["input_evidence"]
            require(float(data["gain_hz"]) == old["gain_hz"], "Archived anchor gain differs")
    require(anchor.shape == (20, 30, 4) and anchor.dtype == np.float64, "Archived anchor geometry differs")
    manifest = dict(schema=INPUT_SCHEMA, task=TASK, checkpoint_sha256=old["expected_checkpoint_sha256"][TASK],
                    mapping_sha256=old["native_plan"]["batches"][0]["setting"]["mapping_sha256"],
                    gain_hz=old["gain_hz"], shards={})

    @lru_cache(maxsize=48)
    def evidence_from_baseline(path, digest):
        with np.load(checked(dict(path=path, sha256=digest)), allow_pickle=False) as data:
            trace = data["input_evidence"]
            require(trace.shape == (20, 30, 4) and trace.dtype == np.float64
                    and float(data["gain_hz"]) == manifest["gain_hz"], "Original W0 activity differs")
            return trace

    plans, across_repeats, slots = [], {}, {}
    for repeat, job in enumerate(original_jobs):
        parent = job["native_plan"]
        require(parent["repeat"] == repeat and parent["neural_seed"] == SEED
                and job["gain_hz"] == manifest["gain_hz"], "Original W0 shard identity differs")
        plan = dict(parent, stage=STAGE, native_execution=BACKEND, batches=[])
        tensor = np.zeros((len(parent["batches"]), 20, 30, 4), dtype=np.float64)
        tensor[0] = anchor
        for batch in parent["batches"]:
            idx = batch["index"]
            setting = batch["setting"]
            require(setting["circuit"] == ON and setting["mapping_sha256"] == manifest["mapping_sha256"],
                    "Physical W0 circuit or connector changed")
            plan["batches"].append(dict(batch, phase=PHASE if idx else "baseline_anchor"))
            for slot, item in enumerate(batch["items"]):
                if item is None:
                    require(not tensor[idx, slot].any(), "Unexpected padded sensory drive")
                    continue
                require(set(item) == {"index", "repeat", "expected_slot", "split"}
                        and item["expected_slot"] == slot, "Unexpected uploaded record field")
                if idx == 0:
                    continue
                row = pairs.pop((repeat, idx, slot))
                original, candidate = row["baseline"], row["candidate"]
                require(row["index"] == item["index"] and item["repeat"] == repeat
                        and original["version"] == 1 and original["slot"] == candidate["slot"] == slot
                        and original["seed"] == candidate["seed"] == SEED,
                        "Candidate does not pair with its exact W0 repeat")
                ref = row["baseline_activity"]
                original_evidence = evidence_from_baseline(ref["path"], ref["sha256"])[slot]
                image = item["index"]
                seen = slots.setdefault(image, set())
                require(slot not in seen, "The repeat is not independently placed")
                seen.add(slot)
                first = across_repeats.setdefault(image, original_evidence.copy())
                require(np.array_equal(first, original_evidence), "Protected evidence changed across repeats")
                tensor[idx, slot] = original_evidence
        require(parent["coverage"]["native_data_paths"] == 560, "Original TRAIN coverage changed")
        plan.pop("plan_sha256")
        plan["plan_sha256"] = fingerprint(plan)
        plans.append(plan)
        path = folder / f"repeat_{repeat}.npz"
        np.savez_compressed(path, input_evidence=tensor)
        manifest["shards"][str(repeat)] = dict(file=path.name, sha256=sha(path), plan_sha256=plan["plan_sha256"])
    require(not pairs and len(slots) == 560 and all(len(value) == 3 for value in slots.values()),
            "Exact matched ownTRAIN coverage was lost")
    write_json(folder / "manifest.json", manifest)
    return original_jobs, plans, pair_file


def make_source(prior, source, inputs, reg, engineering, lock):
    with ZipFile(prior) as archive:
        original = json.loads(archive.read("source_manifest.json"))
        require(len(archive.namelist()) == len(original["files"]) + 1
                and set(archive.namelist()) == set(original["files"]) | {"source_manifest.json"}
                and original["contains_human_data"] is False, "Frozen capsule inventory differs")
        adapter = replace(archive.read(ADAPTER_OLD).decode(), (
            ("'goal38_K4_dominant_evidence_R3'", repr(STAGE)),
            ("'goal38_K4_dominant_evidence_ON_images'", repr(PHASE)),
            ("'two_gpu_goal38_K4_dominant_evidence_ON_v1'", repr(BACKEND)),
            ("'goal38_K4_dominant_evidence_inputs_v1'", repr(INPUT_SCHEMA)),
            ('"true_recurrence_transmission_runtime_v30"', repr(VARIANT)),
            ('and job["human_data_uploaded"] is False,',
             'and job["human_data_uploaded"] is False\n'
             '        and job["reciprocal_nmda_fraction"] == .25 and job["reciprocal_pair"] == [2, 3],'),
            ('technical_replay=batch["phase"] == REPLAY_PHASE,',
             'technical_replay=batch["phase"] == REPLAY_PHASE,\n'
             '        reciprocal_nmda_fraction=.25 if batch["phase"] == DATA_PHASE else 0.0,'),
        ))
        worker = replace(archive.read(WORKER_OLD).decode(), (
            ('dominance-adjusted ON trajectories', 'reciprocal-NMDA trajectories'),
            ('from behavioral.research.goal38_k4_dominant_evidence_bank import (',
             'from behavioral.research.goal40_k4_reciprocal_nmda_bank import ('),
            ("'-m','decision.recurrence_ablation_validation_iofix'", f"'-m','{CUDA}'"),
            ('from decision.recurrence_ablation import build_recurrence_network as build_extended_network',
             f'from {CUDA} import build_reciprocal_network as build_extended_network, run_preferred_controls, verify_fraction_readback'),
            ("        write(folder/'compiled.json'",
             "        run_preferred_controls(model, br.device, cfg, gate_folder/'preferred_controls', deadline, job['decision_readout'])\n"
             "        write(folder/'compiled.json'"),
            ('model.run_args(RateSchedule(schedule),parameters)',
             "model.run_args(RateSchedule(schedule), pair_fraction=(.25 if batch['phase']==DATA_PHASE else 0.0))"),
            ('            native_end=time.monotonic()',
             "            verify_fraction_readback(receipt, cfg, .25 if batch['phase']==DATA_PHASE else 0.0)\n"
             "            native_end=time.monotonic()"),
            ("circuit_variant='true_recurrence_transmission_runtime_v30'", f"circuit_variant='{VARIANT}'"),
        ))
        packaged = dict()
        for name, digest in original["files"].items():
            path = PurePosixPath(name)
            require(not path.is_absolute() and ".." not in path.parts, "Unsafe old source member")
            data = archive.read(name)
            require(hashlib.sha256(data).hexdigest() == digest, "Old source member changed")
            if path.parts[0] != "paired_inputs":
                packaged[name] = data
        for item in lock["source"]:
            name = Path(item["path"]).name
            if name == "validate_goal40_k4_reciprocal_nmda.py":
                continue
            if name in ("goal40_reciprocal_nmda.py",):
                packaged["decision/" + name] = checked(item).read_bytes()
            else:
                parent_bytes = packaged["decision/" + name]
                local_bytes = checked(item).read_bytes()
                require(parent_bytes.replace(b"\r\n", b"\n") == local_bytes.replace(b"\r\n", b"\n"),
                        f"CPU fixture graph content differs from the private parent: {name}")
        files = ("fixture", "reciprocal_zero", "mixed_zero_nonzero", "mixed_nonzero_zero")
        for key in files:
            packaged[f"{FIXTURE}/{key}.npz"] = checked(engineering["files"][key]).read_bytes()
        packaged[f"{FIXTURE}/report.json"] = checked(reg["engineering_fixture"]).read_bytes()
        packaged[f"{FIXTURE}/registration.json"] = checked(engineering["registration"]).read_bytes()
        packaged[CUDA.replace(".", "/") + ".py"] = (ROOT / (CUDA.replace(".", "/") + ".py")).read_bytes()
        packaged[ADAPTER], packaged[WORKER] = adapter, worker
        for file in sorted(inputs.iterdir()):
            packaged["paired_inputs/" + file.name] = file.read_bytes()
        for name, data in packaged.items():
            if name.endswith(".py"):
                compile(data, name, "exec")
        source_manifest = dict(schema="goal40_k4_reciprocal_NMDA_source_v1",
            files={name: hashlib.sha256(data).hexdigest() for name, data in packaged.items()},
            retained_parent_sha256=sha(prior), contains_human_data=False, contains_vision_weights=False,
            human_outcomes_included=False, human_response_targets_included=False)
        with ZipFile(source, "x", compression=ZIP_DEFLATED, compresslevel=5) as out:
            for name, data in packaged.items():
                out.writestr(name, data)
            out.writestr("source_manifest.json", json.dumps(source_manifest, sort_keys=True))
    module = dict(__name__="goal40_k4_cold_source_preflight")
    exec(compile(adapter, ADAPTER, "exec"), module)
    return bind(source), module, hashlib.sha256(worker).hexdigest()


def prepare(run_id, registration):
    require(re.fullmatch(PREFIX + r"\d{8}t\d{6}z", run_id) is not None, "Expected a fresh timestamped run ID")
    reg, engineering, lock = registered_inputs(registration)
    prior = read(PAST / "preparation.json")
    prior_source = checked(prior["source"])
    require(sha(prior_source) == PAST_SOURCE_SHA, "The verified pinned private source changed")
    parent, parent_proof = pinned_parent(TASK)
    # Read only registered native run metadata. Never import behavioral trials into a capsule.
    w0_registration = read(WORK / "pooled_human_fit_20261111_v38/reporting_original_folds_registration_01.json")
    w0_path = checked(w0_registration["native_bank"])
    require(sha(w0_path) == BANK_SHA256, "Protected W0 R10 bank differs")
    w0_bank = read(w0_path)
    w0, = (row for row in w0_bank["jobs"] if row["task"] == TASK)
    policy = w0["decision_readout"]
    require(w0["status"] == "verified" and policy == {
        "rule": "gated_sustained_same_winner", "threshold_hz": 20.0,
        "margin_hz": 0.0, "dwell_ms": 50.0, "gate_fraction": 0.0},
        "Original W0 readout changed")
    out, dist = WORK / "kaggle_parallel_vision" / run_id, ROOT / "dist/kaggle_parallel_vision" / run_id
    require(not out.exists() and not dist.exists() and shutil.disk_usage(WORK).free >= 900 * 2**20,
            "Use a fresh run with sufficient space for complete output preservation")
    inputs = out / "paired_inputs"
    inputs.mkdir(parents=True)
    dist.mkdir(parents=True)
    old_jobs, plans, prior_pairs = plans_and_inputs(prior, prior_source, inputs)
    pair_file = out / "local_pairs.json"
    shutil.copyfile(prior_pairs, pair_file)
    source, adapter, worker_digest = make_source(prior_source, out / "4class_source.zip", inputs, reg, engineering, lock)
    jobs, checks = [], []
    cfg = WangConfig(4, batch_size=20, seed=SEED, stim_on_ms=50, stim_off_ms=1050)
    for repeat, (account, profile) in enumerate(ACCOUNTS[TASK]):
        old, plan = old_jobs[repeat], plans[repeat]
        name = f"wang-g40-rnmda-4c-r{repeat}"
        directory = dist / name
        directory.mkdir()
        slug = "g40-k4-rnmda-src-" + source["sha256"][:12]
        job = {k: v for k, v in old.items() if k != "notebook_sha256"}
        job.update(job=name, directory=str(directory), account=account, profile=profile, run_id=run_id,
                   stage=STAGE, kernel_slug=f"{account}/{name}-{run_id.removeprefix(PREFIX)}",
                   family=f"Goal40 K4 reciprocal NMDA R{repeat}", operation="paired_reciprocal_NMDA",
                   native_execution=BACKEND, circuit_variant=VARIANT, native_plan=plan, decision_readout=policy,
                   changed_parameters=["reciprocal_nmda_fraction"], reciprocal_nmda_fraction=.25, reciprocal_pair=[2, 3],
                   evidence_capsule=dict(relative_directory="paired_inputs", manifest_sha256=sha(inputs / "manifest.json")),
                   bundle_path=source["path"], bundle_sha256=source["sha256"],
                   bundle_input=dict(ref=f"{account}/{slug}", version=1, is_private=True,
                                     file_name="goal40_k4_reciprocal_nmda.bin", sha256=source["sha256"]),
                   expected_input_versions={slug: dict(owner=account, version=1)})
        capsule = adapter["FrozenBatches"](inputs, job)
        for batch in plan["batches"]:
            _, _, valid, physical, schedule, _ = capsule.batch_input(batch, cfg)
            require(physical.to_dict() == ON and schedule.shape == (30000, 20, 4)
                    and not schedule[:500].any() and not schedule[10500:].any()
                    and all(batch["items"][slot] is not None for slot in valid), "Exact W0 schedules failed preflight")
        doc, metadata = pinned_notebook(parent, job)
        cell = doc["cells"][1]
        cell["source"] = replace(cell["source"], (
            ("import behavioral.research.paired_recurrence_gpu as worker",
             "import behavioral.research.goal40_k4_reciprocal_nmda_gpu as worker"),
            ("code/'validation_evidence/recurrence'", f"code/'{FIXTURE}'"),
        )).decode()
        doc["cells"][0]["source"] = "# Paired W0 vs K4 reciprocal NMDA, exact original sensory streams"
        path = directory / "native_images.ipynb"
        write_json(path, doc)
        job["notebook_sha256"] = sha(path)
        metadata.update(id=job["kernel_slug"], title=job["kernel_slug"].split("/")[-1],
                        code_file=path.name, dataset_sources=[job["bundle_input"]["ref"]])
        write_json(directory / "kernel-metadata.json", metadata)
        write_json(directory / "job-spec.json", job)
        verify_notebook_job(path, job)
        prepare_job(job)
        validate(job)
        jobs.append(job)
        checks.append(dict(job=name, repeat=repeat, paired_paths=560, plan_sha256=plan["plan_sha256"], notebook=bind(path)))
    jobs_path, state = dist / "jobs_manifest.json", out / "deployment.json"
    write_json(jobs_path, dict(schema="parallel_vision_jobs_v1", run_id=run_id, stage=STAGE,
                               round_id=jobs[0]["round_id"], jobs=jobs))
    write_json(state, dict(schema="parallel_vision_deployment_v1", run_id=run_id, jobs_manifest=str(jobs_path),
                          jobs={j["job"]: dict(job=j["job"], ref=j["kernel_slug"], account=j["account"],
                                               profile=j["profile"], status="PREPARED_NOT_SUBMITTED") for j in jobs}))
    cold = out / "cold_source_preflight.json"
    write_json(cold, dict(schema="goal40_k4_reciprocal_NMDA_cold_preflight_v1",
        status="verified_offline_before_submission", jobs_manifest=bind(jobs_path), source=source,
        physical_config=cfg.to_dict(), source_worker_sha256=worker_digest, jobs=checks,
        baseline_anchor=jobs[0]["baseline_anchor"], pinned_parent_environment=bind(parent_proof),
        paired_ownTRAIN_paths=1680, exact_original_schedules=True, source_target_rows_included=False, gpu_not_submitted=True))
    result = out / "preparation.json"
    write_json(result, dict(schema="goal40_k4_reciprocal_nmda_preparation_v1", status="prepared_not_submitted",
        run_id=run_id, recorded_at=now(), registration=bind(registration), jobs_manifest=bind(jobs_path), state=str(state),
        builder=bind(__file__), cold_source_preflight=bind(cold), source=source, local_pair_map=bind(pair_file),
        protected_native_bank=prior["protected_native_bank"], original_w0_native_bank=bind(w0_path),
        original_protocol=prior["original_protocol"],
        planned_new_paths=1680, scope="source_0_ownTRAIN only", held_outcomes_read=False, final_R10=False, new_remote_submissions=0))
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--registration", type=Path, required=True)
    args = parser.parse_args()
    print(prepare(args.run_id, args.registration))
