"""Verify and score the fixed K4 reciprocal-NMDA pilot, on original source_0 TRAIN only."""
from argparse import ArgumentParser
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
from pathlib import Path, PurePosixPath
import json
import os
import time

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from threadpoolctl import threadpool_limits

from behavioral.pilot.observation import make_native
from behavioral.research.case_locked_readout import apply_policy, require_row_policy
from behavioral.research.control_eligibility import preferred_response
from behavioral.research.dual_gpu import native_equal, validate_native_geometry
from bridge.schedule import construct_schedule
from decision.config import WangConfig
from decision.goal40_reciprocal_nmda import DEFAULT_PAIR, NOMINAL, fraction_vector
from decision.goal40_reciprocal_nmda_cuda import (
    CASES, CONTROL_SCHEMA, CPU_REGISTRATION_SHA256, CUDA_SCHEMA, control_schedules,
)
from decision.readout import causal_rates
from decision.validation import compare_snapshots
from tools import goal39_k4_archive as archive
from tools.collect_connected_wang_results import verify_rasters
from tools.collect_goal38_paired_recurrence import arrays
from tools.compare_goal38_failure_directed_pilots import original_target, variability
from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.fit_goal38_accumulated_wang import fit_observer
from tools.fit_goal38_paired_recurrence_observers import score_one
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.review_goal38_paired_recurrence_runtime import complete_transport, source_files
from tools.score_goal38_descriptive_native import NORM_KEYS, choice_only, joint, no_image
from tools.validate_goal38_reporting_folds import checked, require
from tools.verify_private_gpu_submission import verify_pinned_worker
from tools.windows_artifact_inventory import WindowsArtifactInventory


ROOT = Path(__file__).resolve().parents[1]
WORK = archive.WORK
OUT = WORK / "pooled_human_fit_20261112_v40"
REG = ROOT / "research/GOAL40_K4_RECIPROCAL_NMDA_PILOT_20261112.json"
ORIGINAL = WORK / "pooled_human_fit_20261111_v38/reporting_original_folds_registration_01.json"
SCHEMA = "goal40_K4_reciprocal_NMDA_verified_native_R3_v1"
SCORE_SCHEMA = "goal40_K4_reciprocal_NMDA_paired_ownTRAIN_v1"
STAGE = "goal40_K4_reciprocal_NMDA_R3"
PHASE = "goal40_K4_reciprocal_NMDA_images"
BACKEND = "two_gpu_goal40_K4_reciprocal_NMDA_v1"
PAIR_MAP_SHA256 = "2ca5c550ee1bcb8700bede5d3ab9b38f91dc03645bdb2d0a01d0fd2b6ad0ab9a"
FRACTION = .25
REPEATS = (0, 1, 2)
ARMS = ("reference", "candidate")
CHOICE = ("choice_jsd", "accuracy_mae")
REJECT_BIAS = ("max_response_bias", "tie_fraction", "timeout_fraction")
PAIR_FIELDS = ("index", "repeat", "source_id", "label", "noise_level")
FRACTION_VAR = "wang_e.fit_pair_fraction"
TIMED_VAR = "wang_stimulus_rates.values"
CFG = WangConfig(4, batch_size=20, seed=archive.SEED, stim_on_ms=50., stim_off_ms=1050.)


def read_ref(ref):
    return read(checked(ref))


def load_preparation(path, digest):
    ref = bind(path)
    require(ref["sha256"] == digest, "Exact prospective preparation is required")
    prep = read(path)
    require(prep["schema"] == "goal40_k4_reciprocal_nmda_preparation_v1"
            and prep["registration"] == bind(REG) and prep["planned_new_paths"] == 1680
            and prep["held_outcomes_read"] is False,
            "Expected the original registered reciprocal pilot")
    reg = read_ref(prep["registration"])
    candidate = reg["candidate"]
    require(reg["schema"] == "goal40_K4_reciprocal_NMDA_native_pilot_registration_v1"
            and reg["status"] == "locked_before_CUDA_or_behavioral_candidate_measurement"
            and not reg["held_outcomes_allowed"] and reg["no_raw_human_data_uploaded"]
            and tuple(candidate["vision_indices"]) == DEFAULT_PAIR
            and candidate["reciprocal_NMDA_fraction"] == FRACTION
            and read_ref(reg["engineering_fixture"])["passed"] is True,
            "The registered topology, scope, fraction or CPU fixture differs")
    original = read(ORIGINAL)
    require(original["status"] == "locked_original_folds" and prep["original_protocol"] == original["protocol"]
            and prep["original_w0_native_bank"] == original["native_bank"]
            and original["native_bank"]["sha256"] == archive.BANK_SHA256
            and original["tasks"][archive.TASK]["endpoints"]["sha256"] == archive.ENDPOINTS_SHA256,
            "Protected W0 identity or original protocol changed")
    fold = read_ref(original["protocol"])["tasks"][archive.TASK]["folds"]["source"][0]
    require(fold["train_signature"] == archive.TRAIN_SIGNATURE and fold["train_rows"] == 11200
            and len(set(fold["train_ids"])) == 112
            and not (set(fold["train_ids"]) & set(fold["validation_ids"])),
            "Original K4 ownTRAIN group definition changed")
    return ref, prep, original, fold


def fraction_receipt(inv, path, rates, cfg, fractions):
    """Verify actual GPU parameter payload and serialized timed stimulus independently."""
    record = inv.json(path)
    require(record["status"] == "device_run_completed_readback_verified"
            and record["original_variable_names_preserved"] is True
            and record["no_physical_parameter_or_equation_change"] is True, "Unverified runtime transport")
    if rates is None:
        require(len(record["arrays"]) == 1
                and record["arrays"][0]["variable"] == FRACTION_VAR
                and record["arrays"][0]["kind"] == "VariableView"
                and record["parameter_readback"] == [dict(variable=FRACTION_VAR, passed=True,
                                                           elements=cfg.batch_size * cfg.n_e)]
                and record["argument_order_preserved"] is True,
                "Exact fraction-only deterministic replay transport required")
    else:
        complete_transport(record, variables={FRACTION_VAR})
    payload = record["readback_payload"]
    require(PurePosixPath(payload["file_name"]).name == payload["file_name"], "Unsafe receipt payload path")
    location = inv.get(str(PurePosixPath(path).parent / payload["file_name"]))
    require(location.stat().st_size == payload["bytes"] and bind(location)["sha256"] == payload["sha256"],
            "Actual device readback payload changed")
    _, expected = fraction_vector(cfg, DEFAULT_PAIR, fractions)
    with np.load(location, allow_pickle=False) as value:
        require(value.files == [FRACTION_VAR] and value[FRACTION_VAR].dtype == np.float64
                and np.array_equal(value[FRACTION_VAR], expected), "Wrong actual device reciprocal fraction")
    wanted = {FRACTION_VAR: expected}
    if rates is not None:
        wanted[TIMED_VAR] = np.concatenate((rates, np.zeros((*rates.shape[:2], 1))), axis=2).reshape(rates.shape[0], -1)
    for row in record["arrays"]:
        value = wanted[row["variable"]]
        require(row["shape"] == list(value.shape) and row["sha256"] == sha256(value.tobytes()).hexdigest(),
                "Actual argument differs from the original rate schedule or registered fraction")
    return bind(inv.get(path))


def policy_values(raw, policy):
    validate_native_geometry(raw, 4)
    verify_rasters(raw, raw["pool_counts"], 4)
    return apply_policy(causal_rates(raw["pool_counts"], dt_ms=.1, pool_size=240, window_ms=50.),
                        raw["time_ms"], policy, window_ms=1000.)


def decode(raw, policy):
    values = policy_values(raw, policy)
    out = []
    for c, tie, timeout, latency, gap in zip(*(values[key] for key in
            ("choice", "tie", "timeout", "neural_latency_ms", "confidence_rate_gap_hz")), strict=True):
        valid = c >= 0
        require(-1 <= c < 4 and int(valid) + int(tie) + int(timeout) == 1
                and (np.isfinite(latency) and latency >= 0 and np.isfinite(gap) and gap >= 0 if valid
                     else np.isnan(latency) and np.isnan(gap)), "Invalid raw neural decision or confidence gap")
        out.append(dict(choice=int(c), tie=bool(tie), timeout=bool(timeout),
                        L_s=float(latency) / 1000. if valid else None, gap_hz=float(gap) if valid else None))
    return out


def control_metadata(job, batch, meta, fraction):
    require(all(meta[k] == v for k, v in batch.items())
            and meta["valid_slots"] == [s for s, item in enumerate(batch["items"]) if item is not None]
            and meta["padded_slots"] == [s for s, item in enumerate(batch["items"]) if item is None]
            and meta["native_seed"] == CFG.seed and meta["input_window_ms"] == [50., 1050.]
            and meta["circuit_parameters"] == NOMINAL.to_dict() and meta["reciprocal_nmda_fraction"] == fraction
            and meta["model_sha256"] == archive.MAPPING_SHA256
            and meta["evidence_capsule_sha256"] == job["evidence_capsule"]["manifest_sha256"],
            "Batch identity, frozen circuit, readout clock or fraction changed")


def batch_activity(inv, prefix, meta, evidence, gain):
    receipt = meta["runtime_argument_receipt"]
    receipt_path = "human_outputs/" + receipt["relative_path"]
    require(bind(inv.get(receipt_path))["sha256"] == receipt["sha256"], "Device runtime receipt changed")
    receipt_ref = fraction_receipt(inv, receipt_path, construct_schedule(evidence, gain, offset_ms=1050.),
                                   CFG, meta["reciprocal_nmda_fraction"])
    path = inv.bound(prefix + "activity.npz", meta["artifacts"]["activity.npz"])
    require(path is not None, "Unverified native activity")
    raw = arrays(path)
    require(raw["input_evidence"].dtype == np.float64 and np.array_equal(raw["input_evidence"], evidence)
            and float(raw["gain_hz"]) == gain, "Physical sensory evidence differs from matched W0")
    return raw, bind(path), receipt_ref


def archived_paths(original, fold):
    target_sources = set(fold["train_ids"])
    baseline = {}
    path = checked(original["tasks"][archive.TASK]["endpoints"])
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            row = json.loads(line)
            if row["source_id"] in target_sources and row["repeat"] in REPEATS:
                key = row["index"], row["repeat"]
                require(key not in baseline, "Duplicate archived W0 stream")
                baseline[key] = row
    require(len(baseline) == 1680 and len({k[0] for k in baseline}) == 560
            and all({key[1] for key in baseline if key[0] == image} == set(REPEATS)
                    for image in {k[0] for k in baseline}), "Original paired W0 bank incomplete")
    return baseline


def check_paired_identity(row, expected, candidate, item, batch):
    ref = row["baseline"]
    require(all(row[key] == expected[key] for key in PAIR_FIELDS)
            and all(row[key] == item[key] for key in ("index", "repeat"))
            and item["split"] == "test_noisy"
            and expected["physical_native_path"] == ref
            and row["candidate"] == {key: candidate[key] for key in ("batch", "slot", "repeat", "seed")}
            and ref["slot"] == candidate["slot"] == item["expected_slot"]
            and ref["seed"] == candidate["seed"] == archive.SEED and ref["version"] == candidate["version"] == 1
            and candidate["batch"] == batch["index"], "Unmatched original W0 stimulus, repeat, batch or RNG slot")


def focal_report(target, model):
    """Require movement toward each human reciprocal category at maximum noise."""
    native = {arm: make_native(model[arm], target.k) for arm in ARMS}
    result = {}
    for label, rival in (DEFAULT_PAIR, DEFAULT_PAIR[::-1]):
        i = target.groups.index((.92, label))
        h = float(target.matrix[i, rival])
        ref, cand = (float(native[arm].matrix[i, rival]) for arm in ARMS)
        counts = {arm: sum(row["choice"] == rival and row["label"] == label and row["noise_level"] == .92
                           for row in model[arm]) for arm in ARMS}
        require(h > 0 and counts["reference"] == 0, "Original reciprocal gap no longer matches registered evidence")
        result[f"{archive.CLASSES[label]}_to_{archive.CLASSES[rival]}"] = dict(
            human_fraction=h, reference_fraction=ref, candidate_fraction=cand,
            observed_native_counts=counts, absolute_error_reduced=abs(cand-h) < abs(ref-h),
            passed=counts["candidate"] > 0 and abs(cand-h) < abs(ref-h))
    return result


def evaluate(target, model, norms, output):
    """Retain choice results even if an arm's continuous observer fails."""
    scores = {}
    for arm in ARMS:
        raw = make_native(model[arm], target.k)
        with reserve(WORK / "cpu_fit_slots", timeout=30), threadpool_limits(limits=1):
            start = time.thread_time()
            try:
                fit = fit_observer(target, raw)
            except (RuntimeError, FloatingPointError) as exc:
                fit = dict(status="invalid", error=str(exc), exception=type(exc).__name__)
            elapsed = time.thread_time() - start
        scores[arm] = dict(fit=fit, metrics=score_one(target, model[arm], fit, norms), charged_cpu_seconds=elapsed)
        save_new(output / f"{arm}.json", scores[arm])
        print(f"{arm} {fit['status']}", flush=True)
    null = no_image(target, target)
    null["metrics"]["joint"] = joint(null["metrics"], norms)
    ref, cand = (scores[arm]["metrics"] for arm in ARMS)
    choice_gates = {key: cand[key] < min(ref[key], null["metrics"][key]) for key in CHOICE}
    choice_gates.update({key: cand[key] <= ref[key] + 1e-12 for key in REJECT_BIAS})
    recall = [float(np.mean([cand["native_response_matrix"][i][label] for i, cell in enumerate(target.groups)
                             if cell[1] == label])) for label in range(4)]
    choice_gates["all_class_recall_positive"] = min(recall) > 0
    focal = focal_report(target, model)
    choice_gates.update({key: value["passed"] for key, value in focal.items()})
    endpoint_checks = {key: dict(comparable=cand[key] is not None and ref[key] is not None,
                                 nonworse_than_reference=cand[key] is not None and ref[key] is not None
                                 and cand[key] <= ref[key] + 1e-12,
                                 inside_original_human_human_margin=cand[key] is not None
                                 and cand[key] <= norms[name])
                       for key, name in NORM_KEYS.items()}
    return dict(arms=scores, no_image=null, choice_gates=choice_gates, focal=focal, candidate_recall=recall,
                endpoint_checks=endpoint_checks, all_choice_gates_pass=all(choice_gates.values()),
                qualifies_for_further_validation=all(choice_gates.values()) and all(
                    endpoint_checks[key]["nonworse_than_reference"] for key in NORM_KEYS if key not in CHOICE),
                per_repeat_choices={str(repeat): {arm: choice_only(target, make_native(
                    [row for row in model[arm] if row["repeat"] == repeat], target.k).matrix) for arm in ARMS}
                    for repeat in REPEATS},
                within_image_pair_disagreement=variability(target, model))


def finite_interval(record):
    start, end, duration = (record[name] for name in ("native_start", "native_end", "native_seconds"))
    require(np.isfinite([start, end, duration]).all() and start < end
            and abs(duration - (end - start)) < 1e-8, "Invalid actual GPU runtime interval")
    return start, end


def prove_parallel(inv, job, source_prefix, fixture):
    plan = job["native_plan"]
    execution = inv.json("human_outputs/parallel_execution.json")
    approval_name = "human_outputs/parallel_replay_approved.json"
    approval = inv.json(approval_name)
    dispatch = execution["dispatch"]
    batches = {str(gpu): list(range(gpu, len(plan["batches"]), 2)) for gpu in (0, 1)}
    devices = approval["physical_devices"]
    require(execution["schema"] == BACKEND and execution["status"] == "complete"
            and execution["replay_proof_sha256"] == bind(inv.get(approval_name))["sha256"]
            and execution["actual_extra_replay_paths_used_as_data"] == 0
            and dispatch["batches_by_gpu"] == batches and dispatch["replay_batch_index"] == 0
            and dispatch["replay_owner"] == 0 and dispatch["native_plan_sha256"] == plan["plan_sha256"]
            and approval["status"] == "verified" and len(devices) == len(set(devices)) == 2
            and approval["actual_input_batch"] == 0 and approval["replay_paths_not_counted_as_extra_repetitions"]
            and set(approval["checks"]) == {"0", "1"}, "Missing proof of separate CUDA devices and canonical replay")
    anchor = job["baseline_anchor"]
    anchor_path = inv.get(source_prefix + anchor["relative_path"])
    require(bind(anchor_path)["sha256"] == anchor["sha256"], "Protected zero replay anchor bytes changed")
    expected = arrays(anchor_path)
    gain = job["gain_hz"]
    evidence = expected["input_evidence"]
    require(float(expected["gain_hz"]) == gain, "Zero anchor gain changed")
    worker_proofs = []
    intervals = []
    serial = None
    for gpu, worker in enumerate(execution["workers"]):
        prefix = f"human_outputs/parallel_workers/gpu{gpu}/"
        require(worker == inv.json(prefix + "result.json") and worker["status"] == "complete"
                and worker["gpu"] == gpu and worker["physical_pci"] == devices[gpu]
                and worker["assigned_batches"] == batches[str(gpu)]
                and [x["index"] for x in worker["batches"]] == batches[str(gpu)],
                "Worker device, completed batch list or identity changed")
        gate_path = "human_outputs/" + worker["gate_path"]
        require(bind(inv.get(gate_path + "/report.json"))["sha256"] == worker["gate_sha256"],
                "Worker fixture result changed")
        proof = verify_device_fixture(inv, gate_path, source_prefix, fixture, job["decision_readout"])
        for mode in (("serial", "parallel") if gpu == 0 else ("parallel",)):
            replay_prefix = prefix + f"replay_{mode}/"
            meta = inv.json(replay_prefix + "batch.json")
            control_metadata(job, plan["batches"][0], meta, 0.)
            raw, activity, receipt = batch_activity(inv, replay_prefix, meta, evidence, gain)
            require(native_equal(expected, raw)["passed"], "Zero-arm replay differs from protected W0 spikes")
            mode_meta = inv.json(prefix + f"replay_{mode}.json")
            require(mode_meta["index"] == 0, "Zero-arm replay batch changed")
            interval = finite_interval(mode_meta)
            proof[mode + "_replay"] = dict(activity=activity, receipt=receipt)
            if mode == "serial":
                serial = raw
            else:
                intervals.append(interval)
                equal = native_equal(serial, raw)
                require(equal["passed"] and equal == approval["checks"][str(gpu)],
                        "Concurrent spike arrays differ from original serial replay")
        worker_proofs.append(proof)
    require(len(worker_proofs) == len(intervals) == 2 and max(a[0] for a in intervals) < min(a[1] for a in intervals),
            "No measured concurrency on two physical GPUs")
    return dict(devices=devices, proofs=worker_proofs, actual_replay_overlap_seconds=(
        min(a[1] for a in intervals) - max(a[0] for a in intervals)))


def shard_data(job, state, official, work):
    name = job["job"]
    saved = state["jobs"][name]
    require(saved["status"] == "COMPLETE" and saved["version_number"] == 1 and saved["ref"] == job["kernel_slug"],
            "Exact private GPU version is not successfully terminal")
    server, = [entry for entry in official["jobs"] if entry["ref"] == job["kernel_slug"]]
    require(server["version"] == 1 and server["is_private"] is True and server["enable_gpu"] is True
            and server["source_fingerprint"] == saved["source_fingerprint"],
            "Missing official private exact-version GPU source proof")
    inv = WindowsArtifactInventory(work / "artifact_inventory" / f"{name}.json", job, saved, work)
    require(inv.value["backup_complete"] and not inv.unavailable, "Preserve every artifact before scoring")
    pin = verify_pinned_worker(job, server, inv)
    require(pin is not None, "The registered CUDA image and compiler must be verified")
    return inv, pin, source_files(inv, job)


def collect(preparation, digest, terminal, official_path, output):
    prep_ref, prep, original, fold = load_preparation(preparation, digest)
    work = preparation.resolve().parent
    state, official = read(terminal), read(official_path)
    manifest = read_ref(prep["jobs_manifest"])
    require(state["run_id"] == manifest["run_id"] == prep["run_id"] and official["status"] == "verified"
            and official["schema"] == "official_private_GPU_exact_submission_review_v1"
            and official["jobs_manifest_sha256"] == prep["jobs_manifest"]["sha256"]
            and len(official["jobs"]) == len(manifest["jobs"]) == 3
            and len({job["account"] for job in manifest["jobs"]}) == 3,
            "Official complete three-account exact-version manifest required")
    cold = read_ref(prep["cold_source_preflight"])
    require(cold["status"] == "verified_offline_before_submission"
            and cold["jobs_manifest"] == prep["jobs_manifest"] and cold["source"] == prep["source"]
            and cold["exact_original_schedules"] is True and cold["source_target_rows_included"] is False,
            "Preserved cold preflight must match the submitted source")
    require(prep["local_pair_map"]["sha256"] == PAIR_MAP_SHA256, "The exact archived physical path map changed")
    local = read_ref(prep["local_pair_map"])["pairs"]
    baseline = archived_paths(original, fold)
    require(len(local) == len(baseline), "The prepared paired map is incomplete")
    local_rows = {(row["index"], row["repeat"]): row for row in local}
    require(set(local_rows) == set(baseline), "The prepared paired map is not the original ownTRAIN bank")
    k4, = (row for row in read_ref(original["native_bank"])["jobs"] if row["task"] == archive.TASK)
    policy = k4["decision_readout"]
    fixture = read_ref(prep["registration"])["engineering_fixture"]
    results = []
    proofs = []

    @lru_cache(maxsize=4)
    def original_activity(path, sha):
        raw = arrays(checked({"path": path, "sha256": sha}))
        return raw["input_evidence"], float(raw["gain_hz"]), decode(raw, policy)

    for job in manifest["jobs"]:
        inv, pin, prefix = shard_data(job, state, official, work)
        plan = job["native_plan"]
        run = inv.json("human_outputs/report.json")
        require(job["native_execution"] == BACKEND and job["decision_readout"] == policy
                and job["bundle_sha256"] == prep["source"]["sha256"] and job["bundle_path"] == prep["source"]["path"]
                and job["reciprocal_nmda_fraction"] == FRACTION and tuple(job["reciprocal_pair"]) == DEFAULT_PAIR
                and job["expected_checkpoint_sha256"][archive.TASK] == archive.CHECKPOINT_SHA256
                and plan["stage"] == STAGE and plan["task"] == archive.TASK and plan["repeat"] in REPEATS
                and plan["neural_seed"] == archive.SEED and plan["batch_size"] == 20
                and plan["human_outcomes_included"] is False and plan["raw_human_records_included"] is False
                and run["status"] == "complete" and run["config"] == CFG.to_dict()
                and run["job"] == {k: v for k, v in job.items() if k != "notebook_sha256"}
                and inv.json("human_outputs/native_plan.json") == plan and run["result"]["trial_count"] == 560,
                "The native source, input geometry or complete scientific coverage differs")
        parallel = prove_parallel(inv, job, prefix, fixture)
        count = 0
        for batch in plan["batches"]:
            if batch["index"] == 0:
                require(batch["phase"] == "baseline_anchor", "The technical anchor cannot enter scientific data")
                continue
            require(batch["phase"] == PHASE, "Unexpected candidate batch type")
            batch_prefix = f"human_outputs/batches/batch_{batch['index']:04d}/"
            meta = inv.json(batch_prefix + "batch.json")
            control_metadata(job, batch, meta, FRACTION)
            evidence = np.zeros((20, 30, 4))
            members = []
            original_batches = set()
            for slot, item in enumerate(batch["items"]):
                if item is None:
                    continue
                index, repeat = item["index"], item["repeat"]
                ref = baseline.pop((index, repeat))
                pair = local_rows.pop((index, repeat))
                physical = dict(ref=job["kernel_slug"], version=1, batch=batch["index"], slot=slot,
                                repeat=repeat, seed=archive.SEED)
                check_paired_identity(pair, ref, physical, item, batch)
                old = pair["baseline"]
                original_batches.add((old["ref"], old["batch"]))
                original_ref = pair["baseline_activity"]
                input_evidence, gain, responses = original_activity(original_ref["path"], original_ref["sha256"])
                require(gain == job["gain_hz"] and input_evidence.shape == evidence.shape
                        and input_evidence.dtype == np.float64, "Original protected evidence differs")
                evidence[slot] = input_evidence[slot]
                require_row_policy(ref, policy)
                measured = responses[slot]
                require(all(measured[k] == ref[k] for k in ("choice", "tie", "timeout"))
                        and all((measured[k] is None and ref[k] is None) or
                                (measured[k] is not None and ref[k] is not None and
                                 np.isclose(measured[k], ref[k], atol=1e-10, rtol=0.))
                                for k in ("L_s", "gap_hz")), "Archived protected causal decisions changed")
                members.append((pair, physical, measured))
            require(len(original_batches) == 1, "Candidate shard regrouped slots across original physical batches")
            raw, activity, receipt = batch_activity(inv, batch_prefix, meta, evidence, job["gain_hz"])
            responses = decode(raw, policy)
            for pair, physical, measured in members:
                results.append(dict(pair, protected_response=measured,
                                    measured_candidate=dict(path=physical, activity=activity,
                                                            arguments=receipt, response=responses[physical["slot"]])))
            count += len(members)
        require(count == 560, "A repeat shard did not yield all 560 ownTRAIN image paths")
        proofs.append(dict(ref=job["kernel_slug"], repeat=plan["repeat"], version=1, runtime=pin,
                           inventory=bind(inv.path), rehashed_artifacts=len(inv.verified), parallel=parallel))
    require(not baseline and not local_rows and len(results) == 1680
            and sorted(proof["repeat"] for proof in proofs) == list(REPEATS), "Exact independent R3 coverage required")
    return save_new(output, dict(schema=SCHEMA, status="verified", source=bind(__file__), preparation=prep_ref,
        registration=prep["registration"], original_training_protocol=original["protocol"],
        terminal=bind(terminal), official=bind(official_path), jobs=proofs, pairs=results,
        readout=policy, native_paths=1680, technical_anchors_used_as_data=0,
        human_outcomes_used=False, final_R10=False, human_fit_accepted=False, recorded_at=now()))


def score(preparation, prep_digest, bank, digest, output):
    prep_ref, prep, original, _ = load_preparation(preparation, prep_digest)
    require(bind(bank)["sha256"] == digest, "Exact locally verified bank is required")
    verified = read(bank)
    pairs = verified["pairs"]
    require(verified["schema"] == SCHEMA and verified["status"] == "verified"
            and verified["source"] == bind(__file__) and verified["preparation"] == prep_ref
            and verified["registration"] == prep["registration"] and verified["native_paths"] == len(pairs) == 1680
            and not verified["human_outcomes_used"] and verified["technical_anchors_used_as_data"] == 0
            and len({(row["index"], row["repeat"]) for row in pairs}) == 1680, "Unverified paired native bank")
    checked(verified["terminal"])
    checked(verified["official"])
    for job in verified["jobs"]:
        checked(job["inventory"])
    target, sig, norms = original_target(original, archive.TASK, pairs)
    model = {arm: [] for arm in ARMS}
    for pair in pairs:
        fields = {name: pair[name] for name in PAIR_FIELDS}
        model["reference"].append(dict(fields, **pair["protected_response"]))
        model["candidate"].append(dict(fields, **pair["measured_candidate"]["response"]))
    output.mkdir(parents=True, exist_ok=False)
    comparison = evaluate(target, model, norms, output)
    return save_new(output / "comparison.json", dict(schema=SCORE_SCHEMA, status="paired_ownTRAIN_diagnostic",
        registration=prep["registration"], preparation=prep_ref, native_bank=bind(bank), source=bind(__file__),
        task=archive.TASK, norms=norms, human_train_signature=sig, original_human_rows=len(target.rows),
        actual_paired_paths=len(pairs), held_outcomes_used=False, human_fit_accepted=False, final_R10=False,
        **comparison, recorded_at=now()))


def verify_device_fixture(inv, gate, source_prefix, fixture, policy):
    ref_prefix = source_prefix + "validation_evidence/goal40_reciprocal_nmda/"
    cpu_path = inv.get(ref_prefix + "report.json")
    reg_path = inv.get(ref_prefix + "registration.json")
    require(bind(cpu_path)["sha256"] == fixture["sha256"]
            and bind(reg_path)["sha256"] == CPU_REGISTRATION_SHA256,
            "Published CPU reference or fixture registration changed")
    cpu, reg = read(cpu_path), read(reg_path)
    gpu = inv.json(gate + "/report.json")
    cfg = WangConfig(**reg["fixture_config"])
    require(gpu["schema"] == CUDA_SCHEMA and gpu["status"] == "verified_CUDA_fixture"
            and gpu["passed"] is True and gpu["CPU_reference_sha256"] == fixture["sha256"]
            and gpu["CPU_registration_sha256"] == CPU_REGISTRATION_SHA256
            and gpu["config"] == cfg.to_dict() and gpu["CPU_tolerances"] == cpu["CPU_tolerances"]
            and gpu["native_image_paths"] == 0 and gpu["actual_argument_readback_required"]
            and set(gpu["cases"]) == set(CASES), "The full physical CPU/CUDA fixture did not pass")
    fixture_path = inv.get(ref_prefix + "fixture.npz")
    require(bind(fixture_path)["sha256"] == cpu["files"]["fixture"]["sha256"], "CPU replay tapes changed")
    verified = {}
    for name, fractions in CASES.items():
        case = gpu["cases"][name]
        reference, actual = inv.get(ref_prefix + name + ".npz"), inv.get(gate + "/" + name + ".npz")
        require(bind(reference)["sha256"] == cpu["files"][name]["sha256"]
                and bind(actual)["sha256"] == case["output_sha256"] and case["fractions"] == list(fractions),
                "Published CPU/CUDA state arrays or per-slot parameters changed")
        comparison = compare_snapshots(arrays(reference), arrays(actual), dt_ms=cfg.dt_ms)
        require(comparison["passed"] and all(case[k] == value for k, value in comparison.items()),
                "Independent full state-and-spike CUDA parity failed")
        receipt_path = gate + "/" + name + "_arguments.json"
        checked_receipt = fraction_receipt(inv, receipt_path, None, cfg, fractions)
        verify_receipt_hash(inv, receipt_path, checked_receipt, case["runtime_argument_receipt"])
        verified[name] = dict(actual=bind(actual), receipt=checked_receipt)
    controls = verify_preferred_controls(inv, gate + "/preferred_controls", policy)
    return dict(gpu_report=bind(inv.get(gate + "/report.json")), CPU_reference=fixture,
                fixture_cases=verified, controls=controls)


def verify_receipt_hash(inv, receipt_path, receipt, expected):
    require(PurePosixPath(receipt_path).name == expected["file"]
            and receipt["sha256"] == expected["sha256"]
            and inv.json(receipt_path)["readback_payload"]["sha256"] == expected["readback_sha256"],
            "Reported GPU receipt differs from the independently verified arguments")


def verify_preferred_controls(inv, prefix, policy):
    path = prefix + "/report.json"
    report = inv.json(path)
    schedules, labels = control_schedules(CFG)
    require(report["schema"] == CONTROL_SCHEMA and report["status"] == "verified_preferred_controls"
            and report["passed"] is True and report["config"] == CFG.to_dict()
            and report["native_image_paths"] == 0 and report["same_physical_seed_and_slots"] is True
            and report["used_for_parameter_selection"] is False
            and report["decision_readout_policy"] == policy and report["nominal_hz"] == 40.
            and report["coherence"] == .256 and report["rotating_preferred_slot_labels"] == labels.tolist()
            and set(report["cases"]) == {f"{arm}_{kind}" for arm in ("zero", "reciprocal") for kind in schedules},
            "Fixed matched physical control coverage differs")
    items = [dict(control="equal") if label < 0 else dict(control="preferred", preferred=int(label))
             for label in labels]
    verified = {}
    for arm, fraction in (("zero", 0.), ("reciprocal", FRACTION)):
        for kind, schedule in schedules.items():
            name = arm + "_" + kind
            case = report["cases"][name]
            artifact = inv.get(prefix + "/" + name + ".npz")
            require(case["passed"] is True and case["fraction"] == fraction and case["control"] == kind
                    and case["stimulus_schedule_sha256"] == schedule.sha256
                    and bind(artifact)["sha256"] == case["output_sha256"], "Control rate or activity differs")
            receipt_path = prefix + "/" + name + "_arguments.json"
            receipt = fraction_receipt(inv, receipt_path, schedule.rates_hz, CFG, fraction)
            verify_receipt_hash(inv, receipt_path, receipt, case["runtime_argument_receipt"])
            raw = arrays(artifact)
            decisions = policy_values(raw, policy)
            require(all(np.array_equal(raw["decision_" + k], value, equal_nan=True)
                        for k, value in decisions.items()), "Control saved choice differs from raw spikes")
            if kind == "background":
                crossings = int(np.count_nonzero(~decisions["timeout"]))
                require(crossings == case["background_crossings"] <= 1 and case["n"] == 20,
                        "Background gate failed")
            else:
                eligible = preferred_response(items, decisions["choice"], 4)
                require(eligible["eligible"] and eligible == case["preferred"], "Preferred-drive gate failed")
            verified[name] = dict(activity=bind(artifact), receipt=receipt)
    return dict(report=bind(inv.get(path)), cases=verified)


def main():
    cli = ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest="action", required=True)
    collect_mode = modes.add_parser("collect")
    score_mode = modes.add_parser("score")
    for mode in (collect_mode, score_mode):
        mode.add_argument("--preparation", type=Path, required=True)
        mode.add_argument("--preparation-sha256", required=True)
        mode.add_argument("--output", type=Path, required=True)
    collect_mode.add_argument("--terminal", type=Path, required=True)
    collect_mode.add_argument("--official", type=Path, required=True)
    score_mode.add_argument("--bank", type=Path, required=True)
    score_mode.add_argument("--bank-sha256", required=True)
    args = cli.parse_args()
    require(not args.output.exists(), "Preserve previous native proofs and scores")
    if args.action == "collect":
        print(collect(args.preparation, args.preparation_sha256, args.terminal, args.official, args.output))
    else:
        require(args.output.resolve().is_relative_to(OUT.resolve()), "Use a fresh Goal 40 score directory")
        print(score(args.preparation, args.preparation_sha256, args.bank, args.bank_sha256, args.output))


if __name__ == "__main__":
    main()

