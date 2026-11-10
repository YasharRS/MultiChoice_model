"""Independent full-noisy exact-input recurrence-block native verification.

Nominal-ineligible points preserve validated controls with zero image paths and
no objective. Eligible points require every540/720 original noisy image. No human
outcomes, fitting, simulation, promotion or Ax updates occur in this collector.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from behavioral.pilot.common import THRESHOLDS, fingerprint
from behavioral.research.case_locked_readout import apply_policy, row_metadata
from behavioral.research.class_shared_coupling_input import compare_fixed_parent
from behavioral.research.recurrence_interaction_plan import (
    BACKEND, DATA_PHASE, PARENT_PHASE, load_capsule as EvidenceCapsule, dispatch, make_plan,
)
from behavioral.research.recurrence_interaction_input import batch_input,metadata_capsule
from behavioral.research.recurrence_interaction_gpu import merge_worker_results, validate_counts
from behavioral.research.control_eligibility import preferred_response
from decision.config import WangConfig
from decision.protected_kinetic_validation import load_index
from decision.readout import causal_rates, threshold_readout
from decision.validation import compare_snapshots
from tools.collect_connected_wang_results import verify_rasters
from tools.kaggle_parallel_vision import prepare_job, write_json
from tools.native_source_storage import verify_receipt as verify_source_receipt
from tools.verify_private_gpu_submission import verify_pinned_worker
from tools.protected_kinetic_api import bind, read, sha
from tools.review_synaptic_precision_readback import verify_receipt as verify_argument_receipt
from tools.verify_paired_parallel_native import concurrent_interval, replay_equal
from tools.windows_artifact_inventory import WindowsArtifactInventory


BANK_SCHEMA = "verified_goal37_recurrence_interaction_full_noisy_R1_v1"
PROTOCOL = ROOT.parent / "work/pooled_human_fit_20261101/protocol_01.json"
PROTOCOL_SHA = "a66fc488cf004c2e5ac901cb6a610832ca799befbf8ab0bbff03d07472541518"
K3_EXACT_CIRCUIT_BANK = ROOT.parent / (
    "work/kaggle_parallel_vision/goal35-class-column-20261105t113200z/"
    "verified_native_20261106_01/comparison.json"
)
K3_EXACT_CIRCUIT_BANK_SHA = "2757e10590d9304dae4a76f6e3f0d06b14549a0ea14d549ed6ad57282716b7bf"
from behavioral.research.goal32_native_objective import NATIVE_SOURCES
OUTPUT = "human_outputs/"
SOURCE_BINDINGS=tuple(dict.fromkeys((*NATIVE_SOURCES,"behavioral/research/recurrence_interaction_domain.py","behavioral/research/recurrence_interaction_plan.py","behavioral/research/recurrence_interaction_input.py","behavioral/research/recurrence_interaction_gpu.py","behavioral/research/recurrence_interaction_validation.py","decision/recurrence_interaction_validation.py","tools/recurrence_interaction_source.py","tools/collect_goal37_recurrence.py")))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def same_arrays(actual, expected):
    return set(actual) == set(expected) and all(
        np.allclose(actual[name], expected[name], rtol=1e-10, atol=1e-8, equal_nan=True)
        for name in expected
    )


def design_requests(job,capsule,plan,fold):
    point=job['recurrence_interaction_design']
    require(point==plan['point'] or all(point[n]==plan['point'][n] for n in plan['point'] if n!='schema'), 'Three-coordinate prospective point differs')
    require(plan['coverage']['image_indices']==list(range(180*job['n_choices'])) and plan['coverage']['native_repeats_per_image']==1 and plan['coverage']['full_presented_stimulus_coverage'] is True, 'Full original presented noisy path plan required')
    return {plan['candidates'][0]['id']:point}


def verified_source(inv, job):
    require(sha(job["bundle_path"]) == job["bundle_sha256"], "Source bundle bytes changed")
    cap_root = Path(job["evidence_origin_manifest"]).parent.resolve()
    source_root = cap_root.parent
    cap_relative = job["evidence_capsule"]["relative_directory"].rstrip("/") + "/manifest.json"
    code_prefix = "wang_code/" + job["bundle_sha256"][:16] + "/"
    with zipfile.ZipFile(job["bundle_path"]) as source:
        names = source.namelist()
        manifest_bytes = source.read("source_manifest.json")
        manifest = json.loads(manifest_bytes)
        require(len(names) == len(set(names)) and set(names) == set(manifest["files"]) | {
            "source_manifest.json"
        } and all(manifest.get(name) is False for name in (
            "contains_human_data", "human_outcomes_included", "human_response_targets_included",
            "contains_vision_weights",
        )), "Explicit safe source archive inventory required")
        require(manifest["files"][cap_relative] == job["evidence_capsule"]["manifest_sha256"]
                and (source_root / cap_relative).resolve() == Path(job["evidence_origin_manifest"]).resolve()
                and (source_root / "source_manifest.json").read_bytes() == manifest_bytes,
                "Local immutable source manifest differs")
        if code_prefix + "source_manifest.json" in inv.verified:
            require(inv.get(code_prefix + "source_manifest.json").read_bytes() == manifest_bytes,
                    "Published source manifest differs")
            runtime_proof = None
        else:
            require(job["source_manifest_sha256"] == hashlib.sha256(manifest_bytes).hexdigest(),
                    "Runtime source receipt must bind the new exact manifest")
            receipt = job["source_publication_policy"]["receipt"]
            runtime_proof = verify_source_receipt(inv.json(receipt), job, manifest)
        for name, digest in manifest["files"].items():
            local = (source_root / name).resolve()
            require(local.is_relative_to(source_root), "Source member escaped its registered tree")
            with source.open(name) as member:
                require(hashlib.file_digest(member, "sha256").hexdigest() == digest,
                        "Source archive member changed: " + name)
            if not name.startswith("wheelhouse/"):
                require(sha(local) == digest, "Original portable source changed: " + name)
                if runtime_proof is None:
                    require(sha(inv.get(code_prefix + name)) == digest,
                            "Published immutable source changed: " + name)
        for name in (
            "behavioral/research/recurrence_interaction_domain.py", "behavioral/research/recurrence_interaction_input.py",
            "behavioral/research/recurrence_interaction_plan.py", "behavioral/research/recurrence_interaction_gpu.py",
            "behavioral/research/case_parallel_gpu.py", "behavioral/research/dual_gpu.py",
            "behavioral/research/case_locked_readout.py", "bridge/synaptic_image_capsule.py",
            "decision/protected_kinetic_validation.py", "decision/cuda_toolchain.py", "decision/readout.py",
        ):
            require(sha(ROOT / name) == manifest["files"][name],
                    "Local verifier and submitted implementation differ: " + name)
    return source_root, cap_root


def physical_reference(job,plan,cfg,source_root):
    base=source_root/job['synaptic_CPU_reference']['relative_directory']
    index,task=load_index(base,cfg.n_choices)
    require(sha(base/'index.json')==job['CPU_portable_index_sha256'] and index['original_report']['sha256']==job['synaptic_CPU_reference']['manifest_sha256'],'Exact newly registered CPU fixture required')
    registered=[parameters for case in task['cases'].values() for parameters in case['parameters']]
    require(all(c['circuit'] in registered for c in [*plan['candidates'],plan['parent_candidate']]),'Every new actual point AND protected anchor requires exact deterministic CPU/CUDA fixture')
    return base,index,task,None


def cpu_cuda_gate(inv, job, worker, compiled, reference):
    base, index, task, _ = reference
    gate_prefix = OUTPUT + worker["gate_path"] + "/"
    gate_path = gate_prefix + "report.json"
    gate = inv.json(gate_path)
    require(sha(inv.get(gate_path)) == worker["gate_sha256"] == compiled["gate_sha256"]
            and gate["schema"] == "protected_kinetic_full_neuron_gpu_v30"
            and gate["passed"] is True and gate["full_neurons_per_replica"] == 2000
            and gate["batch_size"] == 2 and gate["source_hashes"] == index["source_hashes"]
            and gate["runtime_parameter_replacement"] is True
            and gate["CPU_reference_sha256"] == index["original_report"]["sha256"]
            and gate["portable_index_sha256"] == job["CPU_portable_index_sha256"]
            and set(gate["cases"]) == set(task["cases"]), "All registered device gates must pass")
    rates = arrays(base / task["fixture"]["relative_path"])["rates"]
    for name, case in task["cases"].items():
        actual = arrays(inv.get(gate_prefix + name + ".npz"))
        expected = arrays(base / case["snapshot"]["relative_path"])
        require(compare_snapshots(expected, actual)["passed"] and gate["cases"][name]["passed"],
                "Independent CPU/CUDA comparison failed: " + name)
        verify_argument_receipt(inv, gate_prefix + name + "_arguments.json", case["parameters"], rates)
    return gate


def verify_parallel(inv, job, plan, cfg, source_root, report):
    allocation = dispatch(plan)
    execution = inv.json(OUTPUT + "parallel_execution.json")
    result = inv.json(OUTPUT + "result.json")
    require(job["required_GPU_workers"] == 2 and execution["schema"] == BACKEND
            and execution["status"] == result["status"] == "complete"
            and execution["actual_extra_replay_paths_used_as_data"] == 0
            and execution["dispatch"] == allocation == inv.json(OUTPUT + "parallel_dispatch.json")
            and report["result"] == result and result["native_plan_sha256"] == plan["plan_sha256"],
            "Complete exact two-device execution required")
    workers = execution["workers"]
    merged = merge_worker_results(plan, workers, complete=True)
    require(merged == result["batches"] and result["trial_count"] == sum(r["n"] for r in merged),
            "Canonical batch union differs")
    serial = arrays(inv.get(OUTPUT + "parallel_workers/gpu0/replay_serial/activity.npz"))
    devices, checks, intervals = [], {}, []
    from behavioral.research.dual_gpu import native_equal

    reference = physical_reference(job, plan, cfg, source_root)
    for gpu, worker in enumerate(workers):
        folder = OUTPUT + f"parallel_workers/gpu{gpu}/"
        compiled = inv.json(folder + "compiled.json")
        require(worker == inv.json(folder + "result.json")
                and worker["config"] == cfg.to_dict() == compiled["config"]
                and worker["physical_pci"] == compiled["physical_pci"]
                and compiled["visible_devices"] == str(gpu), "Compiled circuit or device identity differs")
        compiler = compiled["compile_check"]
        require(compiler["passed"] is True and compiler["nvcc_cxx17_switches"] == 2
                and compiler["cxx11_switches"] == 0, "Effective C++17 compile proof required")
        devices.append(worker["physical_pci"])
        cpu_cuda_gate(inv, job, worker, compiled, reference)
        pbatch=plan['batches'][allocation['parent_anchor_batch_index']]
        ppath=folder+'replay_parent/'
        pmeta=inv.json(ppath+'batch.json')
        require(all(pmeta[n]==pbatch[n] for n in ('index','phase','setting','items')),'Selected anchor canonical program differs')
        praw=arrays(inv.get(ppath+'activity.npz'))
        pe,pg,_,pp,ps,_=batch_input(EvidenceCapsule(Path(job['evidence_origin_manifest']).parent,job['evidence_capsule']['manifest_sha256'],job['tasks'][0],job['expected_checkpoint_sha256'][job['tasks'][0]]),pbatch,cfg)
        anchor=job['parent_anchor']
        checks_parent=compare_fixed_parent(arrays(source_root/anchor['relative_path']),praw,pe,pg)
        require(sha(source_root/anchor['relative_path'])==anchor['sha256'] and inv.json(ppath+'fixed_parent_verification.json')==dict(status='verified',checks=checks_parent,anchor_sha256=anchor['sha256'],technical_anchor_not_a_scored_new_trial=True),'Both physical devices must reproduce the exact protected old raw anchor')
        receipt=pmeta['runtime_argument_receipt'];require(sha(inv.get(OUTPUT+receipt['relative_path']))==receipt['sha256'],'Selected anchor actual argument receipt changed')
        verify_argument_receipt(inv,OUTPUT+receipt['relative_path'],[pp.to_dict()]*20,ps)
        interval = inv.json(folder + "replay_parallel.json")
        require(interval["index"] == allocation["replay_batch_index"], "Replay batch changed")
        intervals.append(interval)
        parallel = arrays(inv.get(folder + "replay_parallel/activity.npz"))
        replay_equal(serial, parallel, cfg.n_choices)
        checks[str(gpu)] = native_equal(serial, parallel)
    require(all(isinstance(device, str) and device for device in devices)
            and len(set(devices)) == 2, "Distinct physical PCI devices required")
    overlap = concurrent_interval(intervals)
    approval_path = OUTPUT + "parallel_replay_approved.json"
    approval = inv.json(approval_path)
    require(sha(inv.get(approval_path)) == execution["replay_proof_sha256"]
            and approval["checks"] == checks and approval["physical_devices"] == devices
            and approval["actual_input_batch"] == allocation["replay_batch_index"]
            and approval["replay_paths_not_counted_as_extra_repetitions"] is True,
            "Independent concurrent replay approval differs")
    canonical = OUTPUT + f"batches/batch_{allocation['replay_batch_index']:04d}/"
    replay = OUTPUT + f"parallel_workers/gpu{allocation['replay_owner']}/replay_parallel/"
    for name in ("activity.npz", "readout.npz", "selected_readout.npz", "human_bridge.json", "batch.json"):
        require(sha(inv.get(canonical + name)) == sha(inv.get(replay + name)),
                "Canonical reference replay bytes differ")
    anchor = job["baseline_anchor"]
    old = arrays(source_root / anchor["relative_path"])
    replay_equal(old, serial, cfg.n_choices)
    worker_anchor = inv.json(OUTPUT + "parallel_workers/gpu0/baseline_anchor_verification.json")
    require(worker_anchor["status"] == "verified" and worker_anchor["anchor_sha256"] == anchor["sha256"]
            and sha(source_root / anchor["relative_path"]) == anchor["sha256"]
            and worker_anchor["checks"] == native_equal(old, serial),
            "Unchanged old baseline raw replay changed")
    return dict(physical_devices=devices, canonical_batches=len(merged), overlap_seconds=overlap,
                replay_checks=checks, baseline_anchor=worker_anchor,
                exact_circuit_supplemental_bank=reference[3])


def verify_batch(inv, job, batch, cfg, capsule, source_root):
    path = OUTPUT + f"batches/batch_{batch['index']:04d}/"
    metadata = inv.json(path + "batch.json")
    require(all(metadata[name] == batch[name] for name in ("index", "items", "setting", "phase")),
            "Canonical batch plan changed")
    evidence, gain, slots, physical, schedule, audit = batch_input(capsule, batch, cfg)
    policy = job["decision_readout"]
    require(metadata["circuit_parameters"] == physical.to_dict()
            and metadata["valid_slots"] == slots
            and metadata["padded_slots"] == [s for s in range(20) if s not in slots]
            and metadata["native_seed"] == cfg.seed and metadata["decision_readout_policy"] == policy
            and metadata["selected_readout_backend"] == "exact_case_locked_policy_v1"
            and metadata["model_sha256"]
            == metadata_capsule(capsule, batch).cases[batch["setting"]["evidence_case"]]["mapping_sha256"]
            and inv.json(path + "human_bridge.json") == audit
            and metadata["human_bridge_spec"] == audit["spec"]
            and sha(inv.get(path + "human_bridge.json")) == metadata["human_bridge_sha256"],
            "Actual sensory program, readout, model or physical slots differ")
    receipt = metadata["runtime_argument_receipt"]
    receipt_path = OUTPUT + receipt["relative_path"]
    require(sha(inv.get(receipt_path)) == receipt["sha256"], "Actual device argument receipt changed")
    verify_argument_receipt(inv, receipt_path, [physical.to_dict()] * 20, schedule)
    for name, spec in metadata["artifacts"].items():
        inv.bound(path + name, spec)
    raw = arrays(inv.get(path + "activity.npz"))
    counts, clock = raw["pool_counts"], raw["time_ms"]
    validate_counts(raw, cfg.n_choices)
    verify_rasters(raw, counts, cfg.n_choices)
    require(np.array_equal(raw["input_evidence"], evidence) and float(raw["gain_hz"]) == gain,
            "Saved sensory evidence or absolute gain changed")
    parent_proof = None
    if batch["phase"] == PARENT_PHASE:
        spec = job["parent_anchor"]
        anchor = (source_root / spec["relative_path"]).resolve()
        require(anchor.is_relative_to(source_root) and spec["version"] == 1
                and sha(anchor) == spec["sha256"], "Registered fixed parent anchor differs")
        checks = compare_fixed_parent(arrays(anchor), raw, evidence, gain)
        parent_proof = dict(status="verified", checks=checks, anchor_sha256=spec["sha256"],
                            technical_anchor_not_a_scored_new_trial=True)
        require(inv.json(path + "fixed_parent_verification.json") == parent_proof,
                "Actual fixed parent input/count/raster replay failed")
    rates = causal_rates(counts, dt_ms=.1, pool_size=240, window_ms=50.)
    decoded = apply_policy(rates, clock, policy, window_ms=batch["setting"]["window_ms"])
    require(same_arrays(arrays(inv.get(path + "selected_readout.npz")), decoded),
            "Saved selected readout differs from independent raw-spike replay")
    diagnostic = {
        f"h{threshold:g}_{name}": values
        for threshold in THRESHOLDS
        for name, values in threshold_readout(rates, clock, threshold_hz=threshold,
                                              stimulus_on_ms=50).items()
    }
    require(same_arrays(arrays(inv.get(path + "readout.npz")), diagnostic),
            "Saved diagnostic readouts differ from independent raw-spike replay")
    return slots, decoded, parent_proof


def endpoint_rows(job, task, batch, slots, decoded, seed):
    for slot in slots:
        item = batch["items"][slot]
        require(item["expected_slot"] == slot and item["repeat"] == 0,
                "Actual data are original repeat0 paths only")
        number = lambda name: float(decoded[name][slot]) if np.isfinite(decoded[name][slot]) else None
        latency = number("neural_latency_ms")
        yield dict(task=task, candidate=batch["setting"]["id"], setting=batch["setting"],
                   phase=batch["phase"], batch=batch["index"], slot=slot, **item,
                   choice=int(decoded["choice"][slot]), tie=bool(decoded["tie"][slot]),
                   timeout=bool(decoded["timeout"][slot]), L_s=None if latency is None else latency / 1000.,
                   gap_hz=number("confidence_rate_gap_hz"), native_seed=seed,
                   threshold_hz=job["decision_readout"]["threshold_hz"],
                   readout_gate_fraction=job["decision_readout"]["gate_fraction"],
                   **row_metadata(job["decision_readout"]),
                   physical_native_path=dict(ref=job["kernel_slug"], version=1, batch=batch["index"],
                                             slot=slot, seed=seed))


def collect(jobs_path, state_path, output, server_path=None):
    started, cpu_started = time.monotonic(), time.process_time()
    jobs_path, state_path, output = (Path(p).resolve() for p in (jobs_path, state_path, output))
    manifest, deployment = read(jobs_path), read(state_path)
    design_spec = manifest["native_measurement_design"]
    require(bind(design_spec["path"]) == design_spec, "Registered design hash changed")
    design = read(design_spec["path"])
    require(design['schema']=='goal37_recurrence_native_design_v1' and bind(design['bindings']['objective_registration']['path'])==design['bindings']['objective_registration'] and bind(design['bindings']['requests']['path'])==design['bindings']['requests'],'Prospective recurrence registration/request bindings changed')
    jobs = manifest["jobs"]
    names = {j["job"] for j in jobs}
    require(len(jobs) == len(names) > 0 and names == set(design["jobs"]) == set(deployment["jobs"])
            and manifest["run_id"] == deployment["run_id"] == design["run_id"]
            and sha(PROTOCOL) == PROTOCOL_SHA, "Exact run and original TRAIN protocol required")
    protocol = read(PROTOCOL)
    server_path = Path(server_path or state_path.parent / "server_submission_validation_01.json")
    server = read(server_path)
    proof = {record["ref"]: record for record in server["jobs"]}
    require(server["status"] == "verified" and server["jobs_manifest_sha256"] == sha(jobs_path)
            and len(proof) == len(jobs) == len(server["jobs"])
            and set(proof) == {j["kernel_slug"] for j in jobs}, "Official exact notebook audit required")
    output.mkdir(parents=True, exist_ok=False)
    entries, job_proofs, seen_keys = [], [], set()
    for job in jobs:
        name, saved = job["job"], deployment["jobs"][job["job"]]
        expected = proof[job["kernel_slug"]]
        _, _, fingerprint_source = prepare_job(job)
        source = job["bundle_input"]
        dataset = source["ref"].split("/")[-1]
        checked_source = saved["preflight"]["datasets"][dataset]
        require(job["tasks"] == [f"{job['n_choices']}class"] and job["run_id"] == manifest["run_id"]
                and job["native_execution"] == BACKEND and job["expected_version_number"] == 1
                and saved["ref"] == job["kernel_slug"] and saved["status"] == "COMPLETE"
                and saved["version_number"] == expected["version"] == 1
                and expected["is_private"] is True and expected["enable_gpu"] is True
                and expected["requested_machine"] == "NvidiaTeslaT4"
                and expected["source_fingerprint"] == saved["source_fingerprint"] == fingerprint_source
                and source["is_private"] is True and source["version"] == 1
                and source["sha256"] == job["bundle_sha256"]
                and source["ref"].split("/")[0] == job["account"]
                and saved["preflight"]["ok"] is True and checked_source["is_private"] is True
                and checked_source["version"] == 1 and checked_source["access"] == "ok"
                and job["raw_human_records_included"] is False and job["human_data_uploaded"] is False
                and job["snn_training"] is False and job["recurrent_fitting"] is True
                and job.get("current_recurrence_interaction_v37") is True
                and design["jobs"][name] == job["recurrence_interaction_design"],
                "Official submission or prospectively registered job differs")
        task, k = job["tasks"][0], job["n_choices"]
        inv = WindowsArtifactInventory(state_path.parent / "artifact_inventory" / f"{name}.json",
                                       job, saved, state_path.parent)
        require(inv.value["backup_complete"] is True and inv.value["session_status"] == "COMPLETE"
                and not inv.value.get("listing_stale") and not inv.unavailable and bool(inv.files)
                and inv.value.get("input_weights", {}).get("backup_complete") is True,
                "All published exact version artifacts and frozen input weights must be preserved")
        runtime = verify_pinned_worker(job, expected, inv)
        source_root, cap_root = verified_source(inv, job)
        capsule = EvidenceCapsule(cap_root, job["evidence_capsule"]["manifest_sha256"],
                                  task, job["expected_checkpoint_sha256"][task])
        plan = make_plan(capsule, task, job["recurrence_interaction_design"])
        require(plan == job["native_plan"] == inv.json(OUTPUT + "native_plan.json"),
                "Independently rebuilt native plan differs")
        requests = design_requests(job, capsule, plan, protocol["tasks"][task]["folds"]["source"][0])
        cfg = WangConfig(k, batch_size=20, seed=job["native_seed"], stim_on_ms=50,
                         stim_off_ms=job["stimulus_envelope_ms"])
        report = inv.json(OUTPUT + "report.json")
        require(report["status"] == "complete" and report["config"] == cfg.to_dict()
                and report["native_execution"] == BACKEND and report["cpu_fallback"] is False
                and report["human_fitting"] is False and report["human_data_uploaded"] is False
                and report["snn_training"] is False and report["recurrent_fitting"] is True
                and report["job"] == inv.json("remote_job_manifest.json")
                == {key: value for key, value in job.items() if key != "notebook_sha256"},
                "Published completed job differs from the submitted job")
        for relative, spec in report["artifacts"].items():
            inv.bound(OUTPUT + relative, spec)
        parallel = verify_parallel(inv, job, plan, cfg, source_root, report)
        scientific_infeasible=report["result"]["scientific_nominal_ineligible"]
        require(type(scientific_infeasible) is bool,"Explicit nominal feasibility flag required")
        rows = {candidate: [] for candidate in requests}
        controls = {candidate: {} for candidate in requests}
        parent = None
        for batch in plan["batches"]:
            if scientific_infeasible and batch["index"]>=6:continue
            slots, decoded, anchor = verify_batch(inv, job, batch, cfg, capsule, source_root)
            candidate, phase = batch["setting"]["id"], batch["phase"]
            if anchor is not None:
                require(parent is None, "Only one fixed-parent technical anchor required")
                parent = anchor
            if phase == DATA_PHASE:
                rows[candidate].extend(endpoint_rows(job, task, batch, slots, decoded, cfg.seed))
            if candidate in controls and phase in ("background_control", "rotating_control"):
                require(phase not in controls[candidate] and len(slots) == 20
                        and all("control" in batch["items"][slot] for slot in slots),
                        "Exact candidate control requires 20 distinct synthetic slots")
                controls[candidate][phase] = (
                    int(np.count_nonzero(~decoded["timeout"][slots])) if phase == "background_control"
                    else preferred_response(batch["items"], decoded["choice"], k)
                )
        require(parent is not None, "Fixed parent raw replay is required")
        for candidate, request in requests.items():
            key = request["evaluation_key"]
            require(key not in seen_keys, "Duplicate requested point across jobs")
            seen_keys.add(key)
            expected_images = plan["coverage"]["image_indices"]
            endpoints = sorted(rows[candidate], key=lambda row: row["index"])
            require([row["index"] for row in endpoints] == ([] if scientific_infeasible else sorted(expected_images))
                    and set(controls[candidate]) == {"background_control", "rotating_control"},
                    "Each candidate needs all actual paired images and both control arms")
            endpoint = output / f"{task}-{key}_endpoints.jsonl"
            with endpoint.open("x", encoding="utf-8") as stream:
                for row in endpoints:
                    stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
            background = controls[candidate]["background_control"]
            preferred = controls[candidate]["rotating_control"]
            eligible=bool(background<=1 and preferred['eligible'])
            require(eligible is not scientific_infeasible,'Scientific nominal flag disagrees with independently decoded controls')
            point=plan['point']
            entries.append(dict(task=task,context='source_0',job=name,candidate=plan['candidates'][0],
                kinetic_point=point,recurrence_point=point,parameter_key=point['parameter_key'],
                unit_point=point['unit_point'],method=point['method'],evaluation_key=key,
                parameters=request['parameters'],endpoint_path=str(endpoint),endpoint_sha256=sha(endpoint),
                image_indices=[] if scientific_infeasible else expected_images,expected_image_indices=expected_images,
                native_paths=len(endpoints),expected_native_paths=plan['coverage']['native_data_paths'],native_repeats_per_image=1,background_crossings=background,
                preferred_control=preferred,readout_eligible=eligible,objective=None,
                status='native_control_infeasible' if scientific_infeasible else 'native_paths_verified',
                human_supervised_connector=task=='3class',connector_weights_changed=False,
                sensory_event_precision_changed=False,full_presented_stimulus_coverage=not scientific_infeasible,
                final_R10_confirmation=False))
        job_proof = dict(job=name, status="verified", inventory=bind(inv.path), parallel=parallel,
                         fixed_parent=parent, published_files=len(inv.files))
        if runtime is not None:
            job_proof["pinned_worker_environment"] = runtime
        job_proofs.append(job_proof)
    result = dict(schema=BANK_SCHEMA, status="verified", jobs_manifest=bind(jobs_path),
                  terminal_state=bind(state_path), design=design_spec, official_submission=bind(server_path),
                  protocol=bind(PROTOCOL), collector=bind(__file__), jobs=job_proofs, candidates=entries,
                  registration=design["bindings"]["objective_registration"],requests=design["bindings"]["requests"],
                  collector_source_sha256={n:sha(ROOT/n) for n in SOURCE_BINDINGS},
                  native_data_paths=sum(entry["native_paths"] for entry in entries),
                  held_human_outcomes_read=False, human_fit_accepted=False, goal_complete=False,
                  actual_process_seconds=time.process_time() - cpu_started,
                  wall_seconds=time.monotonic() - started)
    write_json(output / "comparison.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("jobs", "state", "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--server", type=Path)
    args = parser.parse_args()
    result = collect(args.jobs, args.state, args.output, args.server)
    print(json.dumps(dict(status=result["status"], native_data_paths=result["native_data_paths"])))
