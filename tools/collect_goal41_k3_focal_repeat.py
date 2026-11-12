"""Independently collect the exact t11 focal repeat extension from terminal private v1 artifacts."""

from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
import re
from time import perf_counter, process_time
from zipfile import ZipFile

import numpy as np

from behavioral.research.dual_gpu import native_equal
from bridge.schedule import construct_schedule
from decision.config import WangConfig
from decision.validation import compare_snapshots
from tools.collect_connected_wang_results import verify_rasters
from tools.collect_goal38_k3_pool_common_pilot import (
    RATE, VARIABLES, classify, endpoint, full_argument_list,
)
from tools.collect_goal38_paired_recurrence import arrays
from tools.compare_goal38_sensory_reporting import save_new
from tools.kaggle_parallel_vision import now, prepare_job
from tools.protected_kinetic_api import bind, read, sha
from tools.review_synaptic_precision_readback import verify_receipt
from tools.score_goal41_k3_focal_repeat import (
    BANK_SCHEMA, FRESH_REPEATS, NEUTRAL, SCHEMA, SOURCE_FILES, new_output, original_scope, verified_grid,
)
from tools.validate_goal38_reporting_folds import checked, require
from tools.verify_private_gpu_submission import verify_pinned_worker
from tools.windows_artifact_inventory import WindowsArtifactInventory


STAGE = "goal41_K3_t11_focal_R10_extension"
PHASE = "goal41_K3_t11_focal_fresh_seed"
JOB = "wang-g41-k3-t11-r10"
ACCOUNT = "yasharrs"
PREFIX = "human_outputs/"
OLD_REF = "aahm18766/wang-g33ax-3c-t11-20261104t233000z"
OLD_BATCH = 5
OLD_ACTIVITY_SHA256 = "d9da3c7bde398c9e4e1e7d441324a3430158d2d1df0502addbe4f6bf2bf39914"
OLD_CPU_INDEX_SHA256 = "a60c47d17259beb0c9ab1a8c2c4016af5a31f1c117c83a1966162060313c7d14"
GAIN = 596.4574827747628
SEED_PATTERN = r"\brandom_number_buffer\.set_seed\s*\(\s*(\d+)ULL\s*\)"
BIN_BOUNDARIES = (np.rint(np.linspace(50., 1050., 31)/.1)*.1).tolist()
DEVICE_PCI = r"(?:[0-9a-fA-F]{4}:)?[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]"
EXPECTED_SEEDS = {
    repeat: int.from_bytes(hashlib.sha256(f"goal41-t11-focal-r10|{repeat}".encode()).digest()[:4], "big")
    for repeat in FRESH_REPEATS
}


def original_evidence(refs, focal):
    old_inv = NEUTRAL.Inventory(refs["t11_inventory"])
    original = NEUTRAL.read_proof(refs["t11_owned_paths"])
    owner = {row["index"]: row["physical_path"] for row in original["per_path_attainable_ticks"]}
    anchor_path = old_inv.get(PREFIX + f"batches/batch_{OLD_BATCH:04d}/activity.npz")
    require(sha(anchor_path) == OLD_ACTIVITY_SHA256 and old_inv.info["ref"] == OLD_REF,
            "Original exact t11 anchor changed")
    anchor = arrays(anchor_path)
    anchor_meta, _, _ = old_inv.batch(OLD_BATCH)
    setting = anchor_meta["setting"]
    require(setting["mapping_sha256"] == NEUTRAL.bound.HEAD
            and anchor_meta["decision_readout_policy"] == NEUTRAL.bound.archive.POLICY,
            "Original t11 mapping and readout identity required")
    evidence = {}
    for row in focal:
        index = row["index"]
        physical = owner[index]
        slot, batch = physical["slot"], physical["batch"]
        meta, raw, _ = old_inv.batch(batch)
        require(physical == dict(ref=OLD_REF, version=1, batch=batch, slot=slot, seed=NEUTRAL.SEED)
                and meta["setting"] == setting and float(raw["gain_hz"]) == GAIN
                and all(meta["items"][slot][key] == row[key] for key in
                        ("index", "source_id", "label", "noise_level")),
                "Original focal t11 stimulus, input, or physical owner differs")
        evidence[index] = raw["input_evidence"][slot]
    return old_inv, anchor_path, anchor, anchor_meta, evidence


def verify_archive_members(inv, job, original_inventory):
    """Check all submitted source members and the exact historical graph."""
    bundle = checked(dict(path=job["bundle_path"], sha256=job["bundle_sha256"]))
    prefix = "wang_code/" + job["bundle_sha256"][:16] + "/"
    original_manifest = original_inventory.info
    with ZipFile(bundle) as archive:
        contents = archive.namelist()
        expected = json.loads(archive.read("source_manifest.json"))
        require(len(contents) == len(set(contents))
                and set(contents) == set(expected["files"]) | {"source_manifest.json"}
                and inv.json(prefix + "source_manifest.json") == expected
                and all(expected.get(key) is False for key in ("contains_human_data", "human_outcomes_included",
                                                               "human_response_targets_included", "contains_vision_weights")),
                "Source ZIP and its published manifest disagree")
        for name, digest in expected["files"].items():
            if name.startswith("wheelhouse/"):
                with archive.open(name) as stream:
                    require(hashlib.file_digest(stream, "sha256").hexdigest() == digest,
                            "Original dependency wheel changed")
            else:
                require(sha(inv.get(prefix + name)) == digest, "Published source member changed: " + name)
        names = [r["name"] for r in original_manifest["files"]
                 if r["name"].startswith("wang_code/") and r["name"].endswith("/decision/config.py")]
        old_config, = names
        old_prefix = old_config.removesuffix("decision/config.py")
        graph = {name: sha(original_inventory.get(old_prefix+name)) for name in NEUTRAL.GRAPH}
        require(all(expected["files"][name] == digest for name, digest in graph.items()),
                "Worker graph differs from exact historical t11 graph")
        require(sha(inv.get(prefix+job["baseline_anchor"]["relative_path"])) == OLD_ACTIVITY_SHA256,
                "Submitted and runtime baseline anchor differ")
    return prefix, graph


def independent_batch(inv, folder, batch, seed, job, e, device_folder, *, anchor=False):
    meta = inv.json(folder + "batch.json")
    slots = [slot for slot, item in enumerate(batch["items"]) if item is not None]
    require(all(meta[key] == value for key, value in batch.items())
            and meta["valid_slots"] == slots and meta["padded_slots"] == [slot for slot in range(20) if slot not in slots]
            and meta["native_seed"] == seed and meta["technical_replay"] is anchor
            and meta["circuit_parameters"] == batch["setting"]["circuit"]
            and meta["decision_readout_policy"] == job["decision_readout"] == NEUTRAL.bound.archive.POLICY
            and meta["input_window_ms"] == [50., 1050.] and meta["bin_boundaries_ms"] == BIN_BOUNDARIES
            and meta["model_sha256"] == NEUTRAL.bound.HEAD and meta["raster_slot"] == 0,
            "Saved exact native batch metadata differs")
    require({"activity.npz", "selected_readout.npz"} <= set(meta["artifacts"]),
            "Missing raw spiking or selected readout arrays")
    for name, receipt in meta["artifacts"].items():
        require("/" not in name and "\\" not in name, "Native artifact escaped its own batch")
        inv.bound(folder + name, receipt)
    activity = inv.get(folder + "activity.npz")
    raw = arrays(activity)
    counts, times = raw["pool_counts"], raw["time_ms"]
    require(counts.shape == (20, 3, 30000) and counts.dtype.kind in "iu"
            and np.all((counts >= 0) & (counts <= 240)) and times.shape == (30000,)
            and np.allclose(times, np.arange(30000)*.1, atol=1e-8, rtol=0.)
            and raw["gain_hz"].shape == () and float(raw["gain_hz"]) == GAIN
            and np.array_equal(raw["input_evidence"], e),
            "Full raw exact-physics trajectories or sensory evidence changed")
    verify_rasters(raw, counts, 3)
    receipt = meta["runtime_argument_receipt"]
    rel = receipt["relative_path"]
    require(PREFIX+rel == device_folder+"arguments.json" and sha(inv.get(PREFIX+rel)) == receipt["sha256"],
            "Physical argument receipt hash differs")
    name = PREFIX + rel
    full_argument_list(inv.json(name), VARIABLES, {RATE})
    rates = construct_schedule(e, GAIN, offset_ms=1050.)
    transport = verify_receipt(inv, name, [batch["setting"]["circuit"]]*20, rates)
    require(transport["passed"] and transport["variable_arrays"] == len(VARIABLES),
            "Independent native argument replay failed")
    decoded = classify(raw, job["decision_readout"])
    selected = arrays(inv.get(folder + "selected_readout.npz"))
    require(set(selected) == set(decoded) and all(
        np.array_equal(selected[key], decoded[key], equal_nan=True) for key in decoded
    ), "Saved selected readout differs from independent causal replay")
    return raw, decoded, dict(activity=bind(activity), physical_arguments=bind(inv.get(name)))


def exact_runtime_seed(inv, device_folder, meta, result, seed, pci):
    """Require the generated seed and full physical configuration for the actual executed batch."""
    compiled_name = device_folder+"compiled.json"
    compiled = inv.json(compiled_name)
    generated = device_folder+"generated_main.cu"
    cfg = WangConfig(3, batch_size=20, seed=seed, stim_on_ms=50., stim_off_ms=1050.)
    require(meta["compiled_seed_receipt"] == dict(relative_path=compiled_name.removeprefix(PREFIX),
                                                  sha256=sha(inv.get(compiled_name)))
            and result["compiled_seed"] == compiled and meta["physical_pci"] == result["physical_pci"] == pci
            and compiled["physical_pci"] == pci and compiled["config"] == cfg.to_dict()
            and type(compiled["seed"]) is int and compiled["seed"] == compiled["rng_literal"] == result["seed"] == seed
            and compiled["generated_main"]["file"] == "generated_main.cu"
            and re.fullmatch(r"[0-9a-f]{64}", compiled["binary_sha256"])
            and type(compiled["binary_bytes"]) is int and compiled["binary_bytes"] > 0,
            "Compiled RNG seed, native binary proof or physical device differs")
    main = inv.bound(generated, compiled["generated_main"])
    require(re.findall(SEED_PATTERN, main.read_text(encoding="utf-8")) == [str(seed)],
            "Saved generated source does not set the registered native seed")
    return dict(seed=seed, physical_pci=pci, generated_main=bind(main), compiled=bind(inv.get(compiled_name)),
                worker_observed_binary_sha256=compiled["binary_sha256"])


def cpu_cuda_fixture(inv, prefix, device_folder, job, child):
    ref = job["synaptic_CPU_reference"]
    base = prefix + ref["relative_directory"].rstrip("/") + "/"
    original_path, index_path = base+"report.json", base+"index.json"
    index, original = inv.json(index_path), inv.json(original_path)
    gate_prefix = device_folder+"gpu_validation/"
    gate_path = gate_prefix+"report.json"
    gate = inv.json(gate_path)
    require(sha(inv.get(original_path)) == ref["manifest_sha256"] == index["original_report"]["sha256"]
            and sha(inv.get(index_path)) == OLD_CPU_INDEX_SHA256
            and original["source_hashes"] == index["source_hashes"] == gate["source_hashes"]
            and gate["schema"] == "protected_kinetic_full_neuron_gpu_v30"
            and gate["passed"] is True and gate["full_neurons_per_replica"] == 2000 and gate["batch_size"] == 2
            and gate["runtime_parameter_replacement"] is True
            and gate["CPU_reference_sha256"] == ref["manifest_sha256"]
            and gate["portable_index_sha256"] == OLD_CPU_INDEX_SHA256
            and sha(inv.get(gate_path)) == child["gate_sha256"], "The exact per-device CPU/CUDA reference did not pass")
    task = index["tasks"]["3"]
    fixture = task["fixture"]
    fixture_path = inv.get(base+fixture["relative_path"])
    require(sha(fixture_path) == fixture["sha256"] and set(gate["cases"]) == set(task["cases"]),
            "Original fixture rates or exact case coverage differ")
    rates = arrays(fixture_path)["rates"]
    for name, case in task["cases"].items():
        snap = case["snapshot"]
        expected = inv.get(base+snap["relative_path"])
        require(sha(expected) == snap["sha256"] and gate["cases"][name]["passed"]
                and compare_snapshots(arrays(expected), arrays(inv.get(gate_prefix+name+".npz")))["passed"],
                "Independent full-neuron CPU/CUDA snapshot replay failed: " + name)
        receipt_path = gate_prefix+name+"_arguments.json"
        full_argument_list(inv.json(receipt_path), VARIABLES - {
            "wang_input_background_e.rates", "wang_input_background_i.rates",
        }, {RATE})
        require(verify_receipt(inv, receipt_path, case["parameters"], rates)["passed"],
                "Independent CPU/CUDA fixture argument replay failed")
    return dict(report=bind(inv.get(gate_path)), verified_cases=sorted(task["cases"]))


def official_inputs(preparation, digest, terminal, official):
    prepared = bind(preparation)
    prep = read(checked(prepared))
    manifest_path = checked(prep["jobs_manifest"])
    manifest = read(manifest_path)
    terminal_state, server = read(terminal), read(official)
    job, = manifest["jobs"]
    confirmation, = server["jobs"]
    saved = terminal_state["jobs"][job["job"]]
    fingerprint = prepare_job(job)[2]
    require(prepared["sha256"] == digest and prep["schema"] == "goal41_k3_t11_focal_r10_preparation_v1"
            and prep["status"] == "prepared_offline_not_submitted" and prep["new_native_image_paths"] == 70
            and manifest["run_id"] == terminal_state["run_id"] == preparation.parent.name
            and job["job"] == JOB and job["profile"] == job["account"] == ACCOUNT and job["tasks"] == ["3class"]
            and job["human_data_uploaded"] is False and job["expected_checkpoint_sha256"] == {"3class": NEUTRAL.CHECKPOINT}
            and server["status"] == "verified" and server["jobs_manifest_sha256"] == prep["jobs_manifest"]["sha256"]
            and saved["status"] == "COMPLETE" and saved["ref"] == confirmation["ref"] == job["kernel_slug"]
            and saved["version_number"] == confirmation["version"] == job["expected_version_number"] == 1
            and saved["source_fingerprint"] == confirmation["source_fingerprint"] == fingerprint
            and confirmation["is_private"] is True and confirmation["enable_gpu"] is True
            and confirmation["requested_machine"] == "NvidiaTeslaT4",
            "Official exact complete private pinned native version required")
    work = terminal.parent
    inv = WindowsArtifactInventory(work / "artifact_inventory" / f"{JOB}.json", job, saved, work)
    require(inv.value["backup_complete"] and inv.value["session_status"] == "COMPLETE"
            and not inv.value["listing_stale"] and not inv.unavailable,
            "Every published exact-version artifact must be preserved and rehashed")
    runtime = verify_pinned_worker(job, confirmation, inv)
    return prepared, prep, job, inv, runtime


def bound_registration(registration, digest):
    ref = bind(registration)
    locked = read(checked(ref))
    prior, _, paired, refs, focal = original_scope()
    require(ref["sha256"] == digest and locked["schema"] == SCHEMA
            and locked["status"] == "sealed_before_fresh_native_scoring"
            and locked["sources"] == [bind(path) for path in SOURCE_FILES]
            and locked["capacity"] == prior and locked["paired_replay_registration"] == paired
            and locked["focal_images"] == focal and locked["held_outcomes_allowed"] is False
            and locked["target_values_opened"] is False and locked["fresh_outcomes_opened"] is False,
            "An exact prospective scoring registration is required")
    return ref, refs, focal


def compare_anchors(inv, prefix, job, batch, original, original_meta):
    old_evidence = original["input_evidence"]
    require(len(batch["items"]) == 20 and all(
        item["index"] == old["index"] and item["expected_slot"] == slot and item["repeat"] == 0
        for slot, (item, old) in enumerate(zip(batch["items"], original_meta["items"], strict=True))
    ), "Packed R0 technical anchor identities changed")
    devices, checks, gates, ends = [], [], [], []
    for gpu in (0, 1):
        folder = PREFIX+f"gpu{gpu}_b00/"
        child = inv.json(folder+"result.json")
        meta = inv.json(folder+"replay/batch.json")
        pci = child["physical_pci"]
        require(re.fullmatch(DEVICE_PCI, pci)
                and child["status"] == "complete" and child["gpu"] == gpu and child["index"] == 0
                and child["technical_replay"] is True and child["n"] == 20 and child["phase"] == "baseline_anchor"
                and np.isfinite([child["native_start"], child["native_end"]]).all()
                and child["native_end"] > child["native_start"], "Invalid executed technical anchor")
        seed = exact_runtime_seed(inv, folder, meta, child, NEUTRAL.SEED, pci)
        raw, _, _ = independent_batch(inv, folder+"replay/", batch, NEUTRAL.SEED, job,
                                       old_evidence, folder, anchor=True)
        comparison = native_equal(original, raw)
        spec = job["baseline_anchor"]
        expected = dict(status="verified", anchor_sha256=OLD_ACTIVITY_SHA256, checks=comparison,
                        source_ref=OLD_REF, source_version=1, source_batch=OLD_BATCH,
                        technical_anchor_not_a_scored_new_trial=True)
        require(comparison["passed"] and child["old_anchor"] == expected and spec["sha256"] == OLD_ACTIVITY_SHA256
                and spec["ref"] == OLD_REF and spec["version"] == 1 and spec["batch"] == OLD_BATCH,
                "Raw archive counts, timings, or rasters differ on a physical device")
        devices.append(pci)
        checks.append(expected)
        gates.append(dict(cpu_cuda=cpu_cuda_fixture(inv, prefix, folder, job, child), seed=seed))
        ends.append(child["native_end"])
    approval = inv.json(PREFIX+"parallel_replay_approved.json")
    require(len(set(devices)) == 2 and approval == dict(status="verified", physical_devices=devices, checks=checks,
                replay_paths_not_counted_as_extra_repetitions=True, actual_input_batch=0),
            "Independent two-device exact archived anchor approval differs")
    for name in ("batch.json", "activity.npz", "selected_readout.npz"):
        require(sha(inv.get(PREFIX+"batches/batch_0000/"+name)) == sha(inv.get(PREFIX+"gpu0_b00/replay/"+name)),
                "The canonical technical anchor differs from the exact approved GPU0 replay")
    return devices, max(ends), dict(cases=gates, archived_raw_checks=checks, paths_counted_as_new=0)


def collect(preparation, preparation_sha256, terminal, official, registration, registration_sha256, output):
    output = new_output(output)
    started, wall = process_time(), perf_counter()
    registration_ref, refs, focal = bound_registration(registration, registration_sha256)
    prep_ref, prep, job, inv, runtime = official_inputs(preparation, preparation_sha256, terminal, official)
    original_inv, anchor_path, anchor, anchor_meta, evidence = original_evidence(refs, focal)
    prefix, graph = verify_archive_members(inv, job, original_inv)
    plan = job["native_plan"]
    items = {row["index"]: row for row in focal}
    offline_plan = read(checked(prep["registration"]))
    cold = read(checked(prep["cold_source_preflight"]))
    require(cold["registration"] == prep["registration"] and cold["jobs_manifest"] == prep["jobs_manifest"]
            and cold["status"] == "verified_offline_before_submission" and cold["exact_original_schedules"] is True
            and cold["source_target_rows_included"] is False and cold["new_native_image_paths"] == 70
            and offline_plan["schema"] == "goal41_K3_t11_focal_repeat_registration_v1"
            and offline_plan["status"] == "registered_before_fresh_native_paths"
            and offline_plan["fresh_seeds"] == {str(k): seed for k, seed in EXPECTED_SEEDS.items()}
            and offline_plan["technical_anchor_is_not_scientific"] is True
            and offline_plan["raw_human_uploaded"] is False and offline_plan["targets_opened"] is False
            and offline_plan["held_outcomes_allowed"] is False
            and offline_plan["old_anchor"] == job["baseline_anchor"] and offline_plan["fixed_setting"] == anchor_meta["setting"],
            "Offline scientific and exact technical path registration differs")
    registered = {(row["index"], row["repeat"]): row for row in offline_plan["fresh_paths"]}
    old_slots = {row["index"]: {r["slot"] for r in row["archived_native"]} for row in offline_plan["stimuli"]}
    require(len(registered) == len(offline_plan["fresh_paths"]) == 70
            and set(registered) == {(i, repeat) for i in items for repeat in FRESH_REPEATS}
            and len(old_slots) == len(offline_plan["stimuli"]) == 10
            and set(old_slots) == set(items) and all(len(s) == 3 for s in old_slots.values()),
            "Offline archived and fresh stream counts differ")
    result, report = inv.json(PREFIX+"result.json"), inv.json(PREFIX+"report.json")
    dispatch = {"0": [1, 3, 5, 7], "1": [2, 4, 6]}
    require(runtime is not None and plan == inv.json(PREFIX+"native_plan.json")
            and plan["schema"] == "human_pilot_native_plan_v1" and plan["stage"] == result["stage"] == STAGE
            and plan["neural_seed"] == job["native_seed"] == NEUTRAL.SEED
            and plan["coverage"]["image_indices"] == sorted(items)
            and plan["coverage"]["native_data_paths"] == result["trial_count"] == 70
            and result["native_plan_sha256"] == plan["plan_sha256"] and result["planned_batches"] == 8
            and result["schema"] == "human_pilot_native_result_v1"
            and report["schema"] == "goal41_K3_t11_focal_r10_gpu_report_v1"
            and result["status"] == report["status"] == "complete" and report["result"] == result
            and report["required_fresh_seed_count"] == 7 and report["technical_anchor_not_counted"] is True
            and report["full_neurons_per_replica"] == result["full_neurons_per_replica"] == 2000
            and result["human_rows_used"] is False and plan["raw_human_records_included"] is False
            and all(report[name] is False for name in
                    ("recurrent_fitting", "human_fitting", "human_data_uploaded", "snn_training", "cpu_fallback"))
            and report["job"] == {key: value for key, value in job.items() if key != "notebook_sha256"}
            and report["config"] == WangConfig(3, batch_size=20, seed=NEUTRAL.SEED, stim_on_ms=50.,
                                                stim_off_ms=1050.).to_dict()
            and len(plan["batches"]) == 8
            and [b["index"] for b in plan["batches"]] == [r["index"] for r in result["batches"]] == list(range(8))
            and inv.json(PREFIX+"parallel_dispatch.json") == dict(batches_by_gpu=dispatch, replay_batch_index=0,
                replay_owner=0, native_plan_sha256=plan["plan_sha256"]),
            "Complete exact focal native plan, version, report and execution required")
    for name, receipt in report["artifacts"].items():
        inv.bound(PREFIX+name, receipt)
    require(result["batches"][0] == inv.json(PREFIX+"gpu0_b00/result.json"), "Canonical R0 execution differs")
    first = plan["batches"][0]
    require(first["phase"] == "baseline_anchor" and first["technical_replay"] is True
            and first["native_seed"] == NEUTRAL.SEED and first["setting"] == anchor_meta["setting"],
            "The registered baseline changed its exact t11 identity")
    devices, anchor_end, anchors = compare_anchors(inv, prefix, job, first, anchor, anchor_meta)
    source = job["evidence_capsule"]
    inputs_path = prefix + source["relative_directory"].rstrip("/") + "/"
    inputs = inv.json(inputs_path + "manifest.json")
    require(sha(inv.get(inputs_path+"manifest.json")) == source["manifest_sha256"]
            and inputs["schema"] == "goal41_K3_t11_focal_inputs_v1"
            and inputs["file"] == "evidence.npz" and inputs["plan_sha256"] == plan["plan_sha256"]
            and inputs["checkpoint_sha256"] == NEUTRAL.CHECKPOINT and inputs["mapping_sha256"] == NEUTRAL.bound.HEAD
            and inputs["gain_hz"] == GAIN and sha(inv.get(inputs_path+inputs["file"])) == inputs["sha256"],
            "The bound sensory bundle must match exact protected input provenance")
    sensory = arrays(inv.get(inputs_path+inputs["file"]))
    require(set(sensory) == {"input_evidence"} and sensory["input_evidence"].shape == (8, 20, 30, 3)
            and sensory["input_evidence"].dtype == np.float64
            and np.array_equal(sensory["input_evidence"][0], anchor["input_evidence"]),
            "Unexpected raw human artifact or malformed sensory arrays")
    rows, builds = [], []
    used_slots = {index: old_slots[index].copy() for index in items}
    for batch, child in zip(plan["batches"][1:], result["batches"][1:], strict=True):
        b, gpu, phase = child["index"], child["gpu"], child["phase"]
        repeat = b+2
        seed = EXPECTED_SEEDS[repeat]
        folder = PREFIX+f"gpu{gpu}_b{b:02d}/"
        target = PREFIX+f"batches/batch_{b:04d}/"
        require(gpu in (0, 1) and b in dispatch[str(gpu)] and child == inv.json(folder+"result.json")
                and phase == batch["phase"] == PHASE and child["status"] == "complete"
                and child["technical_replay"] is batch["technical_replay"] is False
                and child["seed"] == batch["native_seed"] == seed
                and batch["setting"] == first["setting"] and child["n"] == 10
                and len(batch["items"]) == 20 and np.isfinite([child["native_start"], child["native_end"]]).all()
                and anchor_end <= child["native_start"] < child["native_end"],
                "A registered scientific batch did not execute after both exact technical anchors")
        expected, seen = np.zeros((20, 30, 3)), set()
        for slot, item in enumerate(batch["items"]):
            if item is None:
                continue
            index = item["index"]
            require(index in items and index not in seen and slot not in used_slots[index]
                    and item == dict(index=index, repeat=repeat, expected_slot=slot, split="test_noisy")
                    and registered[index, repeat] == dict(index=index, repeat=repeat, slot=slot, seed=seed, batch=b),
                    "Native scientific repeat input, membership or rotated slot differs")
            seen.add(index)
            used_slots[index].add(slot)
            expected[slot] = evidence[index]
        require(seen == set(items) and np.array_equal(expected, sensory["input_evidence"][b]),
                "Scientific batch must use all exact archived sensory programs with padding silent")
        seed_proof = exact_runtime_seed(inv, folder, inv.json(target+"batch.json"), child, seed, devices[gpu])
        _, decoded, physical = independent_batch(inv, target, batch, seed, job, expected, folder)
        for slot, item in enumerate(batch["items"]):
            if item is None:
                continue
            rows.append(dict(items[item["index"]], repeat=repeat, response=endpoint(decoded, slot),
                             physical=dict(ref=job["kernel_slug"], version=1, batch=b, slot=slot, seed=seed)))
        builds.append(dict(batch=b, **seed_proof, **physical))
    _, observed_seeds = verified_grid(rows, focal)
    require(len(rows) == 70 and observed_seeds == list(EXPECTED_SEEDS.values())
            and len({row["worker_observed_binary_sha256"] for row in builds}) == 7,
            "Every distinct fresh physical seed must produce its own compiled native stream")
    return save_new(output, dict(
        schema=BANK_SCHEMA, status="verified_exact_t11_focal_repeat_native_bank", registration=registration_ref,
        preparation=prep_ref, terminal=bind(terminal), official=bind(official), collector_source=bind(__file__),
        inventory=bind(inv.path), verified_artifact_count=len(inv.verified), graph_sha256=graph, runtime=runtime,
        ref=job["kernel_slug"], version=1, checkpoint_sha256=NEUTRAL.CHECKPOINT, mapping_sha256=NEUTRAL.bound.HEAD,
        devices=devices, archived_anchor=bind(anchor_path), technical_anchors=anchors, fresh_builds=builds,
        science_paths=70, technical_paths_counted=0, rows=rows, human_outcomes_read=False, held_outcomes_read=False,
        model_promoted=False, human_fit_accepted=False, full_task_R10=False, goal_complete=False,
        process_seconds=process_time()-started, wall_seconds=perf_counter()-wall, recorded_at=now(),
    ))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("preparation", "terminal", "official", "registration", "output"):
        parser.add_argument("--"+name, required=True, type=Path)
    for name in ("preparation-sha256", "registration-sha256"):
        parser.add_argument("--"+name, required=True)
    args = parser.parse_args()
    print(collect(**vars(args)))
