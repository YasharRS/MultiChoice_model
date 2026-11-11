"""Independently verify the complete K3 protected t11 pool-common pilot."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from behavioral.research.case_locked_readout import apply_policy
from behavioral.research.case_parallel_gpu import validate_counts
from behavioral.research.dual_gpu import native_equal
from behavioral.research.goal38_k3_pool_common_pilot_input import (
    BACKEND, DATA_PHASE, GAIN_HZ, REPLAY_PHASE, RHO, FrozenBatches, dispatch, require,
)
from decision.config import WangConfig
from decision.goal38_pool_common_sensory import FORCE_EVENT, PRIVATE, mode_table
from decision.inputs import RateSchedule
from decision.readout import causal_rates
from tools.build_goal38_k3_pool_common_pilot import ROOT, SCHEMA, WORK, checked
from tools.collect_connected_wang_results import verify_rasters
from tools.collect_goal37_temporal_contrast import cpu_cuda_gate
from tools.collect_goal38_paired_recurrence import arrays
from tools.compare_goal38_sensory_reporting import save_new
from tools.kaggle_parallel_vision import now, prepare_job
from tools.protected_kinetic_api import bind, read, sha
from tools.review_goal38_paired_recurrence_runtime import source_files
from tools.review_synaptic_precision_readback import verify_receipt
from tools.verify_private_gpu_submission import verify_pinned_worker
from tools.windows_artifact_inventory import WindowsArtifactInventory


PREFIX = "human_outputs/"
CPU_PREFIX = "validation_evidence/protected_kinetics/"
RATE = "wang_stimulus_rates.values"
MODE = "wang_pool_common_modes.values"
LOCAL_REPLAY = (
    "behavioral/research/goal38_k3_pool_common_pilot_input.py",
    "behavioral/research/case_locked_readout.py", "behavioral/research/dual_gpu.py",
    "bridge/schedule.py", "decision/config.py", "decision/inputs.py",
    "decision/goal38_pool_common_sensory.py", "decision/readout.py", "decision/validation.py",
)
BG = frozenset({"wang_input_background_e.rates", "wang_input_background_i.rates"})
VARIABLES = BG | {
    "wang_e.fit_wp", "wang_e.fit_wm", "wang_e.fit_tau_nmda", "wang_e.fit_inhibition", "wang_i.fit_inhibition",
    "wang_e.tau", "wang_i.tau", "wang_e.fit_nmda_conductance", "wang_i.fit_nmda_conductance",
    "wang_e.fit_tau_ampa", "wang_i.fit_tau_ampa", "wang_e.fit_tau_gaba", "wang_i.fit_tau_gaba",
    "wang_e.fit_sensory_jump", "wang_i.fit_sensory_jump",
}


class RateOnlyReceipt:
    """Pass the rate and physical argument subset to the unchanged verifier."""

    def __init__(self, inventory, name, record):
        self.inventory = inventory
        self.name = name
        self.record = record

    def json(self, name):
        return self.record if name == self.name else self.inventory.json(name)

    def get(self, name):
        return self.inventory.get(name)


def full_argument_list(receipt, variables, timed):
    args, checks = receipt["arrays"], receipt["parameter_readback"]
    expected = {(name, "VariableView") for name in variables} | {(name, "TimedArray") for name in timed}
    require(len(args) == len(expected) and {(row["variable"], row["kind"]) for row in args} == expected
            and len(checks) == len(variables) and {row["variable"] for row in checks} == variables
            and all(row["passed"] is True for row in checks) and receipt["argument_order_preserved"] is True,
            "Missing, duplicate or invalid runtime parameter/TimedArray arguments")


def verify_pool_transport(inventory, path, physical, schedule, config, rho):
    receipt = inventory.json(path)
    full_argument_list(receipt, VARIABLES, {RATE, MODE})
    rates = RateSchedule(schedule, dt_ms=config.dt_ms)
    packed = rates.packed(config)
    modes = mode_table(config, rates, rho)
    timetables = {RATE: packed, MODE: modes}
    proofs = {}
    for row in receipt["arrays"]:
        if row["kind"] != "TimedArray":
            continue
        value = timetables[row["variable"]]
        data = value.tobytes(order="C")
        digest = sha256(data).hexdigest()
        require(row["shape"] == list(value.shape) and row["dtype"] == "float64"
                and row["bytes"] == len(data) and row["sha256"] == digest
                and row["exact_official_serialized_bytes"] is True, "Serialized rate or mode array changed")
        proofs[row["variable"]] = dict(sha256=digest, shape=list(value.shape), dtype="float64")
    cells = modes.reshape(len(modes), config.batch_size, config.n_choices + 1)
    require(not np.any((modes == FORCE_EVENT) & (packed == 0.))
            and not np.any(cells[:, :, -1] != PRIVATE)
            and not np.any(cells[:500] != PRIVATE) and not np.any(cells[10500:] != PRIVATE)
            and (rho != 0. or not np.any(modes != PRIVATE)), "Mode program violates input clock or silence")
    filtered = dict(receipt, arrays=[row for row in receipt["arrays"] if row["variable"] != MODE])
    verified = verify_receipt(RateOnlyReceipt(inventory, path, filtered), path, [physical]*config.batch_size, schedule)
    require(verified["passed"] and verified["variable_arrays"] == len(VARIABLES),
            "Independent runtime parameter replay failed")
    return dict(rho=rho, conditional_shared_pool_volleys=(cells == FORCE_EVENT).sum(axis=0).tolist(),
                scheduled_pool_switches=(cells != PRIVATE).sum(axis=0).tolist(), timed_arrays=proofs,
                exact_runtime_parameter_readback=True, events_are_mode_program_counts_not_neural_spikes=True)


def verify_batch(inv, folder, capsule, batch, cfg, job):
    meta = inv.json(folder + "batch.json")
    evidence, gain, slots, physical, schedule, audit = capsule.batch_input(batch, cfg)
    require(all(meta[key] == value for key, value in batch.items())
            and meta["valid_slots"] == slots and meta["padded_slots"] == [i for i in range(20) if i not in slots]
            and meta["native_seed"] == cfg.seed and meta["circuit_parameters"] == physical.to_dict()
            and meta["evidence_capsule_sha256"] == job["evidence_capsule"]["manifest_sha256"]
            and meta["paired_input_sha256"] == audit["paired_input_sha256"]
            and meta["model_sha256"] == batch["setting"]["mapping_sha256"]
            and meta["input_window_ms"] == [50., 1050.] and meta["raster_slot"] == 0
            and meta["bin_boundaries_ms"] == (np.rint(np.linspace(50., 1050., 31)/.1)*.1).tolist()
            and meta["technical_replay"] is (batch["phase"] == REPLAY_PHASE), "Native batch metadata differs")
    require(set(meta["artifacts"]) == {"activity.npz"}, "Unexpected native activity inventory")
    path = inv.bound(folder + "activity.npz", meta["artifacts"]["activity.npz"])
    receipt = meta["runtime_argument_receipt"]
    receipt_path = PREFIX + receipt["relative_path"]
    require(receipt["relative_path"].startswith("argument_receipts/") and sha(inv.get(receipt_path)) == receipt["sha256"],
            "Exact native argument receipt changed")
    rho = RHO if batch["phase"] == DATA_PHASE else 0.
    proof = verify_pool_transport(inv, receipt_path, physical.to_dict(), schedule, cfg, rho)
    require(meta["pool_common_mode_transport"] == proof, "Recorded mode proof differs from independent replay")
    raw = arrays(path)
    validate_counts(raw, 3)
    verify_rasters(raw, raw["pool_counts"], 3)
    require(raw["gain_hz"].shape == () and np.array_equal(raw["input_evidence"], evidence)
            and float(raw["gain_hz"]) == gain == GAIN_HZ,
            "Native sensory inputs differ from the frozen programs")
    return raw, slots, path


def archived_index(source):
    # Verify original byte-bound fixture sources in their own cold process.
    # A Windows checkout can have CRLF while the actual archive is LF.
    runner = """
import json
from pathlib import Path
import sys
source = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(source))
from decision import protected_kinetic_validation as validator
assert Path(validator.__file__).resolve().is_relative_to(source)
index, task = validator.load_index(source / 'validation_evidence/protected_kinetics', 3)
print(json.dumps(dict(index=index, task=task)))
"""
    call = subprocess.run([sys.executable, "-I", "-B", "-X", "utf8", "-c", runner, str(source)],
                          capture_output=True, text=True, encoding="utf-8", timeout=90, cwd=source)
    require(call.returncode == 0, "Exact archived CPU fixture could not be independently reopened: " + call.stderr[-1200:])
    proof = json.loads(call.stdout)
    return proof["index"], proof["task"]


def check_replays(inv, job, cfg, capsule, source_prefix, source, execution, merged):
    plan = job["native_plan"]
    anchor_batch = plan["batches"][0]
    archive_file = inv.get(source_prefix + job["baseline_anchor"]["relative_path"])
    require(sha(archive_file) == job["baseline_anchor"]["sha256"], "Original full native anchor archive changed")
    original = arrays(archive_file)
    root = PREFIX + "parallel_workers/"
    serial, _, _ = verify_batch(inv, root + "gpu0/replay_serial/", capsule, anchor_batch, cfg, job)
    saved_serial = inv.json(root + "gpu0/replay_serial.json")
    require(native_equal(original, serial)["passed"], "Serial rho=0 anchor differs from the actual archived t11 trajectory")
    producer_anchor = inv.json(root + "gpu0/baseline_anchor_verification.json")
    require(producer_anchor["status"] == "verified" and producer_anchor["checks"] == native_equal(original, serial)
            and producer_anchor["anchor_sha256"] == job["baseline_anchor"]["sha256"]
            and producer_anchor["source_ref"] == job["baseline_anchor"]["ref"]
            and producer_anchor["source_version"] == 1
            and producer_anchor["source_batch"] == job["baseline_anchor"]["batch"],
            "Producer's serial anchor proof differs")
    fixture = source / CPU_PREFIX
    reference_index, reference = archived_index(source)
    fixture_index_sha = sha(fixture/"index.json")
    require(reference_index["original_report"]["sha256"] == job["synaptic_CPU_reference"]["manifest_sha256"],
            "Protected CPU fixture differs from registered K3 source")
    reference_job = dict(job, CPU_portable_index_sha256=fixture_index_sha)
    anchor_checks, intervals, devices, gates = {}, [], [], []
    for gpu, worker in enumerate(execution["workers"]):
        folder = root + f"gpu{gpu}/"
        compiled = inv.json(folder + "compiled.json")
        payload = inv.json(PREFIX + f"parallel_payload{gpu}.json")
        expected_gate = "gpu_validation" if gpu == 0 else f"parallel_workers/gpu{gpu}/gpu_validation"
        require(worker == inv.json(folder + "result.json") and worker["status"] == "complete" and worker["gpu"] == gpu
                and worker["gate_path"] == expected_gate and worker["config"] == compiled["config"] == cfg.to_dict()
                and payload["gpu"] == gpu and payload["job"] == embedded_job(job)
                and compiled["visible_devices"] == str(gpu) and compiled["physical_pci"] == worker["physical_pci"]
                and compiled["compile_check"]["passed"] is True
                and compiled["compile_check"]["nvcc_cxx17_switches"] == 2
                and compiled["compile_check"]["cxx11_switches"] == 0, "Two independently verified C++17 device builds required")
        gate = cpu_cuda_gate(inv, reference_job, worker, compiled, (fixture, reference_index, reference, None))
        for case in reference["cases"]:
            full_argument_list(inv.json(PREFIX+expected_gate+"/"+case+"_arguments.json"), VARIABLES - BG, {RATE})
        raw, _, _ = verify_batch(inv, folder + "replay_parallel/", capsule, anchor_batch, cfg, job)
        checks = native_equal(serial, raw)
        require(checks["passed"] and native_equal(original, raw)["passed"], "Concurrent rho=0 anchor differs")
        interval = inv.json(folder + "replay_parallel.json")
        require(interval["index"] == saved_serial["index"] == 0 and interval["phase"] == saved_serial["phase"] == REPLAY_PHASE
                and interval["n"] == saved_serial["n"] == 20
                and saved_serial["native_end"] <= interval["native_start"] < interval["native_end"],
                "Original serial/concurrent ordering or technical coverage differs")
        anchor_checks[str(gpu)] = checks
        intervals.append(interval)
        devices.append(worker["physical_pci"])
        gates.append(dict(gpu=gpu, gate=worker["gate_path"], gate_sha256=worker["gate_sha256"], cases=len(gate["cases"])))
    approval_name = PREFIX + "parallel_replay_approved.json"
    approval = inv.json(approval_name)
    overlap = min(row["native_end"] for row in intervals) - max(row["native_start"] for row in intervals)
    complete_at = max(row["native_end"] for row in intervals)
    require(sha(inv.get(approval_name)) == execution["replay_proof_sha256"] and approval["status"] == "verified"
            and approval["checks"] == anchor_checks and approval["physical_devices"] == devices
            and len(set(devices)) == 2 and overlap > 0 and approval["actual_input_batch"] == 0
            and approval["replay_paths_not_counted_as_extra_repetitions"] is True
            and merged[0]["replay_reused"] is True and merged[0]["phase"] == REPLAY_PHASE
            and all(row["native_start"] >= complete_at for row in merged[1:]),
            "Native scientific image execution precedes independent overlapping anchor approval")
    copied, _, _ = verify_batch(inv, PREFIX + "batches/batch_0000/", capsule, anchor_batch, cfg, job)
    require(native_equal(original, copied)["passed"], "Stored technical anchor differs")
    return dict(physical_devices=devices, actual_overlap_seconds=overlap, cpu_cuda_gates=gates,
                exact_full_anchor_replays=3, actual_extra_replay_paths_used_as_data=0)


def embedded_job(job):
    return {name: value for name, value in job.items() if name != "notebook_sha256"}


def classify(raw, policy):
    rates = causal_rates(raw["pool_counts"], dt_ms=.1, pool_size=240, window_ms=50.)
    return apply_policy(rates, raw["time_ms"], policy, window_ms=1000.)


def endpoint(decoded, slot):
    def finite(field, scale=1.):
        value = float(decoded[field][slot])
        return value/scale if np.isfinite(value) else None
    return dict(choice=int(decoded["choice"][slot]), tie=bool(decoded["tie"][slot]),
                timeout=bool(decoded["timeout"][slot]), L_s=finite("neural_latency_ms", 1000.),
                gap_hz=finite("confidence_rate_gap_hz"))


def collect_shard(job, saved, submitted, work, registration, local_paths):
    plan = job["native_plan"]
    require(saved["status"] == "COMPLETE" and saved["ref"] == submitted["ref"] == job["kernel_slug"]
            and saved["version_number"] == submitted["version"] == 1 and submitted["is_private"] is True
            and submitted["enable_gpu"] is True and submitted["requested_machine"] == "NvidiaTeslaT4"
            and saved["source_fingerprint"] == submitted["source_fingerprint"] == prepare_job(job)[2],
            "Only the exact complete private pinned K3 v1 may be collected")
    inventory_path = work/"artifact_inventory"/(job["job"]+".json")
    inv = WindowsArtifactInventory(inventory_path, job, saved, work)
    require(inv.value["backup_complete"] and inv.value["session_status"] == "COMPLETE"
            and not inv.value["listing_stale"] and not inv.unavailable, "Incomplete terminal artifact preservation")
    runtime = verify_pinned_worker(job, submitted, inv)
    source_prefix = source_files(inv, job)
    policy = registration["readout"]
    require(policy["causal_window_ms"] == 50.
            and job["decision_readout"] == {"rule": policy["method"], **{
                key: policy[key] for key in ("threshold_hz", "margin_hz", "dwell_ms", "gate_fraction")
            }}, "Protected locked readout changed")
    report = inv.json(PREFIX+"report.json")
    result = inv.json(PREFIX+"result.json")
    execution = inv.json(PREFIX+"parallel_execution.json")
    cfg = WangConfig(3, batch_size=20, seed=job["native_seed"], stim_on_ms=50., stim_off_ms=1050.)
    require(report["schema"] == "goal38_K3_t11_pool_common_gpu_report_v1"
            and report["status"] == result["status"] == execution["status"] == "complete"
            and report["job"] == inv.json("remote_job_manifest.json") == embedded_job(job)
            and report["config"] == cfg.to_dict() == registration["runtime_config"]
            and report["result"] == result and report["pool_common_rho"] == registration["rho"] == RHO
            and result["native_plan_sha256"] == plan["plan_sha256"]
            and inv.json(PREFIX+"native_plan.json") == plan
            and execution["schema"] == BACKEND and len(execution["workers"]) == 2
            and execution["actual_extra_replay_paths_used_as_data"] == 0
            and execution["dispatch"] == inv.json(PREFIX+"parallel_dispatch.json") == dispatch(plan),
            "Exact frozen plan, configuration, treatment and successful native report required")
    merged = sorted((dict(row, gpu=gpu) for gpu, worker in enumerate(execution["workers"])
                     for row in worker["batches"]), key=lambda row: row["index"])
    require(merged == result["batches"] and result["trial_count"] == plan["coverage"]["native_data_paths"] == 150
            and len(merged) == len(plan["batches"]) == result["planned_batches"] == 14
            and [row["index"] for row in merged] == list(range(14))
            and all(row["phase"] == batch["phase"] and row["n"] == sum(item is not None for item in batch["items"])
                    and row["index"] in execution["dispatch"]["batches_by_gpu"][str(row["gpu"])]
                    for row, batch in zip(merged, plan["batches"], strict=True)),
            "Unique complete data batches and physical worker assignments required")
    shard = registration["shards"][str(plan["repeat"])]
    require(shard["anchor"] == job["baseline_anchor"] and read(checked(shard["plan"])) == plan
            and sha(inv.get(source_prefix+job["baseline_anchor"]["relative_path"])) == shard["anchor_file"]["sha256"],
            "Portable plan or original full t11 anchor changed")
    capsule = FrozenBatches(checked(shard["input_manifest"]).parent, job)
    with TemporaryDirectory(dir=WORK, prefix="g38pc-verify-") as scratch:
        with ZipFile(checked(dict(path=job["bundle_path"], sha256=job["bundle_sha256"]))) as archive:
            for name in LOCAL_REPLAY:
                local = (ROOT/name).read_bytes().replace(b"\r\n", b"\n")
                published = archive.read(name).replace(b"\r\n", b"\n")
                require(local == published, "Local independent replay implementation changed: " + name)
            members = [name for name in archive.namelist() if name.startswith((CPU_PREFIX, "decision/"))]
            require(all(".." not in Path(name).parts and "\\" not in name for name in members),
                    "Unsafe CPU fixture archive path")
            archive.extractall(scratch, members=members)
        hardware = check_replays(inv, job, cfg, capsule, source_prefix, Path(scratch), execution, merged)
    output = []
    archived = defaultdict(list)
    for batch in plan["batches"][1:]:
        raw, slots, activity = verify_batch(inv, PREFIX+f"batches/batch_{batch['index']:04d}/", capsule, batch, cfg, job)
        decoded = classify(raw, job["decision_readout"])
        for slot in slots:
            item = batch["items"][slot]
            key = (item["index"], item["repeat"])
            original = local_paths[key]
            require(original["new_batch"] == batch["index"] and original["slot"] == slot
                    and original["old"]["slot"] == slot and original["old"]["version"] == 1
                    and original["old"]["seed"] == cfg.seed, "An archived stimulus/slot pairing changed")
            past = original["old"]
            row = dict(original, activity=bind(activity), candidate=endpoint(decoded, slot),
                       physical=dict(ref=job["kernel_slug"], version=1, batch=batch["index"], slot=slot, seed=cfg.seed))
            archive_key = f"{past['ref']}/1/human_outputs/batches/batch_{past['batch']:04d}/activity.npz"
            archived[archive_key].append((row, raw["input_evidence"][slot].copy()))
            output.append(row)
    rehearsal = read(checked(registration["rehearsal"]))
    for key, members in archived.items():
        source = checked(rehearsal["archive"][key])
        original_metadata = read(checked(rehearsal["archive"][key.removesuffix("activity.npz")+"batch.json"]))
        raw = arrays(source)
        validate_counts(raw, 3)
        verify_rasters(raw, raw["pool_counts"], 3)
        decoded = classify(raw, job["decision_readout"])
        for row, evidence in members:
            slot = row["slot"]
            original_item = original_metadata["items"][slot]
            require(raw["gain_hz"].shape == () and float(raw["gain_hz"]) == GAIN_HZ
                    and np.array_equal(raw["input_evidence"][slot], evidence)
                    and original_metadata["index"] == row["old"]["batch"]
                    and original_metadata["native_seed"] == row["old"]["seed"]
                    and original_metadata["input_window_ms"] == [50., 1050.]
                    and original_metadata["setting"] == plan["batches"][row["new_batch"]]["setting"]
                    and all(original_item[name] == row[name]
                            for name in ("index", "repeat", "label", "noise_level", "source_id")),
                    "Actual protected original stimulus, input or timing differs")
            row.update(original_activity=bind(source), reference=endpoint(decoded, slot))
    require(len(output) == len({(row["index"], row["repeat"]) for row in output}) == 150,
            "Expected exactly 150 physically matched original image paths per shard")
    return output, dict(ref=job["kernel_slug"], version=1, paths=len(output), inventory=bind(inventory_path),
                        runtime=runtime, hardware=hardware)


def collect(jobs_path, work, output):
    jobs_path, work, output = (Path(p).resolve() for p in (jobs_path, work, output))
    require(not output.exists(), "Never overwrite a completed or partial review")
    prep_path = work/"preparation.json"
    preparation, jobs = read(prep_path), read(jobs_path)
    terminal_path = work/"terminal_deployment_01.json"
    server_path = work/"server_submission_validation_01.json"
    terminal, official = read(terminal_path), read(server_path)
    gate_path = work/"pilot_dispatch_gate_01.json"
    gate = read(gate_path)
    require(preparation["schema"] == SCHEMA and preparation["jobs_manifest"] == gate["jobs_manifest"] == bind(jobs_path)
            and jobs["run_id"] == preparation["run_id"] == terminal["run_id"]
            and len(jobs["jobs"]) == len(official["jobs"]) == 3
            and {job["native_plan"]["repeat"] for job in jobs["jobs"]} == {0, 1, 2}
            and official["status"] == "verified" and official["jobs_manifest_sha256"] == sha(jobs_path),
            "Preserved three-shard official K3 dispatch required")
    require(gate["task"] == "3class" and read(checked(gate["proof"]))["status"] == "verified_fixture_transport",
            "Technical fixture proof must be exact and independently verified")
    registration = read(checked(preparation["input_registration"]))
    local = read(checked(registration["local_bindings"]))["paths"]
    local_paths = {(row["index"], row["repeat"]): row for row in local}
    require(len(local) == len(local_paths) == 450 and registration["human_outcomes_opened"] is False
            and registration["raw_human_records_included"] is False, "Local physical pairing manifest differs")
    submissions = {item["ref"]: item for item in official["jobs"]}
    all_pairs, proofs = [], []
    for job in jobs["jobs"]:
        saved, submitted = terminal["jobs"][job["job"]], submissions[job["kernel_slug"]]
        rows, proof = collect_shard(job, saved, submitted, work, registration, local_paths)
        all_pairs.extend(rows)
        proofs.append(proof)
    require(len(all_pairs) == 450 and {(row["index"], row["repeat"]) for row in all_pairs} == set(local_paths),
            "450 exact nonduplicate matched original/treated paths required")
    output.mkdir(parents=True)
    pairs = output/"pairs.jsonl"
    with pairs.open("x", encoding="utf-8") as stream:
        for row in sorted(all_pairs, key=lambda r: (r["repeat"], r["index"])):
            stream.write(json.dumps(row, allow_nan=False)+"\n")
    return save_new(output/"comparison.json", dict(schema="verified_goal38_K3_t11_pool_common_R3_v1",
        status="verified", source=bind(__file__), preparation=bind(prep_path), gate=bind(gate_path),
        terminal=bind(terminal_path), server=bind(server_path), pairs=bind(pairs), jobs=proofs,
        complete_original_pairs=450, actual_technical_anchor_data_paths=0, human_outcomes_used=False,
        human_fit_accepted=False, goal_complete=False, recorded_at=now()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("jobs", "work", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    print(collect(args.jobs, args.work, args.output), flush=True)
