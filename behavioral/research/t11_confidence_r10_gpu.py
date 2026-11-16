"""Extend the frozen t11 circuit over all noisy stimuli with real native repeats."""

from dataclasses import fields
from hashlib import sha256
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory, gettempdir
from time import monotonic, sleep
import traceback

import numpy as np

from behavioral.pilot.common import read, sha, write
from behavioral.pilot.gpu import validate_plan
from behavioral.research.case_parallel_gpu import save_batch
from behavioral.research.dual_gpu import wait_file
from behavioral.research.goal41_k3_t11_focal_r10_gpu import (
    CHECKPOINT, GAIN, MAPPING, OLD_SEED, POLICY, SEEDS as FOCAL_SEEDS, TASK,
    config, require, seed_proof,
)
from behavioral.research.joint_intrinsic_image_gpu import (
    physical_device, validate_counts, verify_old_anchor, worker_environment,
)
from bridge.runner import progress
from bridge.schedule import construct_schedule
from decision.synaptic_precision import SynapticCircuit


STAGE = "t11_confidence_r10"
BACKEND = "two_gpu_t11_confidence_r10_native_v1"
DATA_PHASE = "t11_confidence_r10_repeat"
REPLAY_PHASE = "baseline_anchor"
SCHEMA = "t11_confidence_r10_inputs_v1"
CODE_ROOT = Path(__file__).resolve().parents[2]
ANCHOR_SHA = "d9da3c7bde398c9e4e1e7d441324a3430158d2d1df0502addbe4f6bf2bf39914"
SEEDS = {repeat: int.from_bytes(sha256(f"t11-confidence-r10|{repeat}".encode()).digest()[:4], "big")
         for repeat in range(1, 10)}
N_IMAGES = 540
N_SLOTS = 20
N_REPEATS = 3
BATCHES_PER_REPEAT = N_IMAGES // N_SLOTS
N_BATCHES = 1 + N_REPEATS * BATCHES_PER_REPEAT
T11_CIRCUIT = SynapticCircuit(
    w_plus=1.6, inhibition_scale=1.0, tau_nmda_ms=100.64713821411132,
    background_scale=.9996754301786422, selective_recurrence_scale=1.0,
    excitatory_tau_ms=19.486701097488403, nmda_conductance_scale=.9953058230876922,
    inhibitory_tau_ms=10.026269855499267, ampa_decay_ms=2.0,
    gaba_decay_ms=4.886333732604981, sensory_event_scale=1.0,
)


def validate_job(job):
    plan = job["native_plan"]
    validate_plan(plan)
    require(job["tasks"] == [TASK] and job["native_execution"] == BACKEND and job["n_choices"] == 3
            and job["expected_checkpoint_sha256"] == {TASK: CHECKPOINT} and job["gain_hz"] == GAIN
            and job["decision_readout"] == POLICY and job["native_seed"] == OLD_SEED
            and job["new_native_image_paths"] == N_REPEATS * N_IMAGES and job["required_GPU_workers"] == 2
            and 0 < job["save_reserve_seconds"] < job["wall_seconds"]
            and all(job[key] is False for key in ("human_data_uploaded", "human_fitting", "snn_training", "recurrent_fitting"))
            and plan["stage"] == STAGE and plan["task"] == TASK and plan["native_execution"] == BACKEND
            and plan["raw_human_records_included"] is False and plan["neural_seed"] == OLD_SEED,
            "Expected the frozen t11 native R10 shard")
    anchor = job["baseline_anchor"]
    require(anchor["sha256"] == ANCHOR_SHA and anchor["batch"] == 5 and anchor["version"] == 1,
            "Exact archived t11 input replay is required")
    repeats = plan["coverage"]["repeats"]
    require(len(plan["batches"]) == N_BATCHES and plan["coverage"]["native_data_paths"] == N_REPEATS * N_IMAGES
            and plan["coverage"]["image_indices"] == list(range(N_IMAGES)) and len(repeats) == N_REPEATS
            and all(type(repeat) is int and repeat in SEEDS for repeat in repeats)
            and sorted(set(repeats)) == repeats
            and len(set(SEEDS.values()) | set(FOCAL_SEEDS.values()) | {OLD_SEED}) == len(SEEDS) + len(FOCAL_SEEDS) + 1,
            "Incomplete or duplicate repeat/image/seed coverage")
    setting = plan["batches"][0]["setting"]
    require(setting["mapping_sha256"] == MAPPING and setting["evidence_case"] == "source_0"
            and setting["window_ms"] == 1000.0 and setting["gain"] == 16.0 and setting["contrast"] == .25
            and setting["circuit"] == T11_CIRCUIT.to_dict(), "The exact t11 connection and circuit are required")

    image_order = []
    for index, batch in enumerate(plan["batches"]):
        repeat = repeats[(index - 1) // BATCHES_PER_REPEAT] if index else 0
        phase, seed = (DATA_PHASE, SEEDS[repeat]) if index else (REPLAY_PHASE, OLD_SEED)
        require(batch["phase"] == phase and batch["native_seed"] == seed and batch["setting"] == setting
                and batch["technical_replay"] is (index == 0), "Invalid phase, seed, or setting")
        ids = []
        for slot, item in enumerate(batch["items"]):
            require(isinstance(item, dict) and set(item) == {"index", "repeat", "expected_slot", "split"}
                    and type(item["index"]) is int and 0 <= item["index"] < N_IMAGES
                    and type(item["repeat"]) is int and item["repeat"] == repeat
                    and type(item["expected_slot"]) is int and item["expected_slot"] == slot
                    and item["split"] == "test_noisy", "Invalid minimal native image identity")
            ids.append(item["index"])
        require(len(ids) == len(set(ids)), "An image occupied multiple slots in one batch")
        if 1 <= index <= BATCHES_PER_REPEAT:
            image_order.extend(ids)
        elif index:
            start = ((index - 1) % BATCHES_PER_REPEAT) * N_SLOTS
            require(ids == image_order[start:start + N_SLOTS], "Physical image slots changed across repeats")
    require(sorted(image_order) == list(range(N_IMAGES)), "A fresh seed must cover all images exactly once")
    return plan


def code_member(relative_path):
    path = (CODE_ROOT / relative_path).resolve()
    require(path.is_relative_to(CODE_ROOT), "Artifact path escapes the source bundle")
    return path


class Frozen:
    def __init__(self, job, source):
        self.plan = validate_job(job)
        path = Path(source) / "manifest.json"
        require(sha(path) == job["evidence_capsule"]["manifest_sha256"], "Evidence manifest differs")
        manifest = read(path)
        require(manifest["schema"] == SCHEMA and manifest["plan_sha256"] == self.plan["plan_sha256"]
                and manifest["checkpoint_sha256"] == CHECKPOINT and manifest["mapping_sha256"] == MAPPING
                and manifest["gain_hz"] == GAIN and manifest["file"] == "evidence.npz"
                and sha(Path(source) / manifest["file"]) == manifest["sha256"], "The frozen t11 input capsule differs")
        with np.load(Path(source) / manifest["file"], allow_pickle=False) as archive:
            require(archive.files == ["input_evidence"], "Unexpected input members")
            self.evidence = archive["input_evidence"]
        require(self.evidence.shape == (N_BATCHES, N_SLOTS, 30, 3) and self.evidence.dtype == np.float64
                and np.isfinite(self.evidence).all() and (self.evidence >= 0).all()
                and self.evidence.max() * GAIN * .1 / 1000. <= 1., "Invalid frozen input shape or Hz")
        first = self.evidence[1:1 + BATCHES_PER_REPEAT]
        for shift in range(1, N_REPEATS):
            start = 1 + shift * BATCHES_PER_REPEAT
            require(np.array_equal(first, self.evidence[start:start + BATCHES_PER_REPEAT]),
                    "Stimulus evidence changed between repeats")
        old = job["baseline_anchor"]
        anchor_path = code_member(old["relative_path"])
        require(sha(anchor_path) == old["sha256"], "Archived replay file changed")
        with np.load(anchor_path, allow_pickle=False) as anchor:
            require(np.array_equal(anchor["input_evidence"], self.evidence[0]) and float(anchor["gain_hz"]) == GAIN,
                    "The historical R0 replay input differs")
        self.cases = {"source_0": {"mapping_sha256": MAPPING}}
        self.evidence.setflags(write=False)

    def batch_input(self, index):
        batch = self.plan["batches"][index]
        evidence = self.evidence[index]
        circuit = batch["setting"]["circuit"]
        parameters = SynapticCircuit(**{field.name: circuit[field.name] for field in fields(SynapticCircuit)})
        schedule = construct_schedule(evidence, GAIN, offset_ms=1050.)
        return batch, evidence, parameters, schedule


def worker_batches(plan):
    """Assign each repeat to one compiled executable and fixed physical GPU."""
    repeats = plan["coverage"]["repeats"]
    groups = []
    for position, repeat in enumerate(repeats):
        first = 1 + position * BATCHES_PER_REPEAT
        groups.append(dict(repeat=repeat, gpu=position % 2, seed=SEEDS[repeat],
                           batches=list(range(first, first + BATCHES_PER_REPEAT))))
    return groups


def run_gate(folder, scratch, payload):
    gate = folder / "gpu_validation"
    with (folder / "gate.log").open("w") as stream:
        try:
            subprocess.run([sys.executable, "-u", "-m", "decision.protected_kinetic_validation",
                            "--output", str(scratch / "gate"), "--reference", payload["validation_dir"], "--k", "3"],
                           stdout=stream, stderr=subprocess.STDOUT, check=True,
                           timeout=max(1, min(1200, payload["work_deadline"] - monotonic())))
        finally:
            if (scratch / "gate").exists():
                shutil.copytree(scratch / "gate", gate, ignore=shutil.ignore_patterns("cuda_build"))
    require(read(gate / "report.json")["passed"], "Archived physical CPU/CUDA parity failed")
    return sha(gate / "report.json")


def child(payload):
    from decision.inputs import RateSchedule
    from decision.standalone_argument_readback import run_verified_argument_transport

    root, folder = Path(payload["root"]), Path(payload["folder"])
    folder.mkdir(parents=True, exist_ok=False)
    group, job = payload["group"], payload["job"]
    gpu, indices = group["gpu"], group["batches"]
    anchor = group["repeat"] == 0
    result = dict(status="starting", **group, completed_batches=[])
    started = monotonic()
    try:
        capsule = Frozen(job, payload["source"])
        require(group in worker_batches(capsule.plan) or group == dict(repeat=0, gpu=gpu, seed=OLD_SEED, batches=[0]),
                "Child batch group differs from the canonical dispatch")
        cfg = config(group["seed"])
        if anchor:
            pci = physical_device(folder)
        else:
            probe = root / f"gpu{gpu}_anchor/device_probe"
            pci = subprocess.run([str(probe)], capture_output=True, text=True, check=True, timeout=30).stdout.strip()
            require(pci == payload["physical_pci"], "Fresh seed ran on a different physical device")
        result["physical_pci"] = pci
        with TemporaryDirectory(prefix=f"t11-confidence-g{gpu}-r{group['repeat']}-") as scratch:
            temp = Path(scratch)
            if anchor:
                result["gate_sha256"] = run_gate(folder, temp, payload)

            import brian2 as br
            from decision.synaptic_precision import build_synaptic_network

            build = temp / "native"
            model = build_synaptic_network(cfg, backend="cuda_standalone",
                                           stimulus_rates_hz=RateSchedule(np.zeros((30000, N_SLOTS, 3))),
                                           build_directory=build)
            prefs = br.prefs.devices.cuda_standalone.cuda_backend
            prefs.extra_compile_args_nvcc = [arg for arg in prefs.extra_compile_args_nvcc
                                            if arg not in ("-use_fast_math", "--use_fast_math")]
            model.run()
            br.device.build(directory=str(build), run=False)
            compiled = folder / "compiled.json"
            result["compiled_seed"] = seed_proof(build, folder, cfg, pci)
            write(compiled, result["compiled_seed"])
            if anchor:
                wait_file(root / f"gpu{1 - gpu}_anchor/compiled.json", payload["work_deadline"])
            compiled_receipt = dict(relative_path=compiled.relative_to(root).as_posix(), sha256=sha(compiled))
            static = (build / "static_arrays").resolve()
            last_elapsed = 0.
            for index in indices:
                if payload["work_deadline"] - monotonic() <= max(15., last_elapsed * 1.2):
                    raise TimeoutError("Insufficient time for another whole native batch")
                tick = monotonic()
                batch, evidence, parameters, schedule = capsule.batch_input(index)
                require(batch["native_seed"] == cfg.seed, "Batch and compiled RNG seed differ")
                receipt = folder / f"arguments_{index:04d}.json"
                native_start = monotonic()
                run_verified_argument_transport(br.device, model.run_args(RateSchedule(schedule), parameters),
                                                receipt_path=receipt, results_directory="current_results", with_output=False)
                native_end = monotonic()
                raw = model.collect()
                validate_counts(raw, 3)
                destination = folder / "replay" if anchor else root / "batches" / f"batch_{index:04d}"
                saved = save_batch(destination, batch, raw, evidence, GAIN, list(range(N_SLOTS)), parameters, capsule, cfg, job)
                saved.update(physical_pci=pci, runtime_argument_receipt=dict(relative_path=receipt.relative_to(root).as_posix(),
                             sha256=sha(receipt)), compiled_seed_receipt=compiled_receipt)
                write(destination / "batch.json", saved)
                if anchor:
                    with np.load(destination / "activity.npz", allow_pickle=False) as archive:
                        result["old_anchor"] = verify_old_anchor({key: archive[key] for key in archive.files}, job)
                # Transport passes filename strings, so Brian's run_args_arrays
                # registry cannot identify these large batch-specific files.
                for arg in read(receipt)["arrays"]:
                    if arg["kind"] == "TimedArray" and "filename" in arg:
                        path = (static / arg["filename"]).resolve()
                        require(path.parent == static and path.name.startswith("init_"), "Unsafe scratch array path")
                        path.unlink()
                last_elapsed = monotonic() - tick
                result["completed_batches"].append(dict(index=index, repeat=group["repeat"], seed=cfg.seed, gpu=gpu,
                    phase=batch["phase"], candidate=batch["setting"]["id"], n=N_SLOTS, technical_replay=anchor, physical_pci=pci,
                    native_start=native_start, native_end=native_end, wall_seconds=last_elapsed))
                write(folder / "result.json", result)
        result["status"] = "complete"
    except Exception as exc:
        result.update(status="partial" if isinstance(exc, TimeoutError) else "failed", error=f"{type(exc).__name__}: {exc}")
        (folder / "failure.txt").write_text(traceback.format_exc())
    finally:
        result["wall_seconds"] = monotonic() - started
        write(folder / "result.json", result)
    return result


def run_stage(job, inputs, output, deadline, validation_dir):
    from decision.runner import _stop, gpu_preflight

    plan = validate_job(job)
    root = Path(output).resolve()
    root.mkdir(parents=True, exist_ok=False)
    (root / "batches").mkdir()
    work_deadline = deadline - job["save_reserve_seconds"]
    source = code_member(job["evidence_capsule"]["relative_directory"])
    groups = worker_batches(plan)
    write(root / "native_plan.json", plan)
    write(root / "parallel_dispatch.json", dict(groups=groups, replay_batch_index=0, replay_devices=[0, 1],
                                               same_seed_and_slot_reused_across_different_images_within_repeat=True,
                                               native_plan_sha256=plan["plan_sha256"]))
    started = monotonic()
    report = dict(schema="t11_confidence_r10_gpu_report_v1", status="starting", job=job, config=config(OLD_SEED).to_dict(),
                  native_execution=BACKEND, recurrent_fitting=False, human_fitting=False, human_data_uploaded=False,
                  snn_training=False, cpu_fallback=False, full_neurons_per_replica=2000,
                  required_fresh_seed_count=N_REPEATS, technical_anchor_not_counted=True)
    result = dict(schema="human_pilot_native_result_v1", status="starting", stage=STAGE, batches=[], planned_batches=N_BATCHES,
                  human_rows_used=False, native_plan_sha256=plan["plan_sha256"], full_neurons_per_replica=2000)
    active, known = {}, {}
    anchors = {}

    def start(group, pci=None):
        gpu, repeat = group["gpu"], group["repeat"]
        suffix = f"repeat{repeat}" if repeat else "anchor"
        name = f"gpu{gpu}_{suffix}"
        folder = root / name
        payload = root / f"{name}_payload.json"
        write(payload, dict(gpu=gpu, group=group, job=job, root=str(root), folder=str(folder), source=str(source),
                            validation_dir=str(validation_dir), work_deadline=work_deadline, physical_pci=pci))
        environment = worker_environment(gpu, Path(gettempdir()) / f"t11-confidence-{os.getpid()}-{name}")
        with (root / f"{name}.log").open("w") as log:
            process = subprocess.Popen([sys.executable, "-u", "-m", __name__, "--payload", str(payload)],
                                       env=environment, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        active[gpu] = (process, folder, group)
        known[(gpu, repeat)] = folder

    def completed(gpu):
        process, folder, group = active[gpu]
        code = process.poll()
        if code is None:
            if monotonic() >= work_deadline:
                raise TimeoutError("Native computation reached the save reserve")
            return None
        del active[gpu]
        value = read(folder / "result.json")
        if value["status"] == "partial":
            raise TimeoutError(value["error"])
        require(code == 0 and value["status"] == "complete" and all(value[key] == expected for key, expected in group.items())
                and [row["index"] for row in value["completed_batches"]] == group["batches"],
                f"Native worker failed or incomplete. See {folder.name} logs")
        return value

    def snapshot(phase):
        workers = [read(folder / "result.json") for folder in known.values() if (folder / "result.json").is_file()]
        rows = [row for record in workers if record["repeat"] for row in record["completed_batches"]]
        result["batches"] = sorted(([anchors[0]["completed_batches"][0]] if len(anchors) == 2 else []) + rows,
                                    key=lambda row: row["index"])
        write(root / "result.json", result)
        write(root / "parallel_execution.json", dict(workers=workers, real_new_paths=sum(row["n"] for row in rows)))
        progress(root, phase, condition=f"{len(rows)}/{N_BATCHES - 1} new native image batches",
                 batches_done=len(rows), batches_total=N_BATCHES - 1,
                 remaining_work_seconds=max(0, work_deadline - monotonic()))

    try:
        require(Path(validation_dir).resolve() == CODE_ROOT / "validation_evidence/protected_kinetics",
                "Exact archived protected CPU reference required")
        Frozen(job, source)
        report["gpu_preflight"] = gpu_preflight()
        names = report["gpu_preflight"]["gpu"].strip().splitlines()
        require(len(names) == 2 and all("T4" in name for name in names)
                and "V12.8.93" in report["gpu_preflight"]["nvcc"], "Pinned two-device T4 CUDA runtime required")
        for gpu in (0, 1):
            start(dict(repeat=0, gpu=gpu, seed=OLD_SEED, batches=[0]))
        last = 0.
        while active:
            for gpu in tuple(active):
                outcome = completed(gpu)
                if outcome is not None:
                    anchors[gpu] = outcome
            if monotonic() - last >= 5:
                snapshot("parallel_gpu_validation_and_R0_anchor")
                last = monotonic()
            sleep(.2)
        pcis = [anchors[gpu]["physical_pci"] for gpu in (0, 1)]
        runs = [anchors[gpu]["completed_batches"][0] for gpu in (0, 1)]
        overlap = min(run["native_end"] for run in runs) - max(run["native_start"] for run in runs)
        require(len(set(pcis)) == 2 and overlap > 0 and all(row["old_anchor"]["status"] == "verified" for row in anchors.values()),
                "Both simultaneously active physical devices must replay the archived counts and raster")
        shutil.copytree(root / "gpu0_anchor/replay", root / "batches/batch_0000")
        write(root / "parallel_replay_approved.json", dict(status="verified", physical_devices=pcis,
              checks=[anchors[gpu]["old_anchor"] for gpu in (0, 1)], overlap_seconds=overlap,
              replay_paths_not_counted_as_extra_repetitions=True, actual_input_batch=0))
        result["status"] = "running"
        remaining = {gpu: iter([group for group in groups if group["gpu"] == gpu]) for gpu in (0, 1)}
        for gpu in (0, 1):
            start(next(remaining[gpu]), pcis[gpu])
        while active:
            for gpu in tuple(active):
                outcome = completed(gpu)
                if outcome is not None:
                    require(outcome["physical_pci"] == pcis[gpu], "Physical device binding differs")
                    group = next(remaining[gpu], None)
                    if group is not None:
                        start(group, pcis[gpu])
            if monotonic() - last >= 5:
                snapshot(DATA_PHASE)
                last = monotonic()
            sleep(.2)
        snapshot(DATA_PHASE)
        require([row["index"] for row in result["batches"]] == list(range(N_BATCHES))
                and sum(row["n"] for row in result["batches"] if not row["technical_replay"]) == N_REPEATS * N_IMAGES,
                "Full three-repeat 1620-path coverage is required")
        result.update(status="complete", trial_count=N_REPEATS * N_IMAGES)
        report.update(status="complete", worker_exit_code=0, full_presented_noisy_coverage=True,
                      gpu_validation=read(root / "gpu0_anchor/gpu_validation/report.json"))
    except Exception as exc:
        report.update(status="partial" if isinstance(exc, TimeoutError) else "failed", error=f"{type(exc).__name__}: {exc}")
        result.update(status=report["status"], error=report["error"])
        (root / "failure.txt").write_text(traceback.format_exc())
    finally:
        for process, _, _ in active.values():
            if process.poll() is None:
                _stop(process)
        snapshot(result["status"])
        report.update(result=result, wall_seconds=monotonic() - started)
        report["artifacts"] = {path.relative_to(root).as_posix(): dict(bytes=path.stat().st_size, sha256=sha(path))
                               for path in root.rglob("*") if path.is_file()}
        write(root / "report.json", report)
    return report


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--payload", type=Path, required=True)
    outcome = child(read(parser.parse_args().payload))
    raise SystemExit(0 if outcome["status"] == "complete" else 2)
