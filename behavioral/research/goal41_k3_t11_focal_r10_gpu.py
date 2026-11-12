"""Run a fixed t11 focal extension with a fresh compiled RNG seed per repeat."""

from collections import defaultdict
from dataclasses import fields
from hashlib import sha256
import os
from pathlib import Path
import re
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
from behavioral.research.joint_intrinsic_image_gpu import (
    physical_device, validate_counts, verify_old_anchor, worker_environment,
)
from bridge.runner import progress
from bridge.schedule import construct_schedule
from decision.config import WangConfig
from decision.synaptic_precision import SynapticCircuit


TASK = "3class"
STAGE = "goal41_K3_t11_focal_R10_extension"
BACKEND = "two_gpu_goal41_t11_focal_native_v1"
DATA_PHASE = "goal41_K3_t11_focal_fresh_seed"
REPLAY_PHASE = "baseline_anchor"
SCHEMA = "goal41_K3_t11_focal_inputs_v1"
CHECKPOINT = "616ebd934558704b008775f0004190416cc52743733284bab47b030aded5a966"
MAPPING = "9506e75dee5b07623b66fcde7646c6b8a285ff5203bb350a0c99e801ed1f8591"
OLD_SEED = 2026110201
GAIN = 596.4574827747628
POLICY = dict(rule="gated_sustained_same_winner", threshold_hz=20.0, margin_hz=0.0, dwell_ms=50.0,
              gate_fraction=0.25)
SEEDS = {r: int.from_bytes(sha256(f"goal41-t11-focal-r10|{r}".encode()).digest()[:4], "big")
         for r in range(3, 10)}
CODE_ROOT = Path(__file__).resolve().parents[2]


def require(value, message):
    if not value:
        raise ValueError(message)


def config(seed):
    return WangConfig(3, batch_size=20, seed=seed, stim_on_ms=50, stim_off_ms=1050.0)


def validate_job(job):
    plan = job["native_plan"]
    validate_plan(plan)
    require(job["tasks"] == [TASK] and job["native_execution"] == BACKEND and job["n_choices"] == 3
            and job["expected_checkpoint_sha256"] == {TASK: CHECKPOINT} and job["gain_hz"] == GAIN
            and job["decision_readout"] == POLICY and job["native_seed"] == OLD_SEED
            and job["new_native_image_paths"] == 70 and job["required_GPU_workers"] == 2
            and job["wall_seconds"] == 3600 and job["save_reserve_seconds"] == 300
            and all(job[k] is False for k in ("human_data_uploaded", "human_fitting", "snn_training", "recurrent_fitting"))
            and plan["stage"] == STAGE and plan["task"] == TASK and plan["native_execution"] == BACKEND
            and plan["raw_human_records_included"] is False and plan["neural_seed"] == OLD_SEED,
            "Expected exact protected t11 focal job")
    require(len(plan["batches"]) == 8 and plan["coverage"]["native_data_paths"] == 70
            and len(plan["coverage"]["image_indices"]) == 10, "Incomplete focal plan")
    setting = plan["batches"][0]["setting"]
    require(setting["mapping_sha256"] == MAPPING and setting["evidence_case"] == "source_0"
            and setting["window_ms"] == 1000.0 and setting["gain"] == 16.0 and setting["contrast"] == .25
            and SynapticCircuit(**{f.name: setting["circuit"][f.name] for f in fields(SynapticCircuit)}).to_dict()
            == setting["circuit"], "Exact t11 physical and connector binding required")
    seen, used_slots = set(), defaultdict(set)
    for index, batch in enumerate(plan["batches"]):
        repeat = index + 2 if index else 0
        phase, seed = (DATA_PHASE, SEEDS[repeat]) if index else (REPLAY_PHASE, OLD_SEED)
        require(batch["phase"] == phase and batch["native_seed"] == seed and batch["setting"] == setting
                and batch["technical_replay"] is (index == 0), "Unexpected phase, seed, or candidate")
        ids = []
        for slot, item in enumerate(batch["items"]):
            if item is None:
                continue
            require(set(item) == {"index", "repeat", "expected_slot", "split"}
                    and type(item["index"]) is int and 0 <= item["index"] < 540 and item["repeat"] == repeat
                    and item["expected_slot"] == slot and item["split"] == "test_noisy", "Invalid minimal path identity")
            ids.append(item["index"])
            if index:
                require(slot not in used_slots[item["index"]] and (seed, slot) not in seen,
                        "Repeated focal slot or physical substream")
                used_slots[item["index"]].add(slot)
                seen.add((seed, slot))
        require(len(ids) == len(set(ids)) and (sorted(ids) == plan["coverage"]["image_indices"] if index else len(ids) == 20),
                "Focal image coverage or original packed anchor differs")
    require(len(seen) == 70 and len(set(SEEDS.values()) | {OLD_SEED}) == 8, "Nonunique fresh seed/slot streams")
    return plan


class Frozen:
    def __init__(self, job, source):
        self.plan = validate_job(job)
        path = Path(source) / "manifest.json"
        require(sha(path) == job["evidence_capsule"]["manifest_sha256"], "Evidence manifest differs")
        manifest = read(path)
        self.digest = manifest["sha256"]
        require(manifest["schema"] == SCHEMA and manifest["plan_sha256"] == self.plan["plan_sha256"]
                and manifest["checkpoint_sha256"] == CHECKPOINT and manifest["mapping_sha256"] == MAPPING
                and manifest["gain_hz"] == GAIN and manifest["file"] == "evidence.npz"
                and sha(Path(source) / manifest["file"]) == self.digest, "Exact focal input capsule required")
        with np.load(Path(source) / manifest["file"], allow_pickle=False) as archive:
            require(archive.files == ["input_evidence"], "Unexpected or human input member")
            self.evidence = archive["input_evidence"]
        require(self.evidence.shape == (8, 20, 30, 3) and self.evidence.dtype == np.float64
                and np.isfinite(self.evidence).all() and (self.evidence >= 0).all()
                and self.evidence.max() * GAIN * .1 / 1000. <= 1., "Invalid frozen program geometry or Hz")
        expected = {}
        for batch, evidence in zip(self.plan["batches"], self.evidence, strict=True):
            for slot, item in enumerate(batch["items"]):
                if item is None:
                    require(not evidence[slot].any(), "Padded slot received extra sensory drive")
                elif batch["index"]:
                    before = expected.setdefault(item["index"], evidence[slot])
                    require(np.array_equal(before, evidence[slot]), "Stimulus evidence changed across repeats")
        self.cases = {"source_0": {"mapping_sha256": MAPPING}}
        self.evidence.setflags(write=False)

    def batch_input(self, index):
        batch = self.plan["batches"][index]
        evidence = self.evidence[index]
        circuit = batch["setting"]["circuit"]
        parameters = SynapticCircuit(**{f.name: circuit[f.name] for f in fields(SynapticCircuit)})
        valid = [i for i, item in enumerate(batch["items"]) if item is not None]
        return batch, evidence, valid, parameters, construct_schedule(evidence, GAIN, offset_ms=1050.0)


def seed_proof(build, output, cfg, pci):
    """Attest actual literal emitted by the unchanged Brian2CUDA code generator."""
    main, binary = build / "main.cu", build / "main"
    source = main.read_text()
    literals = re.findall(r"random_number_buffer\.set_seed\(\s*(\d+)ULL\s*\)\s*;", source)
    require(literals == [str(cfg.seed)] and binary.is_file(), "Compiled native RNG seed differs")
    saved = output / "generated_main.cu"
    saved.write_bytes(main.read_bytes())
    return dict(seed=cfg.seed, physical_pci=pci, config=cfg.to_dict(), rng_literal=int(literals[0]),
                generated_main=dict(file=saved.name, sha256=sha(saved), bytes=saved.stat().st_size),
                binary_sha256=sha(binary), binary_bytes=binary.stat().st_size)


def worker_scratch(index):
    return TemporaryDirectory(prefix=f"g41-b{index}-")


def child(payload):
    from decision.inputs import RateSchedule
    from decision.standalone_argument_readback import run_verified_argument_transport

    root, folder = Path(payload["root"]), Path(payload["folder"])
    folder.mkdir(parents=True, exist_ok=False)
    index, job = payload["index"], payload["job"]
    capsule = Frozen(job, payload["source"])
    batch, evidence, valid, parameters, schedule = capsule.batch_input(index)
    cfg = config(batch["native_seed"])
    result = dict(status="starting", index=index, seed=cfg.seed, gpu=payload["gpu"], phase=batch["phase"])
    tick = monotonic()
    try:
        if index == 0:
            pci = physical_device(folder)
        else:
            probe = root / f"gpu{payload['gpu']}_b00/device_probe"
            pci = subprocess.run([str(probe)], capture_output=True, text=True, check=True,
                                 timeout=30).stdout.strip()
            require(pci == payload["physical_pci"], "Fresh seed ran on a different physical device")
        result["physical_pci"] = pci
        with worker_scratch(index) as scratch:
            temp = Path(scratch)
            if index == 0:
                gate = folder / "gpu_validation"
                with (folder / "gate.log").open("w") as stream:
                    try:
                        subprocess.run([sys.executable, "-u", "-m", "decision.protected_kinetic_validation",
                                        "--output", str(temp / "gate"), "--reference", payload["validation_dir"], "--k", "3"],
                                       stdout=stream, stderr=subprocess.STDOUT, check=True,
                                       timeout=max(1, min(1200, payload["work_deadline"] - monotonic())))
                    finally:
                        if (temp / "gate").exists():
                            shutil.copytree(temp / "gate", gate, ignore=shutil.ignore_patterns("cuda_build"))
                require(read(gate / "report.json")["passed"], "Archived physical CPU/CUDA parity failed")
                result["gate_sha256"] = sha(gate / "report.json")
            import brian2 as br
            from decision.synaptic_precision import build_synaptic_network

            build = temp / "native"
            model = build_synaptic_network(cfg, backend="cuda_standalone",
                                           stimulus_rates_hz=RateSchedule(np.zeros((30000, 20, 3))),
                                           build_directory=build)
            prefs = br.prefs.devices.cuda_standalone.cuda_backend
            prefs.extra_compile_args_nvcc = [s for s in prefs.extra_compile_args_nvcc
                                            if s not in ("-use_fast_math", "--use_fast_math")]
            model.run()
            br.device.build(directory=str(build), run=False)
            proof = seed_proof(build, folder, cfg, pci)
            write(folder / "compiled.json", proof)
            receipt = folder / "arguments.json"
            native_start = monotonic()
            run_verified_argument_transport(br.device, model.run_args(RateSchedule(schedule), parameters),
                                            receipt_path=receipt, results_directory="current_results", with_output=False)
            native_end = monotonic()
            raw = model.collect()
            validate_counts(raw, 3)
            destination = folder / "replay" if index == 0 else root / "batches" / f"batch_{index:04d}"
            saved = save_batch(destination, batch, raw, evidence, GAIN, valid, parameters, capsule, cfg, job)
            saved.update(physical_pci=pci, runtime_argument_receipt=dict(relative_path=receipt.relative_to(root).as_posix(),
                         sha256=sha(receipt)), compiled_seed_receipt=dict(relative_path=(folder/"compiled.json").relative_to(root).as_posix(),
                         sha256=sha(folder/"compiled.json")))
            write(destination / "batch.json", saved)
            if index == 0:
                with np.load(destination / "activity.npz", allow_pickle=False) as saved_raw:
                    result["old_anchor"] = verify_old_anchor({key: saved_raw[key] for key in saved_raw.files}, job)
            result.update(status="complete", n=len(valid), technical_replay=index == 0,
                          native_start=native_start, native_end=native_end, compiled_seed=proof)
    except Exception as exc:
        result.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        (folder / "failure.txt").write_text(traceback.format_exc())
    finally:
        result["wall_seconds"] = monotonic() - tick
        write(folder / "result.json", result)
    return result


def run_stage(job, inputs, output, deadline, validation_dir):
    from decision.runner import _stop, gpu_preflight

    plan = validate_job(job)
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    (root / "batches").mkdir()
    work_deadline = deadline - job["save_reserve_seconds"]
    source = CODE_ROOT / "focal_inputs"
    require(Path(validation_dir).resolve() == CODE_ROOT / "validation_evidence/protected_kinetics",
            "Exact archived protected CPU reference required")
    capsule = Frozen(job, source)
    with np.load(CODE_ROOT / job["baseline_anchor"]["relative_path"], allow_pickle=False) as anchor:
        require(np.array_equal(anchor["input_evidence"], capsule.evidence[0]) and float(anchor["gain_hz"]) == GAIN,
                "The historical R0 replay input differs")
    config_ref = config(OLD_SEED).to_dict()
    started = monotonic()
    report = dict(schema="goal41_K3_t11_focal_r10_gpu_report_v1", status="starting", job=job, config=config_ref,
                  native_execution=BACKEND, recurrent_fitting=False, human_fitting=False, human_data_uploaded=False,
                  snn_training=False, cpu_fallback=False, full_neurons_per_replica=2000,
                  required_fresh_seed_count=7, technical_anchor_not_counted=True)
    result = dict(schema="human_pilot_native_result_v1", status="starting", stage=STAGE, batches=[], planned_batches=8,
                  native_plan_sha256=plan["plan_sha256"], human_rows_used=False, full_neurons_per_replica=2000)
    write(root / "native_plan.json", plan)
    write(root / "result.json", result)
    dispatch = {"0": [1, 3, 5, 7], "1": [2, 4, 6]}
    write(root / "parallel_dispatch.json", dict(batches_by_gpu=dispatch, replay_batch_index=0, replay_owner=0,
                                               native_plan_sha256=plan["plan_sha256"]))
    active = {}

    def start(gpu, index, pci=None):
        name = f"gpu{gpu}_b{index:02d}"
        folder = root / name
        path = root / f"{name}_payload.json"
        write(path, dict(index=index, gpu=gpu, job=job, root=str(root), folder=str(folder), source=str(source),
                         validation_dir=str(validation_dir), work_deadline=work_deadline, physical_pci=pci))
        log = (root / f"{name}.log").open("w")
        environment = worker_environment(gpu, Path(gettempdir()) / f"g41-{os.getpid()}-{name}")
        process = subprocess.Popen([sys.executable, "-u", "-m", __name__, "--payload", str(path)],
                                   env=environment, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        active[gpu] = (process, log, folder, monotonic(), index)

    def finished(gpu):
        process, log, folder, start_time, index = active[gpu]
        code = process.poll()
        if code is None:
            if monotonic() >= work_deadline or (index and monotonic() - start_time > 900):
                raise TimeoutError("Native seed child exceeded its operational time limit")
            return None
        log.close()
        del active[gpu]
        saved = read(folder / "result.json")
        require(code == 0 and saved["status"] == "complete", "Physical worker failed; preserved its log and outputs")
        return saved

    def announce(phase):
        progress(root, phase, condition=f"{len(result['batches'])}/8 batches, including technical anchor",
                 batches_done=len(result["batches"]), batches_total=8,
                 remaining_work_seconds=max(0, work_deadline - monotonic()))

    try:
        report["gpu_preflight"] = gpu_preflight()
        names = report["gpu_preflight"]["gpu"].strip().splitlines()
        require(len(names) == 2 and all("T4" in row for row in names)
                and "V12.8.93" in report["gpu_preflight"]["nvcc"], "Pinned two-device T4 CUDA runtime required")
        for gpu in (0, 1):
            start(gpu, 0)
        anchors = {}
        last = 0.0
        while active:
            for gpu in tuple(active):
                value = finished(gpu)
                if value is not None:
                    anchors[gpu] = value
            if monotonic() - last > 10:
                announce("parallel_gpu_validation_and_R0_anchor")
                last = monotonic()
            sleep(.2)
        pcis = [anchors[gpu]["physical_pci"] for gpu in (0, 1)]
        require(len(set(pcis)) == 2 and all(row["old_anchor"]["status"] == "verified" for row in anchors.values()),
                "Original exact physical anchor must match on two distinct devices")
        shutil.copytree(root / "gpu0_b00/replay", root / "batches/batch_0000")
        anchor_proof = dict(status="verified", physical_devices=pcis, checks=[anchors[g]["old_anchor"] for g in (0, 1)],
                            replay_paths_not_counted_as_extra_repetitions=True, actual_input_batch=0)
        write(root / "parallel_replay_approved.json", anchor_proof)
        result["batches"] = [anchors[0]]
        write(root / "result.json", result)
        remaining = {gpu: iter(dispatch[str(gpu)]) for gpu in (0, 1)}
        for gpu in (0, 1):
            start(gpu, next(remaining[gpu]), pcis[gpu])
        while active:
            for gpu in tuple(active):
                value = finished(gpu)
                if value is None:
                    continue
                require(value["physical_pci"] == pcis[gpu], "Physical device binding differs")
                result["batches"].append(value)
                result["batches"].sort(key=lambda row: row["index"])
                write(root / "result.json", result)
                announce(DATA_PHASE)
                index = next(remaining[gpu], None)
                if index is not None:
                    start(gpu, index, pcis[gpu])
            if monotonic() - last > 10:
                announce(DATA_PHASE)
                last = monotonic()
            sleep(.2)
        require([row["index"] for row in result["batches"]] == list(range(8)), "Missing native batch")
        require(sum(row["n"] for row in result["batches"] if not row["technical_replay"]) == 70,
                "Complete 70-path focal scope required")
        result.update(status="complete", trial_count=70)
        report.update(status="complete", worker_exit_code=0,
                      gpu_validation=read(root / "gpu0_b00/gpu_validation/report.json"))
    except Exception as exc:
        report.update(status="partial" if isinstance(exc, TimeoutError) else "failed", error=f"{type(exc).__name__}: {exc}")
        result.update(status=report["status"], error=report["error"])
        (root / "failure.txt").write_text(traceback.format_exc())
    finally:
        for process, log, *_ in active.values():
            if process.poll() is None:
                _stop(process)
            log.close()
        write(root / "result.json", result)
        report.update(result=result, wall_seconds=monotonic()-started)
        report["artifacts"] = {p.relative_to(root).as_posix(): dict(bytes=p.stat().st_size, sha256=sha(p))
                               for p in root.rglob("*") if p.is_file()}
        write(root / "report.json", report)
    return report


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--payload", type=Path, required=True)
    outcome = child(read(parser.parse_args().payload))
    raise SystemExit(0 if outcome["status"] == "complete" else 2)
