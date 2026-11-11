"""Apply one fixed rate perturbation after exact packed K3 t11 CUDA replay."""

from argparse import ArgumentParser
from dataclasses import asdict
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np

from behavioral.pilot.common import read, sha, write
from behavioral.research.case_parallel_gpu import physical_device, save_batch, validate_counts, worker_environment
from behavioral.research.descriptive_native_contract import IMAGE, PROTECTED, bound, load_archive, physical_parameters, verify_anchor
from behavioral.research.dual_gpu import native_equal, wait_file
from bridge.runner import progress
from bridge.schedule import construct_schedule
from decision.config import WangConfig
from tools.prepare_goal38_k3_image_oracle import DATA_PHASE, PARITY_PHASE, digest_array, require, verify_neutral_batch


BACKEND = "two_gpu_goal38_K3_image_oracle_R0_v1"
CIRCUIT_VARIANT = "six_intrinsic_native_runtime_v30"
SEED = 2026110201
GAIN = 596.4574827747628
READOUT = dict(rule="gated_sustained_same_winner", threshold_hz=20., margin_hz=0., dwell_ms=50., gate_fraction=.25)
REF = PROTECTED["3class"]["refs"][0]
ANCHOR_BATCH = 5
ANCHOR_RAW = "d9da3c7bde398c9e4e1e7d441324a3430158d2d1df0502addbe4f6bf2bf39914"
ANCHOR_READOUT = "59037acfe28be24f1dee290e03e095a18ac632bb28116446a12c19bf075094e7"
NOISES = {.68, .74, .8, .86, .92}
ASSIGNMENT = {"0": [0, 2, 4], "1": [1, 3, 5]}


def configuration():
    return WangConfig(3, batch_size=20, seed=SEED, stim_on_ms=50., stim_off_ms=1050.)


def verify_rate_perturbation(neutral_evidence, rates):
    expected_shape = (60, 30, 3)
    require(neutral_evidence.shape == rates.shape == expected_shape
            and neutral_evidence.dtype == rates.dtype == np.float64
            and all(np.isfinite(value).all() and np.all(value >= 0.) for value in (neutral_evidence, rates)),
            "Expected finite nonnegative raw K3 input bins")
    original = neutral_evidence * GAIN
    total = original.sum(axis=-1, keepdims=True)
    require(float(max(rates.max(), original.max())) * .0001 <= 1.
            and np.array_equal(total[..., 0] == 0., rates.sum(axis=-1) == 0.)
            and np.allclose(total[..., 0], rates.sum(axis=-1), atol=1e-10, rtol=0),
            "Rate intervention changed total drive, silent bins or the source domain")
    for original_row, rate_row, total_row in zip(original, rates, total, strict=True):
        active = total_row[:, 0] > 0
        require(active.any(), "No archived active sensory bin for a selected stimulus")
        row_total = total_row[active]
        dominant_bin = int(np.argmax(row_total[:, 0]))
        coarse = np.rint(8 * (rate_row[active][dominant_bin] - .75*original_row[active][dominant_bin])
                         / (.25*row_total[dominant_bin])) / 8
        expected = .75*original_row + .25*total_row*coarse
        require(np.all((coarse >= 0.) & (coarse <= 1.)) and coarse.sum() == 1.
                and np.allclose(expected, rate_row, atol=1e-10, rtol=0),
                "No fixed admissible coarse perturbation reproduces the supplied rates")


def preflight_job(job, root):
    """Validate only portable stimulus programs, archive anchors and fixed t11 metadata."""
    root = Path(root).resolve(strict=True)
    flags = ("recurrent_fitting", "snn_training", "human_data_uploaded", "raw_human_records_included")
    require(job["n_choices"] == 3 and job["tasks"] == ["3class"] and job["native_execution"] == BACKEND
            and job["circuit_variant"] == CIRCUIT_VARIANT and job["expected_checkpoint_sha256"]["3class"] == PROTECTED["3class"]["checkpoint"]
            and job["decision_readout"] == READOUT and job["native_seed"] == SEED and job["stimulus_envelope_ms"] == 1050.
            and job["required_docker_image"] == IMAGE and job["required_nvcc_version"] == "12.8.93"
            and all(job.get(key) is False for key in flags), "Wrong K3 fixed execution scope")
    oracle = job["image_oracle"]
    directory = (root / oracle["relative_directory"]).resolve(strict=True)
    require(directory == root / "oracle_input", "Oracle inputs must be in the pinned portable directory")
    manifest_path = bound(root, dict(relative_path="oracle_input/manifest.json", sha256=oracle["manifest_sha256"]))
    manifest = read(manifest_path)
    require(manifest["schema"] == "goal38_K3_image_oracle_rates_v1" and manifest["original_gain_hz"] == GAIN
            and manifest["coarse_target_resolution"] == "eighths" and manifest["schedules_encode_coarse_aggregate_behavior"] is True
            and all(manifest[key] is False for key in ("raw_human_records_included", "exact_human_choice_counts_included",
                                                       "per_subject_data_included", "shared_connector_changed")),
            "Unexpected portable oracle rates or participant data")
    plan = read(bound(root, dict(relative_path="oracle_input/plan.json", sha256=manifest["plan_sha256"])))
    payload = load_archive(bound(root, dict(relative_path="oracle_input/schedules.npz", sha256=manifest["schedules_sha256"])))
    require(set(payload) == {"indices", "neutral_evidence", "oracle_rates_hz", "gain_hz"}
            and payload["gain_hz"].ndim == 0 and float(payload["gain_hz"]) == GAIN
            and payload["indices"].dtype == np.int64 and payload["indices"].shape == (60,)
            and np.all(np.diff(payload["indices"]) > 0) and payload["indices"].tolist() == manifest["indices"],
            "Expected only the 60 original indices and their numeric rate bins")
    verify_rate_perturbation(payload["neutral_evidence"], payload["oracle_rates_hz"])
    scope = plan["scope"]
    setting = scope["original_parent_setting"]
    physical = physical_parameters({"task": "3class", "batches": [{"setting": setting}]})
    require(scope == manifest["scope"] and scope["decision_readout"] == READOUT and scope["neural_seed"] == SEED
            and scope["task"] == "3class" and scope["circuit_variant"] == CIRCUIT_VARIANT
            and scope["rate_window_ms"] == [50., 1050.] and scope["simulation_ms"] == 3000. and scope["dt_ms"] == .1
            and scope["method"] == "Euler" and scope["dtype"] == "float64" and scope["full_neurons_per_replica"] == 2000
            and scope["replicas_per_device"] == 20 and scope["physical_devices_requested"] == 2
            and scope["eligible_as_final_model"] is False
            and setting["id"] == "joint-2ea97de7c3e9" and setting["evidence_case"] == "source_0"
            and setting["mapping_sha256"] == PROTECTED["3class"]["mapping"]
            and setting["gain"] == 16. and setting["contrast"] == .25 and setting["window_ms"] == 1000.,
            "The exact archived t11 circuit and locked readout must remain fixed")
    require(plan["schema"] == "goal38_K3_image_oracle_packed_plan_v1"
            and plan["candidate_phase"] == DATA_PHASE and plan["mandatory_parity_phase"] == PARITY_PHASE
            and plan["native_paths_planned"] == plan["archived_paired_R0_paths"] == 60
            and plan["canonical_technical_packed_batches"] == len(plan["batches"]) == 6
            and plan["neutral_parity_all_retained_paths_required_before_candidate"] is True
            and plan["neutral_parity_mismatch_means_zero_candidate_paths"] is True
            and plan["neutral_replay_paths_are_technical_not_behavioral_repetitions"] is True
            and plan["empty_slots_zero_sensory_input"] is True, "Expected six mandatory packed neutral comparisons")
    positions = {int(index): i for i, index in enumerate(payload["indices"])}
    seen, source_noises, physical_paths = set(), {}, set()
    for index, batch in enumerate(plan["batches"]):
        require(batch["index"] == index and len(batch["items"]) == 20 and any(batch["items"]), "Invalid packed bucket")
        for slot, item in enumerate(batch["items"]):
            if item is None:
                continue
            p = item["parent_path"]
            i = item["index"]
            identity = (p["ref"], p["version"], p["batch"], p["slot"], p["seed"])
            require(type(i) is int and i in positions and i not in seen and item["split"] == "test_noisy"
                    and item["repeat"] == 0 and item["expected_slot"] == p["slot"] == slot
                    and p["ref"] == REF and p["version"] == 1 and p["seed"] == SEED and p["batch"] >= ANCHOR_BATCH
                    and identity not in physical_paths and item["label"] in range(3) and item["noise_level"] in NOISES
                    and item["neutral_expected"]["evidence"] == digest_array(payload["neutral_evidence"][positions[i]])
                    and (item["neutral_expected"]["rasters"] is not None) == (slot == 0),
                    "An original packed image, input, seed, slot or archive reference changed")
            seen.add(i)
            physical_paths.add(identity)
            source_noises.setdefault((item["source_id"], item["label"]), []).append(item["noise_level"])
    require(seen == set(positions) and len(source_noises) == 12
            and all(len(noises) == 5 and set(noises) == NOISES for noises in source_noises.values())
            and all(sum(label == c for _, c in source_noises) == 4 for label in range(3)),
            "Expected the four selected source images per class and every original noise version")
    anchor = job["protected_anchor"]
    spec = anchor["raw"]
    require((spec["ref"], spec["version"], spec["batch"], spec["sha256"]) == (REF, 1, ANCHOR_BATCH, ANCHOR_RAW)
            and spec["relative_path"] == "oracle_anchor/activity.npz"
            and anchor["readout"] == dict(relative_path="oracle_anchor/selected_readout.npz", sha256=ANCHOR_READOUT)
            and len(anchor["items"]) == 20 and all(item["expected_slot"] == i and item["repeat"] == 0
                                                   for i, item in enumerate(anchor["items"])),
            "Exact original full K3 t11 anchor changed")
    raw = load_archive(bound(root, spec))
    validate_counts(raw, 3)
    require(raw["input_evidence"].shape == (20, 30, 3) and float(raw["gain_hz"]) == GAIN
            and digest_array(raw["time_ms"]) == manifest["clock_sha256"], "Full anchor input or clock changed")
    verify_anchor(raw, load_archive(bound(root, anchor["readout"])), job, root)
    return dict(manifest=manifest, plan=plan, payload=payload, positions=positions, setting=setting, physical=physical,
                anchor=raw["input_evidence"], manifest_sha256=oracle["manifest_sha256"])


def stimulus(bundle, batch, phase):
    """Use exact archived neutral evidence and direct physical Hz for the candidate."""
    if phase == "protected_full_anchor":
        evidence = bundle["anchor"]
        schedule = construct_schedule(evidence, GAIN, offset_ms=1050.)
        return evidence, schedule, list(range(20))
    require(phase in (PARITY_PHASE, DATA_PHASE), "Unknown oracle execution phase")
    evidence = np.zeros((20, 30, 3), dtype=np.float64)
    rates = np.zeros_like(evidence)
    valid = [slot for slot, item in enumerate(batch["items"]) if item is not None]
    for slot in valid:
        index = bundle["positions"][batch["items"][slot]["index"]]
        neutral = bundle["payload"]["neutral_evidence"][index]
        if phase == PARITY_PHASE:
            evidence[slot] = neutral
            rates[slot] = neutral * GAIN
        else:
            rates[slot] = bundle["payload"]["oracle_rates_hz"][index]
            evidence[slot] = rates[slot] / GAIN
    schedule = construct_schedule(rates, 1., offset_ms=1050.)
    require(not np.any(schedule[:500]) and not np.any(schedule[10500:]), "Candidate sensory envelope changed")
    return evidence, schedule, valid


class ArchivedMapping:
    def __init__(self, setting):
        self.cases = {setting["evidence_case"]: {"mapping_sha256": setting["mapping_sha256"]}}


def device_gate(payload, folder, temp):
    root = Path(payload["root"])
    output = root / "gpu_validation" if payload["gpu"] == 0 else folder / "gpu_validation"
    with (folder / "gate.log").open("w", encoding="utf-8") as stream:
        try:
            subprocess.run([sys.executable, "-u", "-m", "decision.protected_kinetic_validation",
                            "--output", str(temp / "gate"), "--reference", payload["validation_dir"], "--k", "3"],
                           stdout=stream, stderr=subprocess.STDOUT, check=True,
                           timeout=max(1, min(1200, payload["work_deadline"] - time.monotonic())))
        finally:
            if (temp / "gate").exists():
                shutil.copytree(temp / "gate", output, ignore=shutil.ignore_patterns("cuda_build"))
    require(read(output / "report.json")["passed"], "Protected K3 CPU/CUDA fixture failed on the physical GPU")
    return dict(gate_path=output.relative_to(root).as_posix(), gate_sha256=sha(output / "report.json"))


def child(payload):
    from decision.cuda_toolchain import build_with_verified_standard, configure_brian2cuda
    from decision.inputs import RateSchedule
    from decision.standalone_argument_readback import run_verified_argument_transport
    from decision.synaptic_precision import build_synaptic_network
    import brian2 as br

    gpu, root, code = payload["gpu"], Path(payload["root"]), Path(payload["code"])
    folder = root / "parallel_workers" / f"gpu{gpu}"
    folder.mkdir(parents=True, exist_ok=False)
    deadline, job = payload["work_deadline"], payload["job"]
    temp = Path(os.environ["WANG_BUILD_ROOT"])
    cfg = configuration()
    result = dict(status="starting", gpu=gpu, neutral=[], candidate=[], config=cfg.to_dict(),
                  assigned_buckets=ASSIGNMENT[str(gpu)])
    try:
        require(payload["config"] == asdict(cfg), "Worker clock or physical seed changed")
        temp.mkdir(parents=True, exist_ok=False)
        bundle = preflight_job(job, code)
        setting, physical = bundle["setting"], bundle["physical"]
        mapping = ArchivedMapping(setting)
        device = physical_device(folder)
        result.update(physical_pci=device, **device_gate(payload, folder, temp))
        compiler = configure_brian2cuda(br)
        build = temp / "native"
        model = build_synaptic_network(cfg, parameters=physical, backend="cuda_standalone",
            stimulus_rates_hz=RateSchedule(np.zeros((30000, 20, 3))), build_directory=build)
        model.run()
        compile_check = build_with_verified_standard(br.device, build, run=False)
        write(folder / "compiled.json", dict(physical_pci=device, compiler_setup=compiler, compile_check=compile_check,
                                              config=cfg.to_dict(), physical_parameters=physical.to_dict()))
        peers = [root / "parallel_workers" / f"gpu{i}" for i in range(2)]
        for peer in peers:
            wait_file(peer / "compiled.json", deadline)

        def evaluate(batch, phase, destination):
            if deadline - time.monotonic() < 60:
                raise TimeoutError("Insufficient time for a complete packed native batch")
            started = time.monotonic()
            batch = dict(batch, setting=setting, phase=phase)
            evidence, schedule, valid = stimulus(bundle, batch, phase)
            receipt = root / "argument_receipts" / (destination.relative_to(root).as_posix().replace("/", "__") + ".json")
            native_start = time.monotonic()
            run_verified_argument_transport(br.device, model.run_args(RateSchedule(schedule), physical),
                                            receipt_path=receipt, results_directory="current_results", with_output=False)
            native_end = time.monotonic()
            meta = save_batch(destination, batch, model.collect(), evidence, GAIN, valid, physical, mapping, cfg,
                              dict(job, evidence_capsule=job["image_oracle"]))
            ticks = np.rint(np.linspace(50., 1050., 31)/.1).astype(int)[:-1]
            applied = destination / "applied_rate_bins.npz"
            bins = schedule[ticks].transpose(1, 0, 2)
            np.savez_compressed(applied, rates_hz=bins, active_slots=np.asarray(valid, dtype=np.int16))
            meta["artifacts"][applied.name] = dict(bytes=applied.stat().st_size, sha256=sha(applied))
            meta.update(executed_physical_parameters=physical.to_dict(),
                        applied_rate_bins_sha256=digest_array(bins),
                        runtime_argument_receipt=dict(relative_path=receipt.relative_to(root).as_posix(), sha256=sha(receipt)))
            if phase != DATA_PHASE:
                raw = load_archive(destination / "activity.npz")
                chosen = load_archive(destination / "selected_readout.npz")
                proof_path = destination / "replay_verification.json"
                try:
                    if phase == PARITY_PHASE:
                        retained = verify_neutral_batch(batch, raw, chosen, clock_sha256=bundle["manifest"]["clock_sha256"],
                                                        gain_hz=GAIN)
                        proof = dict(status="verified", retained_indices=retained, original_parent_paths=[
                            item["parent_path"] for item in batch["items"] if item is not None])
                    else:
                        proof = verify_anchor(raw, chosen, job, code)
                except ValueError as exc:
                    proof = dict(status="failed", error=str(exc), scored_candidate_started=False)
                    write(proof_path, proof)
                    meta["artifacts"][proof_path.name] = dict(bytes=proof_path.stat().st_size, sha256=sha(proof_path))
                    write(destination / "batch.json", meta)
                    raise
                write(proof_path, proof)
                meta["artifacts"][proof_path.name] = dict(bytes=proof_path.stat().st_size, sha256=sha(proof_path))
            write(destination / "batch.json", meta)
            static = (build / "static_arrays").resolve()
            for name in br.device.run_args_arrays:
                path = (static / name).resolve()
                if path.parent == static and path.name.startswith("init_") and path.is_file():
                    path.unlink()
            return dict(index=batch["index"], phase=phase, n=len(valid), wall_seconds=time.monotonic()-started,
                        native_start=native_start, native_end=native_end, native_seconds=native_end-native_start,
                        directory=destination.relative_to(root).as_posix())

        anchor = dict(index=ANCHOR_BATCH, items=job["protected_anchor"]["items"])
        if gpu == 0:
            write(folder / "anchor_serial.json", evaluate(anchor, "protected_full_anchor", folder / "anchor_serial"))
        wait_file(root / "anchor_parallel_start.json", deadline)
        write(folder / "anchor_parallel.json", evaluate(anchor, "protected_full_anchor", folder / "anchor_parallel"))
        wait_file(root / "anchor_parallel_approved.json", deadline)
        for i in result["assigned_buckets"]:
            batch = bundle["plan"]["batches"][i]
            path = folder / "neutral" / f"batch_{i:04d}"
            result["neutral"].append(evaluate(batch, PARITY_PHASE, path))
            write(folder / "result.json", result)
        write(folder / "neutral_finished.json", dict(status="verified", buckets=result["neutral"]))
        wait_file(root / "packed_neutral_approved.json", deadline)
        require(read(root / "packed_neutral_approved.json")["status"] == "verified", "All six packed neutral buckets must pass")
        for i in result["assigned_buckets"]:
            batch = bundle["plan"]["batches"][i]
            result["candidate"].append(evaluate(batch, DATA_PHASE, root / "batches" / f"batch_{i:04d}"))
            write(folder / "result.json", result)
        result["status"] = "complete"
    except Exception as exc:
        result.update(status="partial" if isinstance(exc, TimeoutError) else "failed", error=type(exc).__name__+": "+str(exc))
        (folder / "failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
    finally:
        write(folder / "result.json", result)
    return result


def approve_anchors(root, peers, deadline):
    if not all((p / "compiled.json").exists() for p in peers):
        return
    devices = [read(p / "compiled.json")["physical_pci"] for p in peers]
    require(len(set(devices)) == 2, "Both physical workers selected the same GPU")
    signal, approval = root / "anchor_parallel_start.json", root / "anchor_parallel_approved.json"
    if (peers[0] / "anchor_serial.json").exists() and not signal.exists():
        write(signal, dict(physical_devices=devices))
    if approval.exists() or not all((p / "anchor_parallel.json").exists() for p in peers):
        return
    reference = load_archive(peers[0] / "anchor_serial/activity.npz")
    intervals = [read(p / "anchor_parallel.json") for p in peers]
    proofs = {}
    for gpu, peer in enumerate(peers):
        destination = peer / "anchor_parallel"
        candidate = load_archive(destination / "activity.npz")
        proof = native_equal(reference, candidate)
        require(proof["passed"] and read(destination / "replay_verification.json")["status"] == "verified"
                and np.array_equal(reference["input_evidence"], candidate["input_evidence"]),
                "Concurrent physical GPU anchor replay differs")
        proofs[str(gpu)] = proof
    overlap = min(x["native_end"] for x in intervals) - max(x["native_start"] for x in intervals)
    require(overlap > 0, "No measured overlap between physical CUDA devices")
    if 7 * max(row["wall_seconds"] for row in intervals) * 1.15 > deadline-time.monotonic():
        raise TimeoutError("Measured packed replay forecast exceeds the remaining native work window")
    write(approval, dict(status="verified", physical_devices=devices, exact_serial_parallel_checks=proofs,
                         physical_overlap_seconds=overlap, technical_paths_not_scored=True))


def approve_neutral(root, peers, plan):
    approval = root / "packed_neutral_approved.json"
    if approval.exists() or not all((p / "neutral_finished.json").exists() for p in peers):
        return
    anchor_approval = root / "anchor_parallel_approved.json"
    require(anchor_approval.is_file() and read(anchor_approval)["status"] == "verified",
            "Both full archived anchors must pass before approving packed neutrality")
    recorded = []
    for gpu, peer in enumerate(peers):
        worker = read(peer / "neutral_finished.json")
        require(worker["status"] == "verified" and [x["index"] for x in worker["buckets"]] == ASSIGNMENT[str(gpu)],
                "Each candidate device must first reproduce its own three archived packed buckets")
        for row in worker["buckets"]:
            i = row["index"]
            path = peer / "neutral" / f"batch_{i:04d}" / "replay_verification.json"
            proof = read(path)
            expected = [item["index"] for item in plan["batches"][i]["items"] if item is not None]
            require(proof["status"] == "verified" and proof["retained_indices"] == expected
                    and row["phase"] == PARITY_PHASE and row["n"] == len(expected),
                    "A packed neutral receipt differs from the prospectively matched support")
            recorded.append(dict(index=i, gpu=gpu, paths=row["n"], proof_sha256=sha(path),
                                 proof_path=path.relative_to(root).as_posix()))
    require(len(recorded) == 6 and sum(x["paths"] for x in recorded) == 60,
            "Actual exact packed parity for all 60 retained paths is required")
    write(approval, dict(status="verified", buckets=sorted(recorded, key=lambda x: x["index"]),
                         retained_technical_paths=60, candidate_paths_before_approval=0,
                         original_full_anchor_proof_sha256=sha(anchor_approval)))


def run_stage(job, inputs, output, deadline, validation_dir):
    from decision.runner import _stop, gpu_preflight

    code = Path(__file__).resolve().parents[2]
    root = Path(output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError(root)
    cfg = configuration()
    started, work_deadline = time.monotonic(), deadline - 300
    workers, streams = [], []
    peers = [root / "parallel_workers" / f"gpu{gpu}" for gpu in range(2)]
    result = dict(status="starting", stage=DATA_PHASE, batches=[], planned_batches=6, planned_candidate_paths=60,
                  actual_native_image_paths=0, technically_valid_for_comparison=False, human_fit_accepted=False)
    report = dict(schema="goal38_K3_image_oracle_gpu_report_v1", status="starting", job=job,
                  config=cfg.to_dict(), native_execution=BACKEND, no_automatic_fallback=True, cpu_fallback=False,
                  snn_training=False, recurrent_fitting=False, human_data_uploaded=False)
    try:
        bundle = preflight_job(job, code)
        plan = bundle["plan"]
        validation_dir = Path(validation_dir).resolve(strict=True)
        require(validation_dir == code / "validation_evidence/protected_kinetics", "Pinned protected CPU fixture required")
        write(root / "native_plan.json", plan)
        write(root / "parallel_dispatch.json", ASSIGNMENT)
        write(root / "result.json", result)
        report.update(physical_parameters=bundle["physical"].to_dict(), gpu_preflight=gpu_preflight())
        devices = report["gpu_preflight"]["gpu"].strip().splitlines()
        require(len(devices) == 2 and all("T4" in row for row in devices)
                and "V12.8.93" in report["gpu_preflight"]["nvcc"],
                "Exact pinned CUDA 12.8.93 and two physical T4 devices required")
        for gpu in range(2):
            payload = root / f"parallel_payload{gpu}.json"
            write(payload, dict(job=job, config=asdict(cfg), gpu=gpu, root=str(root), code=str(code),
                                validation_dir=str(validation_dir), work_deadline=work_deadline))
            stream = (root / f"parallel_gpu{gpu}.log").open("w", encoding="utf-8")
            streams.append(stream)
            env = worker_environment(gpu, Path("/kaggle/temp") / (job["job"]+"-"+str(os.getpid())) / f"gpu{gpu}")
            env["PYTHONPATH"] = str(code)
            workers.append(subprocess.Popen([sys.executable, "-u", "-m", __name__, "--payload", str(payload)],
                                            env=env, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True))
        last = 0.
        while any(worker.poll() is None for worker in workers):
            now = time.monotonic()
            if now >= work_deadline:
                raise TimeoutError("Native work window ended; retaining time to preserve outputs")
            if any(worker.poll() not in (None, 0) for worker in workers):
                raise RuntimeError("A physical CUDA worker failed; inspect preserved device logs")
            approve_anchors(root, peers, work_deadline)
            approve_neutral(root, peers, plan)
            states = [read(p / "result.json") for p in peers if (p / "result.json").exists()]
            rows = sorted((row for state in states for row in state["candidate"]), key=lambda row: row["index"])
            if rows != result["batches"]:
                result.update(batches=rows, actual_native_image_paths=sum(row["n"] for row in rows))
                write(root / "result.json", result)
            if now-last >= 10.:
                gated = (root / "packed_neutral_approved.json").exists()
                phase = DATA_PHASE if gated else PARITY_PHASE if (root / "anchor_parallel_approved.json").exists() else "parallel_gpu_validation_and_compile"
                done = len(rows) if gated else sum(len(state["neutral"]) for state in states)
                progress(root, phase, condition="K3 image oracle: exact archived rates and unchanged Wang t11",
                         batches_done=done, batches_total=6, remaining_work_seconds=max(0., work_deadline-now))
                last = now
            time.sleep(.25)
        require(all(worker.returncode == 0 for worker in workers), "A CUDA worker exited unsuccessfully")
        approval = root / "packed_neutral_approved.json"
        records = [read(p / "result.json") for p in peers]
        require(approval.is_file() and read(approval)["status"] == "verified"
                and all(x["status"] == "complete" and [r["index"] for r in x["candidate"]] == ASSIGNMENT[str(gpu)]
                        for gpu, x in enumerate(records)), "Complete paired candidate coverage is required")
        rows = sorted((row for state in records for row in state["candidate"]), key=lambda row: row["index"])
        require([r["index"] for r in rows] == list(range(6)) and sum(r["n"] for r in rows) == 60,
                "Do not score partial or duplicate packed native results")
        write(root / "parallel_execution.json", dict(schema=BACKEND, status="complete", dispatch=ASSIGNMENT,
              workers=records, packed_neutral_proof_sha256=sha(approval), actual_extra_replay_paths_used_as_data=0))
        result.update(status="complete", batches=rows, actual_native_image_paths=60, technically_valid_for_comparison=True)
        report.update(status="complete", worker_exit_code=0, scientific_status="paired_R0_paths_complete")
    except Exception as exc:
        status = "partial" if isinstance(exc, TimeoutError) else "failed"
        error = type(exc).__name__ + ": " + str(exc)
        report.update(status=status, error=error, worker_exit_code=2,
                      scientific_status="unscored_native_attempt")
        result.update(status=status, error=error, technically_valid_for_comparison=False)
        (root / "failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
    finally:
        for worker in workers:
            if worker.poll() is None:
                _stop(worker)
        for stream in streams:
            stream.close()
        markers = [read(p / "result.json") for p in peers if (p / "result.json").exists()]
        preserved = sorted((row for m in markers for row in m["candidate"]), key=lambda row: row["index"])
        result.update(batches=preserved, actual_native_image_paths=sum(row["n"] for row in preserved),
                      packed_neutral_approved=(root / "packed_neutral_approved.json").exists())
        write(root / "result.json", result)
        report.update(result=result, wall_seconds=time.monotonic()-started,
                      artifacts={p.relative_to(root).as_posix(): dict(bytes=p.stat().st_size, sha256=sha(p))
                                 for p in root.rglob("*") if p.is_file() and p != root / "report.json"})
        write(root / "report.json", report)
    return report


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--payload", type=Path, required=True)
    args = parser.parse_args()
    value = child(read(args.payload))
    raise SystemExit(0 if value["status"] == "complete" else 2)
