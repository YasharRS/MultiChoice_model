"""Qualify the K3 pool-common sensory gate on the original CUDA circuit."""
from argparse import ArgumentParser
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np

from behavioral.pilot.common import read, sha, write
from behavioral.research.case_locked_readout import apply_policy
from behavioral.research.case_parallel_gpu import physical_device
from behavioral.research.descriptive_native_contract import (
    IMAGE, PROTECTED, bound, load_archive, physical_parameters, require, verify_anchor,
)
from bridge.runner import progress
from bridge.schedule import construct_schedule
from decision.config import WangConfig
from decision.goal38_pool_common_sensory import FORCE_EVENT, FORCE_QUIET, attach_modes, mode_table
from decision.inputs import RateSchedule
from decision.readout import causal_rates


SCHEMA = "goal38_k3_pool_common_cuda_canary_v1"
CODE = Path(__file__).resolve().parents[2]
SEED = 2026110201
ANCHOR_GAIN = 596.4574827747628
ANCHOR_RAW = "d9da3c7bde398c9e4e1e7d441324a3430158d2d1df0502addbe4f6bf2bf39914"
ANCHOR_READOUT = "59037acfe28be24f1dee290e03e095a18ac632bb28116446a12c19bf075094e7"
ANCHOR_CONFIG = WangConfig(3, seed=SEED, stim_on_ms=50., stim_off_ms=1050.)
FIXTURE_CONFIG = WangConfig(3, batch_size=2, seed=SEED, duration_ms=50., stim_on_ms=5., stim_off_ms=45.)
READOUT = dict(rule="gated_sustained_same_winner", threshold_hz=20., margin_hz=0., dwell_ms=50., gate_fraction=.25)
SOURCES = ("background_e", "background_i", "stimulus_e")
QUIET_TICK, EVENT_TICK = 126, 127
TARGET_POOL = 1


def preflight(job, code):
    require(job["native_execution"] == SCHEMA and job["tasks"] == ["3class"] and job["n_choices"] == 3
            and job["decision_readout"] == READOUT and job["required_docker_image"] == IMAGE
            and job["required_nvcc_version"] == "12.8.93" and job["human_data_uploaded"] is False
            and job["new_native_image_paths"] == 0, "Unexpected CUDA canary scope")
    anchor = job["protected_anchor"]
    raw, selected = anchor["raw"], anchor["readout"]
    require(raw == dict(ref=PROTECTED["3class"]["refs"][0], version=1, batch=5,
                        sha256=ANCHOR_RAW, relative_path="oracle_anchor/activity.npz")
            and selected == dict(sha256=ANCHOR_READOUT, relative_path="oracle_anchor/selected_readout.npz"),
            "The exact archived K3 v1 batch-five anchor is required")
    setting = job["physical_setting"]
    require(setting["gain"] == 16. and setting["contrast"] == .25 and setting["window_ms"] == 1000.
            and setting["mapping_sha256"] == PROTECTED["3class"]["mapping"], "Protected input setting changed")
    physical = physical_parameters({"task": "3class", "batches": [{"setting": setting}]})
    archive = load_archive(bound(code, raw))
    readout = load_archive(bound(code, selected))
    verify_anchor(archive, readout, job, code)
    return physical, archive


def fixture_schedule():
    rates = np.zeros((500, 2, 3), dtype=np.float64)
    rates[50:250] = [[320., 640., 0.], [40., 160., 480.]]
    rates[250:450] = [[160., 320., 0.], [640., 40., 320.]]
    return RateSchedule(rates)


def force_fixture_codes(schedule):
    codes = mode_table(FIXTURE_CONFIG, schedule, 0.)
    codes[QUIET_TICK, TARGET_POOL] = FORCE_QUIET
    codes[EVENT_TICK, TARGET_POOL] = FORCE_EVENT
    return codes


def events(indices, times_ms):
    ticks = np.rint(times_ms / FIXTURE_CONFIG.dt_ms).astype(np.int64)
    require(np.allclose(ticks * FIXTURE_CONFIG.dt_ms, times_ms, rtol=0, atol=1e-10),
            "CUDA raster left the integration clock")
    return np.column_stack((ticks, indices))[np.lexsort((indices, ticks))]


def fixture_checks(reference, candidate):
    """Check delivered inputs independently of GPU atomic event ordering."""
    cfg = FIXTURE_CONFIG
    require(reference.keys() == candidate.keys(), "Fixture snapshot fields differ")
    for name in ("background_e", "background_i"):
        require(np.array_equal(reference[name], candidate[name]), "Background changed: " + name)
    target = np.arange(TARGET_POOL * cfg.pool_size, (TARGET_POOL + 1) * cfg.pool_size)
    unaffected = []
    target_counts = {}
    for name, sample in (("zero_mode", reference), ("forced_mode", candidate)):
        stimulus = sample["stimulus_e"]
        targets = np.isin(stimulus[:, 1], target)
        quiet = targets & (stimulus[:, 0] == QUIET_TICK)
        volley = targets & (stimulus[:, 0] == EVENT_TICK)
        target_counts[name] = [int(quiet.sum()), int(volley.sum())]
        unaffected.append(stimulus[~(quiet | volley)])
        require(not np.any((stimulus[:, 0] < 50) | (stimulus[:, 0] >= 450))
                and not np.any((stimulus[:, 1] % cfg.n_e) >= cfg.n_choices * cfg.pool_size)
                and not np.any((480 <= stimulus[:, 1]) & (stimulus[:, 1] < 720)),
                "A silent tick or pool emitted sensory events")
        if name == "forced_mode":
            require(not quiet.any() and np.array_equal(stimulus[volley, 1], target),
                    "Runtime codes did not deliver an exact quiet tick and full targeted volley")
    require(target_counts["zero_mode"][0] > 0 and target_counts["zero_mode"][1] < cfg.pool_size
            and np.array_equal(*unaffected), "Non-target inputs or quiet/event controls differ")
    for name, values in reference.items():
        if name in SOURCES:
            continue
        other = candidate[name]
        if name == "pool_counts":
            values, other = values[1], other[1]
        elif name.endswith("_events"):
            size = cfg.n_e if name.startswith("e_") else cfg.n_i
            values, other = (array[array[:, 1] >= size] for array in (values, other))
        elif "_state_" in name and not name.endswith("_times_ms"):
            prefix = name[0]
            size = cfg.n_e if prefix == "e" else cfg.n_i
            key = prefix + "_state_indices"
            values, other = values[reference[key] >= size], other[candidate[key] >= size]
        require(np.array_equal(values, other), "The unaffected replica or clock changed: " + name)
    affected = reference["e_state_indices"] // cfg.pool_size == TARGET_POOL
    delta = candidate["e_state_gea"][affected, EVENT_TICK] - reference["e_state_gea"][affected, EVENT_TICK]
    require(delta.size and np.any(delta > 0), "The volley did not change target excitatory conductance")
    return dict(status="verified", target_quiet_and_volley_counts=target_counts,
                non_target_events_exact=True, unaffected_replica_exact=True,
                target_conductance_delta_max=float(delta.max()))


def compiled_graph(config, physical, build, state_monitor=False):
    import brian2 as br
    from decision.cuda_toolchain import build_with_verified_standard, configure_brian2cuda
    from decision.synaptic_precision import build_synaptic_network

    compiler = configure_brian2cuda(br)
    blank = RateSchedule(np.zeros((round(config.duration_ms / config.dt_ms), config.batch_size, 3)))
    model = build_synaptic_network(config, parameters=physical, backend="cuda_standalone",
                                   stimulus_rates_hz=blank, build_directory=build, monitor_state=state_monitor)
    mode = attach_modes(model, blank, mode_table(config, blank, 0.))
    monitors = {name: br.SpikeMonitor(model.objects[name], name=f"fixture_{name}") for name in SOURCES
                } if state_monitor else {}
    model.network.add(*monitors.values())
    model.run()
    check = build_with_verified_standard(br.device, build, run=False)
    return model, mode, monitors, dict(compiler_setup=compiler, compile_check=check, config=config.to_dict())


def execute(model, mode, physical, schedule, codes, receipt, result_name):
    import brian2 as br
    from decision.standalone_argument_readback import run_verified_argument_transport

    args = model.run_args(schedule, physical)
    args[mode] = codes
    run_verified_argument_transport(br.device, args, receipt_path=receipt,
                                    results_directory=result_name, with_output=False)


def snapshot(model, monitors):
    import brian2 as br
    from decision.validation import _snapshot

    values = _snapshot(model)
    for group in ("e", "i"):
        values[group + "_events"] = events(values.pop(group + "_spike_indices"),
                                           values.pop(group + "_spike_times_ms"))
    for name, monitor in monitors.items():
        values[name] = events(np.asarray(monitor.i[:]), np.asarray(monitor.t[:] / br.ms))
    return values


def run_fixture(physical, folder, build):
    model, mode, monitors, compiled = compiled_graph(FIXTURE_CONFIG, physical, build, state_monitor=True)
    write(folder / "compiled.json", compiled)
    schedule = fixture_schedule()
    captures = {}
    for name, codes in (("zero_mode", mode_table(FIXTURE_CONFIG, schedule, 0.)),
                        ("forced_mode", force_fixture_codes(schedule))):
        execute(model, mode, physical, schedule, codes, folder / (name + "_arguments.json"), name)
        captures[name] = snapshot(model, monitors)
        np.savez_compressed(folder / (name + ".npz"), **captures[name])
    write(folder / "verification.json", fixture_checks(captures["zero_mode"], captures["forced_mode"]))


def run_anchor(job, physical, old, folder, build):
    from decision.runner import _array_payload

    model, mode, _, compiled = compiled_graph(ANCHOR_CONFIG, physical, build)
    write(folder / "compiled.json", compiled)
    evidence, gain = old["input_evidence"], float(old["gain_hz"])
    require(evidence.shape == (20, 30, 3) and gain == ANCHOR_GAIN, "Archived anchor schedule changed")
    schedule = RateSchedule(construct_schedule(evidence, gain, offset_ms=1050.))
    execute(model, mode, physical, schedule, mode_table(ANCHOR_CONFIG, schedule, 0.),
            folder / "anchor_arguments.json", "anchor")
    raw = dict(_array_payload(model.collect()), input_evidence=evidence, gain_hz=np.array(gain))
    selected = apply_policy(causal_rates(raw["pool_counts"], dt_ms=.1, pool_size=240, window_ms=50),
                            raw["time_ms"], job["decision_readout"], window_ms=1000.)
    np.savez_compressed(folder / "activity.npz", **raw)
    np.savez_compressed(folder / "selected_readout.npz", **selected)
    write(folder / "verification.json", verify_anchor(raw, selected, job, CODE))


def child(phase, payload):
    job = payload["job"]
    physical, old = preflight(job, CODE)
    folder = Path(payload["output"]) / phase
    build = Path(payload["scratch"]) / phase
    folder.mkdir()
    device = physical_device(build.parent)
    write(folder / "device.json", dict(pci=device, cuda_visible_devices=os.environ["CUDA_VISIBLE_DEVICES"]))
    if phase == "anchor":
        run_anchor(job, physical, old, folder, build)
    elif phase == "fixture":
        run_fixture(physical, folder, build)
    else:
        from decision.protected_kinetic_validation import run_gpu

        try:
            gate = run_gpu(build, payload["validation_dir"], 3)
        finally:
            if build.exists():
                shutil.copytree(build, folder, dirs_exist_ok=True, ignore=shutil.ignore_patterns("cuda_build"))
        require(gate["passed"], "Pinned original full-circuit CPU/CUDA parity failed")


def run_stage(job, inputs, output, deadline, validation_dir):
    """Run only technical gates, preserving output even on a failed gate."""
    from decision.runner import _stop, gpu_preflight

    root = Path(output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    require(not any(root.iterdir()), "Use a fresh canary output")
    started = time.monotonic()
    report = dict(schema=SCHEMA, status="starting", worker_exit_code=2, new_native_image_paths=0,
                  human_fit_accepted=False, human_data_uploaded=False, stages={})
    try:
        validation = Path(validation_dir).resolve(strict=True)
        require(validation == CODE / "validation_evidence/protected_kinetics", "Pinned CPU fixture required")
        preflight(job, CODE)
        hardware = report["gpu_preflight"] = gpu_preflight()
        require("V12.8.93" in hardware["nvcc"] and "T4" in hardware["gpu"].splitlines()[0],
                "Pinned CUDA 12.8.93 and a physical T4 required")
        scratch = Path("/kaggle/temp") / f"{job['job']}-{os.getpid()}"
        scratch.mkdir(parents=True, exist_ok=False)
        payload = root / "payload.json"
        write(payload, dict(job=job, output=str(root), scratch=str(scratch), validation_dir=str(validation)))
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", PYTHONPATH=str(CODE))
        phases = ("protected_kinetics", "anchor", "fixture")
        for index, phase in enumerate(phases):
            timeout = min(1200., deadline - time.monotonic() - 300.)
            if timeout <= 0.:
                raise TimeoutError("Canary work window ended before the next technical phase")
            progress(root, phase, condition="K3 pool-common CUDA canary", batches_done=index, batches_total=len(phases))
            with (root / (phase + ".log")).open("x", encoding="utf-8") as stream:
                command = [sys.executable, "-u", "-m", __name__, phase, str(payload)]
                worker = subprocess.Popen(command, env=env, stdout=stream,
                                          stderr=subprocess.STDOUT, start_new_session=True)
                try:
                    status = worker.wait(timeout=timeout)
                    if status:
                        raise subprocess.CalledProcessError(status, command)
                finally:
                    if worker.poll() is None:
                        _stop(worker)
            proof = root / phase / ("report.json" if phase == "protected_kinetics" else "verification.json")
            report["stages"][phase] = dict(relative_path=proof.relative_to(root).as_posix(), sha256=sha(proof))
        report.update(status="complete", worker_exit_code=0)
    except Exception as error:
        report.update(status="failed", error=type(error).__name__ + ": " + str(error))
        (root / "failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
    result = dict(status=report["status"], stage=SCHEMA, actual_native_image_paths=0,
                  actual_technical_phases=len(report["stages"]), human_fit_accepted=False)
    write(root / "result.json", result)
    report.update(result=result, wall_seconds=time.monotonic() - started,
                  artifacts={path.relative_to(root).as_posix(): dict(bytes=path.stat().st_size, sha256=sha(path))
                             for path in root.rglob("*") if path.is_file()})
    write(root / "report.json", report)
    return report


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("protected_kinetics", "anchor", "fixture"))
    parser.add_argument("payload", type=Path)
    options = parser.parse_args()
    child(options.phase, read(options.payload))
