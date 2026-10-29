"""Bounded CUDA-only Wang pilot with isolated compilation and durable cases.

The controller never falls back to CPU. Compiler/simulator children are stopped
as a process group at their deadline, leaving already completed case files intact.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import time
import traceback
import zipfile


PACKAGE_PINS = {"brian2": "2.10.1", "Brian2CUDA": "1.0b1"}
OUTPUT_RESERVE_SECONDS = 300.0


def _now():
    return datetime.now(timezone.utc).isoformat()


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for attempt in range(20):
        try:
            temporary.replace(path)
            break
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.05)


def _hash(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def _fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _config_dict(config):
    if is_dataclass(config):
        return asdict(config)
    if isinstance(config, dict):
        return dict(config)
    raise TypeError("config must be WangConfig or its dataclass fields")


def _validate_pilot_config(config):
    from .config import WangConfig

    value = WangConfig(**_config_dict(config))
    if (value.n_choices not in (3, 4) or value.batch_size != 20 or value.dt_ms != 0.1 or
            value.duration_ms != 3000.0 or value.stim_on_ms != 50.0 or value.stim_off_ms != 2000.0):
        raise ValueError("Main GPU pilot requires K3/4, 20 full replicas, dt0.1ms, horizon3000ms and stimulus50–2000ms")
    return value


def gpu_preflight():
    """Record actual compiler/GPU capability, rather than Torch availability."""
    if platform.system() != "Linux":
        raise RuntimeError("The CUDA Wang pilot requires a Linux GPU worker")
    versions = {name: importlib.metadata.version(name) for name in PACKAGE_PINS}
    if versions != PACKAGE_PINS:
        raise RuntimeError("Pinned Brian2/Brian2CUDA versions are required: " + str(versions))
    nvcc = shutil.which("nvcc")
    if nvcc is None:
        candidates = [Path(os.environ.get("CUDA_PATH", "/usr/local/cuda")) / "bin/nvcc"]
        nvcc = next((str(p) for p in candidates if p.is_file()), None)
    if not nvcc or not shutil.which("nvidia-smi") or not shutil.which("g++"):
        raise RuntimeError("GPU preflight requires nvcc, nvidia-smi and a host g++ compiler; no CPU fallback")
    records = {}
    for name, command in (("nvcc", [nvcc, "--version"]),
                          ("host_compiler", [shutil.which("g++"), "--version"]),
                          ("gpu", ["nvidia-smi", "--query-gpu=index,name,driver_version,memory.total",
                                   "--format=csv,noheader,nounits"])):
        result = subprocess.run(command, capture_output=True, text=True, check=True, timeout=20)
        if not result.stdout.strip():
            raise RuntimeError("Empty GPU/compiler preflight response: " + name)
        records[name] = result.stdout[:12000]
    return dict(status="passed", checked_at=_now(), python=platform.python_version(),
                platform=platform.platform(), versions=versions, nvcc_path=nvcc, **records)


def _stop(process):
    if process.poll() is not None:
        return
    if os.name == "posix":
        os.killpg(process.pid, signal.SIGTERM)
    else:
        process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        if os.name == "posix":
            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()
        process.wait(timeout=5)


def _child(mode, config_path, output_dir, work_deadline, *, phase_cap=900.0):
    """Run only our own worker, emitting honest elapsed-time heartbeats."""
    root = Path(output_dir)
    log = root / (mode + ".log")
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[1]) + os.pathsep + environment.get("PYTHONPATH", "")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        environment[name] = "1"
    started, phase_started, last_emit, previous_key = time.monotonic(), time.monotonic(), -100.0, None
    termination = None
    with log.open("wb") as stream:
        process = subprocess.Popen([sys.executable, "-u", "-m", "decision.runner", "--worker", mode,
            "--config", str(config_path)], stdout=stream, stderr=subprocess.STDOUT,
            env=environment, start_new_session=os.name == "posix")
        try:
            while process.poll() is None:
                tick = time.monotonic()
                progress = {}
                path = root / "progress.json"
                try:
                    progress = json.loads(path.read_text())
                except (OSError, ValueError):
                    pass
                key = (progress.get("phase"), progress.get("condition"))
                if key != previous_key:
                    phase_started, previous_key = tick, key
                if tick >= work_deadline:
                    termination = "budget_exhausted"
                elif tick - phase_started > phase_cap:
                    termination = "phase_timeout"
                if termination:
                    _stop(process)
                    break
                if tick - last_emit >= 10:
                    heartbeat = dict(schema="wang_progress_v1", mode=mode, phase=progress.get("phase", mode),
                        condition=progress.get("condition"), completed_conditions=progress.get("completed_conditions", 0),
                        completed_repetitions=progress.get("completed_repetitions", 0),
                        condition_total=progress.get("condition_total"), worker_pid=process.pid,
                        elapsed_seconds=tick - started, phase_elapsed_seconds=tick - phase_started,
                        remaining_work_seconds=max(0, work_deadline - tick), measured_at=_now())
                    _write(root / "heartbeat.json", heartbeat)
                    print("WANG_PROGRESS " + json.dumps(heartbeat, separators=(",", ":")), flush=True)
                    last_emit = tick
                time.sleep(0.25)
        finally:
            if process.poll() is None:
                _stop(process)
    return dict(mode=mode, worker_exit_code=process.returncode, wall_seconds=time.monotonic() - started,
                termination=termination, log=str(log), log_sha256=_hash(log))


def _validate_completed_cases(pilot, config, root):
    from .readout import pilot_conditions

    intended = {case["id"]: case for case in pilot_conditions(config.n_choices)}
    completed = pilot.get("conditions", [])
    names = [item.get("condition", {}).get("id") for item in completed]
    if len(set(names)) != len(names) or any(name not in intended for name in names):
        raise ValueError("Pilot contains duplicate or unexpected conditions")
    if pilot.get("status") == "complete" and (set(names) != set(intended) or pilot.get("condition_total") != len(intended)):
        raise ValueError("Complete pilot is missing one or more prescribed conditions")
    for item in completed:
        name = item["condition"]["id"]
        if (item["condition"] != intended[name] or item.get("config") != config.to_dict() or
                item.get("repetitions") != 20 or len(item.get("choice_counts", [])) != config.n_choices or
                sum(item["choice_counts"]) + item.get("ties", -1) + item.get("timeouts", -1) != 20):
            raise ValueError("Completed condition has a different circuit or incomplete replica outcomes")
        files = item.get("artifacts", {})
        if not {"activity.npz", "readout.npz", "population_activity.png"}.issubset(files):
            raise ValueError("Completed condition is missing required saved outputs")
        for filename, evidence in files.items():
            if Path(filename).name != filename:
                raise ValueError("Unsafe case artifact path")
            path = Path(root) / "cases" / name / filename
            if not path.is_file() or path.stat().st_size != evidence["bytes"] or _hash(path) != evidence["sha256"]:
                raise ValueError("Completed condition artifact is absent or changed")


def run_pilot(config, output_dir, deadline=None, provenance=None, validation_evidence=None):
    """Run one K-choice CUDA pilot; return complete/partial/failed with evidence.

    ``deadline`` is an absolute ``time.monotonic()`` deadline that includes
    notebook setup. ``validation_evidence['reference_dir']`` names the bundled
    local CPU reference directory. Only GPU parity is executed on Kaggle.
    """
    config = _validate_pilot_config(config)
    started = time.monotonic()
    deadline = started + 3600 if deadline is None else float(deadline)
    if not math.isfinite(deadline):
        raise ValueError("A finite monotonic deadline is required")
    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError("A new Wang pilot requires a fresh output directory")
    work_deadline = deadline - OUTPUT_RESERVE_SECONDS
    report = dict(schema="wang_gpu_pilot_v1", status="starting", started_at=_now(),
        config=config.to_dict(), provenance=dict(provenance or {}), backend="cuda_standalone",
        vision_connected=False, human_fitting=False, snn_training=False,
        conditions=[], work_budget_seconds=max(0, work_deadline - started),
        output_reserve_seconds=OUTPUT_RESERVE_SECONDS,
        random_policy="20 independent full circuits per batch; same compiled master seed gives common random numbers across conditions",
        cpu_fallback=False)
    _write(root / "report.json", report)
    evidence = dict(validation_evidence or {})
    payload = dict(config=asdict(config), root=str(root), work_deadline=work_deadline,
                   provenance=dict(provenance or {}), validation_evidence=evidence)
    _write(root / "worker_config.json", payload)
    try:
        if time.monotonic() >= work_deadline:
            report.update(status="partial", reason="budget_exhausted_before_preflight")
            return report
        if not evidence.get("reference_dir"):
            raise ValueError("Bundled local CPU validation reference is required before a GPU pilot")
        report["preflight"] = gpu_preflight()
        _write(root / "report.json", report)
        validation = _child("validation", root / "worker_config.json", root, work_deadline)
        report["validation_process"] = validation
        gpu_report_path = root / "gpu_validation" / "report.json"
        gpu_report = json.loads(gpu_report_path.read_text()) if gpu_report_path.is_file() else {}
        report["gpu_validation"] = gpu_report
        if (validation["worker_exit_code"] != 0 or validation["termination"] or
                not (gpu_report.get("status") in ("passed", "complete") and gpu_report.get("passed", True))):
            raise RuntimeError("GPU graph/reference parity did not pass; main pilot was not started")
        process = _child("pilot", root / "worker_config.json", root, work_deadline)
        report["pilot_process"] = process
        case_report_path = root / "pilot_result.json"
        pilot = json.loads(case_report_path.read_text()) if case_report_path.is_file() else {}
        _validate_completed_cases(pilot, config, root)
        report.update(conditions=pilot.get("conditions", []), timing=pilot.get("timing", {}),
                      condition_total=pilot.get("condition_total"))
        if process["termination"]:
            report.update(status="partial", reason=process["termination"])
        elif process["worker_exit_code"] != 0 or pilot.get("status") == "failed":
            report.update(status="failed", reason=pilot.get("error", "GPU pilot worker failed"))
        else:
            report.update(status=pilot.get("status", "failed"), reason=pilot.get("reason"))
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        (root / "failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
    finally:
        # A killed worker can still have durable completed cases. Never discard
        # them merely because the controller's final report is incomplete.
        if not report.get("conditions"):
            report["conditions"] = [json.loads(p.read_text()) for p in sorted((root / "cases").glob("*/summary.json"))]
        report.update(ended_at=_now(), total_wall_seconds=time.monotonic() - started)
        report["artifacts"] = {p.relative_to(root).as_posix(): dict(bytes=p.stat().st_size, sha256=_hash(p))
            for p in sorted(root.rglob("*")) if p.is_file() and p.name != "report.json"}
        _write(root / "report.json", report)
        print("WANG_FINISHED " + json.dumps(dict(status=report["status"],
              n_choices=config.n_choices, completed_conditions=len(report["conditions"])), separators=(",", ":")), flush=True)
    return report


def _progress(root, phase, **fields):
    record = dict(schema="wang_worker_progress_v1", phase=phase, measured_at=_now(), **fields)
    _write(Path(root) / "progress.json", record)
    print("WANG_STAGE " + json.dumps(record, separators=(",", ":")), flush=True)


def _array_payload(value, prefix=""):
    """Flatten numeric output dictionaries without object arrays or pickles."""
    import numpy as np
    arrays = {}
    for name, item in value.items():
        key = prefix + str(name)
        if isinstance(item, dict):
            if name != "metadata":
                arrays.update(_array_payload(item, key + "_"))
        elif isinstance(item, (np.ndarray, list, tuple)):
            array = np.asarray(item)
            if array.dtype.kind in "biuf" and not array.dtype.hasobject:
                arrays[key] = array
    return arrays


def _plot_case(path, case, time_ms, rates, summary, threshold=25):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for pool in range(rates.shape[1]):
        mean = rates[:, pool].mean(axis=0)
        spread = rates[:, pool].std(axis=0)
        axes[0].plot(time_ms[::10], mean[::10], label=f"Pool {pool + 1}")
        axes[0].fill_between(time_ms[::10], np.maximum(0, mean[::10] - spread[::10]),
                             mean[::10] + spread[::10], alpha=.12)
    axes[0].axhline(threshold, color="black", linestyle="--", linewidth=.8)
    axes[0].axvspan(50, 2000, color="gray", alpha=.08)
    axes[0].set(xlabel="Simulation time (ms)", ylabel="Causal population rate (Hz)")
    axes[0].legend(fontsize=8)
    values = summary["choice_probability"] + [summary["tie_fraction"], summary["timeout_fraction"]]
    axes[1].bar([str(i + 1) for i in range(rates.shape[1])] + ["Tie", "No decision"], values)
    axes[1].set(ylim=(0, 1), xlabel="First crossing outcome", ylabel="Fraction of all 20 trials")
    figure.suptitle(case["id"] + " | 20 full-spiking replicas")
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def _plot_raster(path, output, config, case):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(9, 4))
    raster = output.get("raster", {})
    ids = np.asarray(raster.get("indices", []), dtype=int)
    times = np.asarray(raster.get("times_ms", []), dtype=float)
    trials = np.asarray(raster.get("trial_ids", np.zeros(ids.shape)), dtype=int)
    if ids.shape != times.shape or trials.shape != ids.shape:
        raise ValueError("Sample raster indices and physical times do not align")
    for pool in range(config.n_choices + 1):
        selected = (trials == 0) & (np.minimum((ids % config.n_e) // config.pool_size, config.n_choices) == pool)
        axis.scatter(times[selected], ids[selected] % config.n_e, s=.7, linewidths=0,
                     label=f"Selective {pool + 1}" if pool < config.n_choices else "Nonselective")
    inhibitory = output.get("raster_i", {})
    i_ids = np.asarray(inhibitory.get("indices", []), dtype=int)
    i_times = np.asarray(inhibitory.get("times_ms", []), dtype=float)
    i_trials = np.asarray(inhibitory.get("trial_ids", np.zeros(i_ids.shape)), dtype=int)
    if i_ids.shape != i_times.shape or i_trials.shape != i_ids.shape:
        raise ValueError("Inhibitory sample raster does not align")
    selected = i_trials == 0
    axis.scatter(i_times[selected], config.n_e + i_ids[selected] % config.n_i,
                 s=.7, linewidths=0, color="black", label="Inhibitory")
    axis.axvspan(config.stim_on_ms, config.stim_off_ms, color="gray", alpha=.07)
    axis.set(xlim=(0, config.duration_ms), ylim=(-10, 2010), xlabel="Simulation time (ms)",
             ylabel="Neuron index in replica 1", title=case["id"] + " | first full-spiking replica")
    axis.legend(loc="upper right", markerscale=4, fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def _debug_sources(build, destination):
    """Preserve source, not bulky compiler objects/static-array duplicates."""
    build, destination = Path(build), Path(destination)
    total, skipped = 0, []
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(build.rglob("*")):
            if not path.is_file() or (path.suffix not in (".cpp", ".cu", ".h", ".hpp", ".log", ".txt") and path.name.lower() != "makefile"):
                continue
            if path.stat().st_size > 1024**2 or total + path.stat().st_size > 20 * 1024**2:
                skipped.append(path.relative_to(build).as_posix())
                continue
            archive.write(path, path.relative_to(build).as_posix())
            total += path.stat().st_size
    return dict(path=str(destination), sha256=_hash(destination), uncompressed_bytes=total, skipped=skipped)


def _compile_standalone(device, build_directory):
    # Device.build has its own directory default; set_device(directory=...) does
    # not protect this manual build call from writing into ./output.
    device.build(directory=str(Path(build_directory).resolve()), run=False)


def _pilot_worker(payload):
    import numpy as np
    import brian2 as brian
    from .config import WangConfig
    from .model import build_network
    from .readout import pilot_conditions, causal_rates, threshold_readout, summarize_readout

    root, deadline = Path(payload["root"]), payload["work_deadline"]
    config = _validate_pilot_config(payload["config"])
    cases = pilot_conditions(config.n_choices)
    build_root = Path(os.environ.get("WANG_BUILD_ROOT", "/kaggle/temp/wang_build")).resolve()
    build = build_root / _fingerprint(dict(config=asdict(config), provenance=payload["provenance"]))[:20]
    build.mkdir(parents=True, exist_ok=True)
    result = dict(status="running", conditions=[], condition_total=len(cases), timing={}, backend="cuda_standalone")
    _write(root / "pilot_result.json", result)
    try:
        _progress(root, "compiling", completed_conditions=0, condition_total=len(cases))
        started = time.monotonic()
        bundle = build_network(config, backend="cuda_standalone", stimulus_rates_hz=cases[0]["rates_hz"],
                               monitor_state=False, build_directory=build, implementation="population_exact")
        # This is an explicit fidelity setting, not an installation default.
        brian.prefs.core.default_float_dtype = np.float64
        flags = list(brian.prefs.devices.cuda_standalone.cuda_backend.extra_compile_args_nvcc)
        brian.prefs.devices.cuda_standalone.cuda_backend.extra_compile_args_nvcc = [v for v in flags if v != "-use_fast_math"]
        bundle.run()
        _compile_standalone(brian.device, build)
        result["timing"]["construction_compile_seconds"] = time.monotonic() - started
        result["compile_flags"] = list(brian.prefs.devices.cuda_standalone.cuda_backend.extra_compile_args_nvcc)
        _write(root / "pilot_result.json", result)
        for index, case in enumerate(cases):
            if time.monotonic() >= deadline:
                result.update(status="partial", reason="budget_exhausted")
                break
            if index:
                forecast = max(item["wall_seconds"] for item in result["conditions"]) * (len(cases) - index) * 1.25
                result["remaining_forecast_seconds"] = forecast
                if forecast > deadline - time.monotonic():
                    result.update(status="partial", reason="remaining_cases_exceed_budget")
                    break
            _progress(root, "simulating", condition=case["id"], completed_conditions=index,
                      condition_total=len(cases), completed_repetitions=0, repetitions=20)
            started = time.monotonic()
            brian.device.run(run_args=bundle.run_args(case["rates_hz"]), results_directory=f"results_{index:02d}")
            output = bundle.collect()
            counts, times = np.asarray(output["pool_counts"]), np.asarray(output["time_ms"], dtype=np.float64)
            expected_ticks = round(config.duration_ms / config.dt_ms)
            if counts.shape != (20, config.n_choices, expected_ticks) or times.shape != (expected_ticks,):
                raise ValueError("GPU returned incomplete full-replica population counts")
            if not np.allclose(times, np.arange(expected_ticks) * config.dt_ms, rtol=0, atol=1e-8):
                raise ValueError("GPU population monitoring uses unexpected timestep/timing")
            rates = causal_rates(counts, dt_ms=config.dt_ms, pool_size=config.pool_size)
            readout = threshold_readout(rates, times, stimulus_on_ms=config.stim_on_ms)
            summary = summarize_readout(readout, config.n_choices, favored_pool=case["favored_pool"])
            directory = root / "cases" / case["id"]
            directory.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(directory / "activity.npz", **_array_payload(output), causal_rates_hz=rates)
            np.savez_compressed(directory / "readout.npz", **readout)
            sensitivity = {}
            for bound in (15.0, 20.0, 25.0, 30.0):
                view = readout if bound == 25 else threshold_readout(rates, times, threshold_hz=bound,
                                                                 stimulus_on_ms=config.stim_on_ms)
                sensitivity[str(int(bound))] = summarize_readout(view, config.n_choices, favored_pool=case["favored_pool"])
            summary.update(condition=case, config=config.to_dict(), metadata=output.get("metadata", {}),
                           threshold_hz=25.0, sensitivity=sensitivity,
                           wall_seconds=time.monotonic() - started,
                           replica_count_traces_all_identical=all(np.array_equal(counts[0], v) for v in counts[1:]))
            _write(directory / "summary.json", summary)
            _plot_case(directory / "population_activity.png", case, times, rates, summary)
            _plot_raster(directory / "raster_sample.png", output, config, case)
            summary["wall_seconds"] = time.monotonic() - started
            summary["artifacts"] = {p.name: dict(bytes=p.stat().st_size, sha256=_hash(p))
                                    for p in directory.iterdir() if p.is_file() and p.name != "summary.json"}
            _write(directory / "summary.json", summary)
            result["conditions"].append(summary)
            _write(root / "pilot_result.json", result)
            _progress(root, "case_complete", condition=case["id"], completed_conditions=index + 1,
                      condition_total=len(cases), completed_repetitions=20, repetitions=20,
                      wall_seconds=summary["wall_seconds"])
            del output, counts, rates
        else:
            result.update(status="complete", reason=None)
    except Exception as exc:
        result.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        (root / "pilot_failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        result["debug_sources"] = _debug_sources(build, root / "generated_cuda_sources.zip")
        _write(root / "pilot_result.json", result)
    return result


def _validation_worker(payload):
    from .validation import run_gpu_validation
    root = Path(payload["root"])
    _progress(root, "gpu_validation", completed_conditions=0)
    remaining = min(900, max(1, payload["work_deadline"] - time.monotonic()))
    return run_gpu_validation(root / "gpu_validation",
        reference_dir=payload["validation_evidence"]["reference_dir"], deadline_seconds=remaining,
        n_choices=(2, payload["config"]["n_choices"]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=("validation", "pilot"), required=True)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    payload = json.loads(args.config.read_text())
    function = _validation_worker if args.worker == "validation" else _pilot_worker
    try:
        result = function(payload)
        return 0 if result.get("status") in ("passed", "complete", "partial") else 1
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
