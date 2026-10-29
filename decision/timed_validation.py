"""Short full-size tests of physical-time Wang sensory schedules.

The actual PoissonGroup/TimedArray pathway is exercised with deterministic
zero/one event probabilities. Replayed background events and fixed initial
states make CPU/CUDA comparison meaningful without requiring matching RNGs.
This gate does not establish long-duration stability or human behavioral fit.
"""
from __future__ import annotations

from dataclasses import asdict, replace
import gc
import json
import os
from pathlib import Path
import time
import zipfile

from .config import WangConfig
from .inputs import RateSchedule
from .validation import (STREAMS, TOLERANCES, _batch_inputs, _canonical_stream,
                         _claim_output, _hash, _json, _snapshot, _source_hashes,
                         _trial_snapshot, compare_snapshots, deterministic_replay)

SCHEMA = "wang_timed_input_validation_v1"
REFERENCE_SCHEMA = "wang_timed_input_reference_v1"
SOURCE_KEYS = ("stimulus_trace_indices", "stimulus_trace_times_ms", "stimulus_trace_hz",
               "stimulus_spike_indices", "stimulus_spike_times_ms")


def source_hashes():
    return {**_source_hashes(), "timed_validation.py": _hash(__file__)}


def _choices(values):
    values = tuple(values)
    if not values or len(set(values)) != len(values) or any(isinstance(k, bool) or k not in (2, 3, 4) for k in values):
        raise ValueError("Request distinct two/three/four-choice cases")
    return values


def fixture(config):
    """Distinct B2 pulse profiles, including both edges of the synaptic gate."""
    import numpy as np
    if config.batch_size != 2 or config.dt_ms != .1 or config.duration_ms != 20 or config.stim_on_ms != 5 or config.stim_off_ms != 15:
        raise ValueError("Timed fixture requires B2,20ms,dt0.1ms,stimulus5–15ms")
    single = replace(config, batch_size=1)
    first = deterministic_replay(single, seed=config.seed)
    second = deterministic_replay(single, seed=config.seed + 101)
    replay, initial_e, initial_i = _batch_inputs(first, second, single)
    replay["stimulus_e"] = None
    values = np.zeros((200, 2, config.n_choices), dtype=np.float64)
    for pool in range(config.n_choices):
        values[60 + pool * 3, 0, pool] = 10000.
        values[90 + pool * 4, 1, pool] = 10000.
    values[[49, 50, 149, 150, 151], 0, 0] = 10000.
    values[[51, 148], 1, config.n_choices - 1] = 10000.
    return RateSchedule(values, .1), replay, initial_e, initial_i


def expected_source_events(config, schedule):
    """Independent event construction for schedules whose probabilities are0/1."""
    import numpy as np
    probabilities = schedule.rates_hz * schedule.dt_ms / 1000.
    if not np.all((probabilities == 0) | (probabilities == 1)):
        raise ValueError("Deterministic timed gate requires exact p0/p1 source rates")
    ticks, trials, pools = np.nonzero(probabilities)
    cells = np.arange(config.pool_size, dtype=np.int32)
    indices = ((trials * config.n_e + pools * config.pool_size)[:, None] + cells).reshape(-1)
    times = np.repeat(ticks * config.dt_ms, config.pool_size)
    return _canonical_stream(indices, times)


def _neural(snapshot):
    return {key: value for key, value in snapshot.items() if key not in SOURCE_KEYS}


def _snapshot_source(bundle, rate_monitor, spike_monitor):
    import brian2 as br
    import numpy as np
    result = _snapshot(bundle)
    result["stimulus_trace_indices"] = np.asarray(rate_monitor.record, dtype=np.int32).copy()
    result["stimulus_trace_times_ms"] = np.asarray(rate_monitor.t[:] / br.ms, dtype=np.float64).copy()
    result["stimulus_trace_hz"] = np.asarray(rate_monitor.rates[:] / br.Hz, dtype=np.float64).copy()
    result["stimulus_spike_indices"], result["stimulus_spike_times_ms"] = _canonical_stream(
        spike_monitor.i[:], spike_monitor.t[:] / br.ms)
    return result


def _build(config, schedule, replay, initial_e, initial_i, *, backend="numpy", build_directory=None):
    import brian2 as br
    import numpy as np
    from .model import build_network
    if backend != "numpy":
        try:
            br.get_device().reinit()
        except (AttributeError, NotImplementedError):
            pass
    bundle = build_network(config, backend=backend, stimulus_rates_hz=schedule,
                           replay=replay, monitor_state=True, build_directory=build_directory)
    bundle.E.V, bundle.I.V = initial_e * br.mV, initial_i * br.mV
    indices = np.asarray([trial * config.n_e + pool * config.pool_size
                          for trial in range(config.batch_size) for pool in range(config.n_choices + 1)], dtype=np.int32)
    source = bundle.objects["stimulus_e"]
    rate_monitor = br.StateMonitor(source, "rates", record=indices, when="start", name="wang_timed_rates*")
    spike_monitor = br.SpikeMonitor(source, name="wang_timed_source_spikes*")
    bundle.network.add(rate_monitor, spike_monitor)
    return bundle, rate_monitor, spike_monitor


def _cpu_run(config, schedule, replay, initial_e, initial_i):
    bundle, rates, spikes = _build(config, schedule, replay, initial_e, initial_i)
    bundle.run()
    snapshot = _snapshot_source(bundle, rates, spikes)
    del bundle, rates, spikes
    gc.collect()
    return snapshot


def _source_checks(snapshot, config, schedule):
    import numpy as np
    indices, times = expected_source_events(config, schedule)
    trace = schedule.packed(config).T
    checks = dict(
        physical_time_grid=np.allclose(snapshot["stimulus_trace_times_ms"], np.arange(trace.shape[1]) * config.dt_ms, rtol=0, atol=1e-9),
        actual_timed_lookup=np.array_equal(snapshot["stimulus_trace_hz"], trace),
        exact_deterministic_source_indices=np.array_equal(snapshot["stimulus_spike_indices"], indices),
        exact_deterministic_source_times=np.allclose(snapshot["stimulus_spike_times_ms"], times, rtol=0, atol=1e-9)
            if snapshot["stimulus_spike_times_ms"].shape == times.shape else False,
        nonselective_drive_zero=np.all(snapshot["stimulus_trace_hz"].reshape(config.batch_size, config.n_choices + 1, -1)[:, -1] == 0))
    checks = {key: bool(value) for key, value in checks.items()}
    return dict(passed=all(checks.values()), checks=checks)


def _explicit_replay_run(config, schedule, replay, initial_e, initial_i):
    """Use independently generated, window-filtered events without TimedArray."""
    import brian2 as br
    from .model import build_network
    indices, times = expected_source_events(config, schedule)
    valid = (times >= config.stim_on_ms) & (times < config.stim_off_ms)
    explicit = {**replay, "stimulus_e": (indices[valid], times[valid])}
    bundle = build_network(config, stimulus_rates_hz=[0.] * config.n_choices,
                           replay=explicit, monitor_state=True)
    bundle.E.V, bundle.I.V = initial_e * br.mV, initial_i * br.mV
    bundle.run()
    snapshot = _snapshot(bundle)
    del bundle
    gc.collect()
    return snapshot


def _isolated_inputs(config, schedule, replay, initial_e, initial_i, trial):
    single = replace(config, batch_size=1)
    selected = {"stimulus_e": None}
    for stream in ("background_e", "background_i"):
        count = config.n_i if stream == "background_i" else config.n_e
        indices, times = replay[stream]
        keep = (indices >= trial * count) & (indices < (trial + 1) * count)
        selected[stream] = (indices[keep] - trial * count, times[keep])
    return (single, RateSchedule(schedule.rates_hz[:, trial:trial + 1], schedule.dt_ms), selected,
            initial_e[trial * config.n_e:(trial + 1) * config.n_e],
            initial_i[trial * config.n_i:(trial + 1) * config.n_i])


def constant_tiled_parity(n_choices=3):
    """Native CPU RNG and physical stimulus gating match the legacy constant API."""
    import numpy as np
    config = WangConfig(n_choices, batch_size=2, duration_ms=20., stim_on_ms=5., stim_off_ms=15.)
    constants = np.arange(2 * n_choices, dtype=np.float64).reshape(2, n_choices) * 7 + 20
    schedule = RateSchedule(np.broadcast_to(constants, (200, 2, n_choices)), .1)
    from .model import build_network
    results = []
    for values in (constants, schedule):
        bundle = build_network(config, stimulus_rates_hz=values, monitor_state=True)
        bundle.run()
        results.append(_snapshot(bundle))
        del bundle
        gc.collect()
    return compare_snapshots(results[0], results[1], config.dt_ms)


def _save_fixture(path, config, schedule, replay, initial_e, initial_i):
    import numpy as np
    arrays = dict(rates_hz=schedule.rates_hz, initial_e_v_mV=initial_e, initial_i_v_mV=initial_i)
    for name in ("background_e", "background_i"):
        arrays[name + "_indices"], arrays[name + "_times_ms"] = replay[name]
    np.savez_compressed(path, **arrays)


def _load_fixture(path, config):
    import numpy as np
    with np.load(path, allow_pickle=False) as data:
        schedule = RateSchedule(data["rates_hz"], config.dt_ms)
        schedule.packed(config)
        replay = {name: (data[name + "_indices"].copy(), data[name + "_times_ms"].copy())
                  for name in ("background_e", "background_i")}
        replay["stimulus_e"] = None
        return schedule, replay, data["initial_e_v_mV"].copy(), data["initial_i_v_mV"].copy()


def run_timed_validation(output_dir, *, n_choices=(3, 4), deadline_seconds=900):
    """Export a source-bound deterministic reference; caller bounds long calls."""
    import brian2 as br
    import numpy as np
    requested = _choices(n_choices)
    started, root = time.monotonic(), _claim_output(output_dir)
    report = dict(schema=SCHEMA, status="running", passed=False, backend="numpy", cases={},
                  source_hashes=source_hashes(), tolerances=TOLERANCES, brian2_version=br.__version__,
                  coverage="full2000 neurons/replica,B2,20ms; actual timed sensory lookup/event path, replayed backgrounds, isolated replicas, native constant/tiled equivalence",
                  not_established=["long-duration stability", "native stochastic CPU/CUDA RNG equality", "vision quality", "human behavioral fit"])
    references = {}
    try:
        if br.__version__ != "2.10.1":
            raise RuntimeError("Pinned Brian2==2.10.1 is required")
        for k in requested:
            if time.monotonic() - started >= deadline_seconds:
                raise TimeoutError("Timed CPU validation deadline exceeded between cases")
            config = WangConfig(k, batch_size=2, duration_ms=20., stim_on_ms=5., stim_off_ms=15.)
            schedule, replay, initial_e, initial_i = fixture(config)
            snapshot = _cpu_run(config, schedule, replay, initial_e, initial_i)
            explicit = _explicit_replay_run(config, schedule, replay, initial_e, initial_i)
            checks = dict(actual_source_protocol=_source_checks(snapshot, config, schedule),
                          actual_timed_input_vs_independent_explicit_events=compare_snapshots(explicit, _neural(snapshot), config.dt_ms),
                          native_constant_vs_tiled=constant_tiled_parity(k))
            for trial in (0, 1):
                isolated = _cpu_run(*_isolated_inputs(config, schedule, replay, initial_e, initial_i, trial))
                checks["replica_" + str(trial) + "_isolation"] = compare_snapshots(
                    _neural(isolated), _trial_snapshot(_neural(snapshot), trial, config), config.dt_ms)
            checks["passed"] = all(value["passed"] for value in checks.values())
            report["cases"][str(k)] = checks
            case_root = root / "cases" / ("K" + str(k))
            case_root.mkdir(parents=True)
            _save_fixture(case_root / "fixture.npz", config, schedule, replay, initial_e, initial_i)
            np.savez_compressed(case_root / "reference.npz", **snapshot)
            references[str(k)] = dict(config=asdict(config), schedule_sha256=schedule.sha256,
                files={name: dict(path=(case_root / name).relative_to(root).as_posix(), sha256=_hash(case_root / name))
                       for name in ("fixture.npz", "reference.npz")})
            _json(root / "report.json", report)
            print("WANG_TIMED_CPU_VALIDATION", k, "passed=" + str(checks["passed"]), flush=True)
        report["passed"] = all(case["passed"] for case in report["cases"].values())
        report["status"] = "passed" if report["passed"] else "failed"
    except Exception as exc:
        report.update(status="failed", passed=False, error=type(exc).__name__ + ": " + str(exc))
    report["elapsed_seconds"] = time.monotonic() - started
    _json(root / "report.json", report)
    _json(root / "reference_manifest.json", dict(schema=REFERENCE_SCHEMA, local_validation_passed=report["passed"],
        local_report_path="report.json", local_report_sha256=_hash(root / "report.json"),
        source_hashes=report["source_hashes"], tolerances=TOLERANCES, cases=references))
    return report


def _load_reference(reference_dir, requested):
    root = Path(reference_dir).resolve()
    manifest = json.loads((root / "reference_manifest.json").read_text(encoding="utf-8"))
    if (manifest.get("schema") != REFERENCE_SCHEMA or manifest.get("local_validation_passed") is not True or
            manifest.get("source_hashes") != source_hashes() or manifest.get("tolerances") != TOLERANCES):
        raise ValueError("Timed CPU reference source/schema/tolerance binding failed")
    report_path = (root / manifest["local_report_path"]).resolve()
    if not report_path.is_relative_to(root) or _hash(report_path) != manifest["local_report_sha256"]:
        raise ValueError("Timed local report identity mismatch")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("passed") is not True or report.get("status") != "passed" or report.get("source_hashes") != source_hashes():
        raise ValueError("Timed local reference did not pass")
    for k in requested:
        if not report.get("cases", {}).get(str(k), {}).get("passed") or str(k) not in manifest["cases"]:
            raise ValueError("Requested timed CPU case is not available/passed")
        for evidence in manifest["cases"][str(k)]["files"].values():
            path = (root / evidence["path"]).resolve()
            if not path.is_relative_to(root) or _hash(path) != evidence["sha256"]:
                raise ValueError("Timed reference file hash/path mismatch")
    return root, manifest


def _debug_sources(build, destination):
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(Path(build).rglob("*")):
            if path.is_file() and (path.suffix in (".cu", ".cpp", ".h") or path.name.lower() == "makefile"):
                archive.write(path, path.relative_to(build).as_posix())


def run_gpu_timed_validation(output_dir, *, reference_dir, n_choices=(3, 4), deadline_seconds=900):
    """CUDA-only timed gate, with zero→nonzero→zero compiled run arguments.

    Always invoke in a fresh child process. The caller must enforce a hard
    compilation/run timeout; this function checks its deadline between builds.
    """
    import brian2 as br
    import brian2cuda
    import numpy as np
    requested = _choices(n_choices)
    root, started = _claim_output(output_dir), time.monotonic()
    report = dict(schema=SCHEMA, status="running", passed=False, backend="cuda_standalone", cases={},
                  source_hashes=source_hashes(), tolerances=TOLERANCES,
                  brian2_version=br.__version__, brian2cuda_version=brian2cuda.__version__)
    try:
        if br.__version__ != "2.10.1" or brian2cuda.__version__ != "1.0b1":
            raise RuntimeError("Timed CUDA gate requires Brian2==2.10.1/Brian2CUDA==1.0b1")
        reference_root, manifest = _load_reference(reference_dir, requested)
        flags = list(br.prefs.devices.cuda_standalone.cuda_backend.extra_compile_args_nvcc)
        br.prefs.devices.cuda_standalone.cuda_backend.extra_compile_args_nvcc = [value for value in flags if value not in ("-use_fast_math", "--use_fast_math")]
        for k in requested:
            if time.monotonic() - started >= deadline_seconds:
                raise TimeoutError("Timed CUDA validation deadline exceeded between cases")
            case = manifest["cases"][str(k)]
            config = WangConfig(**case["config"])
            schedule, replay, initial_e, initial_i = _load_fixture(reference_root / case["files"]["fixture.npz"]["path"], config)
            if schedule.sha256 != case["schedule_sha256"]:
                raise ValueError("Timed fixture schedule content changed")
            with np.load(reference_root / case["files"]["reference.npz"]["path"], allow_pickle=False) as values:
                expected = {name: values[name].copy() for name in values.files}
            zeros = RateSchedule(np.zeros_like(schedule.rates_hz), schedule.dt_ms)
            build = Path(os.environ.get("WANG_BUILD_ROOT", "/kaggle/temp/wang_build")) / ("timed_validation_K" + str(k))
            bundle, rate_monitor, spike_monitor = _build(config, zeros, replay, initial_e, initial_i,
                backend="cuda_standalone", build_directory=build)
            bundle.run()
            br.device.build(directory=str(build), run=False)
            collected = []
            for index, stimulus in enumerate((zeros, schedule, zeros)):
                br.device.run(run_args=bundle.run_args(stimulus), results_directory=f"timed_results_{index}")
                collected.append(_snapshot_source(bundle, rate_monitor, spike_monitor))
            zero_before, actual, zero_after = collected
            parity = compare_snapshots(expected, actual, config.dt_ms)
            checks = dict(cpu_vs_cuda_timed=parity, actual_source_protocol=_source_checks(actual, config, schedule),
                          zero_before_source_protocol=_source_checks(zero_before, config, zeros),
                          zero_after_source_protocol=_source_checks(zero_after, config, zeros),
                          zero_reset_repeatability=compare_snapshots(zero_before, zero_after, config.dt_ms))
            checks.update(batch_size=config.batch_size, config=asdict(config), schedule_sha256=schedule.sha256,
                          passed=all(value["passed"] for value in checks.values()))
            report["cases"][str(k)] = checks
            for label, snapshot in (("timed", actual), ("zero_before", zero_before), ("zero_after", zero_after)):
                np.savez_compressed(root / f"cuda_{label}_K{k}.npz", **snapshot)
            _debug_sources(build, root / f"timed_generated_sources_K{k}.zip")
            _json(root / "report.json", report)
            print("WANG_TIMED_CUDA_VALIDATION", k, "passed=" + str(checks["passed"]), flush=True)
            del bundle, rate_monitor, spike_monitor
            gc.collect()
        report["passed"] = all(case["passed"] for case in report["cases"].values())
        report["status"] = "passed" if report["passed"] else "failed"
    except Exception as exc:
        report.update(status="failed", passed=False, error=type(exc).__name__ + ": " + str(exc))
    report["elapsed_seconds"] = time.monotonic() - started
    _json(root / "report.json", report)
    return report
