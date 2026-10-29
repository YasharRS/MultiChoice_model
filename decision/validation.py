"""Short deterministic, full-size Wang implementation validation.

This module never imports vision or behavioral data.  Local validation compares
the explicit dense LIF graph with the algebraically exact population graph.
It exports the same replay and reference arrays for a separate CUDA subprocess.
Passing this gate establishes short-run implementation parity, not behavioral
validity or the long-duration stability of the twenty-replica experiment.
"""
from __future__ import annotations

from dataclasses import asdict
import gc
import hashlib
import json
import os
from pathlib import Path
import time
import zipfile


SCHEMA = "wang_short_full_spiking_validation_v1"
REFERENCE_SCHEMA = "wang_deterministic_replay_reference_v1"
TOLERANCES = {"voltage_atol_mV": 1e-6, "dimensionless_atol": 1e-9,
              "relative": 1e-7, "time_atol_ms": 1e-9}
STREAMS = ("background_e", "background_i", "stimulus_e")
E_FIELDS = ("V_mV", "gea", "gi", "gen", "xpre", "spre")
I_FIELDS = ("V_mV", "gea", "gi", "gen")


def _hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _claim_output(path):
    root = Path(path).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError("Validation requires a fresh empty directory: " + str(root))
    return root


def _source_hashes():
    root = Path(__file__).resolve().parent
    names = ("config.py", "model.py", "inputs.py", "validation.py", "source_oracle.py", "reference/wang-2002.py")
    return {name: _hash(root / name) for name in names if (root / name).is_file()}


def _canonical_stream(indices, times_ms):
    import numpy as np
    indices = np.asarray(indices, dtype=np.int32)
    times_ms = np.asarray(times_ms, dtype=np.float64)
    if indices.shape != times_ms.shape or indices.ndim != 1:
        raise ValueError("Replay indices and times must be matching vectors")
    order = np.lexsort((indices, times_ms))
    return indices[order], times_ms[order]


def deterministic_replay(config, seed=None):
    """Small, explicit source-event tape; no native RNG is used in the graph.

    Background tapes use the supplied script's one-event-per-step Bernoulli
    semantics.  Forced initial spikes below test delayed recurrent pathways.
    The short fixture uses an explicitly shortened 5--15 ms stimulus interval;
    it is not the later 50--2000 ms production protocol.
    """
    import numpy as np
    if config.batch_size != 1:
        raise ValueError("Create single-replica tapes before batching them")
    rng = np.random.default_rng(config.seed if seed is None else seed)
    steps = int(round(config.duration_ms / config.dt_ms))
    if not np.isclose(steps * config.dt_ms, config.duration_ms):
        raise ValueError("Fixture duration must be an integer number of steps")
    times = np.arange(steps, dtype=np.float64) * config.dt_ms
    rates_e = np.full(config.n_e, 2400.0)
    rates_e[:config.n_choices * config.pool_size] = 2392.0
    replay = {}
    for name, rates in (("background_e", rates_e),
                        ("background_i", np.full(config.n_i, 2400.0))):
        events = rng.random((steps, len(rates))) < rates[None, :] * config.dt_ms / 1000
        ticks, indices = np.nonzero(events)
        replay[name] = _canonical_stream(indices, times[ticks])
    # A deliberately explicit, simultaneous volley exercises the stimulus
    # pathway without pretending to test the backend's native Poisson RNG.
    selected = np.arange(config.n_choices * config.pool_size, dtype=np.int32)
    tick_on = int(round(config.stim_on_ms / config.dt_ms))
    tick_next = tick_on + 2
    ticks = [tick for tick in (tick_on, tick_next) if tick * config.dt_ms < min(config.stim_off_ms, config.duration_ms)]
    replay["stimulus_e"] = _canonical_stream(
        np.tile(selected, len(ticks)), np.repeat(np.asarray(ticks) * config.dt_ms, len(selected)))
    initial_e = -70 + rng.uniform(0, 2, config.n_e)
    initial_i = -70 + rng.uniform(0, 2, config.n_i)
    # Above-threshold cells fire at t=0; all other initial voltages follow the
    # supplied initialization. These cells exercise delay, reset and refractory
    # semantics even if a short ordinary background run has few output spikes.
    initial_e[np.arange(config.n_choices + 1) * config.pool_size] = -49.0
    initial_i[0] = -49.0
    return replay, initial_e, initial_i


def _snapshot(bundle):
    import numpy as np
    import brian2 as br
    data = bundle.collect()
    result = {"pool_times_ms": np.asarray(data["time_ms"], dtype=np.float64).copy(),
              "pool_counts": np.asarray(data["pool_counts"]).copy()}
    for prefix, raster in (("e", data["raster"]), ("i", data["raster_i"])):
        result[prefix + "_spike_indices"], result[prefix + "_spike_times_ms"] = _canonical_stream(
            raster["indices"], raster["times_ms"])
        monitor = bundle.monitors["excitatory_state" if prefix == "e" else "inhibitory_state"]
        result[prefix + "_state_indices"] = np.asarray(monitor.record, dtype=np.int32).copy()
        result[prefix + "_state_times_ms"] = np.asarray(monitor.t[:] / br.ms, dtype=np.float64).copy()
        for field in E_FIELDS if prefix == "e" else I_FIELDS:
            values = monitor.V[:] / br.mV if field == "V_mV" else getattr(monitor, field)[:]
            result[prefix + "_state_" + field] = np.asarray(values, dtype=np.float64).copy()
    return result


def compare_snapshots(reference, candidate, dt_ms=.1):
    """Apply fixed physical-unit tolerances and exact discretized spike checks."""
    import numpy as np
    errors, measurements = [], {}
    if set(reference) != set(candidate):
        return {"passed": False, "errors": ["Snapshot keys differ"], "measurements": {}}
    for name, expected in reference.items():
        actual = np.asarray(candidate[name])
        expected = np.asarray(expected)
        if actual.shape != expected.shape:
            errors.append(name + ": shape mismatch")
            continue
        if not np.isfinite(expected).all() or not np.isfinite(actual).all():
            errors.append(name + ": nonfinite values")
            continue
        if name.endswith("_spike_times_ms"):
            ticks_expected = np.rint(expected / dt_ms).astype(np.int64)
            ticks_actual = np.rint(actual / dt_ms).astype(np.int64)
            ok = (np.allclose(expected, ticks_expected * dt_ms, rtol=0, atol=TOLERANCES["time_atol_ms"])
                  and np.allclose(actual, ticks_actual * dt_ms, rtol=0, atol=TOLERANCES["time_atol_ms"])
                  and np.array_equal(ticks_expected, ticks_actual))
        elif name.endswith("_indices") or name == "pool_counts":
            ok = np.array_equal(expected, actual)
        else:
            atol = (TOLERANCES["voltage_atol_mV"] if name.endswith("V_mV") else
                    TOLERANCES["time_atol_ms"] if "times_ms" in name else TOLERANCES["dimensionless_atol"])
            rtol = 0 if "times_ms" in name else TOLERANCES["relative"]
            ok = np.allclose(expected, actual, rtol=rtol, atol=atol)
            measurements[name + "_max_abs"] = float(np.max(np.abs(expected - actual))) if actual.size else 0.0
        if not ok:
            errors.append(name + ": exceeds predeclared parity tolerance")
    return {"passed": not errors, "errors": errors, "measurements": measurements}


def _run_case(config, replay, initial_e, initial_i, *, backend="numpy",
              implementation="population_exact", build_directory=None):
    import brian2 as br
    from .model import build_network
    if backend != "numpy":
        # Each K is an independent graph; discard any previous standalone queue.
        try:
            br.get_device().reinit()
        except (AttributeError, NotImplementedError):
            pass
    bundle = build_network(config, backend=backend, replay=replay, monitor_state=True,
                           build_directory=build_directory, implementation=implementation)
    bundle.E.V = initial_e * br.mV
    bundle.I.V = initial_i * br.mV
    bundle.run()
    if backend != "numpy":
        br.device.build(run=True, directory=str(build_directory), clean=False)
    snapshot, schedule = _snapshot(bundle), bundle.schedule
    del bundle
    gc.collect()
    return snapshot, schedule


def _trial_snapshot(snapshot, trial, config):
    import numpy as np
    result = {"pool_times_ms": snapshot["pool_times_ms"].copy(),
              "pool_counts": snapshot["pool_counts"][trial:trial + 1].copy()}
    for prefix, count, fields in (("e", config.n_e, E_FIELDS), ("i", config.n_i, I_FIELDS)):
        indices = snapshot[prefix + "_spike_indices"]
        keep = (indices >= trial * count) & (indices < (trial + 1) * count)
        result[prefix + "_spike_indices"] = indices[keep] - trial * count
        result[prefix + "_spike_times_ms"] = snapshot[prefix + "_spike_times_ms"][keep].copy()
        recorded = snapshot[prefix + "_state_indices"]
        keep = (recorded >= trial * count) & (recorded < (trial + 1) * count)
        result[prefix + "_state_indices"] = recorded[keep] - trial * count
        result[prefix + "_state_times_ms"] = snapshot[prefix + "_state_times_ms"].copy()
        for field in fields:
            result[prefix + "_state_" + field] = snapshot[prefix + "_state_" + field][keep].copy()
    return result


def _batch_inputs(first, second, config):
    import numpy as np
    replay = {}
    for name in STREAMS:
        n = config.n_i if name == "background_i" else config.n_e
        a, b = first[0][name], second[0][name]
        replay[name] = _canonical_stream(np.concatenate((a[0], b[0] + n)), np.concatenate((a[1], b[1])))
    return replay, np.concatenate((first[1], second[1])), np.concatenate((first[2], second[2]))


def _category_permutation(config):
    import numpy as np
    permutation = np.arange(config.n_choices)
    permutation[0], permutation[-1] = permutation[-1], permutation[0]
    mapping = np.arange(config.n_e)
    for old, new in enumerate(permutation):
        mapping[old * config.pool_size:(old + 1) * config.pool_size] = (
            new * config.pool_size + np.arange(config.pool_size))
    return permutation, mapping


def _permute_inputs(inputs, mapping):
    import numpy as np
    replay, e, i = inputs
    changed = {name: _canonical_stream(mapping[values[0]] if name != "background_i" else values[0], values[1])
               for name, values in replay.items()}
    initial_e = np.empty_like(e)
    initial_e[mapping] = e
    return changed, initial_e, i.copy()


def _undo_category_permutation(snapshot, permutation, mapping):
    import numpy as np
    result = {key: value.copy() for key, value in snapshot.items()}
    inverse = np.argsort(mapping)
    result["e_spike_indices"], result["e_spike_times_ms"] = _canonical_stream(
        inverse[result["e_spike_indices"]], result["e_spike_times_ms"])
    records = inverse[result["e_state_indices"]]
    order = np.argsort(records)
    result["e_state_indices"] = records[order]
    for field in E_FIELDS:
        result["e_state_" + field] = result["e_state_" + field][order]
    result["pool_counts"] = result["pool_counts"][:, permutation, :]
    return result


def _microscopic_checks(snapshot, config):
    """Check independently known source semantics, beyond graph agreement."""
    import numpy as np
    checks = {}
    for prefix, refractory_ms in (("e", 2.), ("i", 1.)):
        times = snapshot[prefix + "_state_times_ms"]
        ticks = np.rint(times / config.dt_ms).astype(int)
        rows = snapshot[prefix + "_state_indices"]
        row = int(np.flatnonzero(rows == 0)[0])
        spikes = snapshot[prefix + "_spike_times_ms"][snapshot[prefix + "_spike_indices"] == 0]
        checks[prefix + "_forced_initial_spike"] = bool(np.any(np.isclose(spikes, 0, atol=1e-9)))
        checks[prefix + "_refractory_suppresses_repeated_spikes"] = bool(
            not np.any((spikes > 1e-9) & (spikes < refractory_ms - 1e-9)))
        # Voltage is reset at t=0, then continues integrating while refractory.
        values = snapshot[prefix + "_state_V_mV"][row]
        early = (ticks > 0) & (times < refractory_ms - 1e-9)
        checks[prefix + "_voltage_integrates_during_refractory"] = bool(
            early.any() and np.any(np.abs(values[early] + 55) > 1e-6))
    times = snapshot["e_state_times_ms"]
    ticks = np.rint(times / config.dt_ms).astype(int)
    row = int(np.flatnonzero(snapshot["e_state_indices"] == 0)[0])
    x = snapshot["e_state_xpre"][row]
    s = snapshot["e_state_spre"][row]
    gen = snapshot["e_state_gen"][row]
    gi = snapshot["e_state_gi"][row]
    delay_tick = int(round(.5 / config.dt_ms))
    def first_positive(values):
        where = np.flatnonzero(values > 1e-12)
        return int(ticks[where[0]]) if len(where) else -1
    checks["self_nmda_arrives_after_point5_ms"] = first_positive(x) == delay_tick
    checks["simultaneous_inhibitory_event_arrives_after_point5_ms"] = first_positive(gi) == delay_tick
    checks["nmda_gate_follows_delayed_rise"] = first_positive(s) == delay_tick + 1
    checks["nmda_current_uses_start_of_step_gate"] = first_positive(gen) == delay_tick + 2
    return {"passed": all(checks.values()), "checks": checks,
            "first_positive_ticks": {"xpre": first_positive(x), "spre": first_positive(s),
                                     "gen": first_positive(gen), "gi": first_positive(gi)}}


def _save_reference(root, config, inputs, snapshot, *, other_inputs, batch_snapshot):
    import numpy as np
    directory = root / ("K" + str(config.n_choices))
    directory.mkdir(parents=True, exist_ok=True)
    for name, tape in (("replay.npz", inputs), ("other_replay.npz", other_inputs)):
        replay, initial_e, initial_i = tape
        arrays = {"initial_e_v_mV": initial_e, "initial_i_v_mV": initial_i}
        for stream, (indices, times) in replay.items():
            arrays[stream + "_indices"], arrays[stream + "_times_ms"] = indices, times
        np.savez_compressed(directory / name, **arrays)
    np.savez_compressed(directory / "reference.npz", **snapshot)
    np.savez_compressed(directory / "batch2_reference.npz", **batch_snapshot)
    return {"config": asdict(config), "full_neurons_per_trial": config.n_e + config.n_i,
            "files": {name: {"path": (directory / name).relative_to(root).as_posix(),
                             "sha256": _hash(directory / name)}
                      for name in ("replay.npz", "other_replay.npz", "reference.npz", "batch2_reference.npz")}}


def run_validation(output_dir, *, duration_ms=20., seed=1729, deadline_seconds=900):
    """Run local NumPy dense/exact gates and export deterministic CUDA evidence.

    The outer caller must enforce a wall timeout: a blocking Brian execution
    cannot be interrupted by this cooperative per-case deadline check.
    """
    import brian2 as br
    from .config import WangConfig
    started = time.monotonic()
    root = _claim_output(output_dir)
    report = {"schema": SCHEMA, "status": "running", "passed": False,
              "backend": "numpy", "brian2_version": br.__version__,
              "tolerances": TOLERANCES, "source_hashes": _source_hashes(),
              "coverage": f"full N=2000, deterministic {duration_ms:g}ms transient; literal supplied-script binary oracle, dense/exact, delay, scheduling, refractory, B2 isolation/permutation",
              "not_established": ["long-duration stability", "native Poisson CPU/GPU RNG parity",
                                  "twenty-replica production performance", "vision or human behavioral fit"],
              "cases": {}}
    references = {}
    try:
        if br.__version__ != "2.10.1":
            raise RuntimeError("Validation requires pinned Brian2==2.10.1")
        if duration_ms < 16 or duration_ms > 100:
            raise ValueError("Short validation duration must be in [16,100] ms")
        for k in (2, 3, 4):
            if time.monotonic() - started >= deadline_seconds:
                raise TimeoutError("Local validation deadline exceeded between cases")
            cfg = WangConfig(k, batch_size=1, duration_ms=duration_ms,
                             stim_on_ms=5., stim_off_ms=15., seed=seed)
            inputs = deterministic_replay(cfg)
            dense, dense_schedule = _run_case(cfg, *inputs, implementation="dense")
            exact, exact_schedule = _run_case(cfg, *inputs)
            case = {"dense_vs_population_exact": compare_snapshots(dense, exact, cfg.dt_ms),
                    "source_semantics": _microscopic_checks(dense, cfg),
                    "dense_schedule": dense_schedule, "population_exact_schedule": exact_schedule}
            if k == 2:
                from .source_oracle import run_source_oracle
                original = run_source_oracle(cfg, *inputs)
                case["supplied_script_vs_dense"] = compare_snapshots(original, dense, cfg.dt_ms)
            other = deterministic_replay(cfg, seed=seed + 101)
            batch_cfg = WangConfig(k, batch_size=2, duration_ms=duration_ms,
                                   stim_on_ms=5., stim_off_ms=15., seed=seed)
            ab, _ = _run_case(batch_cfg, *_batch_inputs(inputs, other, cfg))
            ba, _ = _run_case(batch_cfg, *_batch_inputs(other, inputs, cfg))
            case["batch2_first_isolation"] = compare_snapshots(exact, _trial_snapshot(ab, 0, cfg), cfg.dt_ms)
            case["batch2_swapped_isolation"] = compare_snapshots(exact, _trial_snapshot(ba, 1, cfg), cfg.dt_ms)
            case["batch2_other_permutation"] = compare_snapshots(_trial_snapshot(ab, 1, cfg), _trial_snapshot(ba, 0, cfg), cfg.dt_ms)
            permutation, mapping = _category_permutation(cfg)
            permuted, _ = _run_case(cfg, *_permute_inputs(inputs, mapping))
            case["category_permutation"] = compare_snapshots(exact, _undo_category_permutation(permuted, permutation, mapping), cfg.dt_ms)
            case["passed"] = all(v["passed"] for v in case.values() if isinstance(v, dict) and "passed" in v)
            report["cases"][str(k)] = case
            references[str(k)] = _save_reference(root / "replay_reference", cfg, inputs, dense,
                                                  other_inputs=other, batch_snapshot=ab)
            _json(root / "report.json", report)
            print("WANG_LOCAL_VALIDATION", k, "passed=" + str(case["passed"]), flush=True)
        report.update(passed=all(case["passed"] for case in report["cases"].values()))
        report["status"] = "passed" if report["passed"] else "failed"
    except Exception as exc:
        report.update(status="failed", passed=False, error=type(exc).__name__ + ": " + str(exc))
    report["elapsed_seconds"] = time.monotonic() - started
    _json(root / "report.json", report)
    _json(root / "replay_reference/reference_manifest.json", {
        "schema": REFERENCE_SCHEMA, "local_validation_passed": report["passed"],
        "local_report_path": "../report.json", "local_report_sha256": _hash(root / "report.json"),
        "source_hashes": report["source_hashes"], "tolerances": TOLERANCES,
        "brian2_version": br.__version__, "cases": references})
    return report


def _load_reference(reference_dir):
    root = Path(reference_dir).resolve()
    if not (root / "reference_manifest.json").is_file():
        root /= "replay_reference"
    manifest = json.loads((root / "reference_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != REFERENCE_SCHEMA or manifest.get("local_validation_passed") is not True:
        raise ValueError("A passing local deterministic reference is required")
    report = root / manifest["local_report_path"]
    if _hash(report) != manifest["local_report_sha256"]:
        raise ValueError("Local validation report SHA256 mismatch")
    local = json.loads(report.read_text(encoding="utf-8"))
    if local.get("passed") is not True or set(local.get("cases", {})) != {"2", "3", "4"}:
        raise ValueError("Local gate must cover binary, three-choice and four-choice circuits")
    if manifest.get("source_hashes") != _source_hashes() or manifest.get("tolerances") != TOLERANCES:
        raise ValueError("Model/validation source or declared tolerances differ from the local reference")
    return root, manifest


def run_gpu_validation(output_dir, *, reference_dir, deadline_seconds=600, n_choices=(2, 3, 4)):
    """CUDA-only parity in a fresh subprocess; caller enforces blocking timeout."""
    import numpy as np
    import brian2 as br
    import brian2cuda
    from .config import WangConfig
    started = time.monotonic()
    root = _claim_output(output_dir)
    report = {"schema": SCHEMA, "status": "running", "passed": False,
              "backend": "cuda_standalone", "cases": {}, "tolerances": TOLERANCES,
              "brian2_version": br.__version__, "brian2cuda_version": brian2cuda.__version__}
    try:
        if br.__version__ != "2.10.1":
            raise RuntimeError("CUDA parity requires Brian2==2.10.1")
        requested = tuple(n_choices)
        if not requested or 2 not in requested or any(k not in (2, 3, 4) for k in requested) or len(set(requested)) != len(requested):
            raise ValueError("Validate binary plus distinct requested target choice counts")
        reference_root, manifest = _load_reference(reference_dir)
        # Fast math changes exp/division semantics; do not use it for reference parity.
        flags = list(br.prefs.devices.cuda_standalone.cuda_backend.extra_compile_args_nvcc)
        br.prefs.devices.cuda_standalone.cuda_backend.extra_compile_args_nvcc = [
            flag for flag in flags if flag not in ("-use_fast_math", "--use_fast_math")]
        for k in requested:
            if time.monotonic() - started >= deadline_seconds:
                raise TimeoutError("CUDA validation deadline exceeded between cases")
            case = manifest["cases"][str(k)]
            paths = {}
            for role, spec in case["files"].items():
                path = (reference_root / spec["path"]).resolve()
                if not path.is_relative_to(reference_root) or _hash(path) != spec["sha256"]:
                    raise ValueError("Deterministic reference file identity mismatch")
                paths[role] = path
            def load_tape(path):
                with np.load(path, allow_pickle=False) as data:
                    replay = {name: (data[name + "_indices"].copy(), data[name + "_times_ms"].copy()) for name in STREAMS}
                    return replay, data["initial_e_v_mV"].copy(), data["initial_i_v_mV"].copy()
            inputs = load_tape(paths["replay.npz"])
            with np.load(paths["reference.npz"], allow_pickle=False) as data:
                dense_expected = {name: data[name].copy() for name in data.files}
            config = WangConfig(**case["config"])
            if k == 2:
                expected = dense_expected
                replay, initial_e, initial_i = inputs
            else:
                # The target compile is B2, replacing rather than adding to a
                # target B1 compile. Different tapes exercise CUDA replica
                # indexing; the CPU gate already verified B2 against isolated
                # and swapped single-trial references.
                other = load_tape(paths["other_replay.npz"])
                replay, initial_e, initial_i = _batch_inputs(inputs, other, config)
                config = WangConfig(**{**case["config"], "batch_size": 2})
                with np.load(paths["batch2_reference.npz"], allow_pickle=False) as data:
                    expected = {name: data[name].copy() for name in data.files}
            build_directory = Path(os.environ.get("WANG_BUILD_ROOT", "/kaggle/temp/wang_build")) / ("validation_K" + str(k))
            actual, schedule = _run_case(config, replay, initial_e, initial_i, backend="cuda_standalone",
                                         build_directory=build_directory)
            parity = compare_snapshots(expected, actual, config.dt_ms)
            semantics = _microscopic_checks(actual, config)
            first_trial = _trial_snapshot(actual, 0, config) if config.batch_size == 2 else actual
            dense_parity = compare_snapshots(dense_expected, first_trial, config.dt_ms)
            # Publish generated source for audit, not binary/object/static-array
            # copies from the temporary compiler workspace.
            source_archive = root / ("validation_generated_sources_K" + str(k) + ".zip")
            with zipfile.ZipFile(source_archive, "w", zipfile.ZIP_DEFLATED) as archive:
                for path in sorted(build_directory.rglob("*")):
                    if path.is_file() and (path.suffix in (".cu", ".cpp", ".h") or path.name.lower() == "makefile"):
                        archive.write(path, path.relative_to(build_directory).as_posix())
            report["cases"][str(k)] = {"canonical_cpu_vs_cuda_population_exact": parity,
                                         "dense_trial0_vs_cuda_population_exact": dense_parity,
                                         "batch_size": config.batch_size,
                                         "distinct_replay_batch2_isolation": parity["passed"] if config.batch_size == 2 else None,
                                         "source_semantics": semantics, "schedule": schedule,
                                         "generated_source_archive_sha256": _hash(source_archive),
                                         "passed": parity["passed"] and dense_parity["passed"] and semantics["passed"]}
            np.savez_compressed(root / ("cuda_snapshot_K" + str(k) + ".npz"), **actual)
            _json(root / "report.json", report)
            print("WANG_GPU_VALIDATION", k, "passed=" + str(report["cases"][str(k)]["passed"]), flush=True)
        report["passed"] = all(v["passed"] for v in report["cases"].values())
        report["status"] = "passed" if report["passed"] else "failed"
    except Exception as exc:
        report.update(status="failed", passed=False, error=type(exc).__name__ + ": " + str(exc))
    report["elapsed_seconds"] = time.monotonic() - started
    _json(root / "report.json", report)
    return report
