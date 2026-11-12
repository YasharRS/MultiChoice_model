"""Recover the sealed K4 CPU operating control with durable array serialization."""

from argparse import ArgumentParser
from dataclasses import replace
import gc
import json
import os
from pathlib import Path
from time import monotonic, process_time
from zipfile import BadZipFile, ZIP_STORED, ZipFile

from tools import validate_goal40_k4_reservoir_operating_controls as locked

import numpy as np


SCHEMA = "goal40_K4_reservoir_local_operating_controls_recovery_v1"
ORIGINAL = locked.OUT / "k4_nmda_reservoir_operating_registration_01.json"
ORIGINAL_SHA = "78fd1f630c5232f13577dc6bfdaab9231389d4fa3604d8bc353961cd2d0a3072"
PREVIOUS = locked.OUT / "k4_nmda_reservoir_operating_cpu_03"
PROTECTED = PREVIOUS / "protected_background.npz"
PROTECTED_SHA = "20db19e119f176cfe75cbf9144b991140e98f8c531dce7336dee8a6e4d256733"
PROTECTED_SUMMARY_SHA = "cea54f20af3ff34a5acc73057c30b46a87c7556eb609a8e6f665c20939e8cb71"
PREFIX = locked.OUT / "k4_nmda_reservoir_operating_prefix_01.json"
WINDOWS = locked.OUT / "k4_nmda_reservoir_operating_windows_crash_01.json"
INTERRUPTION = locked.OUT / "k4_nmda_reservoir_operating_technical_interruption_01.json"
PAIRED = ("initial_e_mV", "initial_i_mV", *(f"input_{name}_counts" for name in locked.STREAMS))
CONFIG = locked.CONFIG
SERIALIZER_PROOF = locked.OUT / "k4_nmda_reservoir_operating_serializer_tests_02/report.json"
RASTER_FIELDS = ("indices", "times_ms", "trial_ids", "pool_ids")


def validate_payload(payload, config=CONFIG):
    """Check the entire array contract without relying on model or ZIP metadata."""
    steps = round(config.duration_ms / config.dt_ms)
    size_e, size_i = config.batch_size * config.n_e, config.batch_size * config.n_i
    fixed = {
        "time_ms": ((steps,), "float64"),
        "pool_counts": ((config.batch_size, config.n_choices, steps), "uint32"),
        "initial_e_mV": ((size_e,), "float64"),
        "initial_i_mV": ((size_i,), "float64"),
        "input_background_e_counts": ((size_e,), "int32"),
        "input_background_i_counts": ((size_i,), "int32"),
        "input_stimulus_e_counts": ((size_e,), "int32"),
    }
    raster = {f"{prefix}_{field}" for prefix in ("raster", "raster_i") for field in RASTER_FIELDS}
    locked.require(set(payload) == set(fixed) | raster, "Missing or unexpected native checkpoint arrays")
    for name, (shape, dtype) in fixed.items():
        value = payload[name]
        locked.require(value.shape == shape and value.dtype == np.dtype(dtype),
                       f"Invalid native shape or dtype for {name}")
        locked.require(np.isfinite(value).all(), f"Nonfinite native state in {name}")
        if name.startswith("input_"):
            locked.require(np.all(value >= 0), f"Negative input count in {name}")
    clock = np.arange(steps, dtype=np.float64) * config.dt_ms
    locked.require(np.allclose(payload["time_ms"], clock, atol=1e-9, rtol=0), "Invalid native checkpoint clock")
    for prefix, size, excitatory in (("raster", config.n_e, True), ("raster_i", config.n_i, False)):
        indices, times, trials, pools = (payload[f"{prefix}_{name}"] for name in RASTER_FIELDS)
        locked.require(
            indices.ndim == 1 and indices.shape == times.shape == trials.shape == pools.shape
            and indices.dtype == trials.dtype == pools.dtype == np.dtype("int32")
            and times.dtype == np.dtype("float64") and np.isfinite(times).all()
            and np.all((indices >= 0) & (indices < config.batch_size * size))
            and np.all((times >= 0) & (times < config.duration_ms)) and np.all(np.diff(times) >= 0)
            and np.array_equal(trials, indices // size),
            f"Invalid native raster alignment for {prefix}",
        )
        expected_pools = (np.minimum((indices % size) // config.pool_size, config.n_choices)
                          if excitatory else np.full(indices.shape, -1, dtype=np.int32))
        locked.require(np.array_equal(pools, expected_pools), f"Invalid native raster pools for {prefix}")
        ticks = np.rint(times / config.dt_ms).astype(np.int64)
        locked.require(np.allclose(times, ticks * config.dt_ms, atol=1e-9, rtol=0), "Raster is off native clock")
        if excitatory:
            selected = (trials == 0) & (pools < config.n_choices)
            flat = pools[selected].astype(np.int64) * steps + ticks[selected]
            counts = np.bincount(flat, minlength=config.n_choices * steps).reshape(config.n_choices, steps)
            locked.require(np.array_equal(counts, payload["pool_counts"][0]),
                           "Slot 0 excitatory raster and population counts do not reconcile")


def load_archive(path, *, config=CONFIG, stored=False):
    with ZipFile(path) as archive:
        entries = archive.infolist()
        locked.require(len({entry.filename for entry in entries}) == len(entries), "Duplicate checkpoint members")
        locked.require(archive.testzip() is None, "Checkpoint CRC failure")
        if stored:
            locked.require(all(entry.compress_type == ZIP_STORED for entry in entries), "Compressed recovery checkpoint")
    with np.load(path, allow_pickle=False) as archive:
        payload = {name: archive[name] for name in archive.files}
    validate_payload(payload, config)
    return payload


def prior_partial(labels):
    checkpoint = locked.binding(PROTECTED)
    summary_file = locked.binding(PROTECTED.with_suffix(".json"))
    locked.require(checkpoint["sha256"] == PROTECTED_SHA and summary_file["sha256"] == PROTECTED_SUMMARY_SHA,
                   "Prior protected archive or summary hash changed")
    with ZipFile(PROTECTED) as archive:
        locked.require(archive.testzip() is None, "Prior protected archive CRC changed")
    with np.load(PROTECTED, allow_pickle=False) as archive:
        payload = {name: archive[name] for name in archive.files}
    saved = locked.read(PROTECTED.with_suffix(".json"))
    blank = locked.summarize("background", labels, payload)
    locked.require(saved == dict(arm="protected", case="background", measured=blank, artifact=checkpoint),
                   "Prior counts-only protected blank diagnostic changed")
    invalid_raster_rows = {}
    for prefix, size in (("raster", CONFIG.n_e), ("raster_i", CONFIG.n_i)):
        indices, trials = (payload[f"{prefix}_{name}"] for name in ("indices", "trial_ids"))
        invalid_raster_rows[prefix] = int(np.count_nonzero(trials != indices // size))
    locked.require(invalid_raster_rows == {"raster": 4373, "raster_i": 6754},
                   "Prior corrupted rasters do not match the documented failure")
    return dict(archive=checkpoint, summary=summary_file, counts_only_blank=blank,
                raster_trial_mismatches=invalid_raster_rows, eligible_for_recovery=False)


def registration():
    original = locked.binding(ORIGINAL)
    locked.require(original["sha256"] == ORIGINAL_SHA and locked.read(ORIGINAL) == locked.registration(),
                   "Original operating registration changed")
    serializer = locked.read(SERIALIZER_PROOF)
    source = locked.binding(__file__)
    locked.require(serializer["status"] == "serializer_roundtrip_verified" and serializer["source"] == source,
                   "Expected passed serializer fixture for this source")
    for key in ("protected", "reservoir"):
        artifact = serializer[key]["archive"]
        locked.require(locked.binding(artifact["path"]) == artifact, "Serializer fixture archive changed")
    partial = prior_partial(locked.schedules()[1])
    failures = [INTERRUPTION, WINDOWS, locked.OUT / "k4_nmda_reservoir_operating_cpu_02.stderr.log",
                PREVIOUS / "progress.jsonl", PREVIOUS / "reservoir_background.npz"]
    return dict(schema=SCHEMA, status="locked_before_recovery", source=source, original=original,
                recovery="Owned C-order arrays captured while the model is live, then atomic uncompressed NPZ",
                serializer_proof=locked.binding(SERIALIZER_PROOF), preserved_partial_diagnostic=partial,
                preserved_failed_attempts=[locked.binding(path) for path in failures],
                completed_original_simulations_reused=[],
                plan=[[case, arm] for case in locked.CASES for arm in locked.ARMS],
                native_image_paths=0, human_rows=0, held_outcomes_read=False, cuda_run=False)


def owned_array(value):
    array = np.array(value, order="C", copy=True)
    locked.require(array.flags.owndata and array.flags.c_contiguous and not array.dtype.hasobject,
                   "Could not detach model array from native storage")
    return array


def simulate(builder, config, schedule, emit, deadline):
    import brian2 as br
    from decision.runner import _array_payload

    model = builder(config, stimulus_rates_hz=schedule)
    initial = {"initial_e_mV": owned_array(model.E.V[:] / br.mV),
               "initial_i_mV": owned_array(model.I.V[:] / br.mV)}
    monitors = {name: br.SpikeMonitor(model.objects[name], record=False, name="sealed_input_" + name)
                for name in locked.STREAMS}
    model.network.add(*monitors.values())

    def progress(elapsed, completed, start, duration):
        emit("integrating", simulation_completed=float(completed), brian_elapsed_seconds=float(elapsed / br.second))
        if monotonic() > deadline:
            raise TimeoutError("K4 local CPU operating-control watchdog")

    model.run(report=progress, report_period=12 * br.second)
    emit("capturing_owned_arrays")
    arrays = {name: owned_array(value) for name, value in _array_payload(model.collect()).items()}
    arrays.update(initial)
    arrays.update({f"input_{name}_counts": owned_array(monitor.count[:]) for name, monitor in monitors.items()})
    validate_payload(arrays, config)
    del model, monitors
    gc.collect()
    validate_payload(arrays, config)
    return arrays


def save_checkpoint(path, payload, config=CONFIG):
    locked.require(not path.exists(), "Checkpoint destination already exists")
    temporary = path.with_suffix(".npz.partial")
    with temporary.open("xb") as stream:
        np.savez(stream, **payload)
        stream.flush()
        os.fsync(stream.fileno())
    replay = load_archive(temporary, config=config, stored=True)
    locked.require(all(np.array_equal(replay[name], value) for name, value in payload.items()),
                   "Recovery round trip changed a native array")
    before = locked.binding(temporary)["sha256"]
    temporary.rename(path)
    after = locked.binding(path)
    locked.require(after["sha256"] == before, "Recovery checkpoint bytes changed during commit")
    return after, replay


def run(lock, digest, output):
    import brian2 as br
    from decision.goal40_nmda_reservoir import build_reservoir_network

    reference = locked.binding(lock)
    locked.require(reference["sha256"] == digest and locked.read(lock) == registration(),
                   "Use the exact recovery registration")
    locked.require(br.__version__ == "2.10.1" and output.resolve().parent == locked.OUT.resolve(),
                   "Expected pinned local Brian2 runtime and fresh Goal40 output")
    output.mkdir(exist_ok=False)
    progress_log = output / "progress.jsonl"
    programs, labels = locked.schedules()
    started, cpu = monotonic(), process_time()
    deadline = started + locked.WATCHDOG_SECONDS
    records, files = {arm: {} for arm in locked.ARMS}, {}
    report = dict(schema=SCHEMA, registration=reference, original=locked.binding(ORIGINAL), backend="numpy",
                  completed=False, python_brian_version=br.__version__, pid=os.getpid(), native_image_paths=0,
                  human_rows=0, held_outcomes_read=False, cuda_run=False, files=files, arms=records)
    builders = (locked.build_recurrence_network, lambda config, **kw: build_reservoir_network(
        config, pair=locked.PAIR, pair_fraction=locked.FRACTION, **kw))

    def emit(status, **more):
        event = dict(status=status, pid=os.getpid(), wall_seconds=monotonic() - started, **more)
        line = json.dumps(event, allow_nan=False)
        with progress_log.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(line + "\n")
        print(line, flush=True)

    try:
        with locked.reserve(locked.OUT.parent / "cpu_fit_slots", timeout=120):
            for case in locked.CASES:
                comparison_inputs = {}
                for arm, builder in zip(locked.ARMS, builders, strict=True):
                    emit("begin", case=case, arm=arm)
                    payload = simulate(builder, CONFIG, programs[case],
                                       lambda status, **info: emit(status, case=case, arm=arm, **info), deadline)
                    summary = locked.summarize(case, labels, payload)
                    emit("saving_uncompressed_checkpoint", case=case, arm=arm)
                    path = output / f"{arm}_{case}.npz"
                    files[path.stem], replay = save_checkpoint(path, payload)
                    locked.require(locked.summarize(case, labels, replay) == summary,
                                   "Recovery round trip changed the locked summary")
                    records[arm][case] = summary
                    if arm == "protected":
                        comparison_inputs = {name: payload[name] for name in PAIRED}
                    else:
                        parity = {name: bool(np.array_equal(payload[name], comparison_inputs[name])) for name in PAIRED}
                        summary["paired_inputs_equal"] = parity
                        locked.require(all(parity.values()), "Native CPU random input count or initial state parity failed")
                    summary_file = path.with_suffix(".json")
                    locked.write(summary_file, dict(case=case, arm=arm, measured=summary, artifact=files[path.stem]))
                    files[summary_file.stem + "_summary"] = locked.binding(summary_file)
                    emit("finished", case=case, arm=arm, choices=summary["choices"], timeouts=summary["timeouts"])
        report.update(status="completed_local_operating_controls", completed=True, comparison=locked.compare(records))
    except Exception as error:
        report.update(status="local_operating_controls_incomplete",
                      error=dict(type=type(error).__name__, message=str(error)))
        emit("incomplete", **report["error"])
        raise
    finally:
        report.update(wall_seconds=monotonic() - started, process_cpu_seconds=process_time() - cpu)
        locked.write(output / "report.json", report)
    return locked.binding(output / "report.json")


def serializer_fixture(output):
    from decision.goal40_nmda_reservoir import build_reservoir_network

    locked.require(output.resolve() == SERIALIZER_PROOF.parent.resolve(), "Use the registered fixture destination")
    output.mkdir(exist_ok=False)
    config = replace(CONFIG, duration_ms=100., stim_off_ms=100.)
    _, labels = locked.schedules()
    builders = (locked.build_recurrence_network, lambda cfg, **kw: build_reservoir_network(
        cfg, pair=locked.PAIR, pair_fraction=locked.FRACTION, **kw))
    fixtures, proof = {}, dict(source=locked.binding(__file__), config=config.to_dict(), scope="serializer fixture only")
    try:
        load_archive(PROTECTED)
    except ValueError as exc:
        locked.require("raster alignment" in str(exc), "Expected semantic rejection of prior raster")
        proof["CRC_valid_corrupt_raster_rejected"] = True
    else:
        raise ValueError("Corrupted prior raster was accepted")
    try:
        load_archive(PREVIOUS / "reservoir_background.npz")
    except BadZipFile:
        proof["incomplete_archive_rejected"] = True
    else:
        raise ValueError("Incomplete prior checkpoint was accepted")
    proof["prior_diagnostic"] = prior_partial(labels)

    def emit(status, **values):
        print(json.dumps(dict(status=status, **values)), flush=True)

    with locked.reserve(locked.OUT.parent / "cpu_fit_slots", timeout=120):
        for arm, builder in zip(locked.ARMS, builders, strict=True):
            emit("fixture_begin", arm=arm)
            payload = simulate(builder, config, np.zeros(config.n_choices), emit, monotonic() + 120.)
            locked.require(all(array.flags.owndata and array.flags.c_contiguous for array in payload.values()),
                           "Fixture teardown did not retain owned C-order arrays")
            path = output / f"{arm}.npz"
            ref, _ = save_checkpoint(path, payload, config)
            proof[arm] = dict(archive=ref, raster_e=int(payload["raster_indices"].size),
                              raster_i=int(payload["raster_i_indices"].size), slot0_population_reconciled=True)
            locked.require(proof[arm]["raster_e"] > 0 and proof[arm]["raster_i"] > 0, "Fixture needs actual E/I spikes")
            fixtures[arm] = payload
    proof["paired_inputs_equal"] = {
        name: bool(np.array_equal(fixtures["protected"][name], fixtures["reservoir"][name])) for name in PAIRED
    }
    locked.require(all(proof["paired_inputs_equal"].values()), "Fixture initial or input count pairing changed")
    proof["status"] = "serializer_roundtrip_verified"
    locked.write(output / "report.json", proof)
    return locked.binding(output / "report.json")


def main():
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    register = sub.add_parser("register")
    execute = sub.add_parser("run")
    fixture = sub.add_parser("verify_serializer")
    for command in (register, execute, fixture):
        command.add_argument("--output", required=True, type=Path)
    execute.add_argument("--registration", required=True, type=Path)
    execute.add_argument("--sha256", required=True)
    args = parser.parse_args()
    if args.action == "register":
        locked.require(args.output.resolve().parent == locked.OUT.resolve(), "Use a fresh Goal40 recovery lock")
        locked.write(args.output, registration())
        result = locked.binding(args.output)
    elif args.action == "verify_serializer":
        result = serializer_fixture(args.output)
    else:
        result = run(args.registration, args.sha256, args.output)
    print(result)


if __name__ == "__main__":
    main()
