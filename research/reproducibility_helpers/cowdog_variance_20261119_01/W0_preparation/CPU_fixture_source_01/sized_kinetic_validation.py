"""Check enlarged replica geometry and deterministic CPU/CUDA agreement."""

import argparse
from contextlib import nullcontext
from dataclasses import replace
import gc
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np

from .config import WangConfig
from .extended_validation import single_inputs
from .inputs import RateSchedule
from .synaptic_precision import SynapticCircuit, build_synaptic_network
from .validation import (
    _batch_inputs, _canonical_stream, _claim_output, _hash, _json, _snapshot, _trial_snapshot,
    compare_snapshots, deterministic_replay,
)


SCHEMA = "sized_wang_kinetic_cpu_cuda_v1"
RECURRENT = {
    "ae": (0.05 / 25, 1600), "ai": (0.04 / 20, 1600),
    "nme": (0.165 / 25, 1600), "nmi": (0.13 / 20, 1600),
    "gie": (1.3 / 25, 400), "gii": (1.0 / 20, 400),
}


def fixture(k, total_neurons):
    cfg = WangConfig(k, batch_size=2, duration_ms=12., stim_on_ms=1., stim_off_ms=10.,
                     total_neurons=total_neurons)
    if cfg.total_neurons != 1000 * cfg.n_choices:
        raise ValueError("Use the registered enlarged geometry for the requested task")
    one = replace(cfg, batch_size=1)
    replay, e, i = _batch_inputs(deterministic_replay(one), deterministic_replay(one, seed=1830), one)
    # Drive the initially firing E/I cell in each replica throughout the fixture.
    times = np.arange(120, dtype=np.float64) * cfg.dt_ms
    for name, population_size in (("background_e", cfg.n_e), ("background_i", cfg.n_i)):
        indices, ticks = replay[name]
        forced = np.array([0, population_size], dtype=np.int32)
        keep = ~np.isin(indices, forced)
        replay[name] = _canonical_stream(np.concatenate((indices[keep], np.repeat(forced, len(times)))),
                                         np.concatenate((ticks[keep], np.tile(times, len(forced)))))
    # Test the actual runtime TimedArray via p=0/1 events, including its boundaries.
    replay["stimulus_e"] = None
    rates = np.zeros((120, 2, k), dtype=np.float64)
    pools = np.arange(k)
    rates[20 + 3 * pools, 0, pools] = 10000.
    rates[40 + 4 * pools, 1, pools] = 10000.
    rates[[9, 10, 11, 99, 100, 101], 0, 0] = 10000.
    rates[[12, 98], 1, k - 1] = 10000.
    return cfg, RateSchedule(rates), replay, e, i


def parameter_cases():
    low = SynapticCircuit(w_plus=1.45, inhibition_scale=.85, tau_nmda_ms=85.,
                          nmda_conductance_scale=.9, inhibitory_tau_ms=8., gaba_decay_ms=4.)
    high = SynapticCircuit(w_plus=1.8, inhibition_scale=1.15, tau_nmda_ms=115.,
                           nmda_conductance_scale=1.1, excitatory_tau_ms=22., ampa_decay_ms=2.5)
    reference=SynapticCircuit(nmda_conductance_scale=.8705756446119527,tau_nmda_ms=115.)
    candidate=SynapticCircuit(nmda_conductance_scale=.8705756446119527,tau_nmda_ms=115.,sensory_event_scale=1.5)
    return {"default": [SynapticCircuit()] * 2, "mixed_ab": [low, high], "mixed_ba": [high, low],
            "variance_ab": [reference,candidate], "variance_ba": [candidate,reference], "variance_pair": [candidate,candidate]}


def build_fixture(inputs, *, parameters=None, directory=None):
    import brian2 as br

    cfg, schedule, replay, e, i = inputs
    original_linked_var = br.linked_var

    def linked_var(*args, index=None, **kwargs):
        if isinstance(index, np.ndarray) and index.dtype.kind in "iu":
            # Brian's Windows check expects this native dtype even for equal integer indices.
            native = index.astype(int, copy=True)
            if not np.issubdtype(native.dtype, int) or not np.array_equal(native, index):
                raise ValueError("Windows linked-variable conversion changed an index")
            index = native
        return original_linked_var(*args, index=index, **kwargs)

    adapter = patch.object(br, "linked_var", linked_var) if sys.platform == "win32" and directory is None else nullcontext()
    with adapter:
        model = build_synaptic_network(cfg, backend="numpy" if directory is None else "cuda_standalone",
                                       stimulus_rates_hz=schedule, replay=replay, monitor_state=True,
                                       build_directory=directory)
    if parameters is not None:
        model.set_parameters(parameters)
    model.E.V, model.I.V = e * br.mV, i * br.mV
    model.run()
    return model


def physical_checks(model, snapshot):
    cfg = model.config
    totals = {}
    for field, (base, original_size) in RECURRENT.items():
        count = cfg.n_e if original_size == 1600 else cfg.n_i
        expected, actual = base * original_size, float(model.E.namespace[field]) * count
        totals[field] = dict(expected=expected, actual=actual,
                             passed=bool(np.isclose(actual, expected, atol=1e-12, rtol=0.)))
    refractory = {}
    for prefix, minimum in (("e", 2.), ("i", 1.)):
        indices = snapshot[prefix + "_spike_indices"]
        times = snapshot[prefix + "_spike_times_ms"]
        order = np.lexsort((times, indices))
        intervals = np.diff(times[order])[np.diff(indices[order]) == 0]
        refractory[prefix] = dict(spikes=len(indices), minimum_interval_ms=float(intervals.min()) if len(intervals) else None,
                                  passed=bool(len(intervals) and (intervals >= minimum - 1e-9).all()))
    counts = snapshot["pool_counts"]
    active = bool(np.any(counts > 0) and np.all(counts <= cfg.pool_size) and np.all(counts >= 0)
                  and all(np.any(snapshot[field] > 0) for field in
                          ("e_state_gi", "i_state_gi", "e_state_gen", "i_state_gen")))
    return dict(passed=active and all(row["passed"] for row in (*totals.values(), *refractory.values())),
                recurrent_source_totals=totals, refractory=refractory, nonzero_spikes_and_currents=active)


def run(output, k, total_neurons, *, cpu_only=False):
    from .synaptic_precision_validation import source_hashes

    inputs = fixture(k, total_neurons)
    cfg, schedule, replay, e, i = inputs
    root = _claim_output(output)
    started = time.monotonic()
    arrays = dict(initial_e=e, initial_i=i, rates_hz=schedule.rates_hz)
    for name, tape in replay.items():
        if tape is not None:
            arrays[name + "_indices"], arrays[name + "_times_ms"] = tape
    np.savez_compressed(root / "fixture.npz", **arrays)
    cases = parameter_cases()
    expected = {}
    report = dict(schema=SCHEMA, config=cfg.to_dict(), full_neurons_per_replica=cfg.total_neurons,
                  selective_neurons_per_choice=cfg.pool_size, batch_size=cfg.batch_size,
                  source_sha256=dict(source_hashes(), **{Path(__file__).name: _hash(__file__)}),
                  cases={}, passed=False, cpu_cuda_validated=False)

    def save_report():
        report["wall_seconds"] = time.monotonic() - started
        report["artifacts"] = {path.name: _hash(path) for path in sorted(root.iterdir())
                               if path.is_file() and path.name != "report.json"}
        _json(root / "report.json", report)

    for name, parameters in cases.items():
        model = build_fixture(inputs, parameters=parameters)
        expected[name] = _snapshot(model)
        checks = physical_checks(model, expected[name])
        del model
        gc.collect()
        np.savez_compressed(root / f"cpu_{name}.npz", **expected[name])
        report["cases"][name] = dict(parameters=[p.to_dict() for p in parameters], cpu=checks)

    for case_name in ("mixed_ab","variance_ab","variance_ba","variance_pair"):
        for slot, parameters in enumerate(cases[case_name]):
            isolated = build_fixture(single_inputs(*inputs, slot), parameters=[parameters])
            snapshot = _snapshot(isolated)
            np.savez_compressed(root / f"cpu_{case_name}_isolated_{slot}.npz", **snapshot)
            parity = compare_snapshots(snapshot, _trial_snapshot(expected[case_name], slot, cfg))
            report["cases"][case_name][f"isolated_slot_{slot}"] = parity
            del isolated
            gc.collect()

    cpu_pass = all(case["cpu"]["passed"] for case in report["cases"].values()) and all(
        report["cases"][case_name][f"isolated_slot_{slot}"]["passed"]
        for case_name in ("mixed_ab","variance_ab","variance_ba","variance_pair") for slot in range(cfg.batch_size))
    report["passed"] = cpu_pass and cpu_only
    save_report()
    if cpu_only or not cpu_pass:
        return report

    import brian2 as br

    from .cuda_toolchain import build_with_verified_standard, configure_brian2cuda
    from .standalone_argument_readback import run_verified_argument_transport

    report["compiler_setup"] = configure_brian2cuda(br)
    build = root / "cuda_build"
    model = build_fixture(inputs, directory=build)
    report["compile_check"] = build_with_verified_standard(br.device, build, run=False)
    for name, parameters in cases.items():
        run_verified_argument_transport(br.device, model.run_args(schedule, parameters),
                                        receipt_path=root / f"{name}_arguments.json",
                                        results_directory="run_" + name, with_output=False)
        actual = _snapshot(model)
        np.savez_compressed(root / f"cuda_{name}.npz", **actual)
        report["cases"][name]["cpu_cuda"] = compare_snapshots(expected[name], actual)
        save_report()
    report["cpu_cuda_validated"] = all(case["cpu_cuda"]["passed"] for case in report["cases"].values())
    report["passed"] = report["cpu_cuda_validated"]
    save_report()
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--k", type=int, choices=(3, 4), required=True)
    parser.add_argument("--total-neurons", type=int, choices=(3000, 4000), required=True)
    parser.add_argument("--cpu-only", action="store_true")
    args = parser.parse_args()
    result = run(args.output, args.k, args.total_neurons, cpu_only=args.cpu_only)
    raise SystemExit(0 if result["passed"] else 1)
