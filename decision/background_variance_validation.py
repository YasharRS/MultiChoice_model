"""Independent short full-graph parity for a new background-noise control.

Prescribed event tapes test AMPA jumps, recurrent reduction, delays, refractory
behaviour and replica isolation.  They are not tests of stochastic moments;
the separate exact Bernoulli moment/rate checks establish mean preservation.
No human outcomes or visual labels are used here.
"""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import gc
import json
import time
import numpy as np

from .background_variance import (BackgroundVarianceCircuit as Parameters,
                                  build_background_variance_network as build_network,
                                  parameter_vectors_background_variance as vectors)
from .extended_validation import fixture, single_inputs, cpu_snapshot as old_snapshot
from .validation import (_snapshot, _trial_snapshot, compare_snapshots, _claim_output,
                         _hash, _json)
from .config import WangConfig
from .inputs import RateSchedule


CASES = {
    "reference": [Parameters(), Parameters()],
    "mixed_12": [Parameters(), Parameters(background_jump_scale=2)],
    "mixed_21": [Parameters(background_jump_scale=2), Parameters()],
    "middle": [Parameters(background_jump_scale=1.5)] * 2,
}


def source_hashes():
    root = Path(__file__).parent
    return {name: _hash(root/name) for name in (
        "config.py", "inputs.py", "model.py", "tunable.py", "extended.py",
        "validation.py", "extended_validation.py", "background_variance.py",
        "background_variance_validation.py", "variable_background_graph.py")}


def snapshot(cfg, schedule, replay, e, i, parameters, dense=False):
    import brian2 as br
    kwargs = dict(stimulus_rates_hz=schedule, replay=replay, monitor_state=True,
                  implementation="dense" if dense else "population_exact")
    model = build_network(cfg, parameters=parameters[0] if dense else Parameters(), **kwargs)
    if not dense:
        model.set_parameters(parameters)
    model.E.V = e * br.mV
    model.I.V = i * br.mV
    model.run()
    result = _snapshot(model)
    del model
    gc.collect()
    return result


def _moment_checks(cfg):
    rows = [Parameters(background_jump_scale=x) for x in (1, 1.5, 2)]
    expanded = WangConfig(cfg.n_choices, batch_size=3, dt_ms=cfg.dt_ms)
    v = vectors(expanded, rows)
    result = {}
    for name, n in (("background_e", cfg.n_e), ("background_i", cfg.n_i)):
        rates = v[name+"_hz"].reshape(3, n)
        jumps = v[name+"_jump"].reshape(3, n)
        p = rates * cfg.dt_ms / 1000
        means = p * jumps
        variances = (1-p)*means**2 + p*(jumps-means)**2
        result[name] = dict(
            mean_max_abs=float(np.max(abs(means-means[0]))),
            exact_variance_max_abs=float(np.max(abs(variances-v[name+"_variance_step"].reshape(3,n)))),
            rate_hz_by_eta=[float(x) for x in rates[:, 0]],
            jump_by_eta=[float(x) for x in jumps[:, 0]],
            variance_ratio_eta2=float(variances[2, 0]/variances[0, 0]),
            passed=bool(np.allclose(means, means[0], rtol=1e-15, atol=0)
                        and np.allclose(variances, v[name+"_variance_step"].reshape(3,n), rtol=1e-15, atol=0)
                        and np.all(variances[2] > variances[1])
                        and np.all(variances[1] > variances[0]) and np.max(p) <= 1))
    return result


def run_cpu(output, tasks=(3,4)):
    root = _claim_output(output)
    start, cpu = time.monotonic(), time.process_time()
    report = dict(schema="background_variance_full_graph_cpu_v1", passed=True,
                  source_hashes=source_hashes(), cases={}, human_outcomes_read=False,
                  full_neurons_per_replica=2000, mean_preserved_at_input_not_firing_rate=True,
                  prescribed_tapes_scope="AMPA/parity/isolation; not stochastic moment estimates")
    for k in tasks:
        cfg, schedule, replay, e, i = fixture(k)
        folder = root/f"K{k}"
        folder.mkdir()
        checks, saved = {}, {}
        reference = old_snapshot(cfg, schedule, replay, e, i, reference=True)
        for name, parameters in CASES.items():
            print("BACKGROUND_VARIANCE_CPU " + json.dumps(dict(task=k, case=name)), flush=True)
            result = snapshot(cfg, schedule, replay, e, i, parameters)
            if name == "reference":
                checks["eta1_vs_original"] = compare_snapshots(reference, result)
                checks["eta1_counts_rasters_byte_exact"] = dict(passed=all(
                    np.array_equal(reference[key], result[key]) for key in reference
                    if key == "pool_counts" or "spike_" in key))
            else:
                for slot in (0,1):
                    args = single_inputs(cfg, schedule, replay, e, i, slot)
                    alone = snapshot(*args, [parameters[slot]])
                    checks[f"{name}_slot{slot}_isolated"] = compare_snapshots(
                        alone, _trial_snapshot(result, slot, cfg))
                    if name == "mixed_12":
                        dense = snapshot(*args, [parameters[slot]], dense=True)
                        checks[f"eta{parameters[slot].background_jump_scale}_dense_slot{slot}"] = compare_snapshots(
                            dense, _trial_snapshot(result, slot, cfg))
            np.savez_compressed(folder/(name+".npz"), **result)
            saved[name] = result
        native = {name: None for name in ("background_e", "background_i", "stimulus_e")}
        a = old_snapshot(cfg, schedule, native, e, i, reference=True)
        b = snapshot(cfg, schedule, native, e, i, CASES["reference"])
        checks["eta1_native_RNG_old_graph"] = compare_snapshots(a, b)
        checks["eta1_native_counts_rasters_byte_exact"] = dict(passed=all(
            np.array_equal(a[key], b[key]) for key in a
            if key == "pool_counts" or "spike_" in key))
        for state in ("gea", "V_mV", "gen", "spre"):
            checks["changed_eta_reaches_"+state] = dict(passed=not np.allclose(
                saved["reference"]["e_state_"+state], saved["mixed_12"]["e_state_"+state],
                rtol=1e-9, atol=1e-12))
        moments = _moment_checks(cfg)
        arrays = dict(initial_e=e, initial_i=i, rates=schedule.rates_hz)
        for name, value in replay.items():
            if value is not None:
                arrays[name+"_indices"], arrays[name+"_times_ms"] = value
        np.savez_compressed(folder/"fixture.npz", **arrays)
        passed = all(v["passed"] for v in checks.values()) and all(v["passed"] for v in moments.values())
        report["cases"][str(k)] = dict(config=asdict(cfg), checks=checks, moments=moments,
            passed=passed, files={p.name: dict(path=p.relative_to(root).as_posix(), sha256=_hash(p))
                for p in sorted(folder.glob("*.npz"))})
        report["passed"] &= passed
        report.update(process_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-start)
        _json(root/"report.json", report)
    return report


def run_gpu(output, reference_dir, k, deadline_seconds=1200):
    import brian2 as br
    root, reference_dir = _claim_output(output), Path(reference_dir)
    reference = json.loads((reference_dir/"report.json").read_text())
    if not reference["passed"] or reference["source_hashes"] != source_hashes():
        raise ValueError("Background variance CPU proof/source mismatch")
    case = reference["cases"][str(k)]
    for spec in case["files"].values():
        if _hash(reference_dir/spec["path"]) != spec["sha256"]:
            raise ValueError("Background variance CPU fixture hash mismatch")
    start = time.monotonic()
    cfg = WangConfig(**case["config"])
    with np.load(reference_dir/case["files"]["fixture.npz"]["path"], allow_pickle=False) as a:
        schedule, e, i = RateSchedule(a["rates"]), a["initial_e"].copy(), a["initial_i"].copy()
        replay = {name: (a[name+"_indices"].copy(), a[name+"_times_ms"].copy())
                  for name in ("background_e", "background_i")}
        replay["stimulus_e"] = None
    build = root/"cuda_build"
    model = build_network(cfg, backend="cuda_standalone", stimulus_rates_hz=schedule,
                          replay=replay, monitor_state=True, build_directory=build)
    br.prefs.devices.cuda_standalone.cuda_backend.extra_compile_args_nvcc = [
        v for v in br.prefs.devices.cuda_standalone.cuda_backend.extra_compile_args_nvcc
        if v not in ("-use_fast_math", "--use_fast_math")]
    model.E.V, model.I.V = e*br.mV, i*br.mV
    model.run()
    br.device.build(directory=str(build), run=False)
    report = dict(schema="background_variance_full_graph_cuda_v1", passed=True,
                  source_hashes=source_hashes(), cases={}, full_neurons_per_replica=2000,
                  batch_size=2, runtime_parameter_replacement=True)
    for name, parameters in CASES.items():
        if time.monotonic()-start > deadline_seconds:
            raise TimeoutError("Background variance GPU operational watchdog")
        br.device.run(run_args=model.run_args(schedule, parameters), results_directory="run_"+name,
                      with_output=False)
        actual = _snapshot(model)
        with np.load(reference_dir/case["files"][name+".npz"]["path"], allow_pickle=False) as a:
            expected = {key: a[key] for key in a.files}
        check = compare_snapshots(expected, actual)
        np.savez_compressed(root/(name+".npz"), **actual)
        report["cases"][name] = check
        report["passed"] &= check["passed"]
        report["wall_seconds"] = time.monotonic()-start
        _json(root/"report.json", report)
        print("BACKGROUND_VARIANCE_GPU "+json.dumps(dict(case=name, passed=check["passed"])), flush=True)
    return report


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--reference", type=Path)
    p.add_argument("--k", type=int, choices=(3,4))
    a = p.parse_args()
    if a.reference and a.k is None:
        p.error("--reference requires --k")
    result = run_gpu(a.output,a.reference,a.k) if a.reference else run_cpu(a.output)
    print(json.dumps(dict(passed=result["passed"], behavioral_fit=False)))
    raise SystemExit(0 if result["passed"] else 1)
