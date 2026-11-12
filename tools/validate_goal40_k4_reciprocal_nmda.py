"""Register and verify the Goal 40 K4 reciprocal NMDA deterministic CPU fixture."""
from argparse import ArgumentParser
from dataclasses import asdict, replace
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
from time import monotonic, process_time

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

from decision import goal40_reciprocal_nmda as reciprocal
from decision.config import WangConfig
from decision.extended import build_extended_network
from decision.extended_validation import single_inputs
from decision.inputs import RateSchedule
from decision.recurrence_ablation import build_recurrence_network
from decision.validation import (
    STREAMS, TOLERANCES, _batch_inputs, _category_permutation, _claim_output, _hash,
    _microscopic_checks, _permute_inputs, _snapshot, _trial_snapshot,
    _undo_category_permutation, compare_snapshots, deterministic_replay,
)
from tools.cpu_fit_slots import reserve


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent / "work"
OUT = WORK / "pooled_human_fit_20261112_v40"
SCHEMA = "goal40_k4_reciprocal_nmda_cpu_fixture_v1"
FRACTION = .25
CONFIG = WangConfig(4, batch_size=2, duration_ms=10., stim_on_ms=1., stim_off_ms=9.)


def ref(path):
    path = Path(path).resolve(strict=True)
    return dict(path=str(path), sha256=_hash(path))


def write_new(path, record):
    with path.open("x", encoding="utf-8") as file:
        file.write(json.dumps(record, indent=2, allow_nan=False) + "\n")


def source_refs():
    sources = ("goal40_reciprocal_nmda.py", "recurrence_ablation_graph.py", "recurrence_ablation.py",
               "nmda_charge.py", "extended.py", "extended_validation.py", "tunable.py",
               "model.py", "config.py", "inputs.py", "validation.py")
    return [ref(__file__), *(ref(ROOT / "decision" / name) for name in sources)]


def register(path):
    if path.resolve().parent != OUT.resolve():
        raise ValueError("Use a fresh Goal 40 registration path")
    write_new(path, dict(
        schema=SCHEMA, status="locked_before_cpu_fixture", source=source_refs(),
        rationale=ref(OUT / "k4_archived_option_support_01.json"),
        provenance="Inherited exact W0 graph with recurrence ON. Source hash is a hard runtime dependency.",
        pair={"vision_order": ["car", "cow", "cup", "pear"], "indices": list(reciprocal.DEFAULT_PAIR)},
        topology="Move fraction of (w_plus - w_minus) from the self NMDA weight to the reciprocal "
                 "partner NMDA weight of both equal-sized pools. Preserve both incoming/outgoing sums. "
                 "AMPA/GABA and individual nonlinear NMDA gate dynamics are untouched.",
        fixture_fractions=[0., FRACTION], allowed_fraction=[0., reciprocal.MAX_FRACTION],
        fixture_only="No rates learned from image or behavioral outcomes. Ten milliseconds of explicit "
                     "deterministic tape, full 2000 neurons per replica, original .1 ms Euler float64 "
                     "and .5 ms recurrent delay. Artificial unequal forced t=0 spikes exercise the pair "
                     "and must never enter a behavioral pilot.",
        fixture_config=asdict(CONFIG), CPU_tolerances=TOLERANCES,
        gates=["zero exact W0 and recurrence-ON counts/rasters",
               "nonzero independent dense vs population full physical snapshots",
               "two mixed-amplitude replicas match isolated states/spikes, including swapped fractions",
               "label permutation equivariance when inputs, mapping and pair are permuted together",
               "microscopic delay/gating/refractory checks and nonzero NMDA effect with expected signs"],
        clinical_or_behavioral_data_read=False, native_image_paths_allowed=False, remote_allowed=False,
        recorded_at=datetime.now(timezone.utc).isoformat(),
    ))


def fixture():
    one = replace(CONFIG, batch_size=1)
    a = deterministic_replay(one)
    b = deterministic_replay(one, seed=1830)
    cup, pear = reciprocal.DEFAULT_PAIR
    a[1][cup * one.pool_size:cup * one.pool_size + 8] = -49.
    b[1][pear * one.pool_size:pear * one.pool_size + 6] = -49.
    replay, e, i = _batch_inputs(a, b, one)
    bins = round(CONFIG.duration_ms / CONFIG.dt_ms)
    schedule = RateSchedule(np.zeros((bins, CONFIG.batch_size, CONFIG.n_choices)))
    return CONFIG, schedule, replay, e, i


def snapshot(inputs, builder, **kwargs):
    import brian2 as br

    cfg, schedule, replay, e, i = inputs
    model = builder(cfg, stimulus_rates_hz=schedule, replay=replay, monitor_state=True, **kwargs)
    model.E.V, model.I.V = e * br.mV, i * br.mV
    model.run()
    values = _snapshot(model)
    del model
    gc.collect()
    return values


def exact_discrete(reference, actual):
    keys = ("pool_counts", "pool_times_ms", "e_spike_indices", "e_spike_times_ms",
            "i_spike_indices", "i_spike_times_ms")
    return all(np.array_equal(reference[key], actual[key]) for key in keys)


def sensitivity(zero, changed, cfg):
    delta = changed["e_state_gen"] - zero["e_state_gen"]
    indexes = changed["e_state_indices"] // cfg.pool_size
    first = np.flatnonzero(np.any(np.abs(delta) > 1e-12, axis=0))
    if len(first) == 0:
        return dict(passed=False, error="No measured NMDA conductance response")
    first = int(first[0])
    cup, pear = reciprocal.DEFAULT_PAIR
    target = float(delta[indexes == cup, first][0])
    source = float(delta[indexes == pear, first][0])
    conservation = abs(target + source) <= 1e-12
    unchanged = np.all(np.abs(delta[~np.isin(indexes, (cup, pear)), first]) <= 1e-12)
    return dict(passed=bool(target > 0. and source < 0. and conservation and unchanged),
                first_changed_tick=first, cup_gain=target, pear_loss=source,
                pair_conservation_at_first_tick=conservation,
                unpaired_unchanged_at_first_tick=bool(unchanged))


def check_transport(inputs):
    """Check bound CPU-run-argument geometry without claiming standalone parity."""
    cfg, schedule, replay, _, _ = inputs
    model = reciprocal.build_reciprocal_network(cfg, stimulus_rates_hz=schedule, replay=replay)
    args = model.run_args(schedule, pair_fraction=[0., FRACTION])
    view = next(key for key in args if getattr(key, "name", "") == "fit_pair_fraction")
    values = np.asarray(args[view]).reshape(cfg.batch_size, cfg.n_e)
    cup, pear = reciprocal.DEFAULT_PAIR
    expected = np.zeros_like(values)
    expected[1, cup * cfg.pool_size:(cup + 1) * cfg.pool_size] = FRACTION
    expected[1, pear * cfg.pool_size:(pear + 1) * cfg.pool_size] = FRACTION
    result = dict(passed=bool(np.array_equal(values, expected)), runtime_array_shape=list(values.shape))
    del model
    gc.collect()
    return result


def run(registration, digest, output):
    import brian2

    if output.resolve().parent != OUT.resolve() or output.exists():
        raise ValueError("Use a fresh Goal 40 fixture output directory")
    lock_ref = ref(registration)
    lock = json.loads(registration.read_text(encoding="utf-8"))
    if (lock_ref["sha256"] != digest or lock["source"] != source_refs() or lock["schema"] != SCHEMA
            or lock["status"] != "locked_before_cpu_fixture"
            or lock["fixture_fractions"] != [0., FRACTION] or lock["fixture_config"] != asdict(CONFIG)
            or lock["CPU_tolerances"] != TOLERANCES or brian2.__version__ != "2.10.1"):
        raise ValueError("Require the exact pre-registered fixture and protected Brian2 2.10.1")
    root = _claim_output(output)
    checks, files = {}, {}
    wall_start, cpu_start = monotonic(), process_time()
    report = dict(schema=SCHEMA, status="running", registration=lock_ref, Brian2=brian2.__version__,
                  full_neurons_per_replica=CONFIG.n_e + CONFIG.n_i, batch_size=CONFIG.batch_size,
                  backend="numpy", fixture_fraction=FRACTION, CPU_tolerances=TOLERANCES,
                  no_behavior_outcomes_read=True, GPU_execution=False, standalone_execution=False,
                  native_image_paths=0, checks=checks, files=files)

    def save(name, values):
        path = root / (name + ".npz")
        np.savez_compressed(path, **values)
        files[name] = ref(path)
        return values

    def simulate(name, inputs, builder, **kwargs):
        print("K4 reciprocal NMDA CPU fixture", name, flush=True)
        return save(name, snapshot(inputs, builder, **kwargs))

    try:
        with reserve(WORK / "cpu_fit_slots", timeout=120):
            inputs = fixture()
            cfg, schedule, replay, e, i = inputs
            save("fixture", dict(rates=schedule.rates_hz, initial_e=e, initial_i=i,
                                 **{name + suffix: replay[name][idx] for name in STREAMS
                                    for idx, suffix in enumerate(("_indices", "_times_ms"))}))
            original = simulate("protected_W0", inputs, build_extended_network)
            on = simulate("protected_recurrence_ON", inputs, build_recurrence_network)
            zero = simulate("reciprocal_zero", inputs, reciprocal.build_reciprocal_network)
            for name, base in (("W0", original), ("recurrence_ON", on)):
                metrics = compare_snapshots(base, zero)
                discrete = exact_discrete(base, zero)
                checks["zero_vs_" + name] = {**metrics, "exact_discrete": discrete,
                                            "passed": metrics["passed"] and discrete}
            mix = simulate("mixed_zero_nonzero", inputs, reciprocal.build_reciprocal_network,
                           pair_fraction=[0., FRACTION])
            swapped = simulate("mixed_nonzero_zero", inputs, reciprocal.build_reciprocal_network,
                               pair_fraction=[FRACTION, 0.])
            for slot, active_pair, quiet_pair in ((0, swapped, mix), (1, mix, swapped)):
                isolate = single_inputs(*inputs, slot)
                single = simulate(f"isolated_nonzero_{slot}", isolate, reciprocal.build_reciprocal_network,
                                  pair_fraction=FRACTION)
                active = _trial_snapshot(active_pair, slot, cfg)
                quiet, baseline = (_trial_snapshot(data, slot, cfg) for data in (quiet_pair, zero))
                checks[f"replica_{slot}_matches_its_nonzero_isolate"] = compare_snapshots(single, active)
                checks[f"replica_{slot}_unaffected_by_nonzero_neighbor"] = compare_snapshots(baseline, quiet)
                if slot == 1:
                    dense = simulate("explicit_dense_nonzero", isolate, reciprocal.build_reciprocal_network,
                                     pair_fraction=FRACTION, implementation="dense")
                    checks["independent_dense_nonzero"] = compare_snapshots(dense, single)
                    checks["microscopic_delay_and_refractory"] = _microscopic_checks(single, isolate[0])
                    checks["signed_NMDA_sensitivity"] = sensitivity(baseline, single, isolate[0])
                    permutation, mapping = _category_permutation(isolate[0])
                    perm_replay, perm_e, perm_i = _permute_inputs((isolate[2], isolate[3], isolate[4]), mapping)
                    perm_hz = np.empty_like(isolate[1].rates_hz)
                    perm_hz[:, :, permutation] = isolate[1].rates_hz
                    perm_inputs = isolate[0], RateSchedule(perm_hz), perm_replay, perm_e, perm_i
                    perm_pair = tuple(int(permutation[k]) for k in reciprocal.DEFAULT_PAIR)
                    permuted = simulate("permuted_pair", perm_inputs, reciprocal.build_reciprocal_network,
                                        pair=perm_pair, pair_fraction=FRACTION)
                    checks["label_permutation"] = compare_snapshots(
                        single, _undo_category_permutation(permuted, permutation, mapping))
            checks["standalone_argument_geometry_CPU_only"] = check_transport(inputs)
        report["passed"] = all(check["passed"] for check in checks.values())
        report["status"] = "verified_CPU_fixture" if report["passed"] else "failed_CPU_fixture"
    except Exception as error:
        report.update(status="failed_CPU_fixture", passed=False,
                      failure=dict(type=type(error).__name__, message=str(error)))
        raise
    finally:
        report.update(wall_seconds=monotonic() - wall_start, process_cpu_seconds=process_time() - cpu_start,
                      recorded_at=datetime.now(timezone.utc).isoformat())
        write_new(root / "report.json", report)
    return report["passed"]


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    register_parser = sub.add_parser("register")
    run_parser = sub.add_parser("run")
    run_parser.add_argument("--registration", type=Path, required=True)
    run_parser.add_argument("--sha256", required=True)
    for item in (register_parser, run_parser):
        item.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "register":
        register(args.output)
        print(ref(args.output))
    else:
        passed = run(args.registration, args.sha256, args.output)
        print(ref(args.output / "report.json"))
        raise SystemExit(0 if passed else 1)
