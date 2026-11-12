"""Register and verify the full K4 self-preserving reservoir CPU fixture."""
from argparse import ArgumentParser
from dataclasses import asdict, replace
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
from time import monotonic, process_time

from tools.validate_goal40_k4_reciprocal_nmda import (
    CONFIG, OUT, ROOT, WORK, exact_discrete, ref, snapshot, write_new,
)
import numpy as np

from decision import goal40_nmda_reservoir as reservoir
from decision.extended import build_extended_network
from decision.extended_validation import single_inputs
from decision.inputs import RateSchedule
from decision.recurrence_ablation import build_recurrence_network
from decision.validation import (
    STREAMS, TOLERANCES, _batch_inputs, _category_permutation, _claim_output,
    _microscopic_checks, _permute_inputs, _trial_snapshot, _undo_category_permutation,
    compare_snapshots, deterministic_replay,
)
from tools.cpu_fit_slots import reserve


SCHEMA = "goal40_k4_nmda_reservoir_cpu_fixture_v1"
FRACTION = .25
ALGEBRA_SHA = "a3b6daad97376c4b3c170109796c6952eb90e72671a7b969a0a245e0723f8ae3"
REJECTED_CONTROL_SHA = "40a5b31225192dcc3d51bf695fa69fba57fd715cab7236cbc0636a48f81fc625"
REJECTED_CONTROL = WORK / (
    "kaggle_parallel_vision/goal40-k4-reciprocal-nmda-20261112t024136z"
    "/independent_control_failure_review_01.json"
)
GATES = (
    "Exact zero W0 and recurrence-ON discrete replay with unchanged continuous tolerances",
    "Two independently weighted dense controls versus full population circuits",
    "Mixed and swapped amplitudes match isolated replicas, including inactive neighbors",
    "Permutation of stimulus, initialization and focal pools preserves the response",
    "Initial signed pair and reservoir conductances agree with the previous-tick gate sum",
    "Per-replica CPU argument arrays and actual CPU fraction assignment agree",
)


def source_refs():
    files = (
        "goal40_nmda_reservoir.py", "goal40_reciprocal_nmda.py",
        "recurrence_ablation_graph.py", "recurrence_ablation.py", "nmda_charge.py",
        "extended.py", "extended_validation.py", "tunable.py", "model.py",
        "config.py", "inputs.py", "validation.py",
    )
    return [ref(__file__), ref(ROOT / "tools/validate_goal40_k4_reciprocal_nmda.py"),
            *(ref(ROOT / "decision" / name) for name in files)]


def rationale_refs():
    algebra = ref(OUT / "k4_nmda_reservoir_algebra_01.json")
    rejected = ref(REJECTED_CONTROL)
    if algebra["sha256"] != ALGEBRA_SHA or rejected["sha256"] != REJECTED_CONTROL_SHA:
        raise ValueError("Use the exact prior algebra proof and rejected reciprocal control")
    return dict(algebra=algebra, rejected_reciprocal_control=rejected)


def register(path):
    if path.resolve().parent != OUT.resolve():
        raise ValueError("Use a fresh Goal40 registration path")
    write_new(path, dict(
        schema=SCHEMA, status="locked_before_cpu_fixture", source=source_refs(),
        rationale=rationale_refs(), pair=list(reservoir.DEFAULT_PAIR),
        topology="Change E-to-E NMDA only. Shift paired off-diagonal weight through "
                 "the nonselective pool while preserving every selective self-weight "
                 "and every neuron's incoming and outgoing NMDA weight sum.",
        fixture_fraction=FRACTION,
        fraction_role="The prior rejected arm's reciprocal increment is a mechanical comparator only.",
        fixture_config=asdict(CONFIG), CPU_tolerances=TOLERANCES, gates=list(GATES),
        stimulus="Ten milliseconds of explicit deterministic events. Two artificial initial "
                 "spike patterns exercise the pair and reservoir with opposite directional effects.",
        native_image_paths_allowed=False, human_outcomes_allowed=False, remote_allowed=False,
        recorded_at=datetime.now(timezone.utc).isoformat(),
    ))


def fixture():
    one = replace(CONFIG, batch_size=1)
    left, right = reservoir.DEFAULT_PAIR
    n = one.n_choices * one.pool_size
    a = deterministic_replay(one)
    b = deterministic_replay(one, seed=1830)
    a[1][left * one.pool_size:left * one.pool_size + 8] = -49.
    a[1][n:n + 17] = -49.
    b[1][right * one.pool_size:right * one.pool_size + 6] = -49.
    b[1][n:n + 4] = -49.
    replay, e, i = _batch_inputs(a, b, one)
    bins = round(CONFIG.duration_ms / CONFIG.dt_ms)
    schedule = RateSchedule(np.zeros((bins, CONFIG.batch_size, CONFIG.n_choices)))
    return CONFIG, schedule, replay, e, i


def explicit_dense_oracle(config, *, pair_fraction, **kwargs):
    """Assign signed blocks directly to the protected explicit E-to-E synapses."""
    model = build_recurrence_network(config, implementation="dense", **kwargs)
    synapse = model.objects["nmda_ee"]
    old = np.asarray(synapse.w[:]).copy()
    pre, post = np.asarray(synapse.i[:]), np.asarray(synapse.j[:])
    p, n = config.pool_size, config.n_choices * config.pool_size
    a, b = (range(index * p, (index + 1) * p) for index in reservoir.DEFAULT_PAIR)
    pre_a, pre_b = (a.start <= pre) & (pre < a.stop), (b.start <= pre) & (pre < b.stop)
    post_a, post_b = (a.start <= post) & (post < a.stop), (b.start <= post) & (post < b.stop)
    pre_pool, post_pool = pre_a | pre_b, post_a | post_b
    pre_reservoir, post_reservoir = pre >= n, post >= n
    rho = p / config.n_nonselective
    delta = (.165 / 25.) * (config.w_plus - config.w_minus) * pair_fraction
    changed = old.copy()
    changed[(pre_a & post_b) | (pre_b & post_a)] += delta
    changed[(pre_pool & post_reservoir) | (pre_reservoir & post_pool)] -= rho * delta
    changed[pre_reservoir & post_reservoir] += 2. * rho ** 2 * delta
    selective_self = (pre // p == post // p) & (post < n)
    if not np.array_equal(old[selective_self], changed[selective_self]) or changed.min() < 0.:
        raise ValueError("The explicit oracle changed a selective self-weight or generated a negative weight")
    for endpoints in (pre, post):
        if not np.allclose(np.bincount(endpoints, weights=changed - old), 0., atol=1e-11, rtol=0.):
            raise ValueError("The explicit oracle does not conserve a neuron's NMDA weight mass")
    synapse.w = changed
    return model


def signed_initial_response(reference, candidate, config):
    """Predict first affected NMDA step directly from the full emitted t=0 raster."""
    ticks = candidate["e_state_times_ms"]
    change = candidate["e_state_gen"] - reference["e_state_gen"]
    first = np.flatnonzero(np.any(np.abs(change) > 1e-12, axis=0))
    if not first.size:
        return dict(passed=False, reason="No measured NMDA effect")
    initial = candidate["e_spike_indices"][candidate["e_spike_times_ms"] == 0.]
    counts = np.bincount(np.minimum(initial // config.pool_size, config.n_choices),
                         minlength=config.n_choices + 1)
    a, b = reservoir.DEFAULT_PAIR
    n = config.n_choices
    rho = config.pool_size / config.n_nonselective
    # A unit xpre from each initial spike raises spre by .5/ms * dt after the delay.
    scale = (.165 / 25.) * (config.w_plus - config.w_minus) * FRACTION * .5 * config.dt_ms
    expected = np.zeros(n + 1)
    expected[a] = scale * (counts[b] - rho * counts[n])
    expected[b] = scale * (counts[a] - rho * counts[n])
    expected[n] = scale * (-rho * (counts[a] + counts[b]) + 2. * rho ** 2 * counts[n])
    groups = np.minimum(candidate["e_state_indices"] // config.pool_size, n)
    step = int(first[0])
    expected_tick = round(.5 / config.dt_ms) + 2
    measured = change[:, step]
    error = float(np.max(np.abs(measured - expected[groups])))
    unmodified_current = all(np.array_equal(reference[key][:, :step + 1], candidate[key][:, :step + 1])
                             for key in ("e_state_gea", "e_state_gi", "i_state_gen"))
    return dict(passed=bool(step == expected_tick and np.isclose(ticks[step], expected_tick * config.dt_ms)
                            and error < 1e-12 and unmodified_current
                            and expected[a] * expected[b] < 0. and expected[n] != 0.),
                first_changed_tick=step, observed_t0_spikes_by_pool=counts.tolist(),
                expected_gen_changes_by_pool=expected.tolist(), maximum_error=error,
                unmodified_AMPA_GABA_and_E_to_I_gen_through_first_affected_tick=unmodified_current)


def check_transport(inputs):
    cfg, schedule, replay, _, _ = inputs
    model = reservoir.build_reservoir_network(cfg, stimulus_rates_hz=schedule, replay=replay)
    args = model.run_args(schedule, pair_fraction=[0., FRACTION])
    view = next(key for key in args if getattr(key, "name", "") == "fit_pair_fraction")
    actual = np.asarray(args[view]).reshape(cfg.batch_size, cfg.n_e)
    pools = np.minimum(np.arange(cfg.n_e) // cfg.pool_size, cfg.n_choices)
    selected = np.isin(pools, (*reservoir.DEFAULT_PAIR, cfg.n_choices))
    expected = np.zeros_like(actual)
    expected[1, selected] = FRACTION
    model.set_pair_fraction([FRACTION, 0.])
    observed = np.asarray(model.E.fit_pair_fraction[:]).reshape(cfg.batch_size, cfg.n_e)
    result = dict(passed=bool(np.array_equal(actual, expected) and np.array_equal(observed, expected[::-1])),
                  runtime_array_shape=list(actual.shape), nonzero_E_cells=int(selected.sum()))
    del model
    gc.collect()
    return result


def run(registration, digest, output):
    import brian2

    if output.resolve().parent != OUT.resolve() or output.exists():
        raise ValueError("Use a fresh Goal40 fixture output directory")
    lock_ref = ref(registration)
    lock = json.loads(registration.read_text(encoding="utf-8"))
    if (lock_ref["sha256"] != digest or lock["source"] != source_refs() or lock["schema"] != SCHEMA
            or lock["status"] != "locked_before_cpu_fixture" or lock["rationale"] != rationale_refs()
            or lock["fixture_fraction"] != FRACTION or lock["fixture_config"] != asdict(CONFIG)
            or lock["CPU_tolerances"] != TOLERANCES or lock["gates"] != list(GATES)
            or lock["pair"] != list(reservoir.DEFAULT_PAIR) or brian2.__version__ != "2.10.1"):
        raise ValueError("Require the exact registered sources, controls and protected Brian2 runtime")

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
        print("K4 NMDA reservoir CPU fixture", name, flush=True)
        return save(name, snapshot(inputs, builder, **kwargs))

    try:
        with reserve(WORK / "cpu_fit_slots", timeout=120):
            inputs = fixture()
            cfg, schedule, replay, e, i = inputs
            save("fixture", dict(rates=schedule.rates_hz, initial_e=e, initial_i=i,
                                 **{name + suffix: replay[name][idx] for name in STREAMS
                                    for idx, suffix in enumerate(("_indices", "_times_ms"))}))
            protected = simulate("protected_W0", inputs, build_extended_network)
            recurrence = simulate("protected_recurrence_ON", inputs, build_recurrence_network)
            build = reservoir.build_reservoir_network
            zero = simulate("reservoir_zero", inputs, build)
            for name, expected in (("W0", protected), ("recurrence_ON", recurrence)):
                metrics = compare_snapshots(expected, zero)
                discrete = exact_discrete(expected, zero)
                checks["zero_vs_" + name] = dict(**{key: value for key, value in metrics.items() if key != "passed"},
                                                  exact_discrete=discrete,
                                                  passed=metrics["passed"] and discrete)
            mixed = simulate("mixed_zero_nonzero", inputs, build, pair_fraction=[0., FRACTION])
            swapped = simulate("mixed_nonzero_zero", inputs, build, pair_fraction=[FRACTION, 0.])
            for slot, active, quiet in ((0, swapped, mixed), (1, mixed, swapped)):
                isolated = single_inputs(*inputs, slot)
                single = simulate(f"isolated_nonzero_{slot}", isolated, build, pair_fraction=FRACTION)
                dense = simulate(f"explicit_dense_{slot}", isolated, explicit_dense_oracle,
                                 pair_fraction=FRACTION)
                baseline = _trial_snapshot(zero, slot, cfg)
                checks[f"replica_{slot}_matches_isolate"] = compare_snapshots(single, _trial_snapshot(active, slot, cfg))
                checks[f"replica_{slot}_unaffected_by_neighbor"] = compare_snapshots(
                    baseline, _trial_snapshot(quiet, slot, cfg))
                checks[f"explicit_dense_{slot}"] = compare_snapshots(dense, single)
                checks[f"signed_initial_response_{slot}"] = signed_initial_response(baseline, single, isolated[0])
                if slot == 1:
                    checks["microscopic_delay_and_refractory"] = _microscopic_checks(single, isolated[0])
                    perm, mapping = _category_permutation(isolated[0])
                    perm_evs, perm_e, perm_i = _permute_inputs((isolated[2], isolated[3], isolated[4]), mapping)
                    rates = np.empty_like(isolated[1].rates_hz)
                    rates[:, :, perm] = isolated[1].rates_hz
                    perm_inputs = isolated[0], RateSchedule(rates), perm_evs, perm_e, perm_i
                    pair = tuple(int(perm[k]) for k in reservoir.DEFAULT_PAIR)
                    permuted = simulate("permuted_pair", perm_inputs, build, pair=pair, pair_fraction=FRACTION)
                    checks["label_permutation"] = compare_snapshots(
                        single, _undo_category_permutation(permuted, perm, mapping))
            checks["CPU_argument_geometry_and_assignment"] = check_transport(inputs)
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
