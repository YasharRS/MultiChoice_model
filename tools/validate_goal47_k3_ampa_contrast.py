"""Test a single change to fast recurrent E→E selectivity in t11."""

from argparse import ArgumentParser
from dataclasses import replace
from time import perf_counter, process_time

import numpy as np

from tools import validate_goal47_k3_spike_adaptation as prior
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now, state_lock


arrival, base, OUT = prior.arrival, prior.base, prior.OUT
REGISTRATION = OUT / "k3_ampa_contrast_registration_01.json"
RESULT = OUT / "k3_ampa_contrast_review_01.json"
FRACTION = .90
FAST_EE = .05 / 25.
OLD_ADAPTATION_SHA = "4f7685c871f5c2942c2c0bde5eac36022a4c1a6114d1a8adfb1b83eb877eb193"
FOCAL_SHA = "665161f60679187f5cdc161993fe8fc3bbddb2211fe567f1df4e87078d97573e"
ORIGINAL_WEIGHT = "fit_wm*arrivals_e_total+(fit_wp-fit_wm)*arrivals_e_pool"
TEST_WEIGHT = "fast_ee_minus*arrivals_e_total+(fast_ee_plus-fast_ee_minus)*arrivals_e_pool"
ARCHIVE = base.WORK / "pooled_human_fit_20261112_v41" / "k3_focal_contender_availability_01.json"


def weights(cfg, circuit, fraction):
    wp = circuit.w_plus * circuit.selective_recurrence_scale
    wm = circuit.w_minus * circuit.selective_recurrence_scale
    rho = cfg.pool_size / cfg.n_e
    delta = (fraction - 1.) * (wp - wm)
    return wp + (1. - rho) * delta, wm - rho * delta


def design():
    adaptation, focal = base.bind(prior.RESULT), base.bind(ARCHIVE)
    base.require(adaptation["sha256"] == OLD_ADAPTATION_SHA and focal["sha256"] == FOCAL_SHA
                 and not base.read(base.checked(adaptation))["supports_paired_image_screen"],
                 "Require the reviewed t11 contender and adaptation results")
    _, frozen, reference, circuit, cfg, schedule = base.setup()
    base.require(cfg.n_choices == 3 and cfg.n_e == 1600 and cfg.n_i == 400
                 and cfg.pool_size == 240 and cfg.dt_ms == .1 and circuit.selective_recurrence_scale == 1.,
                 "Expected the exact t11 center")
    before = weights(cfg, circuit, 1.)
    after = weights(cfg, circuit, FRACTION)
    np.testing.assert_allclose(after[0] - after[1], FRACTION * (before[0] - before[1]), atol=1e-14, rtol=0.)
    np.testing.assert_allclose(np.dot(after, [cfg.pool_size, cfg.n_e - cfg.pool_size]),
                               np.dot(before, [cfg.pool_size, cfg.n_e - cfg.pool_size]), atol=1e-12, rtol=0.)
    return dict(
        schema="goal47_K3_fast_EE_ampa_contrast_v1",
        sources=[base.bind(p) for p in (__file__, prior.__file__, arrival.__file__, base.__file__,
                 prior.graph.__file__, base.build_synaptic_network.__code__.co_filename,
                 base.apply_policy.__code__.co_filename, base.causal_rates.__code__.co_filename)],
        terminal_adaptation=adaptation, t11_focal_contender=focal,
        matched_image_audit=base.bind(OUT / "joint_same_image_rival_audit_01.json"),
        archived_centers=base.bind(OUT / arrival.REVIEW), t11_reference=base.bind(reference),
        visual_head_sha256=frozen["frozen_head_sha256"], circuit=circuit.to_dict(), config=cfg.to_dict(),
        sensory_schedule_sha256=schedule.sha256, readout=base.POLICY, slots=base.protocol_slots(),
        seeds=list(arrival.SEEDS), remaining_selectivity_contrast=FRACTION,
        center_fast_weights=dict(within=before[0], across=before[1]),
        candidate_fast_weights=dict(within=after[0], across=after[1]),
        hypothesis="Reducing the fast self-excitation advantage can let a close rival enter competition "
                   "before commitment. Keep incoming fast E→E weight at a uniform presynaptic rate.",
        scope="All three selective E pools use the same shift of fast recurrent E→E AMPA weights. "
              "NMDA, fast E→I, nonselective targets, GABA, clock, refractory, external drive and choice rule are fixed. "
              "Do not equate equal weight sums with equal realized conductance at heterogeneous rates.",
        gate="Require the exact earlier two-seed weak-rival, earlier recruitment, strong, blank, equal "
             "and rejection controls. Success supports only a paired image pilot.",
        mechanism_reference="https://pubmed.ncbi.nlm.nih.gov/12467598/",
        synthetic_only=True, human_outcomes_read=False, held_outcomes_read=False)


def apply_fast_weights(model, circuit, fraction):
    cfg = model.config
    wp, wm = weights(cfg, circuit, fraction)
    if model.implementation == "population_exact":
        runner, = (obj for obj in model.E.contained_objects
                   if isinstance(getattr(obj, "abstract_code", None), str)
                   and ORIGINAL_WEIGHT in obj.abstract_code)
        base.require(runner.when == "after_synapses" and runner.order == 0
                     and runner.abstract_code.count(ORIGINAL_WEIGHT) == 1
                     and model.E.namespace["ae"] == FAST_EE, "Protected fast broadcast changed")
        model.E.namespace.update(fast_ee_plus=wp, fast_ee_minus=wm)
        runner.abstract_code = runner.abstract_code.replace(ORIGINAL_WEIGHT, TEST_WEIGHT)
    else:
        base.require(model.implementation == "dense" and cfg.batch_size == 1, "Unknown dense reference")
        synapses = model.objects["ampa_ee"]
        src, dst = np.asarray(synapses.i[:]), np.asarray(synapses.j[:])
        w = np.asarray(synapses.w[:]).copy()
        selected = dst < cfg.n_choices * cfg.pool_size
        same_pool = src[selected] // cfg.pool_size == dst[selected] // cfg.pool_size
        w[selected] = FAST_EE * np.where(same_pool, wp, wm)
        synapses.w = w


def sample_impulse(br, cfg, circuit, fraction, implementation):
    pools = [k*cfg.pool_size for k in range(cfg.n_choices + 1)]
    e_indices = [r*cfg.n_e + i for r in range(cfg.batch_size) for i in pools]
    i_indices = [r*cfg.n_i for r in range(cfg.batch_size)]
    model = base.build_synaptic_network(cfg, parameters=circuit, backend="numpy", replay={},
        implementation=implementation, monitor_state=dict(e=e_indices, i=i_indices))
    model.E.V = model.I.V = -69 * br.mV
    model.E.V[0] = -49 * br.mV
    if fraction is not None:
        apply_fast_weights(model, circuit, fraction)
    model.run()
    raw = model.collect()
    values = {"counts": raw["pool_counts"].copy()}
    for kind, fields in (("excitatory", arrival.FIELDS), ("inhibitory", ("V", "gea", "gi", "gen"))):
        monitor = model.monitors[f"{kind}_state"]
        values.update({f"{kind}_{name}": np.asarray(getattr(monitor, name)).copy() for name in fields})
    for key in ("raster", "raster_i"):
        values.update({f"{key}_{name}": raw[key][name].copy() for name in ("indices", "times_ms")})
    return values


def validate_impulse(br, prototype, circuit):
    cfg = replace(prototype, batch_size=1, duration_ms=12.)
    control = sample_impulse(br, cfg, circuit, None, "population_exact")
    identity = sample_impulse(br, cfg, circuit, 1., "population_exact")
    candidate = sample_impulse(br, cfg, circuit, FRACTION, "population_exact")
    dense = sample_impulse(br, cfg, circuit, FRACTION, "dense")
    twin = sample_impulse(br, replace(cfg, batch_size=2), circuit, FRACTION, "population_exact")
    for key in control:
        np.testing.assert_array_equal(identity[key], control[key])
        if key == "counts" or key.startswith("raster"):
            np.testing.assert_array_equal(candidate[key], dense[key])
        else:
            np.testing.assert_allclose(candidate[key], dense[key], atol=1e-13, rtol=1e-11)
        np.testing.assert_array_equal(candidate[key], twin[key][:len(candidate[key])])
        if key not in ("excitatory_gea", "excitatory_V"):
            np.testing.assert_array_equal(candidate[key], control[key])
    np.testing.assert_array_equal(candidate["raster_indices"], [0])
    np.testing.assert_array_equal(candidate["raster_times_ms"], [0.])
    np.testing.assert_array_equal(candidate["raster_i_indices"], [])
    np.testing.assert_array_equal(twin["counts"][1], 0)
    for key in ("excitatory_gea", "excitatory_gi", "excitatory_gen", "inhibitory_gea", "inhibitory_gi",
                "inhibitory_gen"):
        np.testing.assert_array_equal(twin[key][len(candidate[key]):], 0.)
    onset = round(cfg.to_dict()["recurrent_delay_ms"] / cfg.dt_ms)
    wp, wm = weights(cfg, circuit, FRACTION)
    traces = candidate["excitatory_gea"]
    wanted = FAST_EE * np.array([wp, wm, wm, 1.])
    np.testing.assert_array_equal(traces[:, :onset], 0.)
    np.testing.assert_allclose(traces[:, onset:], wanted[:, None] *
                               (1 - cfg.dt_ms / circuit.ampa_decay_ms)**np.arange(traces.shape[1] - onset),
                               atol=1e-14, rtol=1e-12)
    np.testing.assert_array_equal(traces[-1], control["excitatory_gea"][-1])
    return dict(identity_replay_exact=True, dense_population_agreement=True, independent_replicas=True,
                arrival_tick=onset, ampa_jumps_at_arrival=traces[:, onset].tolist(),
                same_NMDA_GABA_and_E_to_I_impulses=True, same_nonselective_impulse=True,
                verified_ampa_Euler_decay=True)


def execute(digest):
    import brian2 as br

    wall, cpu = perf_counter(), process_time()
    registration = base.bind(REGISTRATION)
    stored = base.read(base.checked(registration))
    base.require(registration["sha256"] == digest and stored["design"] == design()
                 and br.__version__ == "2.10.1", "Use the exact registered design and runtime")
    spec = stored["design"]
    saved = base.read(base.checked(spec["archived_centers"]))
    _, _, _, circuit, prototype, schedule = base.setup()
    seeds = {}
    with state_lock(OUT / "k3_ampa_contrast_active"), reserve(base.WORK / "cpu_fit_slots", timeout=120):
        base.require(not RESULT.exists() and not any(OUT.glob("k3_ampa_contrast_20*_01.npz")),
                     "An existing measurement must be reconciled first")
        technical = validate_impulse(br, prototype, circuit)
        print("Verified fast E→E impulse, unchanged other conductances and isolated circuits", flush=True)
        for seed in arrival.SEEDS:
            cfg = replace(prototype, seed=seed)
            center = prior.checked_center(saved, seed, cfg)
            model, initial, monitors = base.start_arm(br, cfg, schedule, circuit, 1.)
            apply_fast_weights(model, circuit, FRACTION)
            print(f"Seed {seed}: computing full paired circuits", flush=True)
            started = perf_counter()
            model.run()
            raw = model.collect()
            streams = base.stream_counts(br, monitors)
            base.require(initial == center["initial_voltage_sha256"] and streams == center["external_stream_counts"],
                         "Paired initial states or external streams changed")
            path = OUT / f"k3_ampa_contrast_{seed}_01.npz"
            with path.open("xb") as stream:
                np.savez_compressed(stream, pool_counts=raw["pool_counts"].astype(np.uint16),
                                    time_ms=raw["time_ms"], raster_e_indices=raw["raster"]["indices"],
                                    raster_e_times=raw["raster"]["times_ms"],
                                    raster_i_indices=raw["raster_i"]["indices"],
                                    raster_i_times=raw["raster_i"]["times_ms"])
            candidate = dict(seed=seed, counts=base.bind(path), initial_voltage_sha256=initial,
                             external_stream_counts=streams, pool_counts_sha256=base.hash_arrays(raw["pool_counts"]),
                             summary=arrival.outcome(raw, cfg), simulation_wall_seconds=perf_counter()-started)
            arrival.save_new(path.with_suffix(".json"), candidate)
            seeds[str(seed)] = dict(center=center, candidate=candidate)
            print(f"Seed {seed}: saved choices and spike counts", flush=True)
            del model, raw, monitors
        gates = arrival.summarize({k: dict(center=v["center"], delayed=v["candidate"]) for k,v in seeds.items()})
        return arrival.save_new(RESULT, dict(
            schema=spec["schema"], status="measured_paired_nominal_controls", registration=registration,
            technical=technical, seeds=seeds, gates=gates, native_image_paths=0, fit_accepted=False,
            supports_paired_image_screen=all(all(v["gates"].values()) for v in gates.values()),
            human_outcomes_read=False, held_outcomes_read=False, process_seconds=process_time()-cpu,
            wall_seconds=perf_counter()-wall, recorded_at=now()))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "run"))
    parser.add_argument("--sha256")
    args = parser.parse_args()
    if args.action == "register":
        print(arrival.save_new(REGISTRATION, dict(design=design(), recorded_at=now())))
    else:
        print(execute(args.sha256))


if __name__ == "__main__":
    main()
