"""Test one spike-triggered adaptation current in the full t11 circuit."""

from argparse import ArgumentParser
from dataclasses import replace
from inspect import getsource
from pathlib import Path
from time import perf_counter, process_time
from unittest.mock import patch

import numpy as np

from decision import synaptic_precision_graph as graph
from tools import validate_goal47_k3_ei_gain as prior
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now, state_lock


arrival, base, OUT = prior.arrival, prior.base, prior.OUT
REGISTRATION = OUT / "k3_spike_adaptation_registration_01.json"
RESULT = OUT / "k3_spike_adaptation_review_01.json"
PRIOR_SHA = "f6e69cd75986b2d246f5e8e0d71b525c3bde40c908edf9e3ea5fbee133feb2ee"
AUDIT_SHA = "c0637458dcdecbf3fed3324c20b87bfb31fa8e702a829fa766932b8bfe2ac3a9"
TAU_MS = 100.
JUMP = .002
REVERSAL_MV = -80.


def design():
    prior_ref = base.bind(prior.RESULT)
    previous = base.read(base.checked(prior_ref))
    audit = base.bind(OUT / "joint_same_image_rival_audit_01.json")
    base.require(prior_ref["sha256"] == PRIOR_SHA and not previous["supports_paired_image_pilot"]
                 and audit["sha256"] == AUDIT_SHA, "Use the reviewed same-image and fast E-to-I results")
    proof, protected, reference, center, cfg, schedule = base.setup()
    return dict(schema="goal47_K3_intrinsic_spike_adaptation_nominal_v1",
        source_bindings=[base.bind(source) for source in (
            __file__, graph.__file__, base.build_synaptic_network.__code__.co_filename,
            prior.__file__, arrival.__file__, base.__file__)],
        same_image_audit=audit, previous_failed_EI_control=prior_ref,
        archived_centers=base.bind(OUT / arrival.REVIEW), technical_axis_proof=proof,
        t11_reference=base.bind(reference), mapping_sha256=protected["frozen_head_sha256"],
        source_sensory_rates_sha256=schedule.sha256, circuit=center.to_dict(), config=cfg.to_dict(),
        readout=base.POLICY, slots=base.protocol_slots(), seeds=list(arrival.SEEDS),
        tau_ms=TAU_MS, jump_relative_to_leak=JUMP, reversal_mv=REVERSAL_MV,
        hypothesis="Small identical post-spike hyperpolarizing conductance on selective E neurons may "
                   "reduce the advantage of a persistently active option in close competitions. "
                   "The jump gives a mean near 0.010 of leak at a sustained 50 Hz.",
        equation="Add -g_adaptation*(V-E_adaptation)/tau to dV/dt; decay dg/dt=-g/tau_adaptation; "
                 "add jump at each native selective E spike. Euler, initial g=0, other equations unchanged.",
        scope="Full local Brian2 circuits, synthetic nominal inputs only; no human targets or fit. "
              "Same two seed blocks, reference drives, decision rule and control gates as the preceding probe.",
        mechanism_source="https://pubmed.ncbi.nlm.nih.gov/11316338/")


def adapted_graph(jump):
    source = getsource(graph.build_synaptic_graph)
    line = '    E = br.NeuronGroup(n_e, common + e_extra, threshold="V > Vt", reset="V = Vr",'
    replacement = (
        '    namespace.update(tau_adaptation=' + repr(TAU_MS) + '*br.ms, E_adaptation='
        + repr(REVERSAL_MV) + '*br.mV, jump_adaptation=' + repr(jump) + ')\n'
        '    excitatory_model = common.replace(" - (V-Vl))/tau", '
        '" - g_adaptation*(V-E_adaptation) - (V-Vl))/tau") + e_extra\n'
        '    excitatory_model += "\\ndg_adaptation/dt = -g_adaptation/tau_adaptation : 1\\n"\n'
        '    E = br.NeuronGroup(n_e, excitatory_model, threshold="V > Vt",\n'
        '                       reset="V = Vr; g_adaptation += jump_adaptation*selective",'
    )
    base.require(source.count(line) == 1 and source.count(" - (V-Vl))/tau") == 1,
                 "Unexpected protected graph equations")
    namespace = vars(graph).copy()
    exec(compile(source.replace(line, replacement), graph.__file__, "exec"), namespace)
    return namespace["build_synaptic_graph"]


def impulse(br, cfg, circuit, factory, implementation):
    indices = [0, 1, cfg.n_choices * cfg.pool_size]
    with patch.object(graph, "build_synaptic_graph", factory):
        model = base.build_synaptic_network(cfg, parameters=circuit, backend="numpy", replay={},
            implementation=implementation, monitor_state=dict(e=indices, i=[0]))
    model.E.V = model.I.V = -69*br.mV
    model.E.V[indices[::2]] = -49*br.mV
    adaptation = None
    if hasattr(model.E, "g_adaptation"):
        adaptation = br.StateMonitor(model.E, "g_adaptation", record=indices, when="end")
        model.network.add(adaptation)
    simulator = model.monitors["excitatory_state"]
    model.run()
    raw = model.collect()
    return dict(counts=raw["pool_counts"].copy(), e_indices=raw["raster"]["indices"].copy(),
                e_times=raw["raster"]["times_ms"].copy(), voltage=np.asarray(simulator.V).copy(),
                nmda=np.asarray(simulator.xpre).copy(), gaba=np.asarray(simulator.gi).copy(),
                adaptation=None if adaptation is None else np.asarray(adaptation.g_adaptation).copy())


def validate(br, cfg, circuit, candidate_graph):
    cfg = replace(cfg, batch_size=1, duration_ms=12.)
    control = impulse(br, cfg, circuit, graph.build_synaptic_graph, "population_exact")
    disabled = impulse(br, cfg, circuit, adapted_graph(0.), "population_exact")
    candidate = impulse(br, cfg, circuit, candidate_graph, "population_exact")
    dense = impulse(br, cfg, circuit, candidate_graph, "dense")
    twin = impulse(br, replace(cfg, batch_size=2), circuit, candidate_graph, "population_exact")
    for key in ("counts", "e_indices", "e_times", "nmda", "gaba"):
        np.testing.assert_array_equal(disabled[key], control[key])
        np.testing.assert_array_equal(candidate[key], control[key])
    np.testing.assert_array_equal(disabled["voltage"], control["voltage"])
    np.testing.assert_array_equal(disabled["adaptation"], 0.)
    for key in ("counts", "e_indices", "e_times", "adaptation"):
        np.testing.assert_array_equal(candidate[key], dense[key])
        np.testing.assert_array_equal(candidate[key], twin[key][:1] if key == "counts" else twin[key])
    for key in ("voltage", "nmda", "gaba"):
        np.testing.assert_allclose(candidate[key], dense[key], atol=1e-13, rtol=1e-11)
    np.testing.assert_array_equal(candidate["e_indices"], [0, cfg.n_choices * cfg.pool_size])
    np.testing.assert_array_equal(candidate["e_times"], [0., 0.])
    np.testing.assert_array_equal(twin["counts"][1], 0)
    trace = candidate["adaptation"][0]
    np.testing.assert_allclose(trace, JUMP*(1-cfg.dt_ms/TAU_MS)**np.arange(len(trace)), atol=1e-15, rtol=1e-12)
    np.testing.assert_array_equal(candidate["adaptation"][1:], 0.)
    base.require(candidate["voltage"][0, 1] < control["voltage"][0, 1],
                 "Selective E adaptation should reduce post-spike voltage")
    return dict(zero_jump_exact_replay=True, forced_E_spike_tick=0, same_NMDA_and_GABA_impulses=True,
                restored_dense_parity=True, replica_isolation=True, analytic_Euler_decay=True)


def checked_center(saved, seed, cfg):
    center = saved["seeds"][str(seed)]["center"]
    with np.load(base.checked(center["counts"]), allow_pickle=False) as bundle:
        raw = dict(pool_counts=bundle["pool_counts"].astype(np.uint32), time_ms=bundle["time_ms"])
    base.require(base.hash_arrays(raw["pool_counts"]) == center["pool_counts_sha256"]
                 and arrival.outcome(raw, cfg) == center["summary"], "Archived center failed raw replay")
    return center


def execute(digest):
    import brian2 as br

    wall, cpu = perf_counter(), process_time()
    ref = base.bind(REGISTRATION)
    registration = base.read(base.checked(ref))
    base.require(ref["sha256"] == digest and registration["design"] == design()
                 and br.__version__ == "2.10.1" and not RESULT.exists(), "Use the registered design once")
    spec = registration["design"]
    saved = base.read(base.checked(spec["archived_centers"]))
    _, _, _, circuit, prototype, schedule = base.setup()
    candidate_graph = adapted_graph(JUMP)
    seeds = {}
    with state_lock(RESULT.with_name("k3_spike_adaptation_active")), reserve(base.WORK / "cpu_fit_slots", timeout=120):
        technical = validate(br, prototype, circuit, candidate_graph)
        print("Zero-jump parity, selective spike impulse and isolation verified", flush=True)
        for seed in arrival.SEEDS:
            cfg = replace(prototype, seed=seed)
            baseline = checked_center(saved, seed, cfg)
            print(f"Seed {seed}: running the full circuit with paired drives", flush=True)
            with patch.object(graph, "build_synaptic_graph", candidate_graph):
                model, initial, monitors = base.start_arm(br, cfg, schedule, circuit, 1.)
            model.run()
            raw = model.collect()
            streams = base.stream_counts(br, monitors)
            base.require(initial == baseline["initial_voltage_sha256"]
                         and streams == baseline["external_stream_counts"],
                         "The seed/slot initial state or exogenous streams changed")
            path = OUT / f"k3_spike_adaptation_{seed}_01.npz"
            with path.open("xb") as stream:
                np.savez_compressed(stream, pool_counts=raw["pool_counts"].astype(np.uint16),
                                    time_ms=raw["time_ms"], raster_e_indices=raw["raster"]["indices"],
                                    raster_e_times=raw["raster"]["times_ms"],
                                    raster_i_indices=raw["raster_i"]["indices"],
                                    raster_i_times=raw["raster_i"]["times_ms"])
            candidate = dict(seed=seed, counts=base.bind(path), initial_voltage_sha256=initial,
                             external_stream_counts=streams, pool_counts_sha256=base.hash_arrays(raw["pool_counts"]),
                             summary=arrival.outcome(raw, cfg))
            arrival.save_new(path.with_suffix(".json"), candidate)
            seeds[str(seed)] = dict(center=baseline, candidate=candidate)
            print(f"Seed {seed}: saved paired spike counts and choices", flush=True)
            del model, raw, monitors
    # Delegate the original control criteria, which use the earlier arm name.
    gates = arrival.summarize({k: dict(center=v["center"], delayed=v["candidate"]) for k, v in seeds.items()})
    return arrival.save_new(RESULT, dict(schema=spec["schema"], status="measured_paired_nominal_controls",
        registration=ref, technical=technical, seeds=seeds, gates=gates, native_image_paths=0,
        supports_paired_image_screen=all(all(v["gates"].values()) for v in gates.values()),
        human_outcomes_read=False, held_outcomes_read=False, fit_accepted=False,
        process_seconds=process_time()-cpu, wall_seconds=perf_counter()-wall, recorded_at=now()))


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
