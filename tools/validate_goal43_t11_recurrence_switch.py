"""Verify a matched exact-graph K3 t11 recurrence intervention on CPU tapes."""

from argparse import ArgumentParser
from dataclasses import fields
from pathlib import Path
import platform
from time import perf_counter, process_time

import numpy as np

from decision import synaptic_precision_graph as retained
from decision.config import WangConfig
from decision.extended import apply_values
from decision.nmda_charge import apply_amplitude
from decision.synaptic_precision import SynapticCircuit, apply_synaptic, build_synaptic_network
from decision.validation import _snapshot, deterministic_replay
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now, state_lock, write_json
from tools.protected_kinetic_api import bind, read


OUT = Path(__file__).resolve().parents[2] / "work/pooled_human_fit_20261112_v43"
ARCHIVE = OUT.with_name("pooled_human_fit_20261112_v40") / "k3_early_directional_conflict_t11_jobs_mirror_02.json"
ARCHIVE_SHA = "031eb563fc43a0fc9534ee7de8720ae2a98366e07786fd4d03648cecd68750da"
GRAPH_SHA = "a951d389441ebc00aba7c6999364b6ec42f4ade922329d2f8906302404c077a3"
ARMS = {"ON": (True, True), "E_OFF": (False, True), "I_OFF": (True, False), "OFF": (False, False)}
EDITS = (
    ("    fit_inhibition : 1 (constant)", "    recurrent_ampa : 1 (constant)\n    fit_inhibition : 1 (constant)"),
    ("gea += ae*((1-selective)*arrivals_e_total + selective*(fit_wm*arrivals_e_total+(fit_wp-fit_wm)*arrivals_e_pool))",
     "gea += recurrent_ampa*(ae*((1-selective)*arrivals_e_total + selective*(fit_wm*arrivals_e_total+(fit_wp-fit_wm)*arrivals_e_pool)))"),
    ("gea += ai*arrivals_e_total", "gea += recurrent_ampa*(ai*arrivals_e_total)"),
)
SCHEMA = "goal43_exact_t11_recurrence_switch_CPU_v1"
DESIGN = dict(
    source="Exact t11 synaptic-precision graph plus an independently gated recurrent AMPA addition in each of E and I; "
           "set existing recurrent NMDA and recurrent inhibition gain to zero when appropriate. "
           "Keep the delayed presynaptic bookkeeping alive, and keep all external AMPA, clocks and voltages unchanged.",
    validation="One 10ms, 2,000-neuron deterministic synthetic tape, physically calibrated t11 parameters, "
               "same initial voltage and exogenous event tape in every arm. Compare switch-ON to the unmodified original "
               "pointwise, then measure conductance removal with analytical exogenous AMPA replay. "
               "Require both recurrent pathways to be active in the ON anchor and external input to remain active in OFF.",
    limitation="Local technical gate only; no CUDA anchor parity, visual image paths, human targets or fit. "
               "A separately registered nominal readout gate is required before an image-bearing comparison."
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def save_new(path, value):
    with state_lock(path):
        require(not path.exists(), "Use a new fixture artifact path")
        write_json(path, value)
    return bind(path)


def registration():
    graph = bind(retained.__file__)
    require(graph["sha256"] == GRAPH_SHA, "Exact t11 synaptic graph digest required")
    archive = bind(ARCHIVE)
    require(archive["sha256"] == ARCHIVE_SHA, "Original verified t11 archive differs")
    worker, = (job for job in read(ARCHIVE)["jobs"] if job["job"] == "wang-g33ax-3c-t11")
    setting = worker["native_plan"]["batches"][5]["setting"]
    require(setting["mapping_sha256"] == "9506e75dee5b07623b66fcde7646c6b8a285ff5203bb350a0c99e801ed1f8591",
            "Current protected t11 mapping differs")
    circuit = setting["circuit"]
    p = SynapticCircuit(**{field.name:circuit[field.name] for field in fields(SynapticCircuit)})
    require(p.to_dict() == circuit, "Exact t11 circuit settings required")
    return dict(schema=SCHEMA, design=DESIGN, original_graph=graph, protected_worker_plan=archive,
                source=bind(__file__), circuit=circuit, arms={name:list(switches) for name,switches in ARMS.items()}), p


def switched_builder(source_path):
    """Derive a separate population graph without touching the protected module."""
    source = source_path.read_text(encoding="utf-8-sig")
    modified = source
    for old, new in EDITS:
        require(modified.count(old) == 1, "Unexpected protected recurrent graph")
        modified = modified.replace(old, new)
    reversed_source = modified
    for old,new in reversed(EDITS):
        reversed_source = reversed_source.replace(new, old)
    require(reversed_source == source, "Undeclared source difference")
    namespace = dict(__name__="decision.goal43_switched_fixture", __package__="decision")
    exec(compile(modified, str(source_path), "exec"), namespace)
    return namespace["build_synaptic_graph"]


def simulate(cfg, parameters, tape, e, i, builder=None, switches=(True, True)):
    import brian2 as br

    options = dict(replay=tape, monitor_state=True)
    if builder is None:
        model = build_synaptic_network(cfg, parameters=parameters, **options)
    else:
        model = builder(cfg, parameters=parameters.core(), **options)
        apply_values(model, parameters)
        apply_amplitude(model, parameters)
        apply_synaptic(model, parameters)
        excite, inhibit = switches
        for group in (model.E, model.I):
            group.recurrent_ampa = float(excite)
            if not excite:
                group.fit_nmda_conductance = 0.
            if not inhibit:
                group.fit_inhibition = 0.
    model.E.V, model.I.V = e*br.mV, i*br.mV
    model.run()
    return _snapshot(model)


def expected_external(cfg, parameters, tape, snapshot, prefix):
    recorded = snapshot[prefix+"_state_indices"]
    times = snapshot[prefix+"_state_times_ms"]
    jumps = np.zeros((len(recorded), len(times)))
    streams = [("background_"+prefix, 2.1/25 if prefix == "e" else 1.62/20)]
    if prefix == "e":
        streams.append(("stimulus_e", (2.1/25)*parameters.sensory_event_scale))
    for name, size in streams:
        indices, ticks = tape[name]
        keep = np.isin(indices, recorded)
        if name == "stimulus_e":
            keep &= (ticks >= cfg.stim_on_ms) & (ticks < cfg.stim_off_ms)
        timeslot = np.rint(ticks[keep]/cfg.dt_ms).astype(int)
        recorded_rows = {v:k for k,v in enumerate(recorded)}
        row = np.array([recorded_rows[v] for v in indices[keep]], dtype=int)
        np.add.at(jumps, (row, timeslot), size)
    trace = np.zeros_like(jumps)
    trace[:, 0] = jumps[:, 0]
    for t in range(1, trace.shape[1]):
        trace[:, t] = trace[:, t-1]*(1-cfg.dt_ms/parameters.ampa_decay_ms) + jumps[:, t]
    return trace


def check(output, lock_output):
    import brian2 as br

    cfg = WangConfig(3, batch_size=1, duration_ms=10, stim_on_ms=1, stim_off_ms=9, seed=2026110201)
    output, lock_output = output.resolve(), lock_output.resolve()
    require(all(p.parent == OUT.resolve() and p.suffix == ".json" and not p.exists()
                for p in (output,lock_output)), "Use fresh Goal43 fixture paths")
    lock, parameters = registration()
    lock_ref = save_new(lock_output, dict(**lock, config=cfg.to_dict(), recorded_at=now(),
                                          runtime=dict(python=platform.python_version(), numpy=np.__version__, brian2=br.__version__),
                                          status="locked_before_synthetic_switch_check"))
    cpu, wall = process_time(), perf_counter()
    with reserve(OUT.parent/"cpu_fit_slots", timeout=30):
        tape, e, i = deterministic_replay(cfg)
        graph = Path(lock["original_graph"]["path"])
        require(bind(graph) == lock["original_graph"], "Original graph changed before fixture")
        builder = switched_builder(graph)
        original = simulate(cfg, parameters, tape, e, i)
        values = {arm:simulate(cfg, parameters, tape, e, i, builder, switches) for arm,switches in ARMS.items()}
        require(set(original) == set(values["ON"])
                and all(np.array_equal(original[name],values["ON"][name]) for name in original),
                "Switch-ON does not reproduce the original exact CPU snapshot")
        report = {}
        for prefix in ("e","i"):
            gampa, gnmda, ggaba = [prefix+"_state_"+name for name in ("gea","gen","gi")]
            external = expected_external(cfg, parameters, tape, original, prefix)
            require(np.allclose(values["OFF"][gampa], external, rtol=0., atol=2e-12)
                    and np.allclose(values["E_OFF"][gampa], external, rtol=0., atol=2e-12)
                    and external.max() > 0.
                    and all(np.all(values[a][gnmda] == 0.) for a in ("E_OFF","OFF"))
                    and all(np.all(values[a][ggaba] == 0.) for a in ("I_OFF","OFF")),
                    "At least one disabled recurrent pathway or independent AMPA replay disagrees")
            effects = dict(recurrent_ampa_peak=float((original[gampa]-external).max()),
                           recurrent_nmda_peak=float(original[gnmda].max()),
                           recurrent_gaba_peak=float(original[ggaba].max()))
            require(min(effects.values()) > 0., "Technical tape failed to exercise all recurrent channels")
            report[prefix] = dict(**effects, external_ampa_peak=float(external.max()),
                                  off_external_replay_max_error=float(np.max(np.abs(values["OFF"][gampa]-external))))
    return save_new(output, dict(schema=SCHEMA, status="verified_matched_t11_CPU_recurrence_switch",
                                 registration=lock_ref, verified=report, exact_on_fields=len(original),
                                 neurons=cfg.n_e+cfg.n_i, simulated_arms=list(ARMS), stimulus_bearing_native_paths=0,
                                 native_gpu_paths=0, held_outcomes_read=False, human_fit_accepted=False,
                                 cpu_seconds=process_time()-cpu, wall_seconds=perf_counter()-wall, recorded_at=now()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--registration", required=True, type=Path)
    args = parser.parse_args()
    print(check(args.output, args.registration))
