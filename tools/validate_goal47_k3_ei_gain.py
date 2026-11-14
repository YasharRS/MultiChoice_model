"""Test a small fast E-to-I gain change in the protected t11 circuit."""
from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from tools import validate_goal47_k3_inhibitory_arrival as arrival
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now, state_lock

base = arrival.prior
OUT = arrival.OUT
REGISTRATION = OUT / "k3_fast_ei_gain_registration_01.json"
RESULT = OUT / "k3_fast_ei_gain_review_01.json"
CENTER_SHA = "881fe0d6f55202082fa8f499a4424899ce04f06ec3e06e8c1c562c95351c1ce4"
GAIN = .95
AMPA_EI = .04 / 20.


def design():
    existing = base.bind(OUT / arrival.REVIEW)
    old = base.read(base.checked(existing))
    base.require(existing["sha256"] == CENTER_SHA and not old["supports_native_image_pilot"],
                 "Require the exact negative joint inhibitory-delay control")
    proof, protected, reference, center, cfg, schedule = base.setup()
    return dict(schema="goal47_K3_fast_EI_gain_nominal_v1", previous_delay_control=existing,
                sources=[base.bind(path) for path in (__file__, arrival.__file__, base.__file__,
                         Path(__file__).resolve().parents[1] / "decision/synaptic_precision_graph.py")],
                center=base.bind(reference), mapping_sha256=protected["frozen_head_sha256"],
                same_GABA_axis_proof=proof, config=cfg.to_dict(), center_parameters=center.to_dict(),
                sensory_schedule_sha256=schedule.sha256, slots=base.protocol_slots(),
                seeds=list(arrival.SEEDS), readout=base.POLICY, relative_gain=GAIN,
                hypothesis="Slightly weaker fast recurrent AMPA from E to I can reduce early recruitment of "
                           "shared inhibition and let a weak rival compete. E-to-E, slow NMDA, GABA strength "
                           "and delay, external inputs and readout remain unchanged.",
                decision_rule="Reuse both archived seed centers and the same nominal readiness, actual rival "
                              "choice, strong input, equal, blank and omission checks from the delay experiment. "
                              "Even a control pass requires an actual paired image screen.",
                human_outcomes_allowed=False, held_outcomes_allowed=False)


def change_fast_ei(model):
    # This coefficient is referenced only by the reduced I broadcast of
    # fast excitatory arrivals. Background and NMDA run separately.
    base.require(model.implementation == "population_exact" and model.I.namespace["ai"] == AMPA_EI,
                 "Unexpected protected E-to-I synaptic gain")
    model.I.namespace["ai"] = AMPA_EI * GAIN


def validate_impulse(br, prototype, circuit):
    cfg = replace(prototype, batch_size=1, duration_ms=12.)
    values = {}
    for tag in ("center", "candidate"):
        model = base.build_synaptic_network(cfg, parameters=circuit, backend="numpy", replay={},
                 monitor_state=dict(e=[0], i=[0]))
        model.E.V = model.I.V = -69*br.mV
        model.E.V[0] = -49*br.mV
        if tag == "candidate":
            change_fast_ei(model)
        model.run()
        m = model.monitors
        raw = model.collect()
        values[tag] = dict(e_ampa=np.asarray(m["excitatory_state"].gea[0]).copy(),
                           i_ampa=np.asarray(m["inhibitory_state"].gea[0]).copy(),
                           i_nmda=np.asarray(m["inhibitory_state"].gen[0]).copy(),
                           e_gaba=np.asarray(m["excitatory_state"].gi[0]).copy(),
                           e_times=raw["raster"]["times_ms"].copy(),
                           i_times=raw["raster_i"]["times_ms"].copy())
    a,b = values["center"], values["candidate"]
    for name in ("e_ampa","i_nmda","e_gaba","e_times","i_times"):
        np.testing.assert_array_equal(b[name], a[name])
    idx = np.flatnonzero(a["i_ampa"])
    base.require(len(idx) and idx[0] == 5 and len(a["e_times"]) == 1 and not len(a["i_times"]),
                 "Unexpected isolated impulse or arrival")
    np.testing.assert_allclose(b["i_ampa"], GAIN*a["i_ampa"], rtol=1e-12, atol=1e-14)
    return dict(arrival_tick=int(idx[0]), original_jump=float(a["i_ampa"][idx[0]]),
                changed_jump=float(b["i_ampa"][idx[0]]), locked_impulse_controls=True)


def execute(digest):
    import brian2 as br
    start, cpu = perf_counter(), process_time()
    lock = base.bind(REGISTRATION)
    spec = base.read(REGISTRATION)
    base.require(lock["sha256"] == digest and spec["design"] == design()
                 and br.__version__ == "2.10.1" and not RESULT.exists(), "Use registered design once")
    _,_,_,center,cfg,schedule = base.setup()
    previous = base.read(base.checked(spec["design"]["previous_delay_control"]))
    results = {}
    with state_lock(RESULT.with_name("k3_fast_ei_gain_active")), reserve(base.WORK/"cpu_fit_slots", timeout=120):
        impulse = validate_impulse(br, cfg, center)
        print("Isolated fast E-to-I AMPA impulse verified", flush=True)
        for seed in arrival.SEEDS:
            prior = previous["seeds"][str(seed)]["center"]
            base.checked(prior["counts"])
            arm_cfg = replace(cfg, seed=seed)
            model, initial, monitors = base.start_arm(br, arm_cfg, schedule, center, 1.)
            change_fast_ei(model)
            model.run()
            raw = model.collect()
            streams = base.stream_counts(br, monitors)
            base.require(initial == prior["initial_voltage_sha256"] and streams == prior["external_stream_counts"],
                         "Mismatch in center and candidate external streams")
            path = OUT / f"k3_fast_ei_gain_{seed}_01.npz"
            with path.open("xb") as stream:
                np.savez_compressed(stream, pool_counts=raw["pool_counts"].astype(np.uint16),time_ms=raw["time_ms"])
            candidate = dict(seed=seed, counts=base.bind(path), external_stream_counts=streams,
                             initial_voltage_sha256=initial, pool_counts_sha256=base.hash_arrays(raw["pool_counts"]),
                             summary=arrival.outcome(raw, arm_cfg))
            arrival.save_new(path.with_suffix(".json"),candidate)
            results[str(seed)] = dict(center=prior, delayed=candidate)
            print(f"Paired synthetic controls saved for seed {seed}",flush=True)
            del model, raw
    gates=arrival.summarize(results)
    return arrival.save_new(RESULT,dict(schema="goal47_K3_fast_EI_gain_nominal_v1",status="measured",
        registration=lock,impulse=impulse,center_and_candidate=results,gates=gates,
        supports_paired_image_pilot=all(all(v["gates"].values()) for v in gates.values()),
        image_paths=0, human_outcomes_read=False,held_outcomes_read=False,
        process_seconds=process_time()-cpu,wall_seconds=perf_counter()-start,recorded_at=now()))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("register","run"))
    parser.add_argument("--sha256")
    args=parser.parse_args()
    if args.action == "register":
        print(arrival.save_new(REGISTRATION,dict(design=design(),recorded_at=now())))
    else:
        print(execute(args.sha256))


if __name__ == "__main__":
    main()
