"""Run a paired nominal-only K3 t11 inhibitory-arrival timing experiment."""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from tools import validate_goal40_k3_weak_drive_gaba as prior
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now, state_lock, write_json


OUT = prior.WORK / "pooled_human_fit_20261113_v48"
PRIOR = prior.OUT / "k3_weak_drive_gaba_cpu_01.json"
DELAYS = {"center": .5, "delayed": 2.}
SEEDS = (2026110201, 2026111301)
FIELDS = ("V", "gea", "gi", "gen", "xpre", "spre")
REG = "k3_inhibitory_arrival_registration_02.json"
REVIEW = "k3_inhibitory_arrival_nominal_review_01.json"


def save_new(path, record):
    with state_lock(path):
        if path.exists():
            raise FileExistsError(path)
        write_json(path, record)
    return prior.bind(path)


def registration():
    proof, locked, original, center, cfg, schedule = prior.setup()
    previous = prior.read(PRIOR)
    prior.require(previous["status"] == "measured_paired_local_weak_drive_controls"
                  and previous["local_config"] == cfg.to_dict() and previous["native_image_paths"] == 0,
                  "Use the exact previously measured weak-drive panel")
    sources = (
        __file__, prior.__file__, prior.build_synaptic_network.__code__.co_filename,
        Path(__file__).resolve().parents[1] / "decision/synaptic_precision_graph.py",
        prior.apply_policy.__code__.co_filename, prior.causal_rates.__code__.co_filename,
    )
    return dict(schema="goal47_K3_inhibitory_arrival_timing_registration_v1",
        status="registered_before_candidate_measurement", sources=[prior.bind(source) for source in sources],
        exact_t11=prior.bind(original), center=center.to_dict(), head_sha256=locked["frozen_head_sha256"],
        previous_equal_area_result=prior.bind(PRIOR), previous_archived_counts=previous["raw_counts"],
        technical_retry_of=prior.bind(OUT / "k3_inhibitory_arrival_registration_01.json"),
        diagnosed_monitor_buffer_failure=prior.bind(OUT / "k3_inhibitory_arrival_runtime_failure_01.json"),
        technical_gaba_axis=proof, original_config=cfg.to_dict(), sensory_schedule_sha256=schedule.sha256,
        controls=prior.protocol_slots(), seeds=list(SEEDS), gaba_arrival_delays_ms=DELAYS, readout=prior.POLICY,
        hypothesis="A 2 ms rather than .5 ms recurrent I arrival with the same GABA jump and decay "
                   "may let a close weak competitor recruit earlier while preserving strongly preferred choices. "
                   "This one-sided mechanistic probe uses no human outcomes and has no behavioral fitting role.",
        unchanged="Both I→E and I→I shared arrival timing change together. I→E/I→I conductance amplitudes, decay "
                  "and single-spike infinite area are held. Excitatory transmission, self NMDA, sensory rate schedules, "
                  "decision readout, 2000 neurons, Euler, refractory and float64 clocks are unchanged.",
        technical_requirements="Forced isolated I spike: first conductance tick, same aligned impulse, dense/population "
                               "agreement, unchanged NMDA arrival and no spill to the companion replica. "
                               "On the original seed replay all archived center counts, initial voltage and external streams.",
        gate="Across two seed blocks: no added blank response, no changed equal outcome, no lost correct strong choice "
             "and no extra weak rejection. Each seed adds at least one same-slot actual designated-rival response "
             "and increases oriented predecision threshold-ready support relative to its own center; report all slots. "
             "No causal interpretation from an inactive or late rival and no substitute CPU fit for a native result.",
        native_image_paths=0, human_outcomes_read=False, held_outcomes_read=False, recorded_at=now())


def shift_gaba(model, delay_ms):
    import brian2 as br

    if model.implementation == "population_exact":
        synapses = [model.objects["arrival_i"]]
    else:
        synapses = [model.objects[name] for name in ("gaba_ie", "gaba_ii")]
    for synapse in synapses:
        synapse.delay = delay_ms * br.ms
        np.testing.assert_array_equal(np.asarray(synapse.delay[:] / br.ms), delay_ms)


def impulse_graph(br, cfg, center, delay, implementation, *, active=True):
    model = prior.build_synaptic_network(cfg, parameters=center, backend="numpy", replay={},
        monitor_state=dict(e=[0], i=[0]), implementation=implementation)
    shift_gaba(model, delay)
    model.E.V = -69 * br.mV
    model.I.V = -69 * br.mV
    if active:
        model.E.V[0] = model.I.V[0] = -49 * br.mV
    model.run()
    out = {field: np.asarray(getattr(model.monitors["excitatory_state"], field)[0]).copy()
           for field in FIELDS}
    raw = model.collect()
    # Brian monitor buffers are only valid while this network owns them.
    out["counts"] = raw["pool_counts"].copy()
    for field in ("raster", "raster_i"):
        out[field] = {key: value.copy() for key, value in raw[field].items()}
    return out


def impulse_gate(br, cfg, center):
    one = replace(cfg, duration_ms=12., batch_size=1)
    impulses, summary = {}, {}
    for label, delay in DELAYS.items():
        p = impulse_graph(br, one, center, delay, "population_exact")
        dense = impulse_graph(br, one, center, delay, "dense")
        for key in FIELDS:
            np.testing.assert_allclose(p[key], dense[key], atol=1e-13, rtol=1e-11)
        np.testing.assert_array_equal(p["counts"], dense["counts"])
        for key in ("raster", "raster_i"):
            for field in ("indices", "times_ms"):
                np.testing.assert_array_equal(p[key][field], dense[key][field])
        np.testing.assert_array_equal(p["raster_i"]["indices"], [0])
        np.testing.assert_array_equal(p["raster_i"]["times_ms"], [0.])
        onset = int(np.flatnonzero(p["gi"] > 0.)[0])
        nmda = int(np.flatnonzero(p["xpre"] > 0.)[0])
        prior.require(onset == round(delay/one.dt_ms) and nmda == round(.5/one.dt_ms),
                      "Only recurrent inhibitory arrival may shift")
        np.testing.assert_allclose(p["gi"][onset], 1.3/25 * center.inhibition_scale, rtol=1e-13, atol=0.)
        np.testing.assert_allclose(p["gi"][onset:], p["gi"][onset] * (
            1 - one.dt_ms / center.gaba_decay_ms)**np.arange(len(p["gi"])-onset), rtol=1e-12, atol=1e-14)
        twin = impulse_graph(br, replace(one, batch_size=2), center, delay, "population_exact")
        np.testing.assert_array_equal(twin["counts"][0], p["counts"][0])
        prior.require(not twin["counts"][1].any() and not np.any(twin["raster_i"]["trial_ids"]),
                      "A companion replica received an isolated input")
        impulses[label] = p["gi"][onset:]
        summary[label] = dict(delay_ms=delay, first_gaba_tick=onset, self_nmda_tick=nmda,
                              inhibitory_jump=float(p["gi"][onset]),
                              analytic_impulse_area=float(p["gi"][onset] * center.gaba_decay_ms))
    n = min(map(len, impulses.values()))
    np.testing.assert_array_equal(impulses["center"][:n], impulses["delayed"][:n])
    return dict(arms=summary, exact_aligned_gaba_impulses=True, dense_and_population_equal=True,
                independent_replicas=True, underlying_refractory_and_E_delay_preserved=True)


def outcome(raw, cfg):
    result = prior.outcome_brief(raw, cfg)
    rates = prior.causal_rates(raw["pool_counts"], dt_ms=cfg.dt_ms, pool_size=cfg.pool_size, window_ms=50.)
    clock = raw["time_ms"]
    gate = cfg.stim_on_ms + prior.POLICY["gate_fraction"]*(cfg.stim_off_ms-cfg.stim_on_ms)
    first = int(np.searchsorted(clock, gate))
    for row in result["rows"]:
        slot, rival = row["slot"], row["rival"]
        if rival is None:
            continue
        end = (cfg.stim_off_ms if row["latency_ms"] is None else cfg.stim_on_ms + row["latency_ms"])
        final = int(np.searchsorted(clock, min(end, cfg.stim_off_ms), side="right"))
        indices = np.flatnonzero((rates[slot, rival, first:final] > prior.POLICY["threshold_hz"]))
        row["first_rival_ready_ms_from_onset"] = float(clock[first+indices[0]]-cfg.stim_on_ms) if len(indices) else None
        row["rival_ready_ticks_by_decision"] = len(indices)
    return result


def summarize(seeds):
    tests = {}
    for seed, payload in seeds.items():
        base, changed = (payload[arm]["summary"]["rows"] for arm in ("center", "delayed"))
        weak = [(a,b) for a,b in zip(base, changed, strict=True) if a["kind"] == "weak_pair"]
        strong = [(a,b) for a,b in zip(base, changed, strict=True) if a["kind"] == "strong_preferred"]
        names = ("choice", "tie", "timeout")
        equal = [(a,b) for a,b in zip(base, changed, strict=True) if a["kind"] == "equal"]
        blank = [b for b in changed if b["kind"] == "blank"]
        newly_ready = sum(b["rival_ready_ticks_by_decision"] > a["rival_ready_ticks_by_decision"]
                          and b["first_rival_ready_ms_from_onset"] is not None
                          and (a["first_rival_ready_ms_from_onset"] is None
                               or b["first_rival_ready_ms_from_onset"] < a["first_rival_ready_ms_from_onset"])
                          for a,b in weak)
        more_rival = sum(b["rival_choice"] for _,b in weak) - sum(a["rival_choice"] for a,_ in weak)
        no_added_reject = sum(b["tie"] or b["timeout"] for _,b in weak) <= sum(a["tie"] or a["timeout"] for a,_ in weak)
        gates = dict(no_blank_response=all(b["timeout"] for b in blank),
                     equal_outcome_preserved=all(tuple(a[n] for n in names) == tuple(b[n] for n in names) for a,b in equal),
                     strong_preferences_preserved=all(not a["preferred"] or b["preferred"] for a,b in strong),
                     weak_rejections_nonworse=no_added_reject, additional_weak_rival=more_rival > 0,
                     earlier_weak_rival_readiness=newly_ready > 0)
        tests[seed] = dict(weak_rival_net_change=more_rival, weak_earlier_rival_slots=newly_ready, gates=gates)
    return tests


def execute(digest):
    import brian2 as br

    started, cpu = perf_counter(), process_time()
    lock_path = OUT / REG
    lock_ref = prior.bind(lock_path)
    lock = prior.read(lock_path)
    prior.require(lock_ref["sha256"] == digest and br.__version__ == "2.10.1"
                  and not (OUT / REVIEW).exists(), "Use the registered pinned CPU runtime once")
    expectation = registration()
    for key in expectation:
        if key != "recorded_at":
            prior.require(lock[key] == expectation[key], "Changed registration field " + key)
    _, _, _, center, prototype, schedule = prior.setup()
    saved = prior.read(PRIOR)
    seed_results = {}
    with state_lock(OUT / "k3_inhibitory_arrival_run_02.json"), reserve(prior.WORK / "cpu_fit_slots", timeout=120):
        validation = impulse_gate(br, prototype, center)
        print("Isolated inhibitory delay, dense parity and replica checks passed", flush=True)
        for seed in SEEDS:
            cfg = replace(prototype, seed=seed)
            results = {}
            for label, delay in DELAYS.items():
                model, initial, monitors = prior.start_arm(br, cfg, schedule, center, 1.)
                shift_gaba(model, delay)
                model.run()
                raw = model.collect()
                streams = prior.stream_counts(br, monitors)
                if label == "center" and seed == SEEDS[0]:
                    before = saved["comparison"]["1.0"]
                    prior.require(initial == before["initial_voltage_sha256"] and streams == before["external_stream_counts"]
                                  and prior.hash_arrays(raw["pool_counts"]) == before["pool_counts_sha256"],
                                  "Old local center failed bit-exact replay")
                elif label != "center":
                    before = results["center"]
                    prior.require(initial == before["initial_voltage_sha256"] and streams == before["external_stream_counts"],
                                  "Paired initial voltages or physical source event summaries changed")
                counts_path = OUT / f"k3_inhibitory_arrival_{seed}_{label}_01.npz"
                with counts_path.open("xb") as stream:
                    np.savez_compressed(stream, pool_counts=raw["pool_counts"].astype(np.uint16), time_ms=raw["time_ms"],
                        raster_e_indices=raw["raster"]["indices"], raster_e_times=raw["raster"]["times_ms"],
                        raster_i_indices=raw["raster_i"]["indices"], raster_i_times=raw["raster_i"]["times_ms"])
                receipt = dict(seed=seed, arm=label, delay_ms=delay, counts=prior.bind(counts_path),
                               summary=outcome(raw, cfg), initial_voltage_sha256=initial,
                               external_stream_counts=streams, pool_counts_sha256=prior.hash_arrays(raw["pool_counts"]))
                results[label] = receipt
                save_new(counts_path.with_suffix(".json"), receipt)
                print(f"Seed {seed} {label} complete", flush=True)
                del model, raw
            seed_results[str(seed)] = results
    gates = summarize(seed_results)
    return save_new(OUT / REVIEW, dict(schema="goal47_K3_inhibitory_arrival_nominal_review_v1",
        status="measured_paired_synthetic_controls", registration=lock_ref, technical=validation, seeds=seed_results,
        gates=gates, supports_native_image_pilot=all(all(x["gates"].values()) for x in gates.values()),
        exact_old_local_center_counts_replayed=True, human_outcomes_read=False, held_outcomes_read=False,
        native_image_paths=0, GPU_executed=False, fit_accepted=False, process_seconds=process_time()-cpu,
        wall_seconds=perf_counter()-started, recorded_at=now()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("register", "run"))
    parser.add_argument("--sha256")
    args = parser.parse_args()
    if args.mode == "register":
        OUT.mkdir(exist_ok=True)
        print(save_new(OUT / REG, registration()))
    else:
        print(execute(args.sha256))
