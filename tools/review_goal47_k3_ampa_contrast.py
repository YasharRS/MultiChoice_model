"""Recount the registered t11 fast-excitation control from archived spikes."""

from dataclasses import replace
from time import perf_counter, process_time

import numpy as np

from tools import validate_goal47_k3_ampa_contrast as trial
from tools.kaggle_parallel_vision import now


base, arrival, OUT = trial.base, trial.arrival, trial.OUT
RESULT = OUT / "k3_ampa_contrast_independent_replay_01.json"


def inspect(counts, clock, cfg, slots, policy):
    """Replay the original dwell rule on integer counts, including no response."""
    width = round(50. / cfg.dt_ms)
    threshold_count = policy["threshold_hz"] * cfg.pool_size * width * cfg.dt_ms / 1000.
    gate_ms = cfg.stim_on_ms + policy["gate_fraction"] * (cfg.stim_off_ms - cfg.stim_on_ms)
    first = int(np.searchsorted(clock, gate_ms))
    cumsum = np.cumsum(np.pad(counts, ((0, 0), (0, 0), (1, 0))), axis=-1, dtype=np.int64)
    rolling = cumsum[..., 1:] - cumsum[..., np.maximum(0, np.arange(len(clock)) - width + 1)]
    readout = []
    for path, slot in zip(rolling, slots, strict=True):
        best = path.argmax(axis=0)
        highest = path[best, np.arange(len(clock))]
        eligible = (highest > threshold_count) & ((path == highest).sum(axis=0) == 1)
        starts = np.flatnonzero(np.r_[True, (best[1:] != best[:-1]) | (eligible[1:] != eligible[:-1])])
        tick = None
        for left, right in zip(starts, np.r_[starts[1:], len(clock)], strict=True):
            left = max(left, first)
            if left >= right or not eligible[left]:
                continue
            stop = int(np.searchsorted(clock, clock[left] + policy["dwell_ms"] - 1e-9))
            if stop < right:
                tick = stop
                break
        choice = -1 if tick is None else int(best[tick])
        end = cfg.stim_off_ms if tick is None else min(cfg.stim_off_ms, clock[tick])
        rival = slot["rival"]
        ready = None if rival is None else np.flatnonzero(
            (path[rival, first:] > threshold_count) & (clock[first:] <= end + 1e-9))
        readout.append(dict(choice=choice, timeout=tick is None, tie=False,
                            latency_ms=None if tick is None else float(clock[tick]-cfg.stim_on_ms),
                            first_rival_ready_ms_from_onset=None if ready is None or not len(ready)
                                else float(clock[first+ready[0]]-cfg.stim_on_ms),
                            rival_ready_ticks_by_decision=None if ready is None else len(ready)))
    return readout


def verify_arm(arm, cfg):
    with np.load(base.checked(arm["counts"]), allow_pickle=False) as bundle:
        counts = bundle["pool_counts"].astype(np.uint32)
        clock = bundle["time_ms"]
    base.require(base.hash_arrays(counts) == arm["pool_counts_sha256"]
                 and counts.shape == (cfg.batch_size, cfg.n_choices, round(cfg.duration_ms / cfg.dt_ms))
                 and np.all(counts <= cfg.pool_size), "Wrong recorded spike counts")
    np.testing.assert_allclose(clock, np.arange(counts.shape[-1])*cfg.dt_ms, atol=1e-8, rtol=0.)
    slots = base.protocol_slots()
    summary = arm["summary"]
    observed = inspect(counts, clock, cfg, slots, base.POLICY)
    for slot, computed, producer in zip(slots, observed, summary["rows"], strict=True):
        base.require(all(producer[k] == v for k, v in slot.items()), "Nominal slot or rate program differs")
        for key, value in computed.items():
            if key in producer:
                base.require(value == producer[key], f"Spiking replay differs: {key}")
        computed["preferred"] = computed["choice"] >= 0 and computed["choice"] == slot["favored"]
        computed["rival_choice"] = computed["choice"] >= 0 and computed["choice"] == slot["rival"]
        base.require(computed["preferred"] == producer["preferred"]
                     and computed["rival_choice"] == producer["rival_choice"], "Wrong category in summary")
    weak = [r for i, r in enumerate(observed) if slots[i]["kind"] == "weak_pair"]
    strong = [r for i, r in enumerate(observed) if slots[i]["kind"] == "strong_preferred"]
    values = dict(weak_favored=sum(r["preferred"] for r in weak), weak_rival=sum(r["rival_choice"] for r in weak),
                  weak_other=sum(r["choice"] >= 0 and not (r["preferred"] or r["rival_choice"]) for r in weak),
                  weak_timeouts=sum(r["timeout"] for r in weak), weak_ties=sum(r["tie"] for r in weak),
                  strong_correct=sum(r["preferred"] for r in strong))
    base.require(all(summary[k] == v for k, v in values.items()), "Actual response summary differs")
    return values


def main():
    start, cpu = perf_counter(), process_time()
    ref = base.bind(trial.RESULT)
    report = base.read(base.checked(ref))
    spec = base.read(base.checked(report["registration"]))["design"]
    base.require(spec == trial.design() and all(report["technical"][k] for k in (
        "identity_replay_exact", "dense_population_agreement", "independent_replicas",
        "same_NMDA_GABA_and_E_to_I_impulses", "same_nonselective_impulse", "verified_ampa_Euler_decay")),
        "Missing registered design or impulse proof")
    _, _, _, _, template, _ = base.setup()
    base.require(set(report["seeds"]) == {str(s) for s in arrival.SEEDS}, "Both registered seeds required")
    summaries = {}
    for seed, arms in report["seeds"].items():
        cfg = replace(template, seed=int(seed))
        a, b = arms["center"], arms["candidate"]
        base.require(a["seed"] == b["seed"] == cfg.seed
                     and a["initial_voltage_sha256"] == b["initial_voltage_sha256"]
                     and a["external_stream_counts"] == b["external_stream_counts"],
                     "Streams differ from the original center")
        summaries[seed] = {name: verify_arm(arm, cfg) for name, arm in arms.items()}
    gates = arrival.summarize({k: {"center": v["center"], "delayed": v["candidate"]}
                               for k, v in report["seeds"].items()})
    accepted = all(all(x["gates"].values()) for x in gates.values())
    base.require(gates == report["gates"] and accepted == report["supports_paired_image_screen"],
                 "The original nominal eligibility differs")
    print(arrival.save_new(RESULT, dict(
        status="independently_replayed_paired_nominal_choices", source=base.bind(__file__),
        producer=ref, method="Independent integer moving-count and consecutive unique-winner replay",
        results=summaries, gates=gates, matched_initial_states_and_external_streams=True,
        actual_nominal_paths_checked=template.batch_size*len(summaries)*2, new_native_image_paths=0,
        supports_paired_image_screen=accepted, human_outcomes_read=False, held_outcomes_read=False,
        process_seconds=process_time()-cpu, wall_seconds=perf_counter()-start, recorded_at=now())))


if __name__ == "__main__":
    main()
