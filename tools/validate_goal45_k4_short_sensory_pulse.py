"""Measure one paired 50 ms sensory pulse in the full protected W0 CPU circuit."""

from argparse import ArgumentParser
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from time import monotonic, process_time

from tools import resume_goal40_k4_reservoir_operating_controls as archive
from tools import validate_goal42_k4_prestimulus_pool_bias as protected

import numpy as np

BASE = archive.locked
bind, read, require, checked = BASE.binding, BASE.read, BASE.require, protected.checked
OUT = BASE.OUT.with_name("pooled_human_fit_20261112_v45")
PLAN = OUT / "K4_short_sensory_pulse_CPU_registration_01.json"
RUN = OUT / "K4_short_sensory_pulse_CPU_01"
MEAN_PROOF = OUT / "K4_pair_mean_pulse_feasibility_01.json"
MEAN_SHA = "18e0d309858dbe8e675c42f420d23b9981586169df0cfdb452c49f114db2ed0e"
START_MS, STOP_MS, RATE_HZ = 250., 300., 50.24
WATCHDOG_SECONDS = 360.
PAIR = (2, 3)
EQUAL = {5: 2, 10: 3}
STRONG = {6: 2, 7: 3, 8: 3, 9: 2}


def now():
    return datetime.now(timezone.utc).isoformat()


def schedules():
    programs, preferred = BASE.schedules()
    sham = np.empty_like(programs["background"].rates_hz)
    slots = []
    for slot in range(BASE.CONFIG.batch_size):
        if slot == 0:
            case, kind, target = "blank_anchor", "background", None
        elif slot == 15:
            case, kind, target = "equal_anchor", "rotating", None
        elif slot in EQUAL:
            case, kind, target = "equal_stress", "rotating", EQUAL[slot]
        elif slot in STRONG:
            case, kind, target = "strong_stress", "rotating", STRONG[slot]
        elif slot < 5:
            case, kind, target = "strong_anchor", "rotating", None
        else:
            case, kind, target = "weak_stress", "weak_pair", sum(PAIR)-int(preferred["weak_pair"][slot])
        sham[:, slot] = programs[kind].rates_hz[:, slot]
        old = -1 if kind == "background" else int(preferred[kind][slot])
        require(target is None or target in PAIR, "The pulse must stay within the Cup/Pear pair")
        slots.append(dict(slot=slot, case=case, archive_case=kind, preferred=old, pulse_option=target))

    pulsed = sham.copy()
    first, stop = (round(t / BASE.CONFIG.dt_ms) for t in (START_MS, STOP_MS))
    for row in slots:
        slot, target = row["slot"], row["pulse_option"]
        if target is not None:
            donor = sum(PAIR)-target
            pair_total = sham[first:stop, slot, target] + sham[first:stop, slot, donor]
            require(np.all(pair_total >= RATE_HZ) and np.all(sham[first:stop, slot, target] < RATE_HZ),
                    "The fixed pulse must raise the intended rate within the available pair total")
            pulsed[first:stop, slot, target] = RATE_HZ
            pulsed[first:stop, slot, donor] = pair_total - RATE_HZ
    np.testing.assert_array_equal(sham[:first], pulsed[:first])
    np.testing.assert_array_equal(sham[stop:], pulsed[stop:])
    np.testing.assert_array_equal(sham[..., :2], pulsed[..., :2])
    np.testing.assert_allclose(sham.sum(2), pulsed.sum(2), rtol=0., atol=1e-12)
    require([sum(row["case"] == "weak_stress" and row["pulse_option"] == k for row in slots) for k in PAIR] == [4, 4],
            "Both directions need exactly four preassigned weak controls")
    return BASE.RateSchedule(sham), BASE.RateSchedule(pulsed), slots


def design():
    mean = bind(MEAN_PROOF)
    result = read(checked(mean))
    require(mean["sha256"] == MEAN_SHA and result["comparisons"]["all_easy_leaders_preserved"]["feasible"]
            and not result["held_outcomes_read"] and not result["new_native_paths"], "Exact physical motivation required")
    review, files = protected.baseline_refs()
    w0, config, parameters, policy = BASE.w0_identity()
    require(config == BASE.CONFIG and policy == BASE.POLICY, "Exact W0 configuration required")
    sham, pulse, slots = schedules()
    return dict(
        schema="goal45_K4_short_sensory_pulse_CPU_v1", source=bind(__file__), mean_feasibility=mean,
        helpers=[bind(archive.__file__), bind(BASE.__file__), bind(protected.__file__)],
        W0=w0, parameters=parameters, config=config.to_dict(), readout=policy, backend="numpy", Brian2="2.10.1",
        prior_review=review, prior_files=files, sham_schedule_sha256=sham.sha256, pulse_schedule_sha256=pulse.sha256,
        pulse_start_ms=START_MS, pulse_stop_ms=STOP_MS, pulse_rate_hz=RATE_HZ, slots=slots,
        design="One mixed B20 schedule on the unchanged full W0 CPU circuit, using the exact archived seed, "
               "initial states and same physical slots. The 50 ms pulse starts 200 ms into the sensory window. "
               "Within each assigned slot it raises one Cup/Pear pool to the independently established nominal "
               "preferred sensory rate and debits only its pair partner. Recover sham paths from matched raw W0 archives. "
               "Blank, equal and four rotating anchors have unchanged inputs. Separate equal/strong stress slots "
               "receive balanced opposing pulse directions. In weak slots the pulse opposes the original preference.",
        guard="Require at least one new pulse-directed unique choice in each weak direction and no extra ties/timeouts "
              "in either direction. Every originally correct strong stress response must survive and strong rejects "
              "must not increase. Equal stress must not create additional unique responses or ties. All unmodified "
              "paths and pre-pulse population counts must exactly reproduce the archive. Distinguish a reversal of a "
              "unique response from a new response after a sham omission.",
        scope="Synthetic sufficiency at one pulse clock and seed. No images, human targets, fitted parameters, "
              "changed circuit, new readout or Kaggle submission. The test does not define an image-pulse generator.",
        deadline_seconds=WATCHDOG_SECONDS, human_rows_allowed=False, held_outcomes_allowed=False,
    )


def archive_pairs(files, slots, pulse, change):
    archives = {case: archive.load_archive(checked(ref), stored=True) for case, ref in files.items()}
    original = np.empty_like(pulse["pool_counts"])
    streams = {name: np.empty_like(pulse[name]) for name in archive.PAIRED}
    for row in slots:
        slot = row["slot"]
        reference = archives[row["archive_case"]]
        np.testing.assert_array_equal(reference["time_ms"], pulse["time_ms"])
        original[slot] = reference["pool_counts"][slot]
        for name, values in streams.items():
            span = len(values) // BASE.CONFIG.batch_size
            sl = slice(slot*span, (slot+1)*span)
            values[sl] = reference[name][sl]
    stimulus_key = "input_stimulus_e_counts"
    for name, values in streams.items():
        if name != stimulus_key:
            np.testing.assert_array_equal(values, pulse[name])
    observed = (pulse[stimulus_key]-streams[stimulus_key]).reshape(BASE.CONFIG.batch_size, BASE.CONFIG.n_e)
    changed_pool = change.any(axis=0)
    expected_sign = np.sign(change.sum(axis=0))
    actual = observed[:, :4*BASE.CONFIG.pool_size].reshape(len(slots), 4, BASE.CONFIG.pool_size)
    require(not observed[:, 4*BASE.CONFIG.pool_size:].any() and not actual[~changed_pool].any()
            and np.all(actual[expected_sign > 0] >= 0) and np.all(actual[expected_sign < 0] <= 0)
            and np.any(actual[expected_sign > 0] > 0) and np.any(actual[expected_sign < 0] < 0),
            "Paired stimulus spike counts did not obey the signed physical pulse")
    unmodified = [row["slot"] for row in slots if row["pulse_option"] is None]
    first = round(START_MS / BASE.CONFIG.dt_ms)
    np.testing.assert_array_equal(pulse["pool_counts"][:, :, :first], original[:, :, :first])
    np.testing.assert_array_equal(pulse["pool_counts"][unmodified], original[unmodified])
    for key, array in pulse.items():
        if key.startswith("raster"):
            np.testing.assert_array_equal(array, archives["background"][key])
    return original, actual.sum(axis=2)


def summarize(sham, pulse, clock, slots, input_changes):
    counts = (sham, pulse)
    rates = [BASE.causal_rates(x, dt_ms=BASE.CONFIG.dt_ms, pool_size=BASE.CONFIG.pool_size) for x in counts]
    outcomes = [BASE.apply_policy(x, clock, BASE.POLICY, window_ms=1000.) for x in rates]
    response = []
    measure = (clock >= START_MS) & (clock < BASE.CONFIG.stim_off_ms)
    for row in slots:
        slot, target = row["slot"], row["pulse_option"]
        arms = []
        for causal, result in zip(rates, outcomes, strict=True):
            choice = int(result["choice"][slot])
            arms.append(dict(choice=choice, tie=bool(result["tie"][slot]), timeout=bool(result["timeout"][slot]),
                             latency_ms=float(result["neural_latency_ms"][slot]) if choice >= 0 else None,
                             pulse_option_peak_hz=float(causal[slot, target, measure].max()) if target is not None else None))
        response.append(dict(**row, sham=arms[0], pulse=arms[1], input_spike_count_delta=input_changes[slot].tolist()))

    def rejects(rows, key):
        return tuple(sum(row[key][field] for row in rows) for field in ("tie", "timeout"))

    def nonworse(rows):
        return all(a <= b for a, b in zip(rejects(rows, "pulse"), rejects(rows, "sham"), strict=True))

    weak, strong, equal = ([row for row in response if row["case"] == name] for name in (
        "weak_stress", "strong_stress", "equal_stress"))
    directions = {}
    for target in PAIR:
        group = [row for row in weak if row["pulse_option"] == target]
        gained = [row for row in group if row["sham"]["choice"] != target and row["pulse"]["choice"] == target]
        directions[str(target)] = dict(slots=len(group), new_pulse_option_choices=len(gained),
            unique_opposite_to_pulse=sum(row["sham"]["choice"] == sum(PAIR)-target for row in gained),
            omission_to_pulse=sum(row["sham"]["timeout"] for row in gained), rejects_nonworse=nonworse(group),
            sham_rejects=rejects(group, "sham"), pulse_rejects=rejects(group, "pulse"))
    gates = dict(
        weak_both_directions=all(row["new_pulse_option_choices"] > 0 and row["rejects_nonworse"]
                                  for row in directions.values()),
        strong_protection=nonworse(strong) and all(row["sham"]["choice"] != row["preferred"] or
            row["pulse"]["choice"] == row["preferred"] for row in strong),
        equal_protection=sum(row["pulse"]["choice"] >= 0 for row in equal) <= sum(row["sham"]["choice"] >= 0 for row in equal)
            and rejects(equal, "pulse")[0] <= rejects(equal, "sham")[0],
        blank_preserved=all(row["pulse"]["timeout"] for row in response if row["case"] == "blank_anchor"),
    )
    return dict(rows=response, weak_directions=directions, gates=gates, passes_synthetic_controls=all(gates.values()))


def run(digest):
    import brian2 as br

    require(not RUN.exists() and br.__version__ == "2.10.1", "Use a fresh output and the pinned Brian2 runtime")
    lock_ref = bind(PLAN)
    lock = read(checked(lock_ref))
    require(lock_ref["sha256"] == digest and {key: value for key, value in lock.items() if key != "recorded_at"} == design(),
            "Use the exact prospective control registration")
    RUN.mkdir(exist_ok=False)
    began, cpu = monotonic(), process_time()
    progress = RUN / "progress.jsonl"
    report = dict(schema="goal45_K4_short_sensory_pulse_CPU_result_v1", registration=lock_ref, backend="numpy",
                  synthetic_replicas=0, new_native_image_paths=0, held_outcomes_read=False, raw_human_rows_read=False,
                  gpu_submission=False, human_fit_accepted=False, pid=os.getpid())

    def emit(stage, **fields):
        line = json.dumps(dict(stage=stage, pid=os.getpid(), wall_seconds=monotonic()-began, **fields), allow_nan=False)
        with progress.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(line + "\n")
        print(line, flush=True)

    try:
        with BASE.reserve(OUT.parent / "cpu_fit_slots", timeout=60):
            sham, pulse, slots = schedules()
            emit("starting_paired_synthetic_batch")
            data = archive.simulate(BASE.build_recurrence_network, BASE.CONFIG, pulse, emit, began+WATCHDOG_SECONDS)
            report["checkpoint"], saved = archive.save_checkpoint(RUN / "synthetic_native_counts.npz", data)
            report["synthetic_replicas"] = BASE.CONFIG.batch_size
            original, changes = archive_pairs(lock["prior_files"], slots, saved, pulse.rates_hz-sham.rates_hz)
            report.update(summarize(original, saved["pool_counts"], saved["time_ms"], slots, changes))
            emit("verified_archive_pairing_and_scores", passes=report["passes_synthetic_controls"])
            report.update(status="verified_paired_synthetic_control", exact_stream_and_prefix_checks=True)
    except Exception as error:
        report.update(status="execution_failed", error_type=type(error).__name__, error=str(error))
        raise
    finally:
        report.update(process_seconds=process_time()-cpu, wall_seconds=monotonic()-began, recorded_at=now())
        BASE.write(RUN / "report.json", report)
    return bind(RUN / "report.json")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("register")
    actions.add_parser("run").add_argument("--sha256", required=True)
    args = parser.parse_args()
    if args.action == "register":
        BASE.write(PLAN, dict(**design(), recorded_at=now()))
        print(bind(PLAN))
    else:
        print(run(args.sha256))
