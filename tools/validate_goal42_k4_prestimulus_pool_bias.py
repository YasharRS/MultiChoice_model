"""Run one matched, synthetic CPU operating check of a prestimulus pool-rate redistribution."""
from argparse import ArgumentParser
import gc
import json
import os
from pathlib import Path
from datetime import datetime, timezone
from time import monotonic, process_time

from tools import resume_goal40_k4_reservoir_operating_controls as archive
import numpy as np


BASE = archive.locked
OUT = BASE.OUT.with_name("pooled_human_fit_20261112_v42")
SCHEMA = "goal42_K4_prestimulus_pool_bias_control_v1"
OBSERVED_SHA = "54bf79b4ce9acf9c5615109b5996a6a4307bcd683b828e6612b14f1638443978"
MOTIVATION_REGISTRATION_SHA = "989116e317a7484ad70b7272225775d21edb4aa02e14abbccc4b32d2e25d508a"
MOTIVATION_SOURCE_SHA = "5910cc31458365b6aca42cb78cdbc07b9876e7e373a777addeb093a84995c793"
BASELINE_SHA = "ecd9c2a320ebd9e5c8e1b18ad36dd139f4e354c4599daeb4930264aa9140bb8d"
AMPLITUDE_HZ = 12.
PRE_MS = 50.
WATCHDOG_SECONDS = 360.
PAIR = (2, 3)
CASES = (
    ("blank_anchor", "background", (0,), (0,)),
    ("equal_anchor", "rotating", (15,), (0,)),
    ("blank", "background", (13, 18, 14, 19), (1, -1, 1, -1)),
    ("equal", "rotating", (5, 10), (1, -1)),
    ("strong", "rotating", (1, 6, 2, 7, 3, 8, 4, 9), (1, -1, 1, -1, 1, -1, 1, -1)),
    ("weak", "weak_pair", (11, 16, 12, 17), (1, -1, 1, -1)),
)


def fresh(path):
    path = Path(path).resolve()
    BASE.require(path.parent == OUT.resolve() and not path.exists(), "Use a fresh Goal42 output")
    return path


def checked(ref):
    path = Path(ref["path"])
    BASE.require(BASE.binding(path) == ref, "Bound proof changed: " + path.name)
    return path


def verified_motivation():
    result_ref = BASE.binding(OUT / "k4_participant_option_stability_01.json")
    BASE.require(result_ref["sha256"] == OBSERVED_SHA, "Original ownTRAIN result differs")
    report = BASE.read(result_ref["path"])
    original = BASE.read(checked(report["registration"]))
    BASE.require(report["registration"]["sha256"] == MOTIVATION_REGISTRATION_SHA
                 and original["source_files"][0]["sha256"] == MOTIVATION_SOURCE_SHA
                 and original["source_files"][0] == BASE.binding(BASE.ROOT / "tools/audit_goal42_k4_participant_option_stability.py")
                 and original["targets_opened"] is original["held_outcomes_allowed"] is False
                 and report["schema"] == original["schema"] == "goal42_K4_option_selective_participant_stability_v1"
                 and report["status"] == "ownTRAIN_participant_option_stability_complete"
                 and report["ownTRAIN_images"] == 560 and report["ownTRAIN_sources"] == 112
                 and report["ownTRAIN_observations"] == 11200 and report["participants"] == 20
                 and report["optimizer_calls"] == report["new_native_paths"] == 0
                 and report["held_outcomes_read"] is report["human_fit_accepted"] is False,
                 "Exact outcome-free motivation provenance required")
    rows = report["results"]
    names = ["cup_to_pear", "pear_to_cup"]
    raw = {name: rows[name]["shuffle"]["tail"] for name in names}
    ordered = sorted(names, key=raw.get)
    holm = {ordered[0]: min(1., 2. * raw[ordered[0]]),
            ordered[1]: min(1., max(2. * raw[ordered[0]], raw[ordered[1]]))}
    wrong_counts = {"pooled": 1907, "cup_to_pear": 192, "pear_to_cup": 218}
    for name, row in rows.items():
        desc, shuffled = row["descriptive"], row["shuffle"]
        groups = desc["by_group"]
        count = sum(group["wrong_trials"] for group in groups)
        weighted = sum(group["wrong_trials"] * group["alignment"] for group in groups) / count
        tail = holm.get(name, shuffled["tail"])
        BASE.require([group["source_group"] for group in groups] == [0, 1, 2]
                     and count == desc["wrong_trials"] == wrong_counts[name]
                     and abs(weighted - desc["alignment"]) <= 1e-14
                     and min(weighted, *(group["alignment"] for group in groups)) > 0.
                     and tail <= .05 and row["passes"] is True
                     and (name == "pooled" or tail == shuffled["holm_tail"]),
                     "Original reported participant gates do not replay")
    BASE.require(report["qualifies_synthetic_mechanism_control"] is True, "Synthetic control not qualified")
    return dict(summary=result_ref, ownTRAIN_registration=report["registration"],
                pooled_wrong_count=wrong_counts["pooled"], focal_adjusted_shuffle_tails=holm,
                cup_to_pear_fixed_profile_interval=rows["cup_to_pear"]["fixed_profile_bootstrap"]["percentile_95"],
                individual_rows_read=False)


def baseline_refs():
    review = BASE.binding(BASE.OUT / "k4_nmda_reservoir_operating_final_review_01.json")
    BASE.require(review["sha256"] == BASELINE_SHA, "Protected CPU controls review changed")
    original = BASE.read(review["path"])
    BASE.require(original["status"] == "verified_complete", "Independent protected CPU proof incomplete")
    files = {case: original["files"][f"protected_{case}"] for case in BASE.CASES}
    for ref in files.values():
        checked(ref)
    return review, files


def prepare():
    programs, preferred = BASE.schedules()
    mixed = np.empty_like(programs["background"].rates_hz)
    signs, used, slots = np.zeros(BASE.CONFIG.batch_size), set(), []
    for name, kind, indexes, directions in CASES:
        for slot, sign in zip(indexes, directions, strict=True):
            BASE.require(slot not in used and sign in (-1, 0, 1), "Duplicate or invalid synthetic slot")
            used.add(slot)
            signs[slot] = sign
            mixed[:, slot] = programs[kind].rates_hz[:, slot]
            label = -1 if kind == "background" else int(preferred[kind][slot])
            slots.append(dict(slot=slot, condition=name, archived_condition=kind,
                              sign=sign, preferred=label))
    BASE.require(used == set(range(20)) and signs.sum() == 0. and PRE_MS == BASE.CONFIG.stim_on_ms,
                 "Synthetic physical slot coverage, symmetry or clock changed")
    bg = np.full((20, BASE.CONFIG.n_e), 2400.)
    bg[:, :4 * BASE.CONFIG.pool_size] = 2392.
    pulsed = bg.copy()
    for pool, direction in zip(PAIR, (1, -1), strict=True):
        block = slice(pool * BASE.CONFIG.pool_size, (pool + 1) * BASE.CONFIG.pool_size)
        pulsed[:, block] += direction * AMPLITUDE_HZ * signs[:, None]
    np.testing.assert_array_equal(bg.sum(axis=1), pulsed.sum(axis=1))
    BASE.require(np.all(pulsed >= 0.) and np.all(pulsed * BASE.CONFIG.dt_ms / 1000. <= 1.)
                 and not mixed[:round(PRE_MS / BASE.CONFIG.dt_ms)].any(),
                 "Rates left the native Poisson domain or introduced prestimulus sensory input")
    return BASE.RateSchedule(mixed), bg, pulsed, sorted(slots, key=lambda row: row["slot"]), programs


def design():
    motivation = verified_motivation()
    reference, files = baseline_refs()
    schedule, _, _, slots, programs = prepare()
    w0, config, params, policy = BASE.w0_identity()
    BASE.require(config == BASE.CONFIG and policy == BASE.POLICY and config.seed == 2026110201,
                 "Exact protected W0 control circuit and readout required")
    sources = (Path(__file__), Path(archive.__file__), Path(BASE.__file__),
               BASE.ROOT / "decision/recurrence_ablation.py", BASE.ROOT / "decision/recurrence_ablation_graph.py",
               BASE.ROOT / "decision/runner.py", BASE.ROOT / "behavioral/research/case_locked_readout.py")
    return dict(
        schema=SCHEMA, status="locked_before_synthetic_cpu_control", source_files=[BASE.binding(path) for path in sources],
        motivation=motivation, protected_CPU_review=reference, protected_CPU_files=files, protected_W0=w0,
        physical_parameters=params, config=config.to_dict(), policy=policy, Brian2="2.10.1", backend="numpy",
        amplitude_Hz=AMPLITUDE_HZ, start_ms=0., stop_ms=PRE_MS, pair=list(PAIR), slots=slots,
        schedule_sha256=schedule.sha256, archived_schedule_sha256={case: item.sha256 for case, item in programs.items()},
        intervention="Redistribute selective excitatory background rates by +12/-12 Hz in signed swapped pairs "
                     "from 0 to 50 ms, then restore the exact background vector. Inhibitory/nonselective and "
                     "sensory sources, total rate, all recurrent equations, connections, conductance and seed "
                     "remain identical. No image, participant profile, true-class data or fitted value is used.",
        anchor_gate="Exact physical slot-zero blank counts/raster and slot-15 equal counts, and exact I/sensory "
                    "input counts and E/I initial voltages in every slot. E counts unchanged in unaffected cells; "
                    "paired counts directionally monotone in affected cells.",
        operating_gates="No blank decisions/ties; no additional equal rejections or two equal outcomes on the "
                        "same option; strong preferred accuracy per option and combined ties/timeouts nonworse "
                        "than paired W0. Require positive early (50–150 ms) weak favored-minus-opponent firing "
                        "gap effect under both signed swaps, and no additional weak rejections.",
        scope="One 20-slot synthetic check, not full-power controls, calibrated choices, image evidence, "
              "official CUDA or GPU qualification.",
        deadline_seconds=WATCHDOG_SECONDS, held_outcomes_allowed=False, human_rows_allowed=False,
        optimizer_calls=0, native_image_paths=0,
    )


def simulate(schedule, base, pulse, emit, deadline):
    import brian2 as br
    from decision.runner import _array_payload

    BASE.require(br.__version__ == "2.10.1", "Pinned Brian2 runtime required")
    model = BASE.build_recurrence_network(BASE.CONFIG, stimulus_rates_hz=schedule)
    bg = model.objects["background_e"]
    initial = {"initial_e_mV": archive.owned_array(model.E.V[:] / br.mV),
               "initial_i_mV": archive.owned_array(model.I.V[:] / br.mV)}
    monitors = {name: br.SpikeMonitor(model.objects[name], record=False, name="sealed_input_" + name)
                for name in BASE.STREAMS}
    model.network.add(*monitors.values())
    np.testing.assert_array_equal(bg.rates[:] / br.Hz, base.ravel())
    bg.rates = pulse.ravel() * br.Hz
    np.testing.assert_array_equal(bg.rates[:] / br.Hz, pulse.ravel())
    emit("prestimulus", duration_ms=PRE_MS)
    model.run(duration_ms=PRE_MS)
    BASE.require(abs(float(model.network.t / br.ms) - PRE_MS) <= 1e-9, "Off-grid pulse end")
    bg.rates = base.ravel() * br.Hz
    np.testing.assert_array_equal(bg.rates[:] / br.Hz, base.ravel())

    def progress(elapsed, completed, start, duration):
        emit("integrating", complete_fraction=float(completed), brian_elapsed_seconds=float(elapsed / br.second))
        if monotonic() > deadline:
            raise TimeoutError("Synthetic K4 control exceeded its operational watchdog")

    model.run(duration_ms=BASE.CONFIG.duration_ms - PRE_MS, report=progress, report_period=12 * br.second)
    emit("capturing_owned_arrays")
    payload = {key: archive.owned_array(value) for key, value in _array_payload(model.collect()).items()}
    payload.update(initial)
    payload.update({f"input_{key}_counts": archive.owned_array(value.count[:]) for key, value in monitors.items()})
    del monitors, bg, model
    gc.collect()
    archive.validate_payload(payload)
    return payload


def matched_data(files, slots, candidate, pulse_delta):
    paired = {key: archive.load_archive(checked(ref), stored=True) for key, ref in files.items()}
    result = {name: np.empty_like(candidate[name]) for name in archive.PAIRED}
    counts = np.empty_like(candidate["pool_counts"])
    for row in slots:
        slot = row["slot"]
        ref = paired[row["archived_condition"]]
        np.testing.assert_array_equal(ref["time_ms"], candidate["time_ms"])
        counts[slot] = ref["pool_counts"][slot]
        for name, value in result.items():
            segment = len(value) // 20
            span = slice(slot * segment, (slot + 1) * segment)
            value[span] = ref[name][span]
    affected = "input_background_e_counts"
    for name, value in result.items():
        if name != affected:
            np.testing.assert_array_equal(candidate[name], value)
    difference = candidate[affected] - result[affected]
    flat = pulse_delta.ravel()
    BASE.require(np.all(difference[flat == 0.] == 0) and np.all(difference[flat > 0.] >= 0)
                 and np.all(difference[flat < 0.] <= 0) and np.any(difference[flat > 0.] > 0)
                 and np.any(difference[flat < 0.] < 0), "Paired input streams or signed Poisson effects differ")
    np.testing.assert_array_equal(counts[[0, 15]], candidate["pool_counts"][[0, 15]])
    for key, value in candidate.items():
        if key.startswith("raster"):
            np.testing.assert_array_equal(value, paired["background"][key])
    return counts, difference.reshape(20, BASE.CONFIG.n_e)


def evaluate(paired, candidate, slots, change):
    cfg = BASE.CONFIG
    clock = candidate["time_ms"]
    counts = (paired, candidate["pool_counts"])
    rates = [BASE.causal_rates(count, dt_ms=cfg.dt_ms, pool_size=cfg.pool_size) for count in counts]
    decisions = [BASE.apply_policy(x, clock, BASE.POLICY, window_ms=1000.) for x in rates]
    records = {}
    for name, _, indices, signs in CASES:
        ids = list(indices)
        target = np.asarray([slots[i]["preferred"] for i in ids])
        arms = []
        for data in decisions:
            choices = data["choice"][ids]
            arms.append(dict(choices=choices.tolist(), ties=int(data["tie"][ids].sum()),
                             timeouts=int(data["timeout"][ids].sum()),
                             strong_correct_by_option={str(k): int(np.sum((target == k) & (choices == k)))
                                                       for k in range(4)} if name == "strong" else {}))
        row = dict(slots=ids, protected=arms[0], redistributed=arms[1])
        if name in ("blank", "equal", "strong", "weak"):
            oriented = []
            for mask in ((clock >= 25.) & (clock < PRE_MS), (clock >= PRE_MS) & (clock < 150.)):
                gaps = [np.asarray(signs) * (x[ids, PAIR[0]][:, mask] - x[ids, PAIR[1]][:, mask]).mean(axis=1)
                        for x in rates]
                oriented.append((gaps[1] - gaps[0]).tolist())
            row.update(prestimulus_gap_change_Hz=oriented[0], early_gap_change_Hz=oriented[1])
        records[name] = row
    def nonworse_rejects(name):
        before, after = (records[name][arm] for arm in ("protected", "redistributed"))
        return after["timeouts"] <= before["timeouts"] and after["ties"] <= before["ties"]
    blank, equal, strong, weak = (records[name]["redistributed"] for name in ("blank", "equal", "strong", "weak"))
    equal_choices = [choice for choice in equal["choices"] if choice >= 0]
    early = np.asarray(records["weak"]["early_gap_change_Hz"])
    gates = dict(
        no_blank_decisions=blank["timeouts"] == 4 and blank["ties"] == 0,
        equal_controls_preserved=bool(nonworse_rejects("equal") and len(set(equal_choices)) == len(equal_choices)),
        strong_controls_preserved=nonworse_rejects("strong") and all(
            value >= records["strong"]["protected"]["strong_correct_by_option"][key]
            for key, value in strong["strong_correct_by_option"].items()),
        weak_rejections_nonworse=nonworse_rejects("weak"),
        weak_early_signed_gap_positive_both_swaps=bool(early[::2].mean() > 0. and early[1::2].mean() > 0.),
    )
    change_by_pool = change[:, :4 * cfg.pool_size].reshape(20, 4, cfg.pool_size).sum(2).tolist()
    return dict(records=records, gates=gates, input_E_count_change_by_slot_and_pool=change_by_pool,
                control_eligible=all(gates.values()))


def run(registration, digest, output):
    output = fresh(output)
    start, cpu = monotonic(), process_time()
    receipt = BASE.binding(registration)
    lock = BASE.read(receipt["path"])
    BASE.require(receipt["sha256"] == digest and {k: v for k, v in lock.items() if k != "recorded_at"} == design(),
                 "Use exact prospective Goal42 synthetic control registration")
    output.mkdir()
    def emit(stage, **metadata):
        line = json.dumps(dict(stage=stage, pid=os.getpid(), wall_seconds=monotonic()-start, **metadata))
        with (output / "progress.jsonl").open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(line + "\n")
        print(line, flush=True)
    report = dict(schema=SCHEMA, registration=receipt, native_image_paths=0, human_rows_read=0,
                  held_outcomes_read=False, cuda_run=False, human_fit_accepted=False, optimizer_calls=0)
    try:
        with BASE.reserve(BASE.OUT.parent / "cpu_fit_slots", timeout=30):
            schedule, base, pulsed, slots, _ = prepare()
            payload = simulate(schedule, base, pulsed, emit, start + WATCHDOG_SECONDS)
            saved, raw = archive.save_checkpoint(output / "synthetic_native_counts.npz", payload)
            report["native_checkpoint"] = saved
            paired, change = matched_data(lock["protected_CPU_files"], slots, raw, pulsed - base)
            report.update(evaluate(paired, raw, slots, change))
            report.update(status="synthetic_cpu_control_complete", exact_zero_anchors_replayed=True,
                          exact_unchanged_input_streams_replayed=True, passed_native_GPU_qualification=False)
    except Exception as error:
        report.update(status="execution_failed", error_type=type(error).__name__, error=str(error))
        raise
    finally:
        report.update(process_seconds=process_time()-cpu, wall_seconds=monotonic()-start)
        BASE.write(output / "report.json", report)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    register = actions.add_parser("register")
    execute = actions.add_parser("run")
    for action in (register, execute):
        action.add_argument("--output", type=Path, required=True)
    execute.add_argument("--registration", type=Path, required=True)
    execute.add_argument("--sha256", required=True)
    args = parser.parse_args()
    if args.action == "register":
        destination = fresh(args.output)
        BASE.write(destination, dict(**design(), recorded_at=datetime.now(timezone.utc).isoformat()))
        print(BASE.binding(destination))
    else:
        run(args.registration, args.sha256, args.output)
