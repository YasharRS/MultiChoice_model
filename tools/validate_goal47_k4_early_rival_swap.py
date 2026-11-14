"""Test if protected W0 can recruit a rival given competitive early input."""

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
from time import monotonic, process_time

from tools import resume_goal40_k4_reservoir_operating_controls as runtime
from tools import validate_goal42_k4_prestimulus_pool_bias as archive
from tools.kaggle_parallel_vision import now

import numpy as np


BASE = runtime.locked
CFG = BASE.CONFIG
TASK = "4class"
OUT = BASE.OUT.with_name("pooled_human_fit_20261113_v48")
REGISTRATION = OUT / "k4_early_rival_swap_registration_01.json"
RUN = OUT / "k4_early_rival_swap_CPU_01"
FROZEN_RATES = OUT.with_name("pooled_human_fit_20261113_v47") / "rates_4class.json"
FOCAL = OUT / "k4_fite4c1644c_raw_rival_review_01.json"
SHORT_PULSE = OUT.with_name("pooled_human_fit_20261112_v45") / "K4_short_sensory_pulse_CPU_01" / "report.json"
MOTIVATION_SHA = "e0a8c9e1c6ab004ec0aef0f2b7d9cc72d2b9324a8499cb25612f765dbe1afc12"
SCHEMA = "goal47_K4_native_early_rival_swap_mechanism_v1"
ONSET, SWAP_STOP, OFFSET = 500, 3000, 10500
STEPS, WATCHDOG_SECONDS = 30000, 540.
PAIR = {2: 3, 3: 2}
FOCUS_SLOTS = (1, 2, 3, 5, 6, 7, 10, 11, 12, 15, 16, 17)


def build_schedules():
    rate_receipt = BASE.binding(FROZEN_RATES)
    rate_index = BASE.read(archive.checked(rate_receipt))
    recent = BASE.binding(FOCAL)
    BASE.require(recent["sha256"] == MOTIVATION_SHA, "Use the independently verified recent raw-spike study")
    focal = BASE.read(archive.checked(recent))
    BASE.require(focal["status"] == "verified_same_image_rates_and_neural_traces"
                 and not focal["held_outcomes_read"] and focal["focal_images"] == len(FOCUS_SLOTS),
                 "Expected the original twelve matched screen images")
    panel = BASE.read(archive.checked(rate_index["panel"]))
    task = panel["tasks"][TASK]
    BASE.require(rate_index["identity"]["protected"] == "case-baseline"
                 and rate_index["panel"] == focal["panel"]
                 and rate_index["parity"]["original_native_Hz_bit_exact"] is True,
                 "Exact protected W0 input receipt differs")
    fixture = BASE.read(archive.checked(task["fixture"]))
    images = sorted((x for x in fixture["rows"] if x["index"] in task["screen_indices"]
                     and x["label"] in PAIR and x["noise_level"] == .92), key=lambda x: x["index"])
    BASE.require(len(images) == len(FOCUS_SLOTS) and {x["index"] for x in images}
                 == {x["stimulus_index"] for x in focal["per_image"]}, "Focal image identity changed")
    BASE.require(Counter(x["label"] for x in images) == {2: 6, 3: 6}, "Require both directions")
    refs = dict(receipt=rate_receipt, rates=rate_index["rates"], fixture=task["fixture"],
                panel=rate_index["panel"], focal=recent, earlier_short_pulse=BASE.binding(SHORT_PULSE))
    previous = BASE.read(archive.checked(refs["earlier_short_pulse"]))
    BASE.require(previous["status"] == "verified_paired_synthetic_control"
                 and all(r["new_pulse_option_choices"] == 0 for r in previous["weak_directions"].values()),
                 "Retain the earlier short synthetic-pulse result")
    with np.load(archive.checked(refs["rates"]), allow_pickle=False) as data:
        edges, indices, reference = (data[key] for key in ("tick_edges", "index", "reference_hz"))
    np.testing.assert_array_equal(edges, np.rint(np.linspace(50, 1050, 31) / CFG.dt_ms).astype(int))
    BASE.require(edges[0] == ONSET and edges[-1] == OFFSET and reference.shape == (240, 30, 4),
                 "Protected sensory clock or coverage changed")
    locate = {int(i): pos for pos, i in enumerate(indices)}
    controls, preferred = BASE.schedules()
    raw = np.array(controls["rotating"].rates_hz)
    raw[:, 0] = 0.
    rows = []
    for slot, image in zip(FOCUS_SLOTS, images, strict=True):
        target = image["label"]
        rival = PAIR[target]
        raw[ONSET:OFFSET, slot] = np.repeat(reference[locate[image["index"]]], np.diff(edges), axis=0)
        rows.append(dict(slot=slot, index=image["index"], target=target, rival=rival, noise=.92,
                         source_id=image["source_id"]))
    swapped = raw.copy()
    for row in rows:
        slot, label, rival = (row[key] for key in ("slot", "target", "rival"))
        swapped[ONSET:SWAP_STOP, slot, label] = raw[ONSET:SWAP_STOP, slot, rival]
        swapped[ONSET:SWAP_STOP, slot, rival] = raw[ONSET:SWAP_STOP, slot, label]
    np.testing.assert_array_equal(raw[:ONSET], swapped[:ONSET])
    np.testing.assert_array_equal(raw[SWAP_STOP:], swapped[SWAP_STOP:])
    np.testing.assert_array_equal(raw[..., :2], swapped[..., :2])
    np.testing.assert_allclose(raw.sum(axis=-1), swapped.sum(axis=-1), atol=1e-12, rtol=0.)
    blank_or_nominal = [
        dict(slot=s, archive="background" if s == 0 else "rotating", preferred=int(preferred["rotating"][s]))
        for s in range(CFG.batch_size) if s not in FOCUS_SLOTS]
    BASE.require(len(blank_or_nominal) == 8 and raw.shape == (STEPS, 20, 4)
                 and not raw[:ONSET].any() and not raw[OFFSET:].any(), "Wrong control or sensory geometry")
    control_slots = [row["slot"] for row in blank_or_nominal]
    np.testing.assert_array_equal(raw[:, control_slots], swapped[:, control_slots])
    return refs, rows, blank_or_nominal, {
        name: BASE.RateSchedule(hz, CFG.dt_ms) for name, hz in (("sham", raw), ("swapped", swapped))}


def registered_design():
    refs, rows, controls, schedules = build_schedules()
    proof, prior_files = archive.baseline_refs()
    native_refs, cfg, parameters, policy = BASE.w0_identity()
    BASE.require(cfg == CFG and policy == BASE.POLICY, "Protected full W0 circuit or readout differs")
    return dict(schema=SCHEMA, status="sealed_before_local_simulation",
                source=BASE.binding(__file__), simulator=BASE.binding(runtime.__file__),
                fixture_inputs=refs, CPU_controls=proof, CPU_control_files=prior_files, W0=native_refs,
                config=cfg.to_dict(), circuit=parameters, readout=policy,
                schedule_sha256={key: val.sha256 for key, val in schedules.items()},
                focal=rows, unmodified_controls=controls,
                window_ms=[ONSET * cfg.dt_ms, SWAP_STOP * cfg.dt_ms],
                design="Swap only the two focal additional Poisson rate streams for the first 250 ms of the "
                       "sensory window. All other schedules, per-tick total, full W0 equations and readout remain fixed. "
                       "Same-seed and same-slot CPU sham and swap run side by side. Both retain original input after "
                       "300 ms of simulation. CPU slots are assigned before the run and are distinct from the CUDA slots.",
                interpretation="This deliberate manipulation names the two options to swap using the stimulus label. "
                               "It tests sufficiency of strong early competitor drive in the original full circuit. "
                               "It cannot act as an image-model candidate or a fitted decision policy.",
                criterion="Require at least one new unique rival choice in each direction to demonstrate bidirectional "
                          "sensitivity in this small control. Report first-threshold and actual outcome separately.",
                backend="Brian2 NumPy runtime 2.10.1", no_human_data_opened=True, held_outcomes_allowed=False,
                no_remote_submission=True, no_model_promotion=True)


def decode(payload):
    rates = BASE.causal_rates(payload["pool_counts"], dt_ms=CFG.dt_ms, pool_size=CFG.pool_size)
    decisions = BASE.apply_policy(rates, payload["time_ms"], BASE.POLICY, window_ms=1000.)
    return rates, decisions


def control_parity(sham, swap, controls, archives):
    np.testing.assert_array_equal(sham["time_ms"], swap["time_ms"])
    for key in runtime.PAIRED:
        if key != "input_stimulus_e_counts":
            np.testing.assert_array_equal(sham[key], swap[key])
    np.testing.assert_array_equal(sham["pool_counts"][..., :ONSET], swap["pool_counts"][..., :ONSET])
    for row in controls:
        slot, case = row["slot"], row["archive"]
        for arm in (sham, swap):
            np.testing.assert_array_equal(arm["pool_counts"][slot], archives[case]["pool_counts"][slot])
            for name in runtime.PAIRED:
                width = len(arm[name]) // CFG.batch_size
                use = slice(slot * width, (slot + 1) * width)
                np.testing.assert_array_equal(arm[name][use], archives[case][name][use])


def summarize(sham, swap, rows, schedules):
    decoded = {name: decode(raw) for name, raw in (("sham", sham), ("swapped", swap))}
    records = []
    for row in rows:
        slot, rival = row["slot"], row["rival"]
        comparison = {}
        for name, (rates, decision) in decoded.items():
            hz = schedules[name].rates_hz[ONSET:SWAP_STOP, slot].mean(axis=0)
            winner = int(decision["choice"][slot])
            stop = int(round(decision["crossing_time_ms"][slot] / CFG.dt_ms)) + 1 if winner >= 0 else OFFSET
            prefix = rates[slot, rival, ONSET:stop]
            comparison[name] = dict(choice=winner, tie=bool(decision["tie"][slot]),
                                    timeout=bool(decision["timeout"][slot]),
                                    crossing_ms=float(decision["crossing_time_ms"][slot]) if winner >= 0 else None,
                                    early_input_hz=hz.tolist(),
                                    rival_first_250ms_input_leader=bool(hz[rival] > np.max(np.delete(hz, rival))),
                                    rival_peak_hz_before_choice_or_offset=float(prefix.max()),
                                    rival_crossed_20hz_before_choice_or_offset=bool((prefix > 20.).any()))
        records.append(dict(**row, **comparison))
    directions = {}
    for label, rival in PAIR.items():
        selected = [r for r in records if r["target"] == label]
        directions[str(label)] = dict(
            images=len(selected),
            choices=[sum(r[k]["choice"] == rival for r in selected) for k in decoded],
            timeouts=[sum(r[k]["timeout"] for r in selected) for k in decoded],
            above_20_hz=[sum(r[k]["rival_crossed_20hz_before_choice_or_offset"] for r in selected)
                        for k in decoded],
            early_input_leads=[sum(r[k]["rival_first_250ms_input_leader"] for r in selected) for k in decoded],
            new_rival_choices=sum(r["sham"]["choice"] != rival and r["swapped"]["choice"] == rival
                                  for r in selected))
    return dict(arms=list(decoded), directions=directions, paths=records,
                directional_effects_observed=all(cell["new_rival_choices"] > 0 for cell in directions.values()))


def run(digest):
    import brian2 as br

    reg = BASE.binding(REGISTRATION)
    locked = BASE.read(archive.checked(reg))
    BASE.require(reg["sha256"] == digest and not RUN.exists()
                 and locked == registered_design() | {"recorded_at": locked["recorded_at"]},
                 "Use the exact prospective control once")
    BASE.require(br.__version__ == "2.10.1" and shutil.disk_usage(OUT).free >= 512 * 1024**2,
                 "Pinned local Brian2 runtime and space for both native outputs required")
    RUN.mkdir()
    start, cpu = monotonic(), process_time()
    files = {}

    def emit(stage, **payload):
        item = json.dumps(dict(stage=stage, wall_seconds=monotonic() - start, **payload), allow_nan=False)
        with (RUN / "progress.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(item + "\n")
        print(item, flush=True)

    result = dict(schema=SCHEMA, registration=reg, artifacts=files,
                  human_outcomes_read=False, held_outcomes_read=False, GPU_paths=0, fitted=False)
    try:
        with BASE.reserve(OUT.parent / "cpu_fit_slots", timeout=60):
            _, rows, controls, schedules = build_schedules()
            deadline = monotonic() + WATCHDOG_SECONDS
            measured = {}
            for name, program in schedules.items():
                emit("starting_full_W0_circuit", arm=name)
                payload = runtime.simulate(BASE.build_recurrence_network, CFG, program,
                                           lambda stage, **data: emit(stage, arm=name, **data), deadline)
                files[name], measured[name] = runtime.save_checkpoint(RUN / f"{name}.npz", payload)
                emit("raw_checkpoint_verified", arm=name, sha256=files[name]["sha256"])
            cached = {name: runtime.load_archive(archive.checked(locked["CPU_control_files"][name]), stored=True)
                      for name in ("background", "rotating")}
            control_parity(measured["sham"], measured["swapped"], controls, cached)
            result.update(summarize(measured["sham"], measured["swapped"], rows, schedules))
        result.update(status="measured_and_verified_CPU_mechanism", matched_native_controls=len(controls),
                      paired_focal_image_paths_per_arm=len(rows))
    except Exception as error:
        result.update(status="execution_failed", error_type=type(error).__name__, error=str(error))
        raise
    finally:
        result.update(recorded_at=now(), wall_seconds=monotonic() - start, process_seconds=process_time() - cpu)
        BASE.write(RUN / "report.json", result)
    return BASE.binding(RUN / "report.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("register")
    actions.add_parser("run").add_argument("--sha256", required=True)
    arguments = parser.parse_args()
    if arguments.action == "register":
        BASE.write(REGISTRATION, dict(**registered_design(), recorded_at=now()))
        print(json.dumps(BASE.binding(REGISTRATION)))
    else:
        print(json.dumps(run(arguments.sha256)))
