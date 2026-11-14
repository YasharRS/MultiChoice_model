"""Extend the exact W0 early-rival swap to test whether the original wins back too soon."""

from argparse import ArgumentParser
import json
import shutil
from time import monotonic, process_time

from tools import validate_goal47_k4_early_rival_swap as prior
from tools.kaggle_parallel_vision import now

import numpy as np


BASE = prior.BASE
CFG = prior.CFG
RUNTIME = prior.runtime
OUT = prior.OUT
PLAN = OUT / "k4_rival_swap_duration_registration_01.json"
DATA = OUT / "k4_rival_swap_duration_CPU_01"
SOURCE = OUT / "k4_early_rival_swap_CPU_01/report.json"
SOURCE_SHA = "f268a781dc5f4c570af6ebae2b9c8b11faf0352ccc21f3668af7843b560fa39c"
FS = 5500  # 500 ms after stimulus onset, 0.1 ms integration steps.
WATCHDOG = 360.
SCHEMA = "goal47_K4_rival_swap_duration_CPU_v1"


def schedules():
    origins, rows, controls, original = prior.build_schedules()
    new = original["swapped"].rates_hz.copy()
    sham = original["sham"].rates_hz
    onset = prior.SWAP_STOP
    for row in rows:
        s, a, b = row["slot"], row["target"], row["rival"]
        new[onset:FS, s, a] = sham[onset:FS, s, b]
        new[onset:FS, s, b] = sham[onset:FS, s, a]
    np.testing.assert_array_equal(new[:onset], original["swapped"].rates_hz[:onset])
    np.testing.assert_array_equal(new[FS:], sham[FS:])
    np.testing.assert_array_equal(new[..., :2], sham[..., :2])
    np.testing.assert_array_equal(new[:, [r["slot"] for r in controls]], sham[:, [r["slot"] for r in controls]])
    np.testing.assert_allclose(new.sum(axis=-1), sham.sum(axis=-1), atol=1e-12, rtol=0.)
    return origins, rows, controls, original | {"extended":BASE.RateSchedule(new, CFG.dt_ms)}


def record():
    previous_ref = BASE.binding(SOURCE)
    earlier = BASE.read(prior.archive.checked(previous_ref))
    BASE.require(previous_ref["sha256"] == SOURCE_SHA and earlier["status"] == "measured_and_verified_CPU_mechanism"
                 and not earlier["held_outcomes_read"] and earlier["paired_focal_image_paths_per_arm"] == 12,
                 "Only the independently preserved 250 ms comparison may anchor this test")
    references, labels, controls, programs = schedules()
    prior_plan = BASE.read(prior.archive.checked(earlier["registration"]))
    BASE.require(prior_plan["schedule_sha256"] == {k: programs[k].sha256 for k in ("sham", "swapped")}
                 and prior_plan["focal"] == labels and prior_plan["unmodified_controls"] == controls,
                 "Archived physical programs or slots changed")
    return dict(
        schema=SCHEMA, status="locked_before_duration_control",
        source=BASE.binding(__file__), schedule_helper=BASE.binding(prior.__file__),
        physical_simulator=BASE.binding(RUNTIME.__file__),
        prior_result=previous_ref, prior_registration=earlier["registration"],
        cached_arms={k:prior.BASE.binding(prior.archive.checked(v)) for k,v in earlier["artifacts"].items()},
        inputs=references, controls=controls, focal=labels,
        config=CFG.to_dict(), readout=BASE.POLICY, new_window_ms=[50., 550.],
        previous_window_ms=[50., 300.],
        schedules={k: v.sha256 for k,v in programs.items()},
        design="Continue the same reciprocal exchange to simulation 550 ms while keeping the original pair "
               "rate sum at every tick and both other options unchanged. Preserve full W0 and exact local "
               "seed/physical slots. Reuse both already measured arms. Before simulation, twelve original "
               "focal images and eight unchanged control slots are fixed.",
        ends="Compare true categorical choices and causal peak, threshold, and continuous leader dwell in the "
             "first 250 ms, while additional input differs (300 through 550 ms), and immediately before each "
             "observed commitment. A sensory lead alone is insufficient. For an effect in the underserved "
             "Pear to Cup direction require an added actual rival choice, retain every previous rival win "
             "in both directions, and require no new nondecision and bitwise-identical anchors.",
        limitation="Label-informed manipulation is a mechanism-only control for a fixed circuit. No fitted "
                   "connector, outcome-based route, native screen or Bayesian observation is produced. "
                   "Local CPU slots are paired with the previous local comparison only.",
        clean_easy_images_measured=False, human_outcomes_read=False, held_outcomes_read=False,
        remote_submissions=0, fits=0,
    )


def check_anchors(sham, short, extended, rows, controls):
    for key in RUNTIME.PAIRED:
        if key != "input_stimulus_e_counts":
            np.testing.assert_array_equal(extended[key], short[key])
    np.testing.assert_array_equal(extended["time_ms"], short["time_ms"])
    # Before the intervention differs, both trajectories must match each neuron pool and tick.
    np.testing.assert_array_equal(extended["pool_counts"][..., :prior.SWAP_STOP],
                                  short["pool_counts"][..., :prior.SWAP_STOP])
    for control in controls:
        s = control["slot"]
        np.testing.assert_array_equal(extended["pool_counts"][s], short["pool_counts"][s])
        np.testing.assert_array_equal(extended["pool_counts"][s], sham["pool_counts"][s])
        for key in RUNTIME.PAIRED:
            width = len(extended[key]) // CFG.batch_size
            use = slice(s*width,(s+1)*width)
            np.testing.assert_array_equal(extended[key][use], short[key][use])
    BASE.require(len(rows)==12 and len(controls)==8, "The original focal and control coverage changed")


def continuous_true(mask):
    edges = np.flatnonzero(np.diff(np.r_[False,mask,False]))
    return int(np.max(edges[1::2]-edges[::2], initial=0))


def summarize(rows, programs, payloads):
    decoded = {name:prior.decode(arm) for name,arm in payloads.items()}
    report = []
    for row in rows:
        s, b = row["slot"], row["rival"]
        comparison = {}
        for name,(rates, choice) in decoded.items():
            result = int(choice["choice"][s])
            unique = result >= 0
            tick = (round(float(choice["crossing_time_ms"][s])/CFG.dt_ms) if unique else None)
            end = tick+1 if unique else prior.OFFSET
            observed = rates[s,b,prior.ONSET:end]
            rivals = np.max(np.delete(rates[s,:,prior.ONSET:end],b,axis=0),axis=0)
            over = observed > BASE.POLICY["threshold_hz"]
            input_hz = programs[name].rates_hz[:,s]
            mean_first = input_hz[prior.ONSET:prior.SWAP_STOP].mean(axis=0)
            mean_ext = input_hz[prior.SWAP_STOP:FS].mean(axis=0)
            first_cross = np.flatnonzero(over)
            comparison[name] = dict(
                decision=result, tie=bool(choice["tie"][s]), timeout=bool(choice["timeout"][s]),
                tick=tick, rival_peak_hz=float(observed.max()),
                through_own_choice_limit=tick is not None,
                rival_crossed_threshold=bool(len(first_cross)),
                first_threshold_tick=int(first_cross[0])+prior.ONSET if len(first_cross) else None,
                max_rival_leader_dwell_ticks=continuous_true(over & (observed > rivals)),
                first_250ms_input_Hz=mean_first.tolist(), next_250ms_input_Hz=mean_ext.tolist(),
                rival_peak_hz_first_250ms=float(rates[s,b,prior.ONSET:prior.SWAP_STOP].max()),
                rival_peak_hz_extended_250ms=float(rates[s,b,prior.SWAP_STOP:FS].max()),
                tick_after_return=bool(tick is not None and tick >= FS) if name=="extended" else None,
            )
        report.append(dict(row, arms=comparison))
    directions = {}
    for label,rival in prior.PAIR.items():
        items = [r["arms"] for r in report if r["target"]==label]
        summaries = {key:dict(
            choices=sum(r[key]["decision"]==rival for r in items),
            before_550ms_rival_choices=sum(r[key]["decision"]==rival and r[key]["tick"]<FS for r in items),
            nondecisions=sum(r[key]["decision"]<0 for r in items),
            rival_med_peak_through_commit_Hz=float(np.median([r[key]["rival_peak_hz"] for r in items])),
            rivals_over_threshold=sum(r[key]["rival_crossed_threshold"] for r in items),
        ) for key in payloads}
        directions[str(label)] = dict(summaries, images=len(items), gained_from_250ms=sum(
            r["swapped"]["decision"]!=rival and r["extended"]["decision"]==rival for r in items),
            lost_from_250ms=sum(r["swapped"]["decision"]==rival and r["extended"]["decision"]!=rival for r in items))
    gates = dict(pear_to_cup_additional=bool(directions["3"]["gained_from_250ms"]),
                 previous_rivals_preserved=all(r["lost_from_250ms"]==0 for r in directions.values()),
                 no_additional_nondecisions=all(r["extended"]["nondecisions"]<=r["swapped"]["nondecisions"]
                                                 for r in directions.values()))
    return dict(directions=directions, paths=report, gates=gates, shows_incremental_native_effect=all(gates.values()))


def run(digest):
    import brian2 as br

    reference = BASE.binding(PLAN)
    registered = BASE.read(prior.archive.checked(reference))
    BASE.require(reference["sha256"] == digest and registered == record() | {"recorded_at":registered["recorded_at"]}
                 and not DATA.exists(), "Use the immutable duration control only once")
    BASE.require(br.__version__ == "2.10.1" and shutil.disk_usage(OUT).free>=512*1024**2,
                 "Pinned local runtime and preservation space required")
    DATA.mkdir()
    start,cpu=monotonic(),process_time()
    report=dict(schema=SCHEMA, registration=reference, raw_human_access=False, held_outcomes_read=False,
                GPU_paths=0, fitted=False)

    def emit(stage,**fields):
        message=json.dumps(dict(stage=stage,wall_seconds=monotonic()-start,**fields),allow_nan=False)
        with (DATA/"progress.jsonl").open("a",encoding="utf-8") as stream:
            stream.write(message+"\n")
        print(message,flush=True)

    try:
        with BASE.reserve(OUT.parent/"cpu_fit_slots",timeout=60):
            _, rows, controls, programs=schedules()
            measured={k:RUNTIME.load_archive(prior.archive.checked(b),stored=True)
                      for k,b in registered["cached_arms"].items()}
            emit("integrating_same_W0_circuit", arm="extended")
            payload=RUNTIME.simulate(BASE.build_recurrence_network,CFG,programs["extended"],emit,monotonic()+WATCHDOG)
            archive, verified = RUNTIME.save_checkpoint(DATA/"swap_500ms.npz",payload)
            report["measured_archive"]=archive
            check_anchors(measured["sham"],measured["swapped"],verified,rows,controls)
            report.update(summarize(rows,programs,measured | {"extended":verified}))
        report.update(status="measured_and_paired_CPU_duration_control",new_focal_native_paths=len(rows),
                      exact_unchanged_control_slots=len(controls),physically_identical_initial_state=True)
    except Exception as error:
        report.update(status="execution_failed",error_type=type(error).__name__,error=str(error))
        raise
    finally:
        report.update(wall_seconds=monotonic()-start,process_seconds=process_time()-cpu,recorded_at=now())
        BASE.write(DATA/"report.json",report)
    return BASE.binding(DATA/"report.json")


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    actions=parser.add_subparsers(dest="action",required=True)
    actions.add_parser("register")
    actions.add_parser("run").add_argument("--sha256",required=True)
    args=parser.parse_args()
    if args.action=="register":
        BASE.write(PLAN,record() | {"recorded_at":now()})
        print(json.dumps(BASE.binding(PLAN)))
    else:
        print(json.dumps(run(args.sha256)))

