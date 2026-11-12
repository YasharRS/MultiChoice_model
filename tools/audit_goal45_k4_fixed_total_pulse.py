"""Bound bin-aligned rival drive under fixed-total, mean-preserving W0 variability."""

from argparse import ArgumentParser
from functools import lru_cache
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.optimize import linprog
from threadpoolctl import threadpool_limits

from tools import audit_goal41_k4_focal_native_rivals as focal
from tools import review_goal40_k4_reservoir_operating_controls as controls
from tools.compare_goal38_sensory_reporting import save_new
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


OUT = focal.archive.WORK / "pooled_human_fit_20261112_v45"
PLAN = OUT / "K4_fixed_total_rival_pulse_registration_01.json"
RESULT = OUT / "K4_fixed_total_rival_pulse_01.json"
W0_FOCAL = focal.OUT / "k4_focal_native_rivals_01.json"
CONTROL = focal.archive.WORK / "pooled_human_fit_20261112_v40/k4_nmda_reservoir_operating_final_review_01.json"
PREVIOUS = focal.archive.WORK / "pooled_human_fit_20261112_v44/K4_full_a1_a1p5_paired_capacity_01.json"
PRIOR_VARIABILITY = Path(__file__).resolve().parents[1] / "research/GOAL37_K4_SENSORY_COMPOSITION_RESULT_20261111.json"
RATES = {"weak_44_Hz": 44., "nominal_preferred_50_24_Hz": 50.24}
DURATIONS = (50, 100, 250, 500, 1000)
TOL = 1e-10


def specification():
    known = {
        "control": (CONTROL, "ecd9c2a320ebd9e5c8e1b18ad36dd139f4e354c4599daeb4930264aa9140bb8d"),
        "prior_capacity": (PREVIOUS, "08ad521632b51e9a19410310f32caf236d1c02c489456a49ac9b8787a34926ef"),
    }
    refs = {key: bind(path) for key, (path, _) in known.items()}
    require(all(refs[key]["sha256"] == expected for key, (_, expected) in known.items()),
            "Exact failed archive and separately verified control proof required")
    refs["focal_archive"] = bind(W0_FOCAL)
    refs["closed_trial_persistent_composition"] = bind(PRIOR_VARIABILITY)
    old = read(checked(refs["focal_archive"]))
    require(old["held_outcomes_read"] is False and old["new_native_paths"] == 0
            and old["original_choices_changed"] == 0, "Use the original exact W0 replay")
    return dict(
        schema="goal45_K4_fixed_total_pulse_v1", status="locked_before_new_pulse_bounds",
        source=bind(__file__), helpers=[bind(focal.__file__), bind(controls.__file__)], inputs=refs,
        rate_Hz=RATES, durations_ms=list(DURATIONS),
        hypothesis="A stochastic reshuffle can supply an option with a high sustained sensory input while "
                   "preserving the original per-bin expected rate for every option and the original total in every draw. "
                   "Bound how often an arbitrary reshuffle could supply one focal rival with a pulse made of complete "
                   "contiguous original sensory bins, lasting at least the registered duration. No true class/noise/" 
                   "stimulus-dependent implementation is proposed; each per-image oracle is an optimistic bound.",
        prior_scope="Trial-persistent exchangeable fixed-total, mean-preserving sensory composition was already "
                    "tested on native paths and closed. This is a separate broad transient-pulse feasibility "
                    "bound. No parameter or outcome is imported as a new fit.",
        derivation="For any qualified draw select one shortest witness block. Every selected block consumes at least "
                   "the target Hz in each covered bin, and a block is unavailable wherever fixed total is too low. "
                   "Maximize total selected probability under per-bin expected-rival/rate capacities and a probability "
                   "cap of one. Independently verify this with a continuous packing LP. Also report a looser full-clock "
                   "rate-time budget ceiling that allows a pulse to start anywhere.",
        control_scope="Rehash and re-decode independently verified protected nominal 1s rotating, background and "
                      "weak-pair controls. Nominal positive control rate anchors the benchmark. The 44Hz weak case "
                      "and short pulses are physical sensitivities, with no claim of neural sufficiency or threshold.",
        scoring="Compare group mean ceilings to the two already published source_0 ownTRAIN human reciprocal "
                "response fractions. This is a sensory-pulse feasibility analysis with zero native image paths. "
                "A ceiling above the human response share only keeps that pulse family feasible. A ceiling below it "
                "only rejects a one-pulse-per-choice explanation for that family, not recurrent Wang choice.",
        raw_human_rows_allowed=False, held_outcomes_allowed=False,
    )


def intervals(total, ticks, threshold, duration):
    windows = []
    for first in range(len(total)):
        stop = int(np.searchsorted(ticks, ticks[first] + 10 * duration))
        if stop < len(ticks) and np.all(total[first:stop] >= threshold):
            windows.append((first, stop))
    return tuple(windows)


def exact_bound(windows, capacity):
    if not windows:
        return 0., 0.
    starts = [a for a, _ in windows]
    require(all(a < b for a, b in windows) and starts == sorted(set(starts))
            and [b for _, b in windows] == sorted(b for _, b in windows), "Invalid pulse intervals")

    @lru_cache(maxsize=None)
    def cover(index):
        if index == len(windows):
            return 0.
        first, stop = windows[index]
        return min(float(capacity[bin_index]) + cover(int(np.searchsorted(starts, bin_index, side="right")))
                   for bin_index in range(first, stop))

    derived = min(1., cover(0))
    # The consecutive-ones interval incidence LP supplies an independent primal certificate.
    mask = np.zeros((len(capacity), len(windows)))
    for column, (first, stop) in enumerate(windows):
        mask[first:stop, column] = 1.
    result = linprog(-np.ones(len(windows)), A_ub=np.vstack((mask, np.ones(len(windows)))),
                     b_ub=np.r_[capacity, 1.], method="highs-ds")
    require(result.success and (result.x >= -TOL).all() and
            np.all(mask @ result.x <= capacity + TOL) and result.x.sum() <= 1.+TOL, "Pulse LP failed")
    np.testing.assert_allclose(result.x.sum(), derived, atol=TOL, rtol=0.)
    return derived, float(result.x.sum())


def nominal_controls(ref):
    report = read(checked(ref))
    require(report["status"] == "verified_complete" and report["native_image_paths"] == 0,
            "Use independently verified protected CPU controls")
    lock = read(checked(report["registration"]))
    replayed = {}
    for case in controls.CASES:
        raw = checked(report["files"]["protected_"+case])
        replayed[case], _ = controls.replay(raw, case, lock)
        require(replayed[case] == report["cases"][case]["protected"], "Control readout did not replay exactly")
    require(replayed["background"]["eligible"] and replayed["rotating"]["eligible"]
            and lock["config"]["stim_on_ms"] == 50. and lock["config"]["stim_off_ms"] == 1050.,
            "Original W0 nominal control failed")
    return dict(registration=report["registration"], background_crossings=replayed["background"]["crossings"],
                nominal_1s_preferred=replayed["rotating"]["preferred"], weak_1s=replayed["weak_pair"],
                weak_preferred_rate_hz=44., nominal_preferred_rate_hz=40.*(1.+.256),
                duration_ms=1000)


def evaluate(programs, ticks, stimuli, original):
    clock = np.diff(ticks) / 10000.
    details, table = [], {}
    for label, rival in focal.FOCAL.items():
        ids = [index for index, meta in stimuli.items() if meta["label"] == label]
        name = f"{focal.archive.CLASSES[label]}_to_{focal.archive.CLASSES[rival]}"
        past = original["focal"][name]
        require(len(ids) == past["images"] == 28 and past["reciprocal_choices"] == 0
                and past["paths"] == 280 and past["published_human_observations"] == 560,
                "Incorrect original focal coverage or outcome counts")
        human = past["published_human_reciprocal_choices"] / past["published_human_observations"]
        rows = []
        for index in ids:
            program = programs[index]
            total, expected = program.sum(1), program[:, rival]
            records = {}
            for label_rate, rate in RATES.items():
                for duration in DURATIONS:
                    choices = intervals(total, ticks, rate, duration)
                    exact, _ = exact_bound(choices, expected / rate)
                    dose = min(1., float(clock @ expected)/(rate * duration/1000.))
                    require(-TOL <= exact <= dose + TOL, "Exact aligned bound exceeded the looser dose bound")
                    records[f"{label_rate}_{duration}ms"] = dict(aligned=exact, any_start_dose_only=dose,
                                                                   possible_windows=len(choices))
            rows.append(records)
            details.append(dict(index=index, direction=name, rival_average_hz=float(clock @ expected), bounds=records))
        summaries = {}
        for key in rows[0]:
            aligned, flexible = (np.mean([row[key][field] for row in rows])
                                 for field in ("aligned", "any_start_dose_only"))
            summaries[key] = dict(bin_aligned_ceiling=float(aligned), any_start_dose_ceiling=float(flexible),
                                  images_with_nonzero_bin_aligned=int(sum(row[key]["aligned"] > 0. for row in rows)),
                                  aligned_ceiling_covers_human_share=bool(aligned >= human - TOL),
                                  any_start_dose_ceiling_covers_human_share=bool(flexible >= human - TOL))
        table[name] = dict(images=len(ids), human_share=human, human_choices=past["published_human_reciprocal_choices"],
                           native_reciprocal_choices=past["reciprocal_choices"], pulse_families=summaries)
    return table, details


def run(digest):
    cpu, wall = process_time(), perf_counter()
    registration = bind(PLAN)
    lock = read(checked(registration))
    require(registration["sha256"] == digest and not RESULT.exists()
            and {k: v for k, v in lock.items() if k != "recorded_at"} == specification(), "Use the frozen specification")
    references, stimuli, frozen, gain, ticks = focal.inputs()
    original = read(checked(lock["inputs"]["focal_archive"]))
    report_registration = read(checked(original["registration"]))
    require(report_registration["inputs"] == references and len(ticks) == 31
            and int(ticks[-1]-ticks[0]) == 10000, "Exact archived input or clock changed")
    programs = frozen * gain
    require(np.all(programs >= 0.) and np.all(programs < 10000.), "W0 input left the physical rate domain")
    nominal = nominal_controls(lock["inputs"]["control"])
    table, details = evaluate(programs, ticks, stimuli, original)
    result = dict(schema="goal45_K4_fixed_total_pulse_result_v1", status="verified_ownTRAIN_sensory_ceiling",
                  registration=registration, original_refs=references, nominal=nominal, directions=table,
                  per_image=details, independent_interval_cover_and_lp_agreed=True, fit_accepted=False,
                  held_outcomes_read=False, raw_human_rows_read=False, new_native_paths=0,
                  new_simulations=0, actual_process_seconds=process_time()-cpu, wall_seconds=perf_counter()-wall)
    save_new(RESULT, result)
    return dict(report=bind(RESULT), comparisons={name: dict(human=row["human_share"],
        aligned={key: entry["bin_aligned_ceiling"] for key, entry in row["pulse_families"].items()})
        for name, row in table.items()})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("register")
    actions.add_parser("run").add_argument("--sha256", required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        print(save_new(PLAN, dict(**specification(), recorded_at=now())) if args.action == "register"
              else run(args.sha256))
