"""Independently replay saved K4 reservoir operating controls without human data."""

from argparse import ArgumentParser
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np

from behavioral.research.case_locked_readout import apply_policy
from behavioral.research.control_eligibility import preferred_response
from decision.readout import causal_rates


LOCK_SHA256 = "78fd1f630c5232f13577dc6bfdaab9231389d4fa3604d8bc353961cd2d0a3072"
SCHEMA = "goal40_K4_reservoir_local_operating_controls_v1"
RECOVERY_SCHEMA = "goal40_K4_reservoir_local_operating_controls_recovery_v1"
CASES = ("background", "rotating", "weak_pair")
ARMS = ("protected", "reservoir")
PAIR = (2, 3)
STREAM_SHAPES = {
    "initial_e_mV": (32000,),
    "initial_i_mV": (8000,),
    "input_background_e_counts": (32000,),
    "input_background_i_counts": (8000,),
    "input_stimulus_e_counts": (32000,),
}
RASTER_STREAMS = (("raster", 1600), ("raster_i", 400))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def reference(path):
    path = path.resolve(strict=True)
    with path.open("rb") as stream:
        return {"path": str(path), "sha256": file_digest(stream, "sha256").hexdigest()}


def check_rasters(archive, counts, step_ms):
    for key, neurons in RASTER_STREAMS:
        indices, times, trials, pools = (
            archive[f"{key}_{field}"] for field in ("indices", "times_ms", "trial_ids", "pool_ids"))
        require(indices.ndim == 1 and indices.shape == times.shape == trials.shape == pools.shape
                and indices.dtype.kind in "iu" and (indices >= 0).all() and (indices < neurons).all()
                and (trials == 0).all() and np.isfinite(times).all(), f"Invalid slot-zero {key} event stream")
        ticks = np.rint(times / step_ms).astype(np.int64)
        require((ticks >= 0).all() and (ticks < counts.shape[-1]).all()
                and np.unique(ticks * neurons + indices).size == len(indices),
                f"Out-of-range or duplicate {key} event")
        np.testing.assert_allclose(times, ticks * step_ms, rtol=0., atol=1e-8)
        if key == "raster":
            np.testing.assert_array_equal(pools, np.minimum(indices // 240, 4))
            selected = pools < 4
            reconstructed = np.zeros_like(counts[0])
            np.add.at(reconstructed, (pools[selected], ticks[selected]), 1)
            np.testing.assert_array_equal(reconstructed, counts[0])
        else:
            require((pools == -1).all(), "Inhibitory raster has a selective pool label")


def replay(path, case, lock):
    config, policy = lock["config"], lock["decision_readout"]
    with np.load(path, allow_pickle=False) as archive:
        counts, clock = archive["pool_counts"], archive["time_ms"]
        streams = {name: archive[name] for name in STREAM_SHAPES}
        require(counts.shape == (20, 4, 30000) and counts.dtype == np.uint32
                and (counts <= 240).all() and clock.shape == (30000,), "Native control geometry differs")
        check_rasters(archive, counts, config["dt_ms"])
    np.testing.assert_allclose(clock, np.arange(30000) * config["dt_ms"], rtol=0., atol=1e-8)
    for name, vector in streams.items():
        is_count = name.startswith("input_")
        require(vector.shape == STREAM_SHAPES[name] and np.isfinite(vector).all()
                and (not is_count or (vector.dtype.kind in "iu" and (vector >= 0).all())),
                f"Invalid initial state or count vector {name}")
    if case == "background":
        require(not streams["input_stimulus_e_counts"].any(), "Blank control contains sensory spikes")
    rates = causal_rates(counts, dt_ms=config["dt_ms"], pool_size=240, window_ms=50.)
    start, end = config["stim_on_ms"], config["stim_off_ms"]
    decision = apply_policy(rates, clock, policy, window_ms=end - start)
    choice = decision["choice"]
    result = {"choices": choice.tolist(), "ties": int(decision["tie"].sum()),
              "timeouts": int(decision["timeout"].sum())}
    if case == "background":
        result["crossings"] = 20 - result["timeouts"]
        result["eligible"] = result["crossings"] <= 1
        return result, streams
    labels = np.asarray(lock["preferred_slots"][case])
    if case == "rotating":
        items = [{"control": "equal"} if label < 0 else
                 {"control": "preferred", "preferred": int(label)} for label in labels]
        result["preferred"] = preferred_response(items, choice, 4)
        result["eligible"] = result["preferred"]["eligible"]
    on = (clock >= start) & (clock < end)
    peaks = rates[:, :, on].max(axis=2)
    result["focal_by_preferred_slot"] = {}
    for lead in PAIR:
        slots = np.flatnonzero(labels == lead)
        rival = sum(PAIR) - lead
        target, companion = peaks[slots, lead], peaks[slots, rival]
        result["focal_by_preferred_slot"][str(lead)] = {
            "slots": slots.tolist(), "target_peak_hz": target.tolist(),
            "companion_peak_hz": companion.tolist(),
            "median_companion_peak_hz": float(np.median(companion)),
            "companion_slots_above_20hz": int((companion > 20.).sum()),
            "correct": int((choice[slots] == lead).sum()),
            "companion_wins": int((choice[slots] == rival).sum()),
            "timeouts": int(decision["timeout"][slots].sum()),
        }
    return result, streams


def compare(cases):
    protected, reservoir = ({case: cases[case][arm] for case in CASES} for arm in ARMS)
    gates = {arm: cases["background"][arm]["eligible"] and cases["rotating"][arm]["eligible"]
             for arm in ARMS}
    focal = {str(lead): reservoir["rotating"]["focal_by_preferred_slot"][str(lead)]["correct"]
             >= protected["rotating"]["focal_by_preferred_slot"][str(lead)]["correct"] for lead in PAIR}
    shifts = {str(lead): reservoir["weak_pair"]["focal_by_preferred_slot"][str(lead)]["median_companion_peak_hz"]
              - protected["weak_pair"]["focal_by_preferred_slot"][str(lead)]["median_companion_peak_hz"]
              for lead in PAIR}
    return {"original_operating_gate": gates, "nonworse_focal_preferred_correct": focal,
            "weak_companion_median_peak_change_hz": shifts,
            "weak_timeout_change": reservoir["weak_pair"]["timeouts"] - protected["weak_pair"]["timeouts"],
            "weak_tie_change": reservoir["weak_pair"]["ties"] - protected["weak_pair"]["ties"],
            "candidate_passes_nominal_and_preserves_focal_correct": all(gates.values()) and all(focal.values())}


def audit(run, lock_path, *, recovery_path=None, allow_prefix=False):
    lock_ref = reference(lock_path)
    lock = read(lock_path)
    require(lock_ref["sha256"] == LOCK_SHA256 and lock["schema"] == SCHEMA
            and lock["status"] == "locked_before_local_operating_controls", "Original control lock required")
    expected_report_lock = lock_ref
    expected_report_schema = SCHEMA
    if recovery_path is not None:
        recovery = read(recovery_path)
        require(recovery["schema"] == RECOVERY_SCHEMA and recovery["status"] == "locked_before_recovery"
                and recovery["original"] == lock_ref and not recovery["completed_original_simulations_reused"]
                and reference(Path(recovery["source"]["path"])) == recovery["source"],
                "Expected exact serializer-only recovery of all original conditions")
        expected_report_lock = reference(recovery_path)
        expected_report_schema = RECOVERY_SCHEMA
    report_path = run / "report.json"
    report = read(report_path) if report_path.exists() else None
    complete = report is not None and report["status"] == "completed_local_operating_controls"
    require(allow_prefix or complete, "Terminal completed report required")
    cases, files = {}, {}
    for case in CASES:
        measured, first = {}, None
        for arm in ARMS:
            stem = f"{arm}_{case}"
            checkpoint, summary = run / f"{stem}.npz", run / f"{stem}.json"
            if not summary.is_file():
                require(not complete, f"Missing completed summary {stem}")
                break
            file_ref = reference(checkpoint)
            summary_ref = reference(summary)
            saved = read(summary)
            require(saved["case"] == case and saved["arm"] == arm and saved["artifact"] == file_ref,
                    f"Checkpoint summary binding changed {stem}")
            result, streams = replay(checkpoint, case, lock)
            if arm == "protected":
                first = streams
            else:
                equal = {name: bool(np.array_equal(vector, first[name])) for name, vector in streams.items()}
                require(all(equal.values()), f"Paired input/state counts differ {case}")
                result["paired_inputs_equal"] = equal
            require(result == saved["measured"], f"Control raw replay differs {stem}")
            files[stem], files[stem + "_summary"] = file_ref, summary_ref
            measured[arm] = result
        if measured:
            cases[case] = measured
        if len(measured) != len(ARMS):
            break
    require(bool(files), "No durable control checkpoints")
    result = dict(schema="goal40_K4_reservoir_independent_control_review_v1",
                  status="verified_complete" if complete else "verified_durable_prefix",
                  registration=lock_ref, files=files, cases=cases, native_image_paths=0,
                  human_rows=0, held_outcomes_read=False, cuda_run=False,
                  raster_scope="All-slot counts, complete recorded slot-zero spike events.")
    if complete:
        require(report["completed"] is True and report["registration"] == expected_report_lock
                and report["schema"] == expected_report_schema and report["files"] == files
                and report["arms"] == {arm: {case: cases[case][arm] for case in CASES} for arm in ARMS}
                and report["human_rows"] == report["native_image_paths"] == 0
                and report["held_outcomes_read"] is report["cuda_run"] is False, "Terminal report scope differs")
        comparison = compare(cases)
        require(report["comparison"] == comparison, "Terminal control comparison differs from raw replay")
        result.update(report=reference(report_path), report_registration=expected_report_lock, comparison=comparison)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--recovery-registration", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-prefix", action="store_true")
    args = parser.parse_args()
    result = audit(args.run, args.registration, recovery_path=args.recovery_registration,
                   allow_prefix=args.allow_prefix)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(reference(args.output), flush=True)


if __name__ == "__main__":
    main()

