"""Test raw t11 rate gaps and the fixed gap observer against random confidence controls."""

from argparse import ArgumentParser
import csv
import json
from pathlib import Path

import numpy as np

from tools import audit_wang_confidence_random_controls as controls
from tools import score_final_wang_additive_dt as additive
from tools import score_t11_confidence_r10 as audit
from tools.compare_goal38_sensory_reporting import save_new
from tools.prepare_goal47_regional_rates import bind, checked, read, require


def run(bank_path, registration, m2_results_path, output):
    bank_ref = bind(bank_path)
    bank = read(checked(bank_ref))
    require(bank["schema"] == audit.BANK_SCHEMA and bank["status"] == "verified"
            and bank["native_paths"] == 5400 and bank["images"] == 540
            and bank["repeats_per_image"] == 10 and bank["identical_frozen_input_schedules"] is True,
            "A verified exact t11 R10 corpus is required")
    _, protocol, _, archive, _, groups = audit.load_original()
    rows = audit.verify_coverage(audit.read_jsonl(bank["endpoints"]), archive)
    lock_ref, _, previous, pooled = additive.open_lock(registration)
    require(pooled["tasks"]["3class"]["identity"] == "t11", "Frozen confidence map must belong to t11")
    m2 = bind(m2_results_path)
    require(read(checked(m2))["bank"] == bank_ref, "Locked M2 score must use the same exact paths")
    observer = previous["tasks"]["3class"]["calibration"]
    calibration = dict(theta=[0.] * 4 + observer["C"]["theta"], confidence={"kind": "parametric"})
    ids = {r["index"]: audit.fields(r, ("label", "source_id", "noise_level")) for r in archive}
    ratings = controls.load_humans(protocol, {"3class": ids})
    raw, mapped, decided = {}, {}, {}
    for index, repeats in rows.items():
        gaps = np.asarray([r["gap_hz"] for r in repeats.values() if r["choice"] >= 0], dtype=float)
        decided[index] = len(gaps)
        raw[index] = float(gaps.mean()) if len(gaps) else np.nan
        mapped[index] = float(controls.confidence(calibration, gaps).mean()) if len(gaps) else np.nan
    held = {i: value for i, value in raw.items() if groups[ids[i][1]] == 0}
    panels = (
        ("t11_raw_gap_held_R10", "Hz", held, "original_source_0_held_120"),
        ("t11_raw_gap_descriptive_R10", "Hz", raw, "same_cohort_archived_t11"),
        ("t11_fixed_gap_confidence_descriptive_R10", "confidence points", mapped,
         "same_cohort_fixed_map_calibrated_on_full_R1"),
    )
    results = []
    for name, unit, predicted, scope in panels:
        report, _ = controls.analyze((name, "3class", predicted, ids, groups, ratings))
        if unit == "Hz":
            # A neural rate gap has no low/medium/high bins of human rating units.
            report = {k: v for k, v in report.items() if not k.startswith(("three_bin", "bin_counts"))}
        results.append(dict(report, units=unit, scope=scope))
    output.mkdir(parents=False, exist_ok=False)
    table = output / "per_stimulus_confidence.csv"
    with table.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("index", "source", "label", "noise_level", "source_fold", "unique_native_decisions",
                         "raw_mean_rate_gap_hz", "mapped_confidence_mean", "human_confidence_mean"))
        for i, (label, source, noise) in sorted(ids.items()):
            human = np.asarray(list(ratings["3class", i].values()))
            writer.writerow((i, source, label, noise, groups[source], decided[i],
                             raw[i] if np.isfinite(raw[i]) else "", mapped[i] if np.isfinite(mapped[i]) else "",
                             float(np.nanmean(human)) if np.isfinite(human).any() else ""))
    return save_new(output / "results.json", dict(
        schema="exact_t11_raw_and_fixed_gap_confidence_controls_v1", status="real_native_paths_scored",
        source=bind(__file__), native_bank=bank_ref, exact_fixed_registration=lock_ref, previous_observer=m2,
        table=bind(table), results=results, draws=controls.DRAWS, registered_seed=controls.SEED,
        primary_null="Permute intact five-noise human profiles among sources of same class and source fold "
                     "after removing class × noise × fold means",
        model_readouts="Raw: winner–runner-up gap in Hz. Fixed: arithmetic mean of frozen gap sigmoid per native decision.",
        paths=5400, unique_decisions=sum(decided.values()), no_confidence_images=sum(not n for n in decided.values()),
        no_human_disagreement_filter=True, participant_level_outputs=False, RT_used=False, observer_refits=0,
        new_native_paths=0, goal_complete=False,
    ))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--m2-results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.bank, args.registration, args.m2_results, args.output)))
