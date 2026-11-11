"""Summarize independently verified paired recurrence endpoints without model selection."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import mean

from tools.compare_goal38_sensory_reporting import save_new
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.score_goal38_descriptive_native import NORM_KEYS
from tools.validate_goal38_reporting_folds import checked, require


MODES = ("ON", "OFF")
TASKS = ("3class", "4class")


def complete_mean(values):
    return mean(values) if all(value is not None for value in values) else None


def review(comparison, output):
    report = read(comparison)
    require(report["schema"] == "goal38_paired_recurrence_full_review_v1"
            and report["status"] == "paired_R3_endpoints_reported" and not report["final_R10"],
            "The complete matched R3 review is required")
    lock = read(checked(report["TRAIN_freeze"]))
    native = read(checked(lock["native_bank"]))
    runtime = read(checked(lock["runtime"]))
    choice = read(checked(report["choice"]))
    choice_ci = read(checked(report["choice_uncertainty"]))
    continuous_ci = read(checked(report["continuous_uncertainty"]))
    require(native["status"] == "verified" and native["native_paths"] == 3180
            and runtime["status"] == "verified" and runtime["physical_devices"] == 12
            and choice["TRAIN_lock"] == lock["locks"]["choice"]
            and choice["held_used_for_fitting"] is False
            and choice_ci["held_comparison"] == report["choice"]
            and continuous_ci["TRAIN_freeze"] == report["TRAIN_freeze"],
            "Full paired provenance and held scoring required")

    tasks = {}
    for task in TASKS:
        continuous = read(checked(report["observers"][task]))
        require(continuous["task"] == task and continuous["TRAIN_lock"] == lock["locks"]["observers"][task]
                and continuous_ci["held"][task] == report["observers"][task], "Observation proof differs")
        outputs = {}
        for group in ("source", "subject"):
            folds = [continuous["folds"][f"{group}_{i}"] for i in range(5)]
            endpoint_summary = {}
            for mode in MODES:
                sources = [row[mode] for row in folds]
                endpoint_summary[mode] = dict(
                    mean_MAE={key: complete_mean([row[key] for row in sources]) for key in NORM_KEYS},
                    converged_observers=sum(row["calibration_status"] == "converged" for row in sources),
                    original_endpoint_pass_counts={key: sum(row["inside_original_human_human_margin"][key] for row in sources)
                                                   for key in NORM_KEYS},
                    folds_all_original_endpoints=sum(all(row["inside_original_human_human_margin"].values()) for row in sources),
                    complete_continuous_folds=sum(row["comparable_continuous_endpoints"] for row in sources),
                    mean_joint=complete_mean([row["joint"] for row in sources]))
            outputs[group] = dict(
                fixed_clock_choices=choice["tasks"][task]["summaries"][group],
                secondary_calibrated_endpoints=endpoint_summary,
                choice_OFF_minus_ON_intervals={
                    name: values["OFF_minus_ON"]
                    for name, values in choice_ci["tasks"][task]["groupings"][group]["families"].items()
                },
                continuous_OFF_minus_ON_intervals=continuous_ci["tasks"][task]["groupings"][group],
            )
        tasks[task] = dict(
            matched_pairs=native["tasks"][task]["native_pairs"],
            changed_fixed_clock_responses=native["tasks"][task]["changed_fixed_clock_responses"],
            cached_OFF=native["tasks"][task]["cached_OFF"], groupings=outputs)
    return save_new(output, dict(schema="goal38_paired_recurrence_interpretation_v1", status="verified_summary",
        original_review=bind(comparison), source=bind(__file__), tasks=tasks,
        estimand="Mean across original held-source or held-subject folds within this cohort. Primary fixed-clock "
                 "choices use identical readout. Secondary comparisons use separately calibrated TRAIN observers "
                 "and predeclared background thresholds.",
        lower_endpoint_error_is_better=True, held_used_for_fitting=False, model_promoted=False,
        native_repeats_per_stimulus=3, final_R10=False, goal_complete=False, recorded_at=now()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(review(args.comparison.resolve(), args.output.resolve()))
