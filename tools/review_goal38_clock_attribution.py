"""Independently recount paired held errors for clock, sensory state and reporting."""

from argparse import ArgumentParser
import csv
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
from scipy.spatial.distance import jensenshannon

from tools.kaggle_parallel_vision import now, write_json
from tools.protected_kinetic_api import bind, read
from tools.score_goal38_descriptive_native import checked, new_path, require


TASKS = ("3class", "4class")
CHOICE = ("choice_jsd", "accuracy_mae")
CONTINUOUS = ("DT_mean_mae_s", "RT_mean_mae_s", "C_mean_mae")
CHOICE_ARMS = ("wang_native_clock", "direct_native_clock", "wang_fixed_1000ms", "direct_fixed_1000ms")
REPORT_ARMS = ("original_wang", "noise_only", "sensory_features", "wang_features")
GROUPS = ("source", "subject")


def replay_choice(task, direct, fixed):
    result = []
    error = 0.
    for key, r in sorted(direct["folds"].items()):
        f = fixed["folds"][key]
        require(f["status"] == "scored" and f["human_matrix"] == r["human_matrix"] and f["groups"] == r["groups"]
                and all(x["status"] == "scored" for x in r["controls"].values()), "Complete paired held choice records required")
        human = np.asarray(r["human_matrix"])
        cells = np.arange(len(human))
        labels = np.array(r["groups"])[:, 1].astype(int)
        arms = (r["wang_report"], r["controls"]["matched_clock"], f, r["controls"]["fixed_window"])
        require(np.allclose(np.asarray(arms[0]["response_matrix"])[:, -2:], np.asarray(arms[1]["response_matrix"])[:, -2:],
                            atol=1e-13, rtol=0), "Native-clock omission categories differ")
        for arm, values in zip(CHOICE_ARMS, arms, strict=True):
            p = np.asarray(values["response_matrix"])
            require(p.shape == human.shape and np.all(p >= 0) and np.allclose(p.sum(1), 1., atol=1e-13, rtol=0),
                    "Invalid held probability mass")
            metrics = dict(choice_jsd=float(np.mean(jensenshannon(human, p, axis=1, base=2) ** 2)),
                           accuracy_mae=float(np.abs(p[cells, labels] - human[cells, labels]).mean()))
            error = max(error, *(abs(metrics[k] - values["metrics"][k]) for k in CHOICE))
            result.append(dict(task=task, fold=key, arm=arm, **metrics,
                    **{f"inside_{k}": bool(metrics[k] <= r["limits"][k]) for k in CHOICE}))
    require(len(result) == 40, "Expected ten original contexts with four fully scored choice arms")
    return result, error


def replay_continuous(task, obs, direct):
    result = []
    error = 0.
    for key, r in sorted(obs["folds"].items()):
        old = direct["folds"][key]
        require(r["groups"] == old["groups"] and r["observations"] == old["human_observations"]
                and r["unique_native_paths"] > 0 and all(x["status"] == "scored" for x in r["matched_observers"].values()),
                "Continuous held support differs")
        h = np.asarray(r["human_means"])
        for arm in REPORT_ARMS:
            if arm == REPORT_ARMS[0]:
                metrics = r["original_Wang_observer_mae"]
                error = max(error, *(abs(metrics[k] - old["wang_report"]["metrics"][k]) for k in CONTINUOUS))
            else:
                if arm == "noise_only":
                    means, saved = r["noise_only_means"], r["noise_only_mae"]
                else:
                    a = r["matched_observers"][arm]
                    means, saved = a["means"], a["mae"]
                p = np.asarray(means)
                require(p.shape == h.shape and np.isfinite(p).all() and np.all(p[:, 0] > 0) and np.all(p[:, 1] >= p[:, 0])
                        and np.all((p[:, 2] >= 0) & (p[:, 2] <= 100)), "Invalid observed means")
                metrics = {k: float(x) for k, x in zip(CONTINUOUS, np.abs(p - h).mean(0), strict=True)}
                error = max(error, *(abs(metrics[k] - saved[k]) for k in CONTINUOUS))
            result.append(dict(task=task, fold=key, arm=arm, **metrics,
                **{f"inside_{k}": bool(metrics[k] <= r["limits"][k]) for k in CONTINUOUS},
                **{f"beats_noise_{k}": bool(metrics[k] < r["noise_only_mae"][k]) for k in CONTINUOUS}))
    require(len(result) == 40, "Expected all original continuous reports")
    return result, error


def aggregate(rows, metrics, arms):
    groups = {}
    for grouping in GROUPS:
        groups[grouping] = {}
        for arm in arms:
            sub = [r for r in rows if r["fold"].startswith(grouping) and r["arm"] == arm]
            require(len(sub) == 5, "Original fold count changed")
            a = dict(mean_errors={k: mean(r[k] for r in sub) for k in metrics},
                     folds_inside_limits={k: sum(r[f"inside_{k}"] for r in sub) for k in metrics})
            if metrics == CONTINUOUS:
                a["folds_beating_noise"] = {k: sum(r[f"beats_noise_{k}"] for r in sub) for k in metrics}
            groups[grouping][arm] = a
    return groups


def choice_plot(rows, output):
    fig = plt.figure(figsize=(10.4, 7.1), layout="constrained")
    grid = fig.add_gridspec(3, 2, height_ratios=(.23, 1, 1))
    header = fig.add_subplot(grid[0, :])
    header.set_axis_off()
    header.text(.5, .78, "Held image sources | Matched observation windows", ha="center", va="center",
                transform=header.transAxes, fontsize=16, weight="bold")
    first = []
    colors = {"Wang state": "#0c827d", "Direct Conv3 evidence": "#c06336"}
    positions = np.array([0., 1.])
    for i, task in enumerate(TASKS):
        for j, (metric, label, scale) in enumerate(zip(CHOICE, ("Choice distribution error (JSD)", "Accuracy error (pp)"),
                                                       (1, 100), strict=True)):
            ax = fig.add_subplot(grid[i + 1, j], sharey=first[j] if i else None)
            if i == 0:
                first.append(ax)
            for k, (label_arm, pair) in enumerate(zip(colors, (CHOICE_ARMS[::2], CHOICE_ARMS[1::2]), strict=True)):
                data = [[r[metric] * scale for r in rows if r["task"] == task and r["fold"].startswith("source")
                         and r["arm"] == a] for a in pair]
                xpos = positions + (-.055 if k == 0 else .055)
                for xx, vals in zip(xpos, data, strict=True):
                    ax.scatter(np.full(len(vals), xx), vals, color=colors[label_arm], s=13, alpha=.4)
                ax.plot(xpos, [mean(x) for x in data], color=colors[label_arm], lw=1.7, marker="o", ms=5, label=label_arm)
            ax.set_title(f"{i+3} choices", loc="left")
            ax.set_ylabel(label)
            ax.set_ylim(bottom=0)
            ax.set_xticks(positions, ("Wang decision time", "1,000 ms after onset"))
            ax.set_xlim(-.22, 1.22)
            ax.grid(axis="y", alpha=.2)
    handles, labels = first[0].get_legend_handles_labels()
    header.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def table(rows, path):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return bind(path)


def review(direct_paths, fixed_paths, observer_paths, output):
    output = new_path(output)
    choices, reports, by_task, worst = [], [], {}, 0.
    for task, p, q, r in zip(TASKS, direct_paths, fixed_paths, observer_paths, strict=True):
        a, b, c = (read(path) for path in (p, q, r))
        require(a["task"] == b["task"] == c["task"] == task and a["status"] == "paired_held_choice_comparison"
                and b["status"] == "held_fixed_clock_Wang_comparison" and c["status"] == "held_observation_comparison"
                and b["sensory_comparison"] == bind(p) and a["new_native_runs"] == b["new_native_runs"] == c["new_native_paths"] == 0,
                "The reviewed comparisons do not share the same protocol lineage")
        for record in (a, b, c):
            lock = read(checked(record["TRAIN_lock"]))
            require(lock["registration"] == record["registration"] and not lock["held_outcomes_used"], "Unlocked training inputs")
        observer_registration = read(checked(c["registration"]))
        require(observer_registration["tasks"][task]["old_held"] == a["original_held"], "Observation context differs")
        x, e1 = replay_choice(task, a, b)
        y, e2 = replay_continuous(task, c, a)
        choices.extend(x)
        reports.extend(y)
        by_task[task] = dict(direct=bind(p), fixed_wang=bind(q), observations=bind(r),
                             choice=aggregate(x, CHOICE, CHOICE_ARMS), reporting=aggregate(y, CONTINUOUS, REPORT_ARMS))
        worst = max(worst, e1, e2)
    require(worst < 1e-13, "Independent arithmetic replay failed")
    output.mkdir()
    plot = output / "clock_attribution.png"
    choice_plot(choices, plot)
    payload = dict(status="independently_verified_clock_attribution", source=bind(__file__), tasks=by_task,
        choice_metrics_replayed=len(choices)*len(CHOICE), observation_metrics_replayed=len(reports)*len(CONTINUOUS),
        max_absolute_replay_error=worst, recorded_at=now(), choice_table=table(choices, output / "choice_folds.csv"),
        observation_table=table(reports, output / "observation_folds.csv"), plot=bind(plot),
        new_simulation_paths=0, recurrence_effect_isolated=False, model_promoted=False, goal_complete=False)
    path = output / "review.json"
    write_json(path, payload)
    return bind(path)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for arg in ("direct-held", "fixed-held", "observer-held"):
        parser.add_argument("--" + arg, nargs=2, type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(review(args.direct_held, args.fixed_held, args.observer_held, args.output))
