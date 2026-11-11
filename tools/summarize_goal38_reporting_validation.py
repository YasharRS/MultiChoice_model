"""Independently recount original-fold reporting metrics and render the diagnostic."""

from argparse import ArgumentParser
import csv
from math import fsum
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
from scipy.spatial.distance import jensenshannon

from tools.kaggle_parallel_vision import now, write_json
from tools.protected_kinetic_api import bind, read, sha
from tools.score_goal38_descriptive_native import checked, new_path, require


ARMS = ("native_winner", "winner_and_noise", "trajectory_and_noise")
MEASURES = ("choice_jsd", "accuracy_mae", "DT_mean_mae_s", "RT_mean_mae_s", "C_mean_mae")
LIMITS = ("choice_jsd", "accuracy", "DT", "RT", "C")
GROUPS = ("source", "subject")


def verify(d):
    data = []
    worst = 0.
    lock = read(checked(d["TRAIN_lock"]))
    require(d["status"] == "held_comparison_recorded" and lock["registration"] == d["registration"]
            and not lock["full_corpus_weights_used"] and not lock["held_outcomes_used"], "Original TRAIN/held separation missing")
    for key, fold in sorted(d["folds"].items()):
        require(fold["status"] == "scored", "This complete report requires all ten scored original folds")
        native = fold["native_and_reporting"]
        h = np.asarray(fold["human_response_matrix"])
        k = h.shape[1] - 2
        classes = np.asarray(native["condition_groups"])[:, 1].astype(int)
        cells = np.arange(len(h))
        continuous = {}
        for metric, n in zip(MEASURES[2:], LIMITS[2:], strict=True):
            continuous[metric] = fsum(abs(row["human"][n] - row["model"][n])
                                     for row in native["continuous_curves"]) / len(h)
        omission = np.asarray(native["views"]["native_winner"]["response_matrix"])[:, -2:]
        norms = {metric: fold["original_limits"][key] for metric, key in zip(MEASURES, LIMITS, strict=True)}
        for arm in ARMS:
            record = native["views"][arm]
            m = np.asarray(record["response_matrix"])
            require(m.shape == h.shape and np.allclose(m.sum(1), 1., atol=1e-13, rtol=0)
                    and np.allclose(m[:, -2:], omission, atol=1e-13, rtol=0),
                    "Original omissions or row mass changed")
            found = dict(choice_jsd=float(np.mean(jensenshannon(h, m, base=2, axis=1) ** 2)),
                         accuracy_mae=float(np.abs(h[cells, classes] - m[cells, classes]).mean()), **continuous)
            worst = max(worst, max(abs(found[n] - record["metrics"][n]) for n in MEASURES))
            within = {n: found[n] <= norms[n] for n in MEASURES}
            beats = {n: record["metrics"][n] < fold["no_image"]["metrics"][n] for n in MEASURES}
            require(within == record["original_margin_checks"] and all(within.values()) == record["passed_all"]
                    and (arm != ARMS[2] or beats == fold["primary_better_than_no_image"]),
                    "Stored separate acceptance or comparison differs")
            data.append(dict(task=d["task"], fold=key, arm=arm, human_observations=fold["observations"],
                archived_native_paths=native["paths"], within_all_original_limits=all(within.values()), **found,
                **{f"within_{n}": v for n, v in within.items()}, **{f"beats_no_image_{n}": v for n, v in beats.items()},
                **{f"limit_{n}": v for n, v in norms.items()}))
    require(len(data) == 30 and len({r["fold"] for r in data}) == 10 and worst < 1.e-13,
            "Complete independent held metric replay failed")
    return data, worst


def aggregate(rows):
    summary = {}
    for grouping in GROUPS:
        arms = {}
        for arm in ARMS:
            folds = [row for row in rows if row["arm"] == arm and row["fold"].startswith(grouping)]
            require(len(folds) == 5, "Original grouped fold count changed")
            arms[arm] = dict(mean_errors={n: mean(r[n] for r in folds) for n in MEASURES},
                folds_within_all_limits=sum(r["within_all_original_limits"] for r in folds),
                folds_within_endpoint_limits={n: sum(r[f"within_{n}"] for r in folds) for n in MEASURES},
                folds_beating_no_image={n: sum(r[f"beats_no_image_{n}"] for r in folds) for n in MEASURES},
                folds_meeting_limits_and_no_image=sum(r["within_all_original_limits"]
                    and all(r[f"beats_no_image_{n}"] for n in MEASURES) for r in folds))
        summary[grouping] = arms
    return summary


def figure(rows, output):
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7), sharex=True, sharey="col", layout="constrained")
    fig.suptitle("Frozen visual-only SNN → Wang | Original held-fold choice error", fontsize=16, fontweight="bold")
    names = ("Native winner", "Winner + noise", "Trajectory + noise")
    palette = ("#3a4b65", "#c36932", "#00877f")
    for i, task in enumerate(("3class", "4class")):
        for j, (metric, ylabel, scale) in enumerate((("choice_jsd", "Choice distribution error (JSD)", 1),
                                                    ("accuracy_mae", "Accuracy error (percentage points)", 100))):
            ax = axes[i, j]
            for arm, title, color in zip(ARMS, names, palette, strict=True):
                data = [r for r in rows if r["task"] == task and r["arm"] == arm]
                ax.plot(range(10), [scale * r[metric] for r in data], color=color, marker="o", ms=4.5, label=title)
            ax.plot(range(10), [scale * r[f"limit_{metric}"] for r in data], color="#777777",
                    linestyle="--", linewidth=1.2, label="Original human–human limit")
            ax.axvline(4.5, color="#bbbbbb", lw=1)
            ax.set_ylabel(f"{i+3} choices\n{ylabel}")
            ax.set_ylim(bottom=0)
            ax.grid(axis="y", alpha=.2)
    axes[0, 0].legend(frameon=False, fontsize=8, ncols=2)
    for ax in axes[1]:
        ax.set_xticks(range(10), [f"{tag}{i+1}" for tag in ("S", "P") for i in range(5)])
        ax.set_xlabel("S = held image source · P = held participant")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def summarize(inputs, digests, output):
    output = new_path(output)
    data, tasks, max_error = [], {}, 0.
    for t, path, digest in zip(("3class", "4class"), inputs, digests, strict=True):
        require(sha(path) == digest, "Exact saved held comparison required")
        d = read(path)
        require(d["task"] == t, "Wrong held task identity")
        rows, error = verify(d)
        data.extend(rows)
        max_error = max(error, max_error)
        tasks[t] = dict(comparison=bind(path), by_grouping=aggregate(rows))
    output.mkdir()
    table = output / "held_fold_errors.csv"
    with table.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=data[0].keys())
        writer.writeheader()
        writer.writerows(data)
    plot = output / "held_choice_errors.png"
    figure(data, plot)
    result = output / "review.json"
    write_json(result, dict(status="independently_recounted_original_held_folds", recorded_at=now(), source=bind(__file__),
                            tasks=tasks, metrics_replayed=len(data) * len(MEASURES), maximum_absolute_error=max_error,
                            table=bind(table), plot=bind(plot), new_native_runs=0, model_promoted=False, goal_complete=False))
    return bind(result)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--held", nargs=2, type=Path, required=True, metavar=("K3", "K4"))
    parser.add_argument("--sha256", nargs=2, required=True, metavar=("K3", "K4"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(summarize(args.held, args.sha256, args.output))
