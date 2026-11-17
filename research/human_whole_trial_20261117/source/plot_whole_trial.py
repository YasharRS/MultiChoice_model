"""Plot an existing whole-trial deletion sensitivity report, without fitting.

Usage: python plot_whole_trial.py report.json
All curves, scores and intervals come from the supplied report. Three PNGs
are written next to it. Classwise confidence bounds are never averaged.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


NOISE = np.array([68., 74., 80., 86., 92.])
COLORS = {"raw": "#182333", "DT_only": "#d67a12", "whole_trial": "#ba343d",
          "candidate": "#096bb5", "reference": "#a1a8b3"}
LABELS = {"raw": "Human: original", "DT_only": "Human: DT-only mask",
          "whole_trial": "Human: whole-trial deletion", "candidate": "Unchanged native Wang",
          "reference": "Matched native reference"}
STYLES = {
    "raw": dict(linestyle=":", marker="o", linewidth=1.5, markersize=4.0),
    "DT_only": dict(linestyle="--", marker="^", linewidth=1.55, markersize=4.5),
    "whole_trial": dict(linestyle="-", marker="D", linewidth=1.85, markersize=4.0),
    "candidate": dict(linestyle="-", marker="o", linewidth=2.05, markersize=4.1),
    "reference": dict(linestyle="--", marker="s", linewidth=1.2, markersize=3.2),
}
RULE = "Fixed mask: the same 91 extreme-slow DT records identified by participant-wise log(DT) > Q3 + 3 x IQR"
PROTOCOL = "Original Wang protocol: 2,000 neurons; 1,000 ms stimulus; 20 Hz threshold; 50 ms dwell"


def validate(curves, shape):
    for field in ("mean", "lower", "upper"):
        if curves.get(field) is None:
            if field == "mean":
                raise ValueError("A curve mean is required")
            continue
        array = np.asarray(curves[field], dtype=float)
        if array.shape != shape or not np.isfinite(array).all():
            raise ValueError(f"Invalid {field} curve shape or values: expected {shape}")
    if curves.get("lower") is not None and curves.get("upper") is not None:
        if np.any(np.asarray(curves["lower"]) > np.asarray(curves["upper"])):
            raise ValueError("Interval bounds are reversed")


def read_report(path):
    tasks = json.loads(path.read_text(encoding="utf-8-sig"))["tasks"]
    total_removed = 0
    for task in ("3class", "4class"):
        row = tasks[task]
        k = len(row["classes"])
        if k != int(task[0]) or row["retained_trials"] + row["removed_trials"] != row["original_trials"]:
            raise ValueError(f"Invalid original/retained class or trial counts: {task}")
        total_removed += row["removed_trials"]
        for name in ("raw", "DT_only", "whole_trial"):
            validate(row["variants"][name]["human_curves"], (k, 5, 2))
            if row["variants"][name].get("pooled_human_curves") is not None:
                validate(row["variants"][name]["pooled_human_curves"], (5, 2))
        for curves in row["native_curves"].values():
            validate(curves, (k, 5, 2))
        for curves in row.get("native_pooled_curves", {}).values():
            validate(curves, (5, 2))
        raw = np.asarray(row["variants"]["raw"]["human_curves"]["mean"])
        dt_only = np.asarray(row["variants"]["DT_only"]["human_curves"]["mean"])
        np.testing.assert_allclose(raw[..., 0], dt_only[..., 0], rtol=0, atol=1e-8,
                                   err_msg="A DT-only mask must preserve human accuracy")
    if total_removed != 91:
        raise ValueError("This comparison requires the unchanged 91-record mask")
    return tasks


def all_curves(row, pooled=False):
    result = {}
    for name in ("raw", "DT_only", "whole_trial"):
        variant = row["variants"][name]
        result[name] = (variant.get("pooled_human_curves") if pooled else variant["human_curves"])
    for name in ("reference", "candidate"):
        result[name] = row.get("native_pooled_curves", {}).get(name) if pooled else row["native_curves"][name]
    return result


def legend(fig, y):
    handles = [Line2D([], [], color=COLORS[name], label=LABELS[name], **STYLES[name])
               for name in ("raw", "DT_only", "whole_trial", "candidate", "reference")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.52, y),
               ncol=3, frameon=False, fontsize=9, handlelength=2.5, columnspacing=1.8)


def draw(ax, row, metric, class_index=None):
    grouped = all_curves(row)
    pooled = all_curves(row, pooled=True) if class_index is None else {}
    for name, curves in grouped.items():
        if name == "DT_only" and metric == 0:
            continue
        if class_index is None:
            exact_pooled = pooled.get(name)
            if exact_pooled is None:
                point = np.asarray(curves["mean"])[..., metric].mean(axis=0)
                low = high = None
            else:
                point = np.asarray(exact_pooled["mean"])[:, metric]
                low = None if exact_pooled.get("lower") is None else np.asarray(exact_pooled["lower"])[:, metric]
                high = None if exact_pooled.get("upper") is None else np.asarray(exact_pooled["upper"])[:, metric]
        else:
            point = np.asarray(curves["mean"])[class_index, :, metric]
            low = None if curves.get("lower") is None else np.asarray(curves["lower"])[class_index, :, metric]
            high = None if curves.get("upper") is None else np.asarray(curves["upper"])[class_index, :, metric]
        if low is not None and high is not None:
            ax.fill_between(NOISE, low, high, color=COLORS[name], linewidth=0,
                            alpha=.065 if name in ("raw", "DT_only", "whole_trial") else .105, zorder=1)
        ax.plot(NOISE, point, color=COLORS[name], **STYLES[name],
                zorder=5 if name == "candidate" else 4 if name == "whole_trial" else 3)
    ax.set_xticks(NOISE)
    ax.set_xlim(66.5, 93.5)
    ax.grid(axis="y", alpha=.21, linewidth=.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    if metric == 0:
        ax.set_ylim(0, 103)


def annotation(row, multiline=False):
    raw = row["variants"]["raw"]["metrics"]["candidate"]
    whole = row["variants"]["whole_trial"]["metrics"]["candidate"]
    join = "\n" if multiline else "    |    "
    return join.join((
        f"Trials removed: {row['removed_trials']:,} / {row['original_trials']:,} ({100 * row['removed_trials'] / row['original_trials']:.2f}%)",
        f"Native accuracy MAE: {100 * raw['accuracy_mae']:.2f} to {100 * whole['accuracy_mae']:.2f} pp",
        f"Native DT MAE: {1000 * raw['DT_mean_mae_s']:.2f} to {1000 * whole['DT_mean_mae_s']:.2f} ms",
    ))


def footer(fig, x=.08, base=.023):
    lines = (
        "Sensitivity analysis only: whole-trial deletion does not replace the DT-only preprocessing policy.",
        "All native choices, neural paths and locked additive DT offsets stay fixed; no model fit or new simulation.",
        "Shading: 95% intervals from 2,000 human participant/source draws and 3 actual native repeat blocks where available.",
        PROTOCOL,
    )
    for i, line in enumerate(reversed(lines)):
        fig.text(x, base + i * .029, line, fontsize=8.5, color="#35465a")


def save(fig, path):
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)
    return str(path)


def by_class(task, row, directory):
    k = len(row["classes"])
    fig, axes = plt.subplots(2, k, figsize=(3.65 * k + .8, 8.7),
                             sharex=True, sharey="row", squeeze=False)
    for c, name in enumerate(row["classes"]):
        for metric in (0, 1):
            draw(axes[metric, c], row, metric, class_index=c)
        axes[0, c].set_title(str(name).capitalize(), loc="left", fontweight="bold", pad=9)
        axes[1, c].set_xlabel("Image noise (%)")
    axes[0, 0].set_ylabel("Correct choices (%)")
    axes[1, 0].set_ylabel("Mean decision time (ms)")
    fig.suptitle(f"{row['name']} | Whole-trial deletion sensitivity", x=.08, y=.976,
                 ha="left", fontsize=18, fontweight="bold")
    fig.text(.08, .931, annotation(row), fontsize=9.4, color="#35465a")
    fig.text(.08, .895, RULE, fontsize=9.2, color="#35465a")
    fig.text(.08, .866, f"{row['retained_trials']:,} records retained in this task; the DT-only mask leaves choices unchanged.",
             fontsize=9.2, color="#35465a")
    legend(fig, .847)
    footer(fig)
    fig.subplots_adjust(left=.08, right=.98, bottom=.195, top=.745, hspace=.19, wspace=.13)
    return save(fig, directory / f"{row['name']}_whole_trial_by_class.png")


def pooled(tasks, directory):
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 9.5), sharex=True, squeeze=False)
    for i, task in enumerate(("3class", "4class")):
        row = tasks[task]
        for metric in (0, 1):
            draw(axes[i, metric], row, metric)
            axes[i, metric].set_title(f"{row['name']} | {task[0]} choices", loc="left", fontweight="bold", pad=9)
            axes[i, metric].set_ylabel("Correct choices (%)" if metric == 0 else "Mean decision time (ms)")
            if i == 1:
                axes[i, metric].set_xlabel("Image noise (%)")
        axes[i, 1].text(.025, .975, annotation(row, multiline=True), transform=axes[i, 1].transAxes,
                         fontsize=7.9, color="#35465a", verticalalignment="top",
                         bbox=dict(facecolor="white", edgecolor="none", alpha=.9, pad=3))
    retained = sum(row["retained_trials"] for row in tasks.values())
    fig.suptitle("Whole-trial deletion | Pooled sensitivity comparison", x=.08, y=.978,
                 ha="left", fontsize=18, fontweight="bold")
    fig.text(.08, .938, RULE, fontsize=9.5, color="#35465a")
    fig.text(.08, .906, f"{retained:,} of 25,200 original records retained after removing the same 91 flagged trials.",
             fontsize=9.5, color="#35465a")
    legend(fig, .886)
    footer(fig, base=.023)
    fig.subplots_adjust(left=.08, right=.975, bottom=.19, top=.775, hspace=.36, wspace=.27)
    return save(fig, directory / "pooled_whole_trial_comparison.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    report = args.report.resolve()
    tasks = read_report(report)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.labelcolor": "#263447", "text.color": "#182333",
                         "xtick.color": "#35465a", "ytick.color": "#35465a"})
    for task in ("3class", "4class"):
        print(by_class(task, tasks[task], report.parent))
    print(pooled(tasks, report.parent))


if __name__ == "__main__":
    main()
