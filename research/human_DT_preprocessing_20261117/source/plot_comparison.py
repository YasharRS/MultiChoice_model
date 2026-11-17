"""Plot an existing human preprocessing comparison; no data cleaning or fitting.

Usage: python plot_comparison.py comparison.json
The input supplies all means, intervals, exclusions and scores. PNG files are
written beside that input. Pooled panels use intervals only when the input
supplies proper pooled resampling curves; classwise bounds are never averaged.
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
COLORS = {"raw": "#182333", "primary": "#d67a12", "candidate": "#096bb5", "reference": "#929baa"}
RULE = "Primary rule: participant-specific upper log(DT) fence, Q3 + 3 x IQR"
PROTOCOL = "Original Wang protocol: 2,000 neurons; 1,000 ms stimulus; 20 Hz threshold; 50 ms dwell"
LABELS = {"raw": "Human: original DT", "primary": "Human: cleaned DT", "candidate": "Best measured native Wang", "reference": "Matched native reference"}
STYLE = {
    "raw": dict(linestyle=":", marker="o", linewidth=1.6, markersize=4.2),
    "primary": dict(linestyle="-", marker="^", linewidth=1.8, markersize=4.9),
    "candidate": dict(linestyle="-", marker="o", linewidth=2.1, markersize=4.2),
    "reference": dict(linestyle="--", marker="s", linewidth=1.35, markersize=3.6),
}


def read_report(path):
    report = json.loads(path.read_text(encoding="utf-8-sig"))
    tasks = report["tasks"]
    for task in ("3class", "4class"):
        row = tasks[task]
        k = len(row["classes"])
        if k != int(task[0]):
            raise ValueError(f"Class count mismatch: {task}")
        for key in ("raw", "primary"):
            variant = row["variants"][key]
            validate_curves(variant["human_curves"], k)
            if variant["excluded_DT_count"] + variant["retained_DT_count"] != row["observations"]:
                raise ValueError(f"DT count mismatch: {task}/{key}")
        for key in ("candidate", "reference"):
            validate_curves(row["native_curves"][key], k)
        raw_acc = np.asarray(row["variants"]["raw"]["human_curves"]["mean"])[..., 0]
        clean_acc = np.asarray(row["variants"]["primary"]["human_curves"]["mean"])[..., 0]
        np.testing.assert_allclose(raw_acc, clean_acc, atol=1e-8, rtol=0,
                                   err_msg="DT-only cleaning must preserve human accuracy")
    return tasks


def validate_curves(curves, k):
    for field in ("mean", "lower", "upper"):
        values = np.asarray(curves[field], dtype=float)
        if values.shape != (k, 5, 2) or not np.isfinite(values).all():
            raise ValueError(f"Invalid {field} curve shape or values")
    if np.any(np.asarray(curves["lower"]) > np.asarray(curves["upper"])):
        raise ValueError("Interval endpoints are reversed")


def series(row):
    return {
        "raw": row["variants"]["raw"]["human_curves"],
        "primary": row["variants"]["primary"]["human_curves"],
        "reference": row["native_curves"]["reference"],
        "candidate": row["native_curves"]["candidate"],
    }


def legends(fig, y):
    handles = [Line2D([], [], color=COLORS[key], label=LABELS[key], **STYLE[key])
               for key in ("raw", "primary", "candidate", "reference")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.52, y),
               ncol=4, frameon=False, fontsize=9, handlelength=2.5, columnspacing=1.7)


def draw(ax, data, metric, class_index=None, pooled_curves=None):
    for key, curves in data.items():
        if metric == 0 and key == "primary":
            continue
        point = np.asarray(curves["mean"], dtype=float)
        if class_index is None:
            pooled = (pooled_curves or {}).get(key)
            values = point[..., metric].mean(axis=0) if pooled is None else np.asarray(pooled["mean"])[:, metric]
            if pooled is not None and pooled.get("lower") is not None and pooled.get("upper") is not None:
                low, high = (np.asarray(pooled[field], dtype=float) for field in ("lower", "upper"))
                if low.shape != (5, 2) or high.shape != (5, 2) or not np.isfinite([low, high]).all():
                    raise ValueError("Invalid pooled interval shape or values")
                ax.fill_between(NOISE, low[:, metric], high[:, metric], color=COLORS[key],
                                linewidth=0, alpha=.09 if key in ("raw", "primary") else .12, zorder=1)
        else:
            values = point[class_index, :, metric]
            low = np.asarray(curves["lower"])[class_index, :, metric]
            high = np.asarray(curves["upper"])[class_index, :, metric]
            ax.fill_between(NOISE, low, high, color=COLORS[key], linewidth=0,
                            alpha=.09 if key in ("raw", "primary") else .12, zorder=1)
        ax.plot(NOISE, values, color=COLORS[key], **STYLE[key],
                zorder=4 if key == "candidate" else 3)
    ax.set_xticks(NOISE)
    ax.grid(axis="y", alpha=.21, linewidth=.7)
    ax.set_axisbelow(True)
    ax.set_xlim(66.5, 93.5)
    if metric == 0:
        ax.set_ylim(0, 103)
    ax.spines[["top", "right"]].set_visible(False)


def annotation(row):
    variants = row["variants"]
    removed = variants["primary"]["excluded_DT_count"]
    total = row["observations"]
    raw = variants["raw"]["metrics"]["candidate"]["DT_mean_mae_s"] * 1000
    clean = variants["primary"]["metrics"]["candidate"]["DT_mean_mae_s"] * 1000
    return (f"DT excluded: {removed:,} / {total:,} ({100 * removed / total:.2f}%)"
            f"    |    Native DT MAE: {raw:.2f} to {clean:.2f} ms")


def save(fig, path):
    fig.savefig(path, dpi=190, facecolor="white")
    plt.close(fig)
    return str(path)


def by_class(task, row, output):
    k = len(row["classes"])
    fig, axes = plt.subplots(2, k, figsize=(3.65 * k + .8, 8.15),
                             sharex=True, sharey="row", squeeze=False)
    for c, name in enumerate(row["classes"]):
        for metric in range(2):
            draw(axes[metric, c], series(row), metric, class_index=c)
        axes[0, c].set_title(str(name).capitalize(), loc="left", fontweight="bold", pad=9)
        axes[1, c].set_xlabel("Image noise (%)")
    axes[0, 0].set_ylabel("Correct choices (%)")
    axes[1, 0].set_ylabel("Mean decision time (ms)")
    fig.suptitle(f"{row['name']} | Human DT cleaning and unchanged native Wang", x=.08,
                 y=.976, ha="left", fontsize=17, fontweight="bold")
    fig.text(.08, .921, annotation(row), fontsize=10.3, color="#35465a")
    fig.text(.08, .887, RULE, fontsize=9.5, color="#35465a")
    legends(fig, .861)
    fig.text(.08, .113, "Human choices are unchanged. Native choices, neural latencies and the locked additive DT offset are unchanged.",
             fontsize=8.7, color="#35465a")
    fig.text(.08, .083, "Shading: 95% resampling intervals; humans use 2,000 participant/source draws; native Wang uses 3 real repeat blocks.",
             fontsize=8.7, color="#35465a")
    fig.text(.08, .053, PROTOCOL, fontsize=8.7, color="#35465a")
    fig.text(.08, .023, "The cleaning rule was selected independently of model fit. Descriptive comparison of the full original participant/stimulus sample.",
             fontsize=8.7, color="#35465a")
    fig.subplots_adjust(left=.08, right=.98, bottom=.20, top=.77, hspace=.18, wspace=.13)
    return save(fig, output / f"{row['name']}_cleaning_by_class.png")


def pooled(tasks, output):
    fig, axes = plt.subplots(2, 2, figsize=(11.9, 8.3), sharex=True, squeeze=False)
    for i, task in enumerate(("3class", "4class")):
        row = tasks[task]
        supplied = {key: variant["pooled_human_curves"]
                    for key, variant in row["variants"].items()
                    if key in ("raw", "primary") and "pooled_human_curves" in variant}
        supplied.update(row.get("native_pooled_curves", {}))
        for metric in range(2):
            draw(axes[i, metric], series(row), metric, pooled_curves=supplied)
            axes[i, metric].set_ylabel("Correct choices (%)" if metric == 0 else "Mean decision time (ms)")
            axes[i, metric].set_title(f"{row['name']} | {task[0]} choices", loc="left", fontweight="bold", pad=8)
            if i == 1:
                axes[i, metric].set_xlabel("Image noise (%)")
        axes[i, 1].text(.025, .04, annotation(row).replace("    |    ", "\n"),
                         transform=axes[i, 1].transAxes, fontsize=8.4, color="#35465a",
                         bbox=dict(facecolor="white", edgecolor="none", alpha=.85, pad=3))
    fig.suptitle("Human DT cleaning | Pooled comparison", x=.08, y=.974,
                 ha="left", fontsize=18, fontweight="bold")
    fig.text(.08, .924, RULE, fontsize=10, color="#35465a")
    legends(fig, .902)
    fig.text(.08, .099, "Class-balanced means; shading uses supplied pooled resampling intervals where available. Human choices are unchanged.",
             fontsize=8.8, color="#35465a")
    fig.text(.08, .066, "DT = neural latency + the previously locked offset. The cleaning rule was selected independently of model fit.",
             fontsize=8.8, color="#35465a")
    fig.text(.08, .033, PROTOCOL, fontsize=8.8, color="#35465a")
    fig.subplots_adjust(left=.08, right=.975, bottom=.18, top=.80, hspace=.35, wspace=.26)
    return save(fig, output / "pooled_cleaning_comparison.png")


def exclusions(tasks, output):
    prepared = []
    for task in ("3class", "4class"):
        row = tasks[task]
        cells = row["variants"]["primary"]["counts"]["by_cell"]
        counts = np.zeros((len(row["classes"]), 5), dtype=int)
        totals = np.zeros_like(counts)
        seen = set()
        for cell in cells:
            label = cell["label"]
            c = int(label) if isinstance(label, (int, float)) or str(label).isdigit() else row["classes"].index(label)
            noise = float(cell["noise_level"])
            noise = noise * 100 if noise <= 1 else noise
            j = int(np.argmin(np.abs(NOISE - noise)))
            if abs(NOISE[j] - noise) > 1e-6 or (c, j) in seen:
                raise ValueError("Unexpected or repeated exclusion condition")
            seen.add((c, j))
            counts[c, j] = cell["excluded"]
            totals[c, j] = cell["total"]
        if len(seen) != counts.size or np.any(totals <= 0):
            raise ValueError("Incomplete exclusion count grid")
        prepared.append((row, counts, 100 * counts / totals))
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.1), squeeze=False)
    maximum = max(float(item[2].max()) for item in prepared)
    for ax, (row, counts, percent) in zip(axes[0], prepared):
        im = ax.imshow(percent, cmap="YlOrBr", vmin=0, vmax=max(maximum, .01), aspect="auto")
        for c, j in np.ndindex(counts.shape):
            ax.text(j, c, f"{counts[c, j]}\n{percent[c, j]:.1f}%", ha="center", va="center", fontsize=10,
                    color="white" if percent[c, j] > .57 * maximum else "#292e35")
        ax.set_xticks(np.arange(5), [f"{int(n)}" for n in NOISE])
        ax.set_yticks(np.arange(len(row["classes"])), [str(s).capitalize() for s in row["classes"]])
        ax.set_xlabel("Image noise (%)")
        ax.set_title(f"{row['name']} | Excluded DT observations", loc="left", fontweight="bold", pad=12)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.suptitle("Where the primary DT mask applies", x=.08, y=.97, ha="left", fontsize=18, fontweight="bold")
    fig.text(.08, .89, RULE, fontsize=10, color="#35465a")
    fig.text(.08, .06, "Each cell shows excluded count and share of original observations. Choices, RT and confidence remain available.",
             fontsize=9, color="#35465a")
    fig.subplots_adjust(left=.08, right=.88, top=.78, bottom=.18, wspace=.30)
    cax = fig.add_axes([.91, .22, .017, .50])
    fig.colorbar(im, cax=cax, label="DT excluded (%)")
    return save(fig, output / "DT_exclusion_heatmap.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison", type=Path)
    args = parser.parse_args()
    path = args.comparison.resolve()
    tasks = read_report(path)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.labelcolor": "#263447", "text.color": "#182333",
                         "xtick.color": "#35465a", "ytick.color": "#35465a"})
    files = [by_class(task, tasks[task], path.parent) for task in ("3class", "4class")]
    files.extend((pooled(tasks, path.parent), exclusions(tasks, path.parent)))
    for result in files:
        print(result)


if __name__ == "__main__":
    main()
