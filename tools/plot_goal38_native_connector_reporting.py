"""Plot the matched descriptive SNN-to-Wang reporting comparison."""
from argparse import ArgumentParser
from collections import defaultdict
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from tools.protected_kinetic_api import read
from tools.validate_goal38_reporting_folds import checked, require


def pooled(cells, field):
    groups = defaultdict(list)
    for cell in cells:
        groups[cell["noise_level"]].append(cell[field])
    levels = sorted(groups)
    return np.asarray(levels) * 100, np.array([np.mean(groups[level]) for level in levels])


def export_cells(data, prior, path):
    rows = []
    for task in ("3class", "4class"):
        fit = read(checked(data["results"][task]["result"]))["curves"]
        reference = prior["results"][task]["cells"]
        require(len(fit) == len(reference) == int(task[0]) * 5, "Full class/noise cell coverage required")
        for left, right in zip(fit, reference, strict=True):
            keys = ("noise_level", "label", "human_accuracy", "human_DT", "human_RT", "human_C")
            require(all(np.isclose(left[key], right[key], rtol=0, atol=1e-12) for key in keys),
                    "Human class/noise targets changed between connectors")
            row = dict(left, protected_raw_wang_accuracy=right["original_native_accuracy"])
            for endpoint in ("DT", "RT", "C"):
                row["protected_" + endpoint] = right["model_" + endpoint]
                row["candidate_abs_error_" + endpoint] = abs(left["model_" + endpoint] - left["human_" + endpoint])
                row["protected_abs_error_" + endpoint] = abs(right["model_" + endpoint] - left["human_" + endpoint])
            rows.append(row)
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(comparison, output, cells=None):
    data = read(comparison)
    require(data["status"] == "complete" and data["observations"] == 25200,
            "Both complete descriptive fits are required")
    plan = read(checked(data["registration"]))
    prior = read(checked(plan["protected_review"]))
    require(not output.exists(), "Choose a fresh plot path")
    colors = dict(human="#1f2937", learned="#057a79", protected="#747986", raw="#b36a18")
    fig, axes = plt.subplots(2, 4, figsize=(12.6, 5.8), layout="constrained")
    fields = (
        ("Choice accuracy", "Correct responses (%)", "human_accuracy", "candidate_report_accuracy", "fitted_report_accuracy", 100.),
        ("Mean DT", "Seconds", "human_DT", "model_DT", "model_DT", 1.),
        ("Mean RT", "Seconds", "human_RT", "model_RT", "model_RT", 1.),
        ("Mean confidence", "Score (0–100)", "human_C", "model_C", "model_C", 1.),
    )
    for task, row in zip(("3class", "4class"), axes, strict=True):
        cells = read(checked(data["results"][task]["result"]))["curves"]
        reference = prior["results"][task]["cells"]
        for i, (ax, (title, units, human, candidate, original, scale)) in enumerate(zip(row, fields, strict=True)):
            x, y = pooled(cells, human)
            _, fitted = pooled(cells, candidate)
            _, protected = pooled(reference, original)
            series = [(y, "human", "Human", "-", "o"),
                      (fitted, "learned", "Learned connector + reporting", "-", "s"),
                      (protected, "protected", "Protected connector + same reporting", "--", "^")]
            if i == 0:
                _, raw = pooled(cells, "actual_wang_accuracy")
                series.append((raw, "raw", "Learned connector, raw Wang choice", ":", "d"))
            for values, color, label, linestyle, marker in series:
                ax.plot(x, values*scale, color=colors[color], lw=1.6, ls=linestyle, marker=marker, ms=4, label=label)
            if task == "3class":
                ax.set_title(title, loc="left", fontsize=11)
            ax.set_xlabel("Gray-pixel noise (%)")
            ax.set_ylabel(f"{task[0]} choices\n{units}" if i == 0 else units)
            ax.set_xticks(x)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color="#dee0e5", linewidth=.65)
            ax.margins(x=.06, y=.12)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False, fontsize=9)
    fig.suptitle("Descriptive SNN → Wang fit on the original 25,200 observations", fontsize=15, fontweight="semibold")
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)
    if cells is not None:
        export_cells(data, prior, cells)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cells", type=Path)
    args = parser.parse_args()
    plot(args.comparison.resolve(), args.output.resolve(), args.cells)
