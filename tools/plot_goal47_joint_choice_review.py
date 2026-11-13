"""Show the two tasks' verified raw Wang choices on the original TRAIN screen."""

from argparse import ArgumentParser
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np

from tools.protected_kinetic_api import bind, read
from tools.review_goal47_joint_choice_screen import SCHEMA
from tools.validate_goal38_reporting_folds import checked, require


ARMS = ("human", "reference", "candidate")
COLORS = ("#212c39", "#8893a2", "#087c87")
MARKERS = ("o", "s", "D")
LABELS = ("Human", "Protected Wang reference", "Joint Conv3 + Wang candidate")
MODELS = {"3class": "t11", "4class": "W0"}


def plot(review_path, digest, output):
    review = read(checked(dict(path=str(review_path.resolve()), sha256=digest)))
    output = output.resolve()
    require(review["schema"] == SCHEMA and review["held_human_outcomes_read"] is False
            and output.parent == review_path.resolve().parent and output.suffix == ".png"
            and not output.exists(), "Use the verified TRAIN report and a fresh figure")
    tasks = {}
    for row in review["candidates"].values():
        if row["status"] == "scored_actual_choice_screen":
            require(row["task"] not in tasks and row["actual_repeats_per_image"] == 1
                    and row["variant"] == "kinetics", "Require the measured kinetics arm once per task")
            tasks[row["task"]] = row
    require(set(tasks) == set(MODELS), "Both measured tasks are required")

    fig, axes = plt.subplots(2, 2, figsize=(10.8, 6.9), layout="constrained",
                             gridspec_kw={"width_ratios": [1.42, 1]})
    fig.suptitle("Actual Wang choices after a joint connector and kinetics change\n"
                 "Matched TRAIN sources, six per class, one real neural repeat per image",
                 fontsize=14, fontweight="semibold")
    largest_focal = max(cell[arm] for row in tasks.values() for cell in row["measured_choice"]["focal"] for arm in ARMS)
    focal_limit = min(115, max(45, 100*largest_focal + 17))
    for (task, row), (curve, bars) in zip(sorted(tasks.items()), axes, strict=True):
        k = int(task[0])
        measurement = row["measured_choice"]
        groups = measurement["group_responses"]
        noises = sorted({r["noise"] for r in groups})
        require(len(noises) == 5 and len(groups) == 5*k, "The original class/noise support changed")
        for arm, color, marker in zip(ARMS, COLORS, MARKERS, strict=True):
            acc = [100*np.mean([r["accuracy"][arm] for r in groups if r["noise"] == noise]) for noise in noises]
            curve.plot(np.array(noises)*100, acc, color=color, marker=marker, lw=2.1)
        curve.axhline(100/k, color="#b8c0c9", ls=":", lw=1)
        curve.set(title=f"{k} choices · {MODELS[task]} · {row['original_images']} images",
                  ylabel="Correct responses", xlabel="Gray-pixel noise (%)", ylim=(0, 103),
                  xticks=np.array(noises)*100)
        curve.yaxis.set_major_formatter(PercentFormatter(decimals=0))
        focal = measurement["focal"]
        labels = [f"{cell['stimulus'].title()} → {cell['answer'].title()}" for cell in focal]
        for offset, arm, color in zip((-.23, 0, .23), ARMS, COLORS, strict=True):
            values = [100*cell[arm] for cell in focal]
            positions = np.arange(len(labels))+offset
            bars.barh(positions, values, color=color, height=.19, zorder=3)
            for y, value in zip(positions, values, strict=True):
                bars.annotate(f"{value:.1f}%", (value, y), xytext=(4, 0), textcoords="offset points",
                              fontsize=9, va="center", ha="left")
        bars.set(title="Target confusions at 92% noise", xlabel="Response share",
                 yticks=np.arange(len(labels)), yticklabels=labels, xlim=(0, focal_limit),
                 ylim=(-.55, len(labels)-.45))
        bars.xaxis.set_major_formatter(PercentFormatter(decimals=0))
        bars.invert_yaxis()
        for axis, grid in ((curve, "y"), (bars, "x")):
            axis.spines[["top", "right"]].set_visible(False)
            axis.set_axisbelow(True)
            axis.grid(axis=grid, color="#e1e5ea", lw=.7)
    fig.legend(handles=[Line2D([0], [0], color=color, marker=marker, label=label, lw=2)
                        for color, marker, label in zip(COLORS, MARKERS, LABELS, strict=True)],
               loc="outside lower center", ncol=3, frameon=False)
    with output.open("xb") as stream:
        fig.savefig(stream, dpi=170, format="png")
    plt.close(fig)
    return bind(output)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--review-sha", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(plot(args.review, args.review_sha, args.output))
