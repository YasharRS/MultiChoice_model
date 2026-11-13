"""Plot the verified paired Goal47 TRAIN screen choices and directional errors."""

from argparse import ArgumentParser
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator, PercentFormatter
import numpy as np

from tools.score_goal47_direct_choices import OUT, bind, bound, require


ARMS = ("human", "reference", "candidate")
COLORS = ("#20242b", "#7b8694", "#087d89")
MARKERS = ("o", "s", "D")
LABELS = ("Human", "Protected Wang", "Wang with regional timing")
MODELS = {"3class": "t11", "4class": "W0"}


def plot(references, output):
    reports = [bound(reference) for reference in references]
    require(all(row["schema"] == "goal47_direct_choice_screen_result_v1"
                and row["status"] == "measured_native_screen"
                and row["actual_repeats_per_image"] == 1 and row["held_scoring"] is False
                and row["confirmation_scoring"] is False for row in reports), "Expected original native screen scores")
    tasks = {row["task"]: row for row in reports}
    require(len(tasks) == len(reports) and all(task in MODELS for task in tasks), "Distinct known tasks required")
    output = output.resolve()
    require(output.parent == OUT.resolve() and output.suffix == ".png" and not output.exists(),
            "Use a fresh Goal47 work figure")
    fig, axes = plt.subplots(len(tasks), 2, squeeze=False, figsize=(10.7, 1.8 + 2.8*len(tasks)),
                             layout="constrained", gridspec_kw={"width_ratios": [1.48, 1]})
    fig.suptitle("Direct Wang choices | Regional timing screen\n"
                 "One paired neural repeat per image on source_0 TRAIN", fontsize=14.5, fontweight="semibold")
    for (task, report), (curve, bars) in zip(sorted(tasks.items()), axes, strict=True):
        by_group = report["group_responses"]
        levels = sorted({row["noise"] for row in by_group})
        k = int(task[0])
        require(len(levels) == 5 and len(by_group) == 5*k and len(report["focal"]) == k-2,
                "Original class/noise and focal coverage required")
        for arm, color, marker in zip(ARMS, COLORS, MARKERS, strict=True):
            accuracy = [100*np.mean([row["accuracy"][arm] for row in by_group if row["noise"] == noise])
                        for noise in levels]
            curve.plot([100*noise for noise in levels], accuracy, color=color, marker=marker, lw=2.1)
        curve.axhline(100/k, color="#b4bac3", ls=":", lw=1)
        curve.set(title=f"{k} choices · {MODELS[task]} · {report['image_paths']} images",
                  ylabel="Correct responses", xlabel="Gray-pixel noise (%)", ylim=(0, 103),
                  xticks=[100*noise for noise in levels])
        curve.yaxis.set_major_formatter(PercentFormatter())
        labels = [f"{row['stimulus'].title()} → {row['answer'].title()}" for row in report["focal"]]
        for offset, arm, color in zip((-.25, 0, .25), ARMS, COLORS, strict=True):
            data = [100*row[arm] for row in report["focal"]]
            bars.barh(np.arange(len(labels))+offset, data, color=color, height=.20, zorder=3)
            for y, value in enumerate(data):
                bars.annotate(f"{value:.1f}%", (value, y+offset), xytext=(4, 0), textcoords="offset points",
                              fontsize=9, va="center", ha="left")
        bound_pct = max(row[arm] for row in report["focal"] for arm in ARMS) * 100
        bars.set(title="Focal wrong choices at 92% noise", yticks=np.arange(len(labels)), yticklabels=labels,
                 xlabel="Response share", xlim=(0, max(40, bound_pct + 14)), ylim=(-.54, len(labels)-.46))
        bars.xaxis.set_major_locator(MultipleLocator(10 if bound_pct < 55 else 20))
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
        fig.savefig(stream, dpi=165, format="png")
    plt.close(fig)
    return bind(output)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--score", nargs=2, action="append", required=True, metavar=("PATH", "SHA256"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(plot([dict(path=str(Path(path).resolve()), sha256=digest) for path, digest in args.score], args.output))
