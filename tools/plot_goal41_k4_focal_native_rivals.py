"""Visualize verified W0 sensory drive, native contender activity and reciprocal choices."""

from argparse import ArgumentParser
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tools.protected_kinetic_api import bind, read


REPORT_SHA = "dcecdd20c6563c67ef29857c1512b633a801c7dd38435ec22722bdab6af40341"
DIRECTIONS = (("cup_to_pear", "Cup → Pear", "#245f89", 2, 3),
              ("pear_to_cup", "Pear → Cup", "#b14e2d", 3, 2))
INK = "#202d3a"


def panels(report):
    source = read(report)
    if (bind(report)["sha256"] != REPORT_SHA
            or source["status"] != "verified_W0_focal_native_contenders"
            or source["held_outcomes_read"] or len(source["paths"]) != 560):
        raise ValueError("Use the independently verified W0 focal replay")
    for key, label, color, target, rival in DIRECTIONS:
        rows = [row for row in source["paths"] if row["label"] == target and row["rival"] == rival]
        first = {row["index"]: row for row in rows if row["repeat"] == 0}
        rates = np.array([[row["sensory_full_1000ms"][field] for field in ("mean_rival_hz", "mean_true_hz")]
                          for row in first.values()])
        neural = np.array([row["readiness"]["at_commit_rival_hz"] for row in rows if row["readiness"] is not None])
        summary = source["focal"][key]
        if len(rows) != 280 or len(first) != 28 or len(neural) != 280-summary["timeouts"]-summary["ties"]:
            raise ValueError("Archived repeat counts differ")
        yield label, color, rates, neural, summary


def render(report, output):
    if output.suffix.lower() != ".png" or output.exists():
        raise ValueError("Use a fresh PNG output")
    fig, axes = plt.subplots(1, 3, figsize=(11.7, 4.05))
    fig.subplots_adjust(left=.115, right=.978, top=.73, bottom=.24, wspace=.42)
    for index, (label, color, rates, neural, summary) in enumerate(panels(report)):
        sensory, activity, behavior = axes
        positions = 1 - index + np.linspace(-.11, .11, len(rates))
        for (rival, target), y in zip(rates, positions, strict=True):
            sensory.plot(np.log1p([rival, target]), [y, y], color=color, lw=.7, alpha=.18, zorder=1)
        sensory.scatter(np.log1p(rates[:, 0]), positions, s=16, facecolors="white", edgecolors=color,
                        linewidths=.8, label="Rival" if index == 0 else None, zorder=3)
        sensory.scatter(np.log1p(rates[:, 1]), positions, s=16, color=color,
                        label="Stimulus class" if index == 0 else None, zorder=3)
        ordered = np.sort(neural)
        activity.step(np.r_[0., ordered, 20.], np.r_[0., np.arange(1, len(ordered)+1)/len(ordered), 1.],
                      where="post", color=color, lw=2., label=f"{label} ({len(ordered)})")
        fractions = [
            100*summary["published_human_reciprocal_choices"]/summary["published_human_observations"],
            100*summary["reciprocal_choices"]/summary["paths"],
        ]
        behavior.bar(index-.16, fractions[0], color=color, width=.30)
        behavior.bar(index+.16, fractions[1], width=.30, facecolor="none", edgecolor=color)
        for x, value in zip((index-.16, index+.16), fractions, strict=True):
            behavior.text(x, value+.65, f"{value:.1f}%", ha="center", fontsize=9, color=INK)
    names = [item[1] for item in DIRECTIONS]
    ticks = [0, 1, 5, 20, 100, 250]
    axes[0].set_xticks(np.log1p(ticks), ticks)
    axes[0].set_yticks([1, 0], names)
    axes[0].set_ylim(-.30, 1.30)
    axes[0].set_xlabel("Mean sensory drive (Hz, log1p spacing)")
    axes[0].set_title("Sensory drive per image", loc="left", weight="bold")
    axes[0].legend(loc="center left", fontsize=8, frameon=False)
    axes[1].set(xlim=(0., 20.8), ylim=(0., 1.06), xlabel="Rival rate at decision (Hz)",
                ylabel="Cumulative share of unique decisions")
    axes[1].axvline(20., color="#758291", ls="--", lw=1.2)
    axes[1].text(19.6, .07, "20 Hz threshold", rotation=90, ha="right", va="bottom", color="#566578", fontsize=8)
    axes[1].set_title("Rival population activity", loc="left", weight="bold")
    axes[1].legend(loc="lower center", fontsize=8, frameon=False)
    axes[2].set_xticks([0, 1], names)
    axes[2].set_ylim(0, 22)
    axes[2].set_ylabel("Reciprocal choices (%)")
    axes[2].set_title("Human and native choices", loc="left", weight="bold")
    axes[2].text(.04, .95, "Solid  Human   ·   Outline  W0", transform=axes[2].transAxes, fontsize=8, color=INK)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=INK, labelsize=8.5)
    fig.suptitle("Protected four-choice W0 at 92% noise", x=.115, y=.95, ha="left", fontsize=17, weight="bold", color=INK)
    fig.text(.115, .855, "OwnTRAIN only · 28 images per direction · 280 native paths and 560 human responses per direction",
             fontsize=10, color=INK)
    fig.text(.115, .063, "Input averaged over 1,000 ms. One W0 Cup timeout is included in choice fractions.",
             fontsize=9, color="#536271")
    with output.open("xb") as stream:
        fig.savefig(stream, format="png", dpi=200, facecolor="white")
    plt.close(fig)
    return bind(output)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--report", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    print(render(args.report, args.output))
