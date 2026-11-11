"""Render the verified same-cohort SNN to Wang reporting prototype."""

from argparse import ArgumentParser
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from tools.protected_kinetic_api import read, sha


CLASSES = {"3class": ("Cow", "Dog", "Horse"), "4class": ("Car", "Cow", "Cup", "Pear")}


def plot(review, output):
    data = read(review)
    if data["status"] != "verified_descriptive_prototype" or output.exists():
        raise ValueError("Use an independently verified prototype and a fresh figure path")
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.8), sharex=True, sharey=True)
    colors = ("#24364b", "#8b96a4", "#0e7776")
    labels = ("Human", "Original Wang choice", "Fitted report probabilities")
    fig.subplots_adjust(left=.105, bottom=.15, top=.78, right=.97, wspace=.20, hspace=.44)
    for row, (task, names) in enumerate(CLASSES.items()):
        cells = data["results"][task]["cells"]
        for col, name in enumerate(names):
            ax = axes[row, col]
            points = sorted((x for x in cells if x["label"] == col), key=lambda x: x["noise_level"])
            x = [round(100 * p["noise_level"]) for p in points]
            for field, color, marker, linestyle in zip(
                    ("human_accuracy", "original_native_accuracy", "fitted_report_accuracy"),
                    colors, ("o", "s", "D"), ("-", "--", "-"), strict=True):
                ax.plot(x, [100 * p[field] for p in points], color=color, marker=marker, linestyle=linestyle,
                        lw=2.2, markersize=5)
            ax.set_title(name, loc="left", fontsize=12, fontweight="semibold")
            ax.set_ylim(0, 104)
            ax.set_yticks([0, 25, 50, 75, 100])
            ax.set_xticks([68, 74, 80, 86, 92])
            ax.grid(color="#e0e6ed")
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelbottom=True, length=0)
        if row == 0:
            axes[row, 3].set_axis_off()
        axes[row, 0].set_ylabel(f"{len(names)} choices\nAccuracy (%)", fontsize=10)
    handles = [Line2D([0], [0], color=c, marker=m, linestyle=s, lw=2.2, label=l)
               for c, m, s, l in zip(colors, ("o", "s", "D"), ("-", "--", "-"), labels, strict=True)]
    fig.text(.105, .94, "Full-corpus behavioral prototype", fontsize=22, fontweight="bold", color="#192c42")
    fig.text(.105, .893, "25,200 observations from the same 20 participants per task", fontsize=11, color="#4f6274")
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.096, .878), ncol=3, frameon=False)
    fig.supxlabel("Gray-pixel noise (%)", y=.086, fontsize=11)
    fig.text(.105, .037, "In-sample reconstruction. Report probabilities use one archived native Wang path per stimulus.",
             fontsize=10, color="#4f6274")
    fig.savefig(output, dpi=160, metadata={"Description": "Independent review SHA256 " + sha(review)})
    plt.close(fig)
    return output.resolve()


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--review", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    print(plot(a.review, a.output))

