"""Render the exact protected K3 ownTRAIN choice-error decomposition."""

from argparse import ArgumentParser
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tools.protected_kinetic_api import bind, read


COMPONENTS = (
    ("correct_vs_noncorrect_jsd", "Correct-response frequency", "#3569a3"),
    ("wrong_identity_jsd", "Which wrong option", "#db8540"),
    ("omission_composition_jsd", "Ties and timeouts", "#7b648b"),
)


def render(report, output):
    source = read(report)
    if (source["schema"] != "goal40_k3_exact_choice_jsd_chain_v1"
            or source["status"] != "ownTRAIN_decomposition_complete"
            or source["held_outcomes_read"] or source["overall"]["images"] != 420
            or output.exists()):
        raise ValueError("Use the verified original K3 TRAIN decomposition and a fresh output")
    rows = source["overall"]["cells"]
    fig, axes = plt.subplots(1, 3, figsize=(10.7, 4.05), sharey=True)
    for label, ax in enumerate(axes):
        cells = sorted((row for row in rows if row["label"] == label), key=lambda row: row["noise"])
        if len(cells) != 5:
            raise ValueError("Five original noise levels required per class")
        positions = np.arange(len(cells))
        bottom = np.zeros(len(cells))
        for key, name, color in COMPONENTS:
            values = np.asarray([row[key] for row in cells])
            ax.bar(positions, values, bottom=bottom, width=.7, color=color, label=name, zorder=3)
            bottom += values
        np.testing.assert_allclose(bottom, [row["total_jsd"] for row in cells], rtol=0., atol=1e-12)
        ax.set_xticks(positions, [f'{100*row["noise"]:.0f}' for row in cells])
        ax.set_title(cells[0]["class_name"].capitalize())
        ax.set_xlabel("Gray-pixel noise (%)")
        ax.set_ylim(bottom=0.)
        ax.grid(axis="y", color="#e5e7eb", zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Choice Jensen–Shannon divergence")
    fig.suptitle("Where the protected three-choice model differs from humans", fontsize=15)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .89), ncol=3, frameon=False)
    fig.text(.5, .055, "TRAIN only · 420 stimuli · 8,400 human responses · one native repeat per stimulus",
             ha="center", fontsize=9, color="#475569")
    fig.subplots_adjust(top=.73, bottom=.22, wspace=.22)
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

