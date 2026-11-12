"""Plot verified t11 focal choices and causal Dog-pool availability."""

from argparse import ArgumentParser
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tools.protected_kinetic_api import bind, read


SCORE_SHA = "04ed937c643603f001c7fc31b118447304bc3fcd9bcd67dc3746ea5ac0c8e4c7"
CONTENDER_SHA = "665161f60679187f5cdc161993fe8fc3bbddb2211fe567f1df4e87078d97573e"
COLORS = ("#303c4b", "#a3adba", "#216f86", "#b5572f")
INK = "#202d3a"
AVAILABILITY = (
    ("dog_selected", "Dog selected"),
    ("dog_precommit_support_observed", "Earlier support"),
    ("dog_same_time_support_observed", "Support at decision"),
)


def render(score_path, contender_path, output):
    if output.suffix.lower() != ".png" or output.exists():
        raise ValueError("Use a fresh PNG output")
    score, contender = read(score_path), read(contender_path)
    if (bind(score_path)["sha256"] != SCORE_SHA or bind(contender_path)["sha256"] != CONTENDER_SHA
            or score["status"] != "verified_focal_ownTRAIN_diagnostic"
            or contender["status"] != "exact_focal_contender_diagnostic_complete"
            or score["verified_bank"] != contender["bank"] or score["held_outcomes_read"]
            or contender["held_outcomes_opened"] or score["focal_images"] != 10):
        raise ValueError("Use the exact verified focal ownTRAIN replay")
    summary = score["summaries"]
    cohorts = (
        ("Human (200)", summary["fresh_R7"]["human_shares"]),
        ("Archive (30)", summary["archived_R3"]["response_shares"]),
        ("Fresh (70)", summary["fresh_R7"]["response_shares"]),
        ("Combined (100)", summary["combined_focal_R10"]["response_shares"]),
    )
    x = np.arange(3)
    fig, axes = plt.subplots(1, 2, figsize=(10.7, 4.5))
    fig.subplots_adjust(left=.085, right=.98, top=.69, bottom=.24, wspace=.31)
    for i, ((name, shares), color) in enumerate(zip(cohorts, COLORS, strict=True)):
        axes[0].bar(x + (i-1.5)*.19, 100*np.asarray(shares[:3]), width=.17, label=name, color=color)
    axes[0].set_xticks(x, ("Cow", "Dog", "Horse"))
    axes[0].set_title("Choice fractions", loc="left", weight="bold")
    axes[0].set_ylabel("All focal paths or responses (%)")
    axes[0].set_ylim(0, 80)
    axes[0].legend(loc="upper left", frameon=False, ncol=2, fontsize=8)
    crossed = contender["observed_source_and_seed_sensitivity"]["crossed"]
    for shift, key, color, name in ((-.17, "archived_R3", COLORS[1], "Archive"),
                                     (.17, "fresh_R7", COLORS[2], "Fresh")):
        estimates = 100*np.array([crossed[key][measure]["estimate"] for measure, _ in AVAILABILITY])
        axes[1].bar(x+shift, estimates, width=.29, color=color, label=name, zorder=2)
        if key == "fresh_R7":
            limits = 100*np.array([crossed[key][measure]["limits"] for measure, _ in AVAILABILITY]).T
            uncertainty = np.stack((estimates-limits[0], limits[1]-estimates))
            axes[1].errorbar(x+shift, estimates, yerr=uncertainty, fmt="none",
                             ecolor=INK, capsize=3, lw=.95, zorder=4)
    axes[1].set_xticks(x, [name for _, name in AVAILABILITY], fontsize=8.5)
    axes[1].set_ylim(0, 95)
    axes[1].set_title("Dog population support", loc="left", weight="bold")
    axes[1].set_ylabel("All focal native paths (%)")
    axes[1].legend(loc="upper left", frameon=False, fontsize=8)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=INK, labelsize=8.5)
        ax.grid(axis="y", color="#e3e8ee", zorder=0)
        ax.set_axisbelow(True)
    fig.suptitle("Protected three-choice t11 · Cow images at 92% noise", x=.085, y=.946,
                 ha="left", fontsize=16, weight="bold", color=INK)
    fig.text(.085, .844, "OwnTRAIN · ten images · seven fresh physical seeds",
             fontsize=10, color=INK)
    fig.text(.085, .104, "Fresh whiskers are 95% percentile sensitivities from resampling images and whole seed blocks.",
             fontsize=8.8, color="#536271")
    fig.text(.085, .058, "Every displayed native path committed uniquely. Technical replay is excluded.",
             fontsize=8.8, color="#536271")
    with output.open("xb") as stream:
        fig.savefig(stream, format="png", dpi=200, facecolor="white")
    plt.close(fig)
    return bind(output)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("score", "contender", "output"):
        cli.add_argument("--"+name, type=Path, required=True)
    args = cli.parse_args()
    print(render(args.score, args.contender, args.output))
