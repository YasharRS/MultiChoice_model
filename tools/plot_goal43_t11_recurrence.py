"""Plot the verified t11 recurrence comparison from sealed ownTRAIN summaries."""

from argparse import ArgumentParser
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tools.audit_goal43_control_limits import archived, OUT
from tools.validate_goal38_reporting_folds import require


SCORE_SHA = "e594b7508139f922faed1f06cbfb4beae29353d9f9a96d16652526659872ba9f"
ARMS = ("original_t11", "fixed_ON", "fixed_OFF", "accumulated_ON", "accumulated_OFF", "no_image")
LABELS = ("t11 reference", "Fixed ON", "Fixed OFF", "Accumulated ON", "Accumulated OFF", "No-image control")
COLORS = ("#253a58", "#168382", "#c25b43", "#168382", "#c25b43", "#a2a9b3")


def plot(output):
    require(output.resolve().parent == OUT.resolve() and output.suffix == ".png" and not output.exists(),
            "Write a fresh Goal43 scientific figure")
    _, report = archived(OUT / "t11_native_recurrence_score_01.json", SCORE_SHA)
    require(report["status"] == "verified_ownTRAIN_mechanism_choice_comparison"
            and report["stimuli"] == 420 and not report["held_outcomes_opened"], "Expected verified paired ownTRAIN score")
    scores = report["scores"]
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.3), gridspec_kw={"width_ratios": [1.12, 1., 1.04]})
    order = np.arange(len(ARMS))
    for index, (key, title, scale) in enumerate((
        ("choice_jsd", "Choice-distribution error", 1.), ("accuracy_mae", "Accuracy error (pp)", 100.),
    )):
        axis = axes[index]
        data = [scale * scores[arm][key] for arm in ARMS]
        axis.barh(order, data, color=COLORS, height=.63)
        axis.axvline(scale * report["original_margins"][key], color="#26303e", lw=1.2, ls="--")
        axis.set_title(title, loc="left", fontsize=11.5, weight="semibold")
        axis.set_yticks(order, LABELS if index == 0 else [""] * len(ARMS))
        axis.set_xlim(0., max(data) * 1.16)
        for row, value in zip(order, data, strict=True):
            axis.text(value + max(data) * .02, row, f"{value:.3f}" if scale == 1. else f"{value:.1f}",
                      va="center", fontsize=8)
        axis.invert_yaxis()
    axis = axes[2]
    human = scores["original_t11"]["focal_cow92_dog"]["human_share"] * 100.
    data = [scores[arm]["focal_cow92_dog"]["model_share"] * 100. for arm in ARMS[:-1]]
    axis.barh(order[:-1], data, color=COLORS[:-1], height=.63)
    axis.axvline(human, color="#26303e", lw=1.2, ls="--")
    axis.set_yticks(order, [""] * len(ARMS))
    axis.set_xlim(0., 34.)
    axis.set_ylim(5.5, -.5)
    axis.set_title("Cow at 92% noise\nDog response (%)", loc="left", fontsize=11.5, weight="semibold")
    for row, value in zip(order[:-1], data, strict=True):
        count = scores[ARMS[row]]["focal_cow92_dog"]["wins"]
        axis.text(value + .65, row, f"{count}/28", va="center", fontsize=8)
    axis.text(human, 5, f"Human {human:.1f}%", fontsize=8, ha="right", va="center",
              bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    for axis in axes:
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.tick_params(axis="y", length=0, labelsize=9)
        axis.tick_params(axis="x", labelsize=9)
        axis.set_axisbelow(True)
        axis.grid(axis="x", color="#e4e7eb", lw=.6)
    fig.suptitle("Three-choice t11 | Matched Wang recurrence comparison", x=.024, ha="left",
                 y=.976, fontsize=16, weight="semibold")
    fig.text(.024, .027, "420 source_0 ownTRAIN stimuli, one paired native repeat. Dashed lines show human–human "
             "error margins (left) and the observed human choice share (right).", fontsize=8.4)
    fig.subplots_adjust(left=.145, right=.985, bottom=.14, top=.76, wspace=.2)
    with output.open("xb") as stream:
        fig.savefig(stream, format="png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    plot(parser.parse_args().output)
