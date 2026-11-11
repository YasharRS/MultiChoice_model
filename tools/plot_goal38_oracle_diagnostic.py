"""Plot paired Goal38 input diagnostics from the exact saved score."""

from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import rel_entr

from tools.kaggle_parallel_vision import state_lock, write_json
from tools.plot_current_human_fit import CLASSES
from tools.protected_kinetic_api import bind, read
from tools.score_goal38_descriptive_native import checked, endpoints, new_path, require


def condition_errors(arm, groups, k):
    human = np.asarray(arm["human_response_matrix"])
    model = np.asarray(arm["response_matrix"])
    require(human.shape == model.shape == (len(groups), k + 2)
            and np.allclose(human.sum(axis=1), 1) and np.allclose(model.sum(axis=1), 1),
            "Expected complete condition response distributions")
    curves = arm["curves"]
    require([(row["noise_level"], row["label"]) for row in curves] == groups,
            "Condition order differs from the registered score")
    mid = (human + model) / 2
    jsd = (.5 * (rel_entr(human, mid) + rel_entr(model, mid))).sum(axis=1) / np.log(2)
    confidence = np.array([abs(row["model"]["C"] - row["human"]["C"]) for row in curves])
    require(np.isfinite(jsd).all() and np.isfinite(confidence).all()
            and np.isclose(jsd.mean(), arm["metrics"]["choice_jsd"])
            and np.isclose(confidence.mean(), arm["metrics"]["C_mean_mae"]),
            "Per-cell errors must reproduce the archived metrics")
    return human, jsd, confidence


def render(score_ref, output):
    score_path = checked(score_ref)
    score = read(score_path)
    bank = read(checked(score["bank"]))
    task = bank["task"]
    count = {"3class": 60, "4class": 80}[task]
    label = "K" + task[0]
    k = len(CLASSES[task])
    require(score["schema"] == f"goal38_{label}_image_oracle_descriptive_score_v1"
            and score["status"] == "scored_diagnostic" and score["original_stimuli"] == count
            and score["original_observations"] == 20 * count and score["native_repeats_per_image"] == 1
            and score["held_generalization_established"] is False
            and bank["status"] == "verified" and bank["native_data_paths"] == count,
            "Require the paired descriptive diagnostic and its exact native bank")
    noises = (.68, .74, .80, .86, .92)
    groups = [(noise, c) for noise in noises for c in range(k)]
    reference, candidate = (condition_errors(score[arm], groups, k)
                            for arm in ("protected_R0", "candidate"))
    require(np.array_equal(reference[0], candidate[0]), "Human comparator differs across arms")
    deltas = [(candidate[i] - reference[i]).reshape(len(noises), k).T for i in (1, 2)]

    with checked(bank["protected_endpoint"]).open(encoding="utf8") as stream:
        ids = {json.loads(line)["index"] for line in stream}
    before, after = (endpoints(bank[key], task, ids) for key in ("protected_endpoint", "candidate_endpoint"))
    require(len(ids) == count and all(after[i]["paired_baseline_native_path"] == before[i]["physical_native_path"]
                                    for i in ids), "Exact native pairing differs")
    unique = [i for i in sorted(ids) if before[i]["choice"] >= 0 and after[i]["choice"] >= 0]
    gaps = np.array([(before[i]["gap_hz"], after[i]["gap_hz"]) for i in unique], dtype=float)
    changed = np.array([before[i]["choice"] != after[i]["choice"] for i in unique], dtype=bool)
    require(len(unique) > 0 and np.isfinite(gaps).all(), "Require jointly unique decisions with finite gaps")

    fig, axes = plt.subplots(1, 3, figsize=(12.7, 4.15), layout="constrained")
    for ax, data, title, digits in zip(
            axes[:2], deltas, ("Choice-distribution error Δ (JSD)", "Confidence error Δ (0–100)"), (2, 1)):
        vmax = max(float(np.abs(data).max()), 1e-9)
        image = ax.imshow(data, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
        ax.set(xticks=range(len(noises)), xticklabels=[f"{n:.0%}" for n in noises],
               yticks=range(k), yticklabels=[name.title() for name in CLASSES[task]],
               xlabel="Gray-pixel noise", title=title)
        for c, n in np.ndindex(data.shape):
            ax.text(n, c, f"{data[c, n]:+.{digits}f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(data[c, n]) > .58 * vmax else "#223142")
        fig.colorbar(image, ax=ax, shrink=.78)
    ax = axes[2]
    extent = max(float(gaps.max()), 1.0) * 1.04
    ax.plot((0, extent), (0, extent), color="#a2a9b1", linestyle="--", linewidth=1)
    for mask, name, color in ((~changed, "Same choice", "#116a89"), (changed, "Changed choice", "#bd5925")):
        ax.scatter(*gaps[mask].T, s=22, alpha=.82, label=f"{name} ({int(mask.sum())})", color=color)
    ax.set(xlabel="Reference gap (Hz)", ylabel="Modified-input gap (Hz)",
           xlim=(0, extent), ylim=(0, extent), title="Winner–runner-up gap")
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    fig.suptitle(f"{k}-choice input diagnostic · {count} paired stimuli · one native repeat per image", fontsize=14)
    fig.supxlabel("Errors are modified input minus paired reference. Blue is closer to human. Same cohort informed the intervention.",
                  fontsize=9)

    output = new_path(output)
    with state_lock(output):
        output.mkdir(exist_ok=False)
        path = output / "choice_confidence_gap.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        result = dict(schema="goal38_oracle_diagnostic_figure_v1", score=score_ref, bank=score["bank"],
                      figure=bind(path), source=bind(__file__), jointly_unique=len(unique),
                      changed_choices_in_scatter=int(changed.sum()), native_repeats_per_image=1,
                      descriptive_only=True, new_native_paths=0, new_fits=0)
        write_json(output / "figure.json", result)
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--score", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(render(dict(path=str(args.score.resolve()), sha256=args.sha256), args.output)))
