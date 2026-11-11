"""Render same-cohort Goal38 curves and response residuals from sealed scores."""

from argparse import ArgumentParser
from datetime import datetime, timezone
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tools.kaggle_parallel_vision import state_lock, write_json
from tools.plot_current_human_fit import CLASSES
from tools.protected_kinetic_api import bind, read, sha
from tools.score_goal38_descriptive_native import (
    GOAL_WORK, SCOPE, checked, endpoints, make_native, make_target, read_rows, require, simple_rows,
)


STYLES = {
    "human": ("Human", "#26364a", "o", "-"),
    "candidate": ("New connector + Wang", "#008080", "s", "-"),
    "protected_R0": ("Protected Wang reference", "#b36729", "^", "--"),
    "simple": ("Simple temporal integrator", "#71588d", "D", ":"),
    "noise_only": ("No-image control", "#727880", "x", "--"),
}
FIELDS = ("Accuracy (%)", "Mean DT (s)", "Mean RT (s)", "Mean confidence (0–100)")
NOISES = (.68, .74, .8, .86, .92)


def series(score, reconstructed):
    arms = score["arms"]
    groups = [(noise, label) for noise in NOISES for label in range(int(score["task"][0]))]
    old_curves = arms["protected_R0"]["curves"]
    require([(row["noise_level"], row["label"]) for row in old_curves] == groups,
            "Require exact class/noise curves in the protected score")

    def values(curve, arm):
        accuracy = curve[f"{arm}_accuracy"]
        return [100 * accuracy if accuracy is not None else None,
                *(curve[arm][endpoint] for endpoint in ("DT", "RT", "C"))]

    data = {"human": np.array([values(row, "human") for row in old_curves], dtype=float)}
    human_times = data["human"][:, 1:].reshape(len(NOISES), -1, 3)
    matrices = {}
    for name, arm in arms.items():
        matrix = np.asarray(arm.get("response_matrix", reconstructed.get(name)), dtype=float)
        require(matrix.shape == (len(groups), int(score["task"][0])+2)
                and np.isfinite(matrix).all() and np.allclose(matrix.sum(axis=1), 1),
                "Require a complete response distribution including ties and timeouts")
        matrices[name] = matrix
        if "curves" in arm:
            require([(row["noise_level"], row["label"]) for row in arm["curves"]] == groups,
                    "Score condition ordering differs across arms")
            data[name] = np.array([values(row, "model") for row in arm["curves"]], dtype=float)
        elif name == "noise_only":
            time_means = np.repeat(np.mean(human_times, axis=1), int(score["task"][0]), axis=0)
            data[name] = np.column_stack((100 * matrix[np.arange(len(groups)), [g[1] for g in groups]], time_means))
        else:
            data[name] = np.column_stack((100 * matrix[np.arange(len(groups)), [g[1] for g in groups]],
                                          np.full((len(groups), 3), np.nan)))
    return data, matrices


def curves_figure(score, names, data):
    fig, axes = plt.subplots(len(names), 4, figsize=(14, 2.5*len(names)), squeeze=False, sharex=True, sharey="col")
    for label, name in enumerate(names):
        for field, ax in enumerate(axes[label]):
            for arm, (legend, color, marker, line) in STYLES.items():
                if arm in data:
                    ax.plot(np.array(NOISES)*100, data[arm][label::len(names), field],
                            color=color, marker=marker, linestyle=line, markersize=4, label=legend)
            if label == 0:
                ax.set_title(FIELDS[field])
            if field == 0:
                ax.set_ylabel(name)
                ax.set_ylim(0, 102)
                ax.axhline(100/len(names), color="#aaa", linestyle=":", lw=1)
            if field == 3:
                ax.set_ylim(0, 102)
            ax.grid(axis="y", alpha=.2)
            ax.set_xticks(np.array(NOISES)*100)
            if label == len(names)-1:
                ax.set_xlabel("Gray-pixel noise (%)")
    fig.suptitle(f"{len(names)}-choice · same-cohort descriptive reconstruction · {score['native_paths_per_arm']} stimuli")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .95), ncols=len(labels), frameon=False)
    fig.text(.5, .015, "One actual paired neural realization per stimulus. Times and confidence use unique decisions.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .04, 1, .89))
    return fig


def response_figure(names, matrices, human):
    fig, axes = plt.subplots(1, len(matrices), figsize=(4.4*len(matrices), 7), squeeze=False, layout="constrained")
    for ax, (arm, matrix) in zip(axes[0], matrices.items()):
        image = ax.imshow(100*(matrix-human), aspect="auto", cmap="RdBu_r", vmin=-100, vmax=100)
        ax.set_title(STYLES[arm][0])
        ax.set_xticks(range(len(names)+2), [*names, "Tie", "Timeout"], rotation=40, ha="right")
        ax.set_yticks(range(len(names)*len(NOISES)), [f"{int(n*100)}%  {c}" for n in NOISES for c in names])
        ax.set_xlabel("Response")
    fig.colorbar(image, ax=axes.ravel(), label="Model minus human (percentage points)", shrink=.9)
    fig.suptitle("Response distribution residuals by stimulus class and noise")
    return fig


def run(score_path, digest, output):
    require(sha(score_path) == digest, "Use the exact score receipt")
    score = read(score_path)
    require(score["schema"] == "goal38_descriptive_native_score_v1" and score["scope"] == SCOPE
            and score["status"] in ("scored_descriptive", "invalid_observer_preserved"),
            "Use a verified all-stimulus score with genuine native paths")
    bank = read(checked(score["bank"]))
    require(bank["status"] == "verified" and bank["readout_eligible"] is True
            and bank["native_data_paths"] == score["native_paths_per_arm"], "Verified full native bank required")
    names = [label.title() for label in CLASSES[score["task"]]]
    registration = read(checked(score["registration"]))
    spec = registration["tasks"][score["task"]]
    candidate = score["arms"]["candidate"]
    missing = [name for name, arm in score["arms"].items() if "response_matrix" not in arm]
    reconstructed = {}
    if missing:
        rows = endpoints(bank["candidate_endpoint"], score["task"], set(range(score["native_paths_per_arm"])))
        for name in missing:
            require(name in ("candidate", "simple") and score["arms"][name]["status"] == "invalid_preserved",
                    "Only an invalid observer may require reconstructing its separate choice metrics")
            reconstructed[name] = make_native(list(rows.values()) if name == "candidate" else simple_rows(spec, rows),
                                               len(names)).matrix
    data, matrices = series(score, reconstructed)
    original = read_rows(checked(registration["trials"]))
    task_rows = [row for row in original if row["task"] == score["task"]]
    require(len(original) == 25200 and len(task_rows) == score["original_observations"], "Original cohort support differs")
    target = make_target(task_rows, len(names), norms=spec["norms"])
    require(target.groups == [(noise, label) for noise in NOISES for label in range(len(names))],
            "Original human condition ordering differs")
    human = target.matrix
    require(human.shape == matrices["protected_R0"].shape and np.isfinite(human).all(), "Missing human response distribution")
    output = output.resolve()
    require(output.is_relative_to(GOAL_WORK) and output.parent.is_dir() and not output.exists(), "Choose a fresh output directory")
    with state_lock(output.with_suffix(".lock")):
        output.mkdir(exist_ok=False)
        receipts = {}
        for name, fig in (("class_noise_curves", curves_figure(score, names, data)),
                          ("response_residuals", response_figure(names, matrices, human))):
            for extension in ("png", "svg"):
                path = output / f"{name}.{extension}"
                fig.savefig(path, dpi=160, facecolor="white")
                receipts[path.name] = bind(path)
            plt.close(fig)
        manifest = output/"figures.json"
        write_json(manifest, dict(schema="goal38_descriptive_native_figures_v1", score=bind(score_path),
            generated_at=datetime.now(timezone.utc).isoformat(), scope=SCOPE, task=score["task"],
            files=receipts, candidate_observer_status=candidate["status"], new_fits=0, new_native_paths=0))
    return bind(manifest)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--score", type=Path, required=True)
    parser.add_argument("--score-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.score, args.score_sha256, args.output)))


if __name__ == "__main__":
    main()
