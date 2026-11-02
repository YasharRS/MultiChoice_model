"""Plot reviewed connected-model results; no fitting or neural simulation."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def arm(report, task):
    source = report["tasks"][task]["source"]
    return source.get("arms", source.get("selected", source))["parametric"]


def joint(result):
    r = result["ratios_to_train_bootstrap"]["weighted"]
    return (r["choice_jsd"] + (r["DT_mean_mae_s"] + r["RT_mean_mae_s"]) / 2 + r["C_mean_mae"]) / 3


def points(result, side, endpoint):
    rows = result["oof"]["curves"]
    noises = sorted({r["noise_level"] for r in rows})
    values = []
    for noise in noises:
        subset = [r for r in rows if r["noise_level"] == noise]
        values_i = [r[side + "_accuracy"] if endpoint == "accuracy" else r[side][endpoint] for r in subset]
        weights = [r["validation_rows"] if side == "human" or endpoint == "accuracy" else r["model_mean_coverage"][endpoint] for r in subset]
        if not all(v is not None and np.isfinite(v) for v in values_i):
            raise ValueError("Missing or nonfinite endpoint; do not impute")
        values.append(float(np.average(values_i, weights=weights)))
    return np.array(noises) * 100, np.array(values)


def export(root, output):
    if output.exists():
        raise FileExistsError("Preserve previous snapshots")
    folders = ["current_full_comparison_01", "current_reference_R10_comparison_01", "shared_variability_adaptive_comparison_01", "input_compression_comparison_01", "lower_readout_comparison_01"]
    reports = {folder: read(root / folder / "comparison.json") for folder in folders}
    selections = {}
    ranking = []
    for task in ("3class", "4class"):
        for folder, report in reports.items():
            result = arm(report, task)
            if not result["all_required_folds_valid"] or not result["all_observed_groups_predicted"]:
                raise ValueError("Only complete primary source-validation results may be displayed")
            reference = arm(reports[folders[1]], task)
            if report["tasks"][task]["human_rows"] != reports[folders[1]]["tasks"][task]["human_rows"]:
                raise ValueError("Different human coverage")
            for key in ("accuracy", "DT", "RT", "C"):
                if not np.allclose(points(result, "human", key)[1], points(reference, "human", key)[1], rtol=0, atol=1e-12):
                    raise ValueError("Different held-out human targets")
            for f, ref in zip(result["folds"], reference["folds"]):
                if f["fold"] != ref["fold"] or f["validation_rows"] != ref["validation_rows"]:
                    raise ValueError("Different source-validation folds")
            if not np.isfinite(list(result["ratios_to_train_bootstrap"]["weighted"].values())).all():
                raise ValueError("Invalid score")
            for f, ref in zip(result["folds"], reference["folds"]):
                for key in ("choice_jsd", "accuracy_mae", "DT_mean_mae_s", "RT_mean_mae_s", "C_mean_mae"):
                    own_margin = f["metrics"][key] / f["ratios"][key]
                    ref_margin = ref["metrics"][key] / ref["ratios"][key]
                    if not np.isclose(own_margin, ref_margin, rtol=1e-10, atol=1e-12):
                        raise ValueError("Different TRAIN human-human normalization; do not rank")
            ranking.append(dict(task=task, family=folder, normalized_joint_score=joint(result)))
        selections[task] = min((r for r in ranking if r["task"] == task), key=lambda r: r["normalized_joint_score"])["family"]
    expected = {"3class": folders[2], "4class": folders[1]}
    if selections != expected:
        raise ValueError("Review the display policy: the expected numerical ranking changed")
    output.mkdir(parents=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold", "svg.fonttype": "none"})
    colors = dict(human="#182e3c", model="#087f8c", fixed="#a2abb4")
    keys = ("accuracy", "DT", "RT", "C")
    titles = ("Choice accuracy", "Mean decisionTimes", "Mean reactionTimes", "Mean confidence")
    labels = ("Correct responses (%)", "Reported time (s)", "Reported time (s)", "Confidence (0–100)")
    limits = {"accuracy": (0, 100)}
    for key in keys[1:]:
        values = []
        for task in selections:
            for result in (arm(reports[selections[task]], task), arm(reports[folders[1]], task)):
                for side in ("human", "model"):
                    values.extend(points(result, side, key)[1])
        lo, hi = min(values), max(values)
        step = .05 if key == "DT" else .1 if key == "RT" else 5
        padding = max((hi - lo) * .12, step * .4)
        limits[key] = (max(0, np.floor((lo - padding) / step) * step), min(100, np.ceil((hi + padding) / step) * step) if key == "C" else np.ceil((hi + padding) / step) * step)
    fig, axes = plt.subplots(2, 4, figsize=(15.6, 7.5))
    fig.subplots_adjust(left=.07, right=.985, bottom=.23, top=.80, wspace=.32, hspace=.60)
    curve_rows = []
    metrics = {}
    for row, task in enumerate(selections):
        result = arm(reports[selections[task]], task)
        fixed = arm(reports[folders[1]], task)
        for col, key in enumerate(keys):
            ax = axes[row, col]
            scale = 100 if key == "accuracy" else 1
            x, human = points(result, "human", key)
            _, model = points(result, "model", key)
            ax.plot(x, human * scale, "o-", color=colors["human"], lw=2.1, ms=5)
            if task == "3class":
                ax.plot(x, points(fixed, "model", key)[1] * scale, "^--", color=colors["fixed"], lw=1.3, ms=4)
            ax.plot(x, model * scale, "s-", color=colors["model"], lw=1.8, ms=5)
            ax.set(title=titles[col], xlabel="Gray-pixel noise (%)", ylabel=labels[col], xticks=x, ylim=limits[key])
            ax.grid(alpha=.16)
            if key == "accuracy":
                ax.axhline(100 / int(task[0]), color="#9aa5ad", ls=":", lw=1)
            for n, h, m in zip(x, human, model):
                curve_rows.append(dict(task=task, noise_percent=n, endpoint=key, human=h * scale, model=m * scale))
        axes[row, 0].text(-.27, .5, f"{task[0]} CHOICES", rotation=90, transform=axes[row, 0].transAxes, ha="center", va="center", weight="bold", color=colors["model"], fontsize=12)
        metrics[task] = dict(family=selections[task], metrics=result["metrics"]["weighted"], acceptance=result["separate_acceptance"], normalized_joint_score=joint(result), human_accuracy=float(np.trace(np.array(result["oof"]["human_confusion"])[:, :int(task[0])]) / int(task[0])), model_accuracy=float(np.trace(np.array(result["oof"]["model_confusion"])[:, :int(task[0])]) / int(task[0])))
    fig.suptitle("Best current connected-model results | human vs full SNN → Wang", fontsize=17, x=.50, y=.975)
    fig.text(.50, .925, "20 participants per task · all 540 / 720 noisy stimuli · five source-held-out folds", ha="center", fontsize=11)
    handles = [Line2D([], [], color=colors["human"], marker="o", label="Human mean"), Line2D([], [], color=colors["model"], marker="s", label="Lowest reviewed joint error"), Line2D([], [], color=colors["fixed"], ls="--", marker="^", label="Fixed model, 10 neural repeats (K3 comparison)")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.52, .90), ncol=3, frameon=False, fontsize=10)
    notes = ["K3: provisional input-variability pipeline; settings differ by fold; one actual neural trajectory per stimulus.", "K4: fixed connected model with ten native neural repeats per stimulus. Full 2,000-neuron Wang circuits in both tasks.", "DT / RT / confidence use a TRAIN-fitted empirical report mapping, conditional on unique decisions; omissions remain choice errors.", "Point means shown; uncertainty not displayed here. Focused time/confidence axes share ranges across tasks; no plotted means are clipped.", "Adaptive internal development, not independent final validation. Neither task meets joint human-fit acceptance."]
    for i, note in enumerate(notes):
        fig.text(.07, .115 - i * .024, note, fontsize=8.8, color="#495967")
    for ext in ("png", "svg"):
        fig.savefig(output / ("best_current_human_fit." + ext), dpi=180, facecolor="white")
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 8.3))
    fig.subplots_adjust(left=.095, right=.86, top=.86, bottom=.25, hspace=.70, wspace=.35)
    for row, task in enumerate(selections):
        result = arm(reports[selections[task]], task)
        k = int(task[0]); names = reports[selections[task]]["tasks"][task]["classes"] + ["Tie", "No choice"]
        for col, side in enumerate(("human", "model")):
            ax = axes[row, col]; matrix = np.array(result["oof"][side + "_confusion"]) * 100
            if not np.allclose(matrix.sum(1), 100, atol=1e-8):
                raise ValueError("Confusion rows must include all missing choices")
            im = ax.imshow(matrix, vmin=0, vmax=100, cmap="Blues", aspect="auto")
            for y in range(k):
                for x in range(k + 2):
                    ax.text(x, y, f"{matrix[y, x]:.1f}", ha="center", va="center", color="white" if matrix[y, x] > 55 else "#182e3c", fontsize=10)
            ax.set(title=f"{k} choices · {'Human' if side == 'human' else 'Connected model'}", xticks=range(k + 2), xticklabels=names, yticks=range(k), yticklabels=names[:k], xlabel="Response", ylabel="True class")
            ax.tick_params(axis="x", rotation=30)
    cax = fig.add_axes([.89, .25, .02, .49]); fig.colorbar(im, cax=cax, label="Row percentage (%)")
    fig.suptitle("Response patterns | same held-out-source predictions", fontsize=16, y=.965)
    fig.text(.095, .075, "K3: provisional one-repeat input-variability pipeline. K4: fixed model with ten neural repeats.", fontsize=9)
    fig.text(.095, .04, "Ties and missing decisions are retained. Human / neural sample sizes differ; internal validation only.", fontsize=9)
    for ext in ("png", "svg"):
        fig.savefig(output / ("best_current_confusion." + ext), dpi=180, facecolor="white")
    plt.close(fig)
    with (output / "curves.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(curve_rows[0])); writer.writeheader(); writer.writerows(curve_rows)
    (output / "export_source.py").write_bytes(Path(__file__).read_bytes())
    manifest = dict(schema="best_current_connected_fit_display_v1", status="exported", selected=metrics, ranking=ranking, selection_scope="Lowest existing source-CV normalized joint error among the five listed comparable reviewed current-protocol pipelines; retrospective display ranking, no new parameter selection or fitting.", inputs={n: dict(path=str(root / n / "comparison.json"), sha256=digest(root / n / "comparison.json")) for n in folders}, new_fits=0, new_neural_simulations=0, analytic_choice_diagnostics_excluded=True, uncertainty_not_displayed=True, independent_final_test=False, human_fit_accepted=False, goal_complete=False, files={p.name: dict(bytes=p.stat().st_size, sha256=digest(p)) for p in output.iterdir()})
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(export(args.root.resolve(), args.output.resolve())["selected"], ensure_ascii=False))
