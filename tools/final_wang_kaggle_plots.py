"""Render pooled and class-wise plots from portable cohort and native data."""

from pathlib import Path

import numpy as np
from tools.final_wang_kaggle_objective import checked_target, neural_intervals, score


ENDPOINTS = ("Accuracy (%)", "Mean DT (s)", "Mean confidence (0–100)")
COLORS = {"human": "#202c3e", "reference": "#687989", "candidate": "#008078"}


def _cohort_matrix(target, k):
    _, response, means = checked_target(target)
    matrix = response.reshape(-1, k, k + 2)
    labels = np.arange(k)
    point = np.stack((
        100 * matrix[:, labels, labels],
        means["DT"].reshape(-1, k),
        means["C"].reshape(-1, k),
    ), axis=-1).transpose(1, 0, 2)
    intervals = target["human_intervals"]
    np.testing.assert_allclose(intervals["by_class"]["mean"], point, rtol=0, atol=1e-9)
    np.testing.assert_allclose(intervals["pooled"]["mean"], point.mean(axis=0), rtol=0, atol=1e-9)
    return matrix


def _model_matrix(arm, k):
    return np.asarray([cell["model_response"] for cell in arm["conditions"]]).reshape(-1, k, k + 2)


def _save(figure, output, stem):
    paths = {}
    for extension in ("png", "pdf"):
        path = output / f"{stem}.{extension}"
        figure.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
        paths[extension] = str(path)
    return paths


def _curves(plt, output, curves, repeats, noises, names):
    paths = {}
    positions = 100. * np.asarray(noises)
    for scope, labels in (("pooled", ["Pooled classes"]), ("by_class", names)):
        fig, axes = plt.subplots(len(labels), 3, squeeze=False, sharey="col",
                                 figsize=(11.5, 2.3 * len(labels) + 1.45))
        for label, row in enumerate(axes):
            for metric, ax in enumerate(row):
                for arm, dx in zip(curves, np.linspace(-.22, .22, len(curves)), strict=True):
                    summary = curves[arm][scope]
                    key = (slice(None), metric) if scope == "pooled" else (label, slice(None), metric)
                    color = COLORS[arm]
                    x = positions + dx
                    ax.plot(x, np.asarray(summary["mean"])[key], color=color, marker="o", markersize=4,
                            label=arm.capitalize() + (f" (R{repeats[arm]})" if arm in repeats else ""))
                    if summary.get("lower95") is not None:
                        lo = np.asarray(summary["lower95"], dtype=float)[key]
                        hi = np.asarray(summary["upper95"], dtype=float)[key]
                        ax.vlines(x, lo, hi, color=color, linewidth=1)
                        ax.hlines(lo, x-.32, x+.32, color=color, linewidth=.95)
                        ax.hlines(hi, x-.32, x+.32, color=color, linewidth=.95)
                ax.set(title=f"{labels[label]} · {ENDPOINTS[metric]}", xticks=positions, xlabel="Gray-pixel noise (%)")
                if metric in (0, 2):
                    ax.set_ylim(0, 103)
                else:
                    ax.set_ylim(bottom=0)
                if metric == 0:
                    ax.axhline(100. / len(names), color=".65", linewidth=.9, linestyle=":")
                ax.grid(alpha=.18)
                ax.spines[["top", "right"]].set_visible(False)
        handles, legend = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, legend, loc="upper center", bbox_to_anchor=(.5, .93), ncols=len(legend), frameon=False)
        fig.suptitle(f"{len(names)} choices · Pooled human reconstruction", fontweight="bold")
        fig.text(.02, .005, "95% bars where available. Humans: participants and source images. "
                 "Wang: actual neural repeat blocks. DT and confidence use unique decisions.", size=8)
        fig.tight_layout(rect=(0, .06, 1, .87 if scope == "pooled" else .89))
        stem = "pooled_curves" if scope == "pooled" else "class_noise_curves"
        paths[stem] = _save(fig, output, stem)
        plt.close(fig)
    return paths


def _response(plt, output, matrices, noises, names):
    titles = names + ["Tie", "No decision"]
    fig, axes = plt.subplots(len(matrices), len(noises), figsize=(14, 2.75 * len(matrices)),
                             squeeze=False, layout="constrained")
    for (arm, matrix), row in zip(matrices.items(), axes, strict=True):
        for i, (noise, ax) in enumerate(zip(noises, row, strict=True)):
            values = 100 * matrix[i]
            image = ax.imshow(values, vmin=0, vmax=100, cmap="Blues", aspect="auto")
            for actual, response in np.ndindex(values.shape):
                percent = values[actual, response]
                ax.text(response, actual, f"{percent:.0f}", ha="center", va="center", fontsize=7,
                        color="white" if percent > 50 else "#172838")
            ax.set(title=f"{arm.capitalize()} · {noise:.0%}", xticks=range(len(titles)), xticklabels=titles,
                   yticks=range(len(names)) if i == 0 else (), yticklabels=names if i == 0 else ())
            ax.tick_params(axis="x", labelrotation=46, labelsize=8)
    fig.colorbar(image, ax=axes.ravel(), shrink=.82, label="Response frequency (%)")
    fig.suptitle("Responses by stimulus class and noise", fontweight="bold")
    result = _save(fig, output, "response_matrix")
    plt.close(fig)
    return result


def _trace(plt, output, history, reference_J):
    if isinstance(history, dict):
        history = [row["score"] for wave in history.get("R1_waves", history.get("waves", ()))
                   for row in wave["records"]]
    values = np.array([np.nan if item.get("J") is None else float(item["J"]) for item in history or ()])
    fig, ax = plt.subplots(figsize=(8.25, 4.1))
    positions = np.arange(1, len(values) + 1)
    finite = np.isfinite(values)
    if np.any(finite):
        best = np.minimum.accumulate(np.where(finite, values, np.inf))
        ax.plot(positions, values, color=COLORS["candidate"], marker="o", linewidth=1, label="Measured cost")
        ax.step(positions, np.where(np.isfinite(best), best, np.nan), where="post", color="#203344", linestyle="--",
                label="Lowest measured cost")
    else:
        ax.text(.5, .5, "No valid R1 costs recorded", transform=ax.transAxes, ha="center", va="center")
    if reference_J is not None:
        ax.axhline(reference_J, color=COLORS["reference"], linestyle=":", label="Reference R1 cost")
    if len(values):
        ax.set_xlim(.6, max(1.4, len(values) + .4))
    invalid = np.count_nonzero(~finite)
    if invalid:
        ax.text(.99, .97, f"{invalid} evaluation{'s' if invalid != 1 else ''} without a valid score",
                transform=ax.transAxes, ha="right", va="top", fontsize=8, color=".3")
    ax.set(title="Native Wang optimization · R1 search", xlabel="Recorded evaluation", ylabel="Behavioral cost J")
    ax.grid(alpha=.2)
    ax.spines[["top", "right"]].set_visible(False)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(frameon=False)
    result = _save(fig, output, "optimization_trace")
    plt.close(fig)
    return result


def _omissions(plt, output, curves, target, noises):
    fig, ax = plt.subplots(figsize=(8.25, 4.1))
    x = 100. * np.asarray(noises)
    for arm, color in ((arm, COLORS[arm]) for arm in curves if arm != "human"):
        values = curves[arm]["omissions"]
        means = np.asarray(values["mean"])
        for i, (label, style) in enumerate((("ties", ":"), ("no decision", "-"))):
            ax.plot(x, means[:, i], color=color, marker="o", linestyle=style, label=f"{arm.capitalize()} · {label}")
            if values.get("lower95") is not None:
                lo, hi = (np.asarray(values[key])[:, i] for key in ("lower95", "upper95"))
                ax.fill_between(x, lo, hi, color=color, alpha=.10)
    cells = target["cells"]
    n = target["observations"] / len(cells)
    valid = np.asarray([cell["valid_observations"]["choice"] for cell in cells]).reshape(len(noises), -1)
    ax.plot(x, 100. * (1. - valid.mean(axis=1) / n), color=COLORS["human"], marker="o", linestyle="--",
            label="Human · missing or invalid")
    ax.set(title="Unresolved choices", xticks=x, xlabel="Gray-pixel noise (%)", ylabel="Trials (%)")
    ax.set_ylim(bottom=0)
    ax.grid(alpha=.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    result = _save(fig, output, "missing_choices")
    plt.close(fig)
    return result


def write_figures(target, native_rows, history, output):
    """Write figure pairs for a locked or best available native result."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    names = [name.capitalize() for name in target["classes"]]
    k = len(names)
    noises = target["noise_levels"]
    curves = {"human": target["human_intervals"], "reference": target["reference_neural_intervals_R10"]}
    reference = target["reference_arms"]
    matrices = {"human": _cohort_matrix(target, k), "reference": _model_matrix(reference["10"], k)}
    repeats = {"reference": 10}
    if native_rows is not None:
        rows = list(native_rows.values()) if isinstance(native_rows, dict) else list(native_rows)
        repeats["candidate"] = len({row["repeat"] for row in rows})
        evaluation = score(target, rows, repeats["candidate"])
        curves["candidate"] = neural_intervals(target, rows, repeats["candidate"])
        matrices["candidate"] = _model_matrix(evaluation["arms"]["candidate"], k)
    paths = _curves(plt, output, curves, repeats, noises, names)
    paths["response_matrix"] = _response(plt, output, matrices, noises, names)
    paths["missing_choices"] = _omissions(plt, output, curves, target, noises)
    paths["optimization_trace"] = _trace(plt, output, history, reference["1"]["objective"]["J"])
    return paths
