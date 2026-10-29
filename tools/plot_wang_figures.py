"""Publication-quality explanations of saved full-spiking Wang pilot dynamics.

This module reads verified saved trials. It never runs Brian, invents input spike
times, changes the diagnostic readout, or computes decisions from an average.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

if __package__:
    from .wang_visual_data import COLORS, PilotData, contrast_basis, decision_tick, sensory_inputs
else:
    from wang_visual_data import COLORS, PilotData, contrast_basis, decision_tick, sensory_inputs


CONDITIONS = ("equal", "favored_1_c0p128", "favored_1_c0p256")
TITLES = ("Equal evidence", "Weak evidence · c = 0.128", "Stronger evidence · c = 0.256")
INK, MUTED, RULE, NO_CHOICE = "#172033", "#526176", "#cbd5e1", "#94a3b8"


def _style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.labelcolor": INK, "text.color": INK, "axes.edgecolor": RULE,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.titleweight": "semibold",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": .23, "grid.color": RULE,
        "legend.frameon": False, "savefig.facecolor": "white",
        "svg.fonttype": "none", "figure.facecolor": "white",
    })


def _save(fig, output, name, title, k, **metadata):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    paths = {suffix: output / (name + "." + suffix) for suffix in ("png", "svg")}
    for suffix, path in paths.items():
        fig.savefig(path, dpi=220, bbox_inches="tight", format=suffix)
    plt.close(fig)
    return dict(name=name, title=title, n_choices=k,
                **{suffix: str(path) for suffix, path in paths.items()},
                sha256={suffix: hashlib.sha256(path.read_bytes()).hexdigest() for suffix, path in paths.items()},
                **metadata)


def _rates(case):
    values = np.asarray(case["rates_hz"], dtype=float)
    times = np.asarray(case["time_ms"], dtype=float)
    if values.ndim != 3 or values.shape[-1] != len(times):
        raise ValueError("Expected saved rates [replica, pool, time] aligned with physical times")
    return times, values


def _every_ms(times, interval=2.0):
    return slice(None, None, max(1, round(interval / float(np.median(np.diff(times))))))


def _epoch(ax):
    ax.axvspan(50, 2000, color="#e2e8f0", alpha=.38, zorder=-5)
    for event in (50, 2000):
        ax.axvline(event, color="#64748b", linestyle=":", linewidth=.8)
    ax.set_xlim(0, 3000)
    ax.xaxis.set_major_locator(MaxNLocator(7))
    ax.set_axisbelow(True)


def _pool_legend(k, **kwargs):
    return [Line2D([0], [0], color=COLORS[i], linewidth=2, label=f"Pool {i+1}") for i in range(k)]


def _choice_label(readout, replica):
    choice = int(np.asarray(readout["choice"])[replica])
    if choice >= 0:
        cross = float(np.asarray(readout["crossing_time_ms"])[replica])
        return f"chose Pool {choice+1} · latency {cross-50:.1f} ms"
    if bool(np.asarray(readout["tie"])[replica]):
        return "tie at first crossing"
    return "no decision by 3,000 ms"


def _decision(ax, case, replica, *, annotate=True):
    times, rates = _rates(case)
    readout = case["readout"]
    choice = int(np.asarray(readout["choice"])[replica])
    if choice >= 0:
        cross = float(np.asarray(readout["crossing_time_ms"])[replica])
        tick = decision_tick(case, replica)
        ax.axvline(cross, color=COLORS[choice], linestyle="--", linewidth=1, alpha=.75)
        ax.plot(cross, rates[replica, choice, tick], marker="*", color=COLORS[choice],
                markeredgecolor="white", markeredgewidth=.8, markersize=13, zorder=10)
    if annotate:
        ax.text(.02, .96, _choice_label(readout, replica), transform=ax.transAxes,
                va="top", fontsize=9, color=INK,
                bbox=dict(facecolor="white", edgecolor="none", alpha=.85, pad=3))


def _plot_input(ax, case, *, legend=False):
    times, _ = _rates(case)
    k = int(case["n_choices"])
    designed = np.asarray(sensory_inputs(case, times))
    if designed.shape != (k, len(times)):
        raise ValueError("Sensory input helper must return [pool, time]")
    for pool in range(k):
        ax.plot(times, designed[pool], color=COLORS[pool], linewidth=1.7,
                linestyle=("-" if pool == 0 else (0, (5+pool, 2))))
    _epoch(ax)
    ax.set_ylim(-1, 56)
    ax.set_ylabel("Additional sensory input\n(mean Hz per driven neuron)")
    if legend:
        ax.legend(handles=_pool_legend(k), loc="lower center", ncol=k, fontsize=8)


def _plot_trial(ax, case, replica, ymax):
    times, rates = _rates(case)
    selection = _every_ms(times)
    for pool in range(int(case["n_choices"])):
        ax.plot(times[selection], rates[replica, pool, selection], color=COLORS[pool], linewidth=1.5)
    _epoch(ax)
    ax.axhline(25, color=INK, linestyle="--", linewidth=.9)
    ax.set_ylim(-1, ymax)
    ax.set_ylabel("Causal output rate (Hz)\n50 ms trailing window")
    _decision(ax, case, replica)


def _overview(pilot, output, k):
    cases = [pilot.load_case(k, condition) for condition in CONDITIONS]
    ymax = max(45., np.ceil(max(_rates(case)[1].max() for case in cases)/10)*10)
    fig, axes = plt.subplots(3, 3, figsize=(15.5, 10.8), sharex=True,
                             gridspec_kw=dict(height_ratios=(.8, 1, 1)))
    for column, (case, title) in enumerate(zip(cases, TITLES)):
        axes[0, column].set_title(title, fontsize=12, pad=12)
        _plot_input(axes[0, column], case, legend=column == 0)
        _plot_trial(axes[1, column], case, 0, ymax)
        times, rates = _rates(case)
        step = _every_ms(times)
        mean, lower, upper = rates.mean(axis=0), *np.quantile(rates, [.1, .9], axis=0)
        for pool in range(k):
            axes[2, column].plot(times[step], mean[pool, step], color=COLORS[pool], linewidth=1.8)
            axes[2, column].fill_between(times[step], lower[pool, step], upper[pool, step],
                                         color=COLORS[pool], alpha=.13, linewidth=0)
        _epoch(axes[2, column])
        axes[2, column].set_ylim(-1, ymax)
        axes[2, column].axhline(25, color=INK, linestyle="--", linewidth=.9)
        axes[2, column].set_ylabel("Mean output of 20 replicas (Hz)\nshade = 10–90% across replicas")
        axes[2, column].set_xlabel("Simulation time (ms)")
        if column:
            axes[0, column].set_ylabel("")
            axes[1, column].set_ylabel("")
            axes[2, column].set_ylabel("")
    fig.suptitle(f"{k}-choice Wang · sensory input → individual competition → ensemble variation", fontsize=17, y=.995)
    fig.text(.5, .956, "Top: designed sensory rates. Middle: the same replica 1. Bottom: all 20 full-spiking replicas.",
             ha="center", color=MUTED, fontsize=10)
    fig.text(.5, .013, "Shaded time interval: stimulus 50–2,000 ms; background drive continues throughout. "
             "Stars mark saved individual first >25 Hz crossings. Ensemble means do not determine choices.",
             ha="center", fontsize=9, color=MUTED)
    fig.tight_layout(rect=(0, .04, 1, .94), h_pad=2)
    return _save(fig, output, f"wang_{k}choice_input_output", "Designed input and measured output", k,
                 conditions=list(CONDITIONS), replicas="replica 1 plus all 20",
                 description="Sensory mean rates, an actual individual trial, and separate ensemble mean/10–90% range.")


def _trajectory_coordinates(rates, k):
    values = np.asarray(rates, dtype=float)
    if values.ndim != 3 or values.shape[1] != k:
        raise ValueError("Trajectories require [replica, pool, time]")
    if k == 3:
        return np.moveaxis(values, 1, 2)
    if k != 4:
        raise ValueError("Only three- and four-choice saved pilots are supported")
    basis = np.asarray(contrast_basis(k), dtype=float)
    return np.einsum("bkt,kd->btd", values, basis)


def _trajectories(pilot, output, k):
    cases = [pilot.load_case(k, condition) for condition in CONDITIONS]
    coordinates = [_trajectory_coordinates(_rates(case)[1], k) for case in cases]
    if k == 3:
        lower, upper = -1., max(45., np.ceil(max(x.max() for x in coordinates)/10)*10)
        labels = ("Pool 1 rate (Hz)", "Pool 2 rate (Hz)", "Pool 3 rate (Hz)")
        subtitle = "Full three-dimensional population-rate state; every axis retains physical Hz."
    else:
        limit = max(20., np.ceil(max(np.max(np.abs(x)) for x in coordinates)/10)*10)
        lower, upper = -limit, limit
        labels = ("Contrast C1 (Hz)", "Contrast C2 (Hz)", "Contrast C3 (Hz)")
        subtitle = "Four rates projected onto three orthonormal contrasts; shared activity is omitted. Contrast axes retain Hz units."
    fig = plt.figure(figsize=(17, 6.4))
    for index, (case, title, coords) in enumerate(zip(cases, TITLES, coordinates)):
        ax = fig.add_subplot(1, 3, index+1, projection="3d")
        times, _ = _rates(case)
        step = _every_ms(times, 5)
        choices = np.asarray(case["readout"]["choice"])
        for replica in range(1, coords.shape[0]):
            color = COLORS[int(choices[replica])] if choices[replica] >= 0 else NO_CHOICE
            path = coords[replica, step]
            ax.plot(path[:, 0], path[:, 1], path[:, 2], color=color, linewidth=.7, alpha=.27)
        path = coords[0, step]
        choice = int(choices[0])
        color = COLORS[choice] if choice >= 0 else "#334155"
        ax.plot(path[:, 0], path[:, 1], path[:, 2], color="#172033", linewidth=3.2, alpha=.8)
        ax.plot(path[:, 0], path[:, 1], path[:, 2], color=color, linewidth=1.8)
        ax.scatter(*coords[0, 0], marker="o", s=35, color="white", edgecolor=INK, depthshade=False, zorder=10)
        ax.scatter(*coords[0, -1], marker="s", s=38, color=color, edgecolor="white", depthshade=False, zorder=10)
        if choice >= 0:
            crossing = float(np.asarray(case["readout"]["crossing_time_ms"])[0])
            tick = decision_tick(case, 0)
            ax.scatter(*coords[0, tick], marker="*", s=170, color=color, edgecolor="white", depthshade=False, zorder=20)
        for setter in (ax.set_xlim, ax.set_ylim, ax.set_zlim):
            setter(lower, upper)
        ax.set(xlabel=labels[0], ylabel=labels[1], zlabel=labels[2])
        ax.set_title(title + "\nReplica 1: " + _choice_label(case["readout"], 0), fontsize=10.5, pad=16)
        ax.view_init(elev=24, azim=-54)
        ax.set_box_aspect((1, 1, 1))
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_major_locator(MaxNLocator(4))
            axis.pane.set_facecolor("white")
            axis.pane.set_edgecolor("#e2e8f0")
        ax.tick_params(labelsize=8, pad=1)
    legends = [Line2D([0], [0], color=COLORS[i], label=f"Chose Pool {i+1}") for i in range(k)]
    legends += [Line2D([0], [0], color=NO_CHOICE, label="No unique choice"),
                Line2D([0], [0], color=INK, linewidth=3, label="Replica 1 highlighted"),
                Line2D([0], [0], marker="*", color=INK, linestyle="none", markersize=10, label="Saved first crossing")]
    fig.legend(handles=legends, loc="lower center", ncol=4, fontsize=9, bbox_to_anchor=(.5, -.005))
    fig.suptitle(f"{k}-choice Wang · trajectories of 20 individual circuits", fontsize=17, y=1.02)
    fig.text(.5, .945, subtitle, ha="center", fontsize=10, color=MUTED)
    fig.text(.5, .092, "Paths run from initialization ○ to 3,000 ms □. Color = eventual choice; thin paths show other replicas. "
             "The star is the recorded decision, not the end of the trajectory.", ha="center", fontsize=9, color=MUTED)
    fig.subplots_adjust(left=.005, right=.98, bottom=.17, top=.85, wspace=.1)
    return _save(fig, output, f"wang_{k}choice_trajectories", "Population-rate state trajectories", k,
                 conditions=list(CONDITIONS), replicas="all 20; replica 1 emphasized",
                 projection="none: full rate coordinates" if k == 3 else "orthonormal Helmert contrasts; common mode removed",
                 contrast_basis=None if k == 3 else np.asarray(contrast_basis(k)).tolist(),
                 description="Raw K3 rate trajectories or relative K4 activity contrasts, with actual first-crossing markers.")


def _raster_values(raster, n):
    ids = np.asarray(raster.get("i", raster.get("indices", [])), dtype=int)
    times = np.asarray(raster.get("t", raster.get("times_ms", [])), dtype=float)
    trials = np.asarray(raster.get("trial", raster.get("trial_ids", ids//n)), dtype=int)
    if ids.shape != times.shape or trials.shape != ids.shape:
        raise ValueError("Saved first-replica raster arrays do not align")
    selected = trials == 0
    return ids[selected] % n, times[selected]


def _plot_raster(ax, case):
    k = int(case["n_choices"])
    ids, times = _raster_values(case["raster"], 1600)
    pools = np.minimum(ids//240, k)
    for pool in range(k+1):
        selected = pools == pool
        ax.scatter(times[selected], ids[selected], s=.38, linewidths=0, alpha=.75,
                   color=COLORS[pool] if pool < k else "#94a3b8", rasterized=True)
    i_ids, i_times = _raster_values(case["raster_i"], 400)
    ax.scatter(i_times, 1600+i_ids, s=.38, linewidths=0, alpha=.65, color="#172033", rasterized=True)
    for boundary in [240*(i+1) for i in range(k)] + [1600]:
        ax.axhline(boundary, color=RULE, linewidth=.55)
    _epoch(ax)
    ax.set_ylim(0, 2000)
    ax.set_yticks([0, k*240, 1600, 2000], ["0", f"{k*240}", "1600", "2000"])
    ax.set_ylabel("Replica 1 neuron index\nselective E · nonselective E · I")
    ax.grid(False)


def _story(pilot, output, k):
    conditions = CONDITIONS[1:]
    cases = [pilot.load_case(k, condition) for condition in conditions]
    ymax = max(45., np.ceil(max(_rates(case)[1][[0, 5]].max() for case in cases)/10)*10)
    fig, axes = plt.subplots(4, 2, figsize=(14.5, 12.5), sharex=True,
                             gridspec_kw=dict(height_ratios=(.7, 1.1, 1, 1)))
    for column, (case, title) in enumerate(zip(cases, TITLES[1:])):
        axes[0, column].set_title(title + " · favored Pool 1", fontsize=12, pad=12)
        _plot_input(axes[0, column], case, legend=column == 0)
        _plot_raster(axes[1, column], case)
        _plot_trial(axes[2, column], case, 0, ymax)
        axes[2, column].set_ylabel("Replica 1 output rate (Hz)\n50 ms causal window")
        _plot_trial(axes[3, column], case, 5, ymax)
        axes[3, column].set_ylabel("Replica 6 output rate (Hz)\nrate traces only; no saved raster")
        axes[3, column].set_xlabel("Simulation time (ms)")
        if column:
            for row in range(4):
                axes[row, column].set_ylabel("")
    fig.suptitle(f"{k}-choice Wang · how identical input settings produce different decisions", fontsize=16.5, y=.995)
    fig.text(.5, .96, "Replica 1: recorded spikes and population rates. Replica 6: population rates under the same input settings.",
             ha="center", fontsize=10, color=MUTED)
    fig.text(.5, .013, "The two replicas receive independent noise. Weak/strong conditions reuse matched random streams. "
             "Only replica 1 spike rasters were saved. Stars mark the prespecified first >25 Hz crossing.",
             ha="center", fontsize=9, color=MUTED)
    fig.text(.5, .028, "Selected examples: replica 6 illustrates an error; use the 20-trial summaries to estimate choice probabilities.",
             ha="center", fontsize=9, color=MUTED)
    fig.tight_layout(rect=(0, .04, 1, .945), h_pad=1.8)
    return _save(fig, output, f"wang_{k}choice_single_trial_story", "Individual spikes, competition and alternative outcomes", k,
                 conditions=list(conditions), replicas="1 (raster and rates), 6 (rates only)",
                 description="Matched weak/strong sensory inputs, actual first-replica E/I spikes, and a second replica's different outcome.")


def create_figures(pilot, output_dir):
    """Create six PNG/SVG figure pairs without running or refitting a model."""
    _style()
    output = Path(output_dir).resolve()
    return [function(pilot, output, k) for k in (3, 4) for function in (_overview, _trajectories, _story)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    records = create_figures(PilotData(args.comparison), args.output)
    (args.output / "figures_manifest.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(json.dumps(dict(figures=len(records), output=str(args.output.resolve()))))


if __name__ == "__main__":
    main()
