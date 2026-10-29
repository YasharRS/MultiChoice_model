"""Animate recorded full-spiking Wang pilots; no model runs or invented spikes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if __package__:
    from .wang_visual_data import COLORS, PilotData, contrast_basis, decision_tick, sensory_inputs, sha256, state_coordinates
else:
    from wang_visual_data import COLORS, PilotData, contrast_basis, decision_tick, sensory_inputs, sha256, state_coordinates


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
        "axes.labelcolor": "#334155", "text.color": "#0f172a", "axes.titleweight": "semibold",
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#cbd5e1",
        "grid.color": "#e2e8f0", "grid.linewidth": .65, "figure.facecolor": "white",
        "savefig.facecolor": "white", "axes.facecolor": "white"})


def frames_for(case, count=121):
    # Frame decimation is visual only. Actual decisions retain their 0.1 ms tick.
    ticks = np.rint(np.linspace(0, len(case["time_ms"]) - 1, count)).astype(int)
    return np.r_[np.zeros(8, dtype=int), ticks, np.repeat(ticks[-1], 16)]


def setup_time_axis(axis, title, ylabel, ymax):
    axis.set(title=title, ylabel=ylabel, xlim=(0, 3000), ylim=(0, ymax), xlabel="Simulation time (ms)")
    axis.axvspan(50, 2000, color="#94a3b8", alpha=.10, zorder=0)
    axis.axvline(50, color="#94a3b8", linewidth=.65)
    axis.axvline(2000, color="#94a3b8", linewidth=.8, linestyle=":")
    axis.grid(axis="y", alpha=.8)


def input_panel(axis, case, title):
    ticks = np.asarray([0, 49.9, 50, 1999.9, 2000, 3000])
    values = sensory_inputs(case, ticks)
    setup_time_axis(axis, title, "Sensory mean\n(Hz / neuron)", 58)
    for pool in range(case["n_choices"]):
        # Dash patterns distinguish exactly overlapping competitor inputs.
        axis.plot(ticks, values[pool], color=COLORS[pool], lw=2.2 if pool == 0 else 1.6,
                  linestyle="-" if pool == 0 else (0, (5 - pool, 1 + pool)), label=f"P{pool+1}")
    axis.legend(loc="upper right", ncol=case["n_choices"], frameon=False, fontsize=8, columnspacing=.8)
    axis.set_yticks([0, 20, 40, 55])
    return axis.axvline(0, color="#0f172a", lw=1.2)


def trajectory_axis(axis, k, coordinates):
    axis.view_init(elev=23, azim=-57)
    axis.set_box_aspect((1, 1, .85))
    if k == 3:
        limit = max(40, float(np.ceil(np.max(coordinates) / 10) * 10 + 5))
        axis.set(xlim=(0, limit), ylim=(0, limit), zlim=(0, limit),
                 xlabel="P1 output (Hz)", ylabel="P2 output (Hz)", zlabel="P3 output (Hz)")
        axis.xaxis.label.set_color(COLORS[0]); axis.yaxis.label.set_color(COLORS[1]); axis.zaxis.label.set_color(COLORS[2])
        axis.set_title("Full three-rate state", fontsize=11, pad=4)
    else:
        limit = max(20, float(np.ceil(np.max(np.abs(coordinates)) / 5) * 5 + 3))
        axis.set(xlim=(-limit, limit), ylim=(-limit, limit), zlim=(-limit, limit),
                 xlabel="Relative axis 1 (Hz)", ylabel="Relative axis 2 (Hz)", zlabel="Relative axis 3 (Hz)")
        axis.set_title("Four-rate state: relative 3D view", fontsize=11, pad=4)
        for pool, direction in enumerate(contrast_basis(4)):
            end = direction / np.linalg.norm(direction) * limit * .92
            axis.plot([0, end[0]], [0, end[1]], [0, end[2]], color=COLORS[pool], alpha=.4, lw=1, linestyle=":")
            axis.text(*end, f" P{pool+1}", color=COLORS[pool], fontsize=9, fontweight="bold")
    axis.tick_params(labelsize=7, pad=0)
    axis.xaxis.label.set_size(8); axis.yaxis.label.set_size(8); axis.zaxis.label.set_size(8)
    for pane in (axis.xaxis.pane, axis.yaxis.pane, axis.zaxis.pane):
        pane.set_facecolor((.96, .97, .99, .2))


def _set3(artist, values):
    values = np.atleast_2d(values)
    artist.set_data_3d(values[:, 0], values[:, 1], values[:, 2])


def _status(case, replica, tick):
    readout = case["readout"]
    dtick = decision_tick(case, replica)
    if dtick is not None and tick >= dtick:
        if readout["tie"][replica]:
            return "TIE at first crossing", "#b45309"
        choice = int(readout["choice"][replica])
        crossing = float(readout["crossing_time_ms"][replica])
        return f"CHOICE P{choice+1}  |  t={crossing:.1f} ms  |  latency={crossing-50:.1f} ms", COLORS[choice]
    if tick == len(case["time_ms"]) - 1:
        return "NO DECISION by end of simulation", "#64748b"
    return "Awaiting the first strict >25 Hz crossing", "#64748b"


def _export(figure, update, case, destination, *, frame_count=121, fps=12):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    schedule = frames_for(case, frame_count)
    animation = FuncAnimation(figure, update, frames=schedule, interval=1000/fps, blit=False,
                              repeat=True, cache_frame_data=False)
    print("RENDERING", destination.name, len(schedule), "requested frames", flush=True)
    animation.save(destination, writer=PillowWriter(fps=fps), dpi=90)
    update(len(case["time_ms"]) - 1)
    poster = destination.with_suffix(".png")
    figure.savefig(poster, dpi=130)
    # A contact sheet verifies the start, growth, and final decision visually.
    panels = []
    for tick in (0, 10000, 20000, len(case["time_ms"]) - 1):
        update(tick); figure.canvas.draw()
        pixels = np.asarray(figure.canvas.buffer_rgba())[:, :, :3].copy()
        img = Image.fromarray(pixels)
        img.thumbnail((680, 500))
        panels.append(img)
    contact = Image.new("RGB", (1360, 2 * max(p.height for p in panels)), "white")
    for index, img in enumerate(panels):
        contact.paste(img, ((index % 2) * 680, (index // 2) * max(p.height for p in panels)))
    contact_path = destination.with_name(destination.stem + "_contact.png")
    contact.save(contact_path)
    plt.close(figure)
    with Image.open(destination) as gif:
        total_ms = 0
        for frame in range(gif.n_frames):
            gif.seek(frame); total_ms += gif.info.get("duration", 0)
        actual_frames, dimensions = gif.n_frames, gif.size
    print("SAVED", destination.name, destination.stat().st_size, "bytes", flush=True)
    return dict(gif=str(destination.resolve()), poster_png=str(poster.resolve()),
                contact_png=str(contact_path.resolve()), frames=actual_frames,
                playback_duration_ms=total_ms, dimensions=dimensions,
                simulation_frame_ticks=schedule.tolist(), fps_requested=fps,
                sha256=sha256(destination), bytes=destination.stat().st_size)


def paired(pilot, k, output, *, frame_count=121, fps=12):
    style()
    cases = [pilot.load_case(k, name) for name in ("favored_1_c0p128", "favored_1_c0p256")]
    fig = plt.figure(figsize=(13.8, 9.6))
    grid = fig.add_gridspec(3, 2, height_ratios=(.9, 1.55, 2.0), left=.075, right=.97,
                           top=.88, bottom=.10, hspace=.50, wspace=.25)
    fig.suptitle(f"{k} choices | from sensory input to a recorded decision", fontsize=18, x=.05, ha="left", y=.98)
    fig.text(.05, .94, "Matched replica 1 of 20 in both conditions  •  each circuit has 2,000 spiking neurons",
             fontsize=11, color="#475569")
    clock = fig.text(.97, .915, "", ha="right", fontsize=11, family="monospace", color="#0f172a")
    artists = []
    ymax = max(40, float(np.ceil(max(c["rates_hz"][0].max() for c in cases) / 10) * 10 + 5))
    all_coords = np.concatenate([state_coordinates(c["rates_hz"][0].T, k) for c in cases])
    for col, case in enumerate(cases):
        condition = case["condition"]
        input_axis = fig.add_subplot(grid[0, col])
        label = "Weaker evidence" if col == 0 else "Stronger evidence"
        input_cursor = input_panel(input_axis, case, f"{label}  |  c={condition['coherence']:.3f}")
        output_axis = fig.add_subplot(grid[1, col])
        setup_time_axis(output_axis, "Recorded output — replica 1", "Causal rate (Hz)", ymax)
        output_axis.axhline(25, color="#475569", lw=1, linestyle="--")
        output_axis.text(2980, 25.7, "25 Hz", ha="right", fontsize=8, color="#475569")
        lines = [output_axis.plot([], [], color=COLORS[j], lw=1.8)[0] for j in range(k)]
        dots = [output_axis.plot([], [], "o", color=COLORS[j], ms=3)[0] for j in range(k)]
        status = output_axis.text(.015, .95, "", transform=output_axis.transAxes, va="top", fontsize=8.5,
            bbox=dict(boxstyle="round,pad=.25", facecolor="white", edgecolor="none", alpha=.95))
        decision_line = output_axis.axvline(0, color=COLORS[0], lw=1, linestyle=":", visible=False)
        decision_point = output_axis.plot([], [], "*", ms=12, color=COLORS[0], markeredgecolor="white", zorder=8)[0]
        ax3 = fig.add_subplot(grid[2, col], projection="3d")
        trajectory_axis(ax3, k, all_coords)
        path = ax3.plot([], [], [], color="#334155", lw=1.5)[0]
        current = ax3.plot([], [], [], "o", ms=5, color="#0f172a")[0]
        star = ax3.plot([], [], [], "*", ms=13, color=COLORS[0], markeredgecolor="white")[0]
        off = ax3.plot([], [], [], "D", ms=4, color="#64748b")[0]
        coords = state_coordinates(case["rates_hz"][0].T, k)
        _set3(ax3.plot([], [], [], "o", ms=4, mfc="white", mec="#0f172a")[0], coords[0])
        artists.append((case, input_cursor, lines, dots, status, decision_line, decision_point,
                        path, current, star, off, coords))
    projection = ("Trajectory shows all three population rates directly." if k == 3 else
                  "Trajectory projects four rates into 3D relative activity; the shared component is omitted. Absolute rates remain above.")
    fig.text(.05, .060, "Sensory panels show designed extra Poisson mean rates; background input stays active throughout. Raster/input spikes are not invented.", fontsize=8.5, color="#475569")
    fig.text(.05, .039, "Output = saved trailing 50 ms causal rate.  ★ original first >25 Hz decision;  ◆ sensory offset at 2,000 ms.  Playback slowed; times are neural ms.", fontsize=8.5, color="#475569")
    fig.text(.05, .018, projection, fontsize=8.5, color="#475569")

    def update(tick):
        time = float(cases[0]["time_ms"][tick])
        phase = "background only" if time < 50 else "sensory input ON" if time < 2000 else "sensory input OFF"
        clock.set_text(f"t = {time:7.1f} ms  |  {phase}")
        for case, cursor, lines, dots, status, dline, dpoint, path, point, star, off, coords in artists:
            cursor.set_xdata([time, time])
            view = np.unique(np.r_[np.arange(0, tick + 1, 20), tick])
            for pool in range(k):
                lines[pool].set_data(case["time_ms"][view], case["rates_hz"][0, pool, view])
                dots[pool].set_data([time], [case["rates_hz"][0, pool, tick]])
            text, color = _status(case, 0, tick); status.set_text(text); status.set_color(color)
            trajectory_view = np.unique(np.r_[np.arange(0, tick + 1, 60), tick])
            _set3(path, coords[trajectory_view]); _set3(point, coords[tick])
            dtick = decision_tick(case, 0)
            crossed = dtick is not None and tick >= dtick
            dline.set_visible(crossed)
            if crossed:
                crossing = case["time_ms"][dtick]
                chosen = int(case["readout"]["choice"][0])
                dline.set_xdata([crossing, crossing])
                dpoint.set_data([crossing], [case["rates_hz"][0, chosen, dtick]])
                _set3(star, coords[dtick])
            else:
                dpoint.set_data([], []); star.set_data_3d([], [], [])
            if tick >= 20000: _set3(off, coords[20000])
            else: off.set_data_3d([], [], [])
        return []

    result = _export(fig, update, cases[0], Path(output) / f"wang_{k}choice_input_to_decision.gif",
                     frame_count=frame_count, fps=fps)
    result.update(name=f"wang_{k}choice_input_to_decision", n_choices=k, kind="paired",
                  title=f"{k} choices: weaker versus stronger input", replica_index=0,
                  conditions=[case["condition"]["id"] for case in cases],
                  description="Matched replica 0; full input schedule, recorded causal rates, exact first-crossing marker, and state trajectory.")
    return result


def ensemble(pilot, k, output, *, frame_count=121, fps=12):
    style()
    case = pilot.load_case(k, "favored_1_c0p128")
    fig = plt.figure(figsize=(13.8, 8.8))
    grid = fig.add_gridspec(3, 2, height_ratios=(.8, 1.4, .85), width_ratios=(1, 1.25),
        left=.075, right=.98, top=.85, bottom=.12, hspace=.65, wspace=.12)
    fig.suptitle(f"{k} choices | same mean input, 20 independent circuit outcomes", fontsize=17, x=.05, ha="left", y=.98)
    fig.text(.05, .94, "Each trace is one 2,000-neuron circuit. Pool 1 is favored (c=0.128). Random spikes differ across replicas.", fontsize=10.5, color="#475569")
    clock = fig.text(.97, .89, "", ha="right", fontsize=11, family="monospace")
    input_axis = fig.add_subplot(grid[0, 0]); cursor = input_panel(input_axis, case, "Same sensory mean schedule for all 20 replicas")
    rate_axis = fig.add_subplot(grid[1, 0])
    setup_time_axis(rate_axis, "Recorded causal output — featured replica 1", "Rate (Hz)", max(45, np.ceil(case["rates_hz"][0].max()/10)*10+5))
    rate_axis.axhline(25, color="#475569", lw=1, linestyle="--")
    lines = [rate_axis.plot([], [], color=COLORS[j], lw=1.8)[0] for j in range(k)]
    status = rate_axis.text(.01, .95, "", transform=rate_axis.transAxes, va="top", fontsize=8)
    bar_axis = fig.add_subplot(grid[2, 0])
    labels = [f"P{j+1}" for j in range(k)] + ["Tie", "Waiting"]
    bars = bar_axis.bar(np.arange(k+2), np.zeros(k+2), color=list(COLORS[:k])+["#b45309", "#94a3b8"], width=.65)
    counts_text = [bar_axis.text(j, .5, "", ha="center", fontsize=8) for j in range(k+2)]
    bar_axis.set(ylim=(0, 22), ylabel="Replicas / 20", title="Latched first-crossing outcomes so far")
    bar_axis.set_xticks(np.arange(k+2), labels, fontsize=8); bar_axis.set_yticks([0, 10, 20]); bar_axis.grid(axis="y", alpha=.5)
    coords = state_coordinates(np.transpose(case["rates_hz"], (0, 2, 1)), k)
    ax3 = fig.add_subplot(grid[:, 1], projection="3d"); trajectory_axis(ax3, k, coords)
    paths, points = [], []
    for replica in range(20):
        line = ax3.plot([], [], [], color="#94a3b8", alpha=.55,
                        lw=2.2 if replica == 0 else 1.7 if replica == 5 else .75,
                        linestyle="--" if replica == 5 else "-")[0]
        point = ax3.plot([], [], [], marker="s" if replica == 5 else "o", linestyle="None",
                         ms=6 if replica in (0,5) else 3, color="#94a3b8",
                         mec="#0f172a" if replica == 0 else "none", mew=1.0)[0]
        paths.append(line); points.append(point)
    ax3.legend(handles=[Line2D([], [], color="#334155", lw=2.2, label="Bold: replica 1"),
                        Line2D([], [], color="#334155", lw=1.7, ls="--", label="Dashed: replica 6")],
               loc="upper left", bbox_to_anchor=(.02, .96), frameon=False, fontsize=9)
    fig.text(.05, .075, "Path color becomes the recorded chosen pool only after its first >25 Hz crossing. Gray = no decision yet. Decisions stay latched.", fontsize=9, color="#475569")
    fig.text(.05, .047, "Only the featured replica's rates are shown at left; all 20 trajectories are at right. Output uses a trailing 50 ms window; no extra smoothing.", fontsize=9, color="#475569")
    fig.text(.05, .019, "K3: full three-rate coordinates. K4: relative-rate projection, shared activity omitted. Synthetic sensory means; neural time, not human RT.", fontsize=9, color="#475569")
    dticks = [decision_tick(case, replica) for replica in range(20)]

    def update(tick):
        time = case["time_ms"][tick]
        clock.set_text(f"t = {time:7.1f} ms  |  20 independent replicas")
        cursor.set_xdata([time, time])
        view = np.unique(np.r_[np.arange(0, tick+1, 20), tick])
        for pool, line in enumerate(lines):line.set_data(case["time_ms"][view], case["rates_hz"][0, pool, view])
        text, color = _status(case, 0, tick); status.set_text(text); status.set_color(color)
        totals = np.zeros(k+2, dtype=int)
        tv = np.unique(np.r_[np.arange(0, tick+1, 60), tick])
        for replica in range(20):
            crossed = dticks[replica] is not None and tick >= dticks[replica]
            choice = int(case["readout"]["choice"][replica])
            if crossed and choice >= 0:
                color = COLORS[choice]; totals[choice] += 1
            elif crossed:
                color = "#b45309"; totals[k] += 1
            else:
                color = "#94a3b8"; totals[k+1] += 1
            paths[replica].set_color(color); points[replica].set_color(color)
            _set3(paths[replica], coords[replica, tv]); _set3(points[replica], coords[replica, tick])
        for index, (bar, text) in enumerate(zip(bars, counts_text)):
            bar.set_height(totals[index]); text.set_position((index, totals[index]+.4)); text.set_text(str(totals[index]))
        bar_axis.set_xticks(np.arange(k+2), labels[:-1] + ["No decision" if tick == len(case["time_ms"])-1 else "Waiting"], fontsize=8)
        return []

    result = _export(fig, update, case, Path(output)/f"wang_{k}choice_20_trajectories.gif", frame_count=frame_count, fps=fps)
    result.update(name=f"wang_{k}choice_20_trajectories", n_choices=k, kind="ensemble",
                  title=f"{k} choices: how 20 independent trials diverge", replica_indices=list(range(20)),
                  conditions=[case["condition"]["id"]], description="All recorded trajectories; colors reveal latched choices, with live outcome counts.")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--choices", type=int, choices=(3,4), required=True)
    parser.add_argument("--kind", choices=("paired", "ensemble"), required=True)
    parser.add_argument("--frames", type=int, default=121)
    parser.add_argument("--fps", type=int, default=12)
    args = parser.parse_args()
    pilot = PilotData(args.comparison)
    function = paired if args.kind == "paired" else ensemble
    result = function(pilot, args.choices, args.output, frame_count=args.frames, fps=args.fps)
    result["provenance"] = pilot.provenance()
    Path(args.output, result["name"] + ".json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
