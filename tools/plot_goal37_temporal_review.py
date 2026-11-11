"""Plot the CLOSED paired temporal ownTRAIN control; never fit or score held data.

Only sealed response matrices, their 150 paired native endpoints and the
independent review are opened. Neural latency and rate gap are not human DT/RT
or confidence. Existing output folders are never overwritten.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

NAMES = ("Cow", "Dog", "Horse")
COLORS = dict(human="#233649", baseline="#008D96", early_half="#D67A1E")
CLASS_COLORS = ("#4776A8", "#9C4D89", "#558A49")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def bind(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=sha(path))


def bound(spec):
    require(bind(spec["path"]) == spec, "A sealed input changed")
    return read(spec["path"])


def write(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def load(run, review_path):
    review = read(review_path)
    require(review["schema"] == "goal37_temporal_scientific_review_v1"
            and review["status"] == "independently_verified_negative_TRAIN_control"
            and review["held_outcomes_read"] is False and review["human_fit_accepted"] is False,
            "The closed independently reviewed ownTRAIN control is required")
    independent = bound(review["independent_review"])
    require(independent["status"] == "verified_negative_TRAIN_control"
            and independent["coverage"] == dict(native_paths=300, unique_images=150, independent_repeats=1,
                                                disjoint_shards=3, ownTRAIN_human_rows=3000,
                                                participants=20, class_noise_groups=15)
            and review["choice_result"] == independent["choice"]
            and review["native_bank"] == independent["native_bank"],
            "Independent exact coverage and input lineage are required")
    choice = bound(review["choice_result"])
    bank = bound(review["native_bank"])
    require(Path(review["choice_result"]["path"]).resolve() == run / "ownTRAIN_review_01/choice_result.json"
            and Path(review["native_bank"]["path"]).resolve() == run / "verified_01/comparison.json"
            and bank["status"] == "verified" and bank["native_data_paths"] == 300
            and choice["status"] == "verified_TRAIN_choice_screen"
            and choice["images"] == 150 and choice["native_repeats"] == 1
            and choice["human_rows_parsed"] == 3000 and choice["baseline_replay"]["passed"] is True
            and not choice["candidate"]["eligible_for_matched_observer_fit"],
            "Do not substitute full-fit, held or retrospectively selected results")
    groups = [tuple(g) for g in choice["groups"]]
    require(groups == [(n, c) for n in (.68, .74, .8, .86, .92) for c in range(3)],
            "Original class and noise ordering required")
    matrices = dict(human=np.array(choice["human_response_matrix"], float),
                    baseline=np.array(choice["reference"]["response_matrix"], float),
                    early_half=np.array(choice["candidate"]["response_matrix"], float))
    for matrix in matrices.values():
        require(matrix.shape == (15, 5) and np.isfinite(matrix).all() and (matrix >= 0).all()
                and np.allclose(matrix.sum(1), 1, atol=1e-12, rtol=0), "Complete response probabilities required")
    rows = {}
    for arm, key in (("baseline", "1.0"), ("early_half", "0.5")):
        spec = choice["merged_endpoints"][key]
        require(bind(spec["path"]) == spec, "Paired native endpoint bytes changed")
        rows[arm] = sorted([json.loads(s) for s in Path(spec["path"]).read_text().splitlines()], key=lambda r: r["index"])
        require(len(rows[arm]) == len({r["index"] for r in rows[arm]}) == 150, "Exactly150 actual R1 endpoints required")
        for row in rows[arm]:
            require(row["source_id"].split("/")[0] == NAMES[row["label"]].lower()
                    and row["repeat"] == 0 and row["choice"] >= 0
                    and not row["tie"] and not row["timeout"]
                    and np.isfinite([row["L_s"], row["gap_hz"]]).all(), "Original unique native responses required")
    for a, b in zip(rows["baseline"], rows["early_half"]):
        require(all(a[k] == b[k] for k in ("index", "source_id", "label", "noise_level", "repeat", "native_seed", "slot")),
                "Pairing cannot borrow another image or random stream")
    return review, independent, choice, groups, matrices, rows


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.titlesize": 13, "axes.labelsize": 11,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none", "figure.facecolor": "white"})


def save(fig, output, stem):
    result = []
    for extension in ("png", "svg"):
        path = output / f"{stem}.{extension}"
        fig.savefig(path, dpi=180, facecolor="white")
        result.append(bind(path))
    plt.close(fig)
    return result


def choice_figure(output, choice, groups, matrices):
    fig, axes = plt.subplots(2, 3, figsize=(14.6, 9.6))
    fig.subplots_adjust(top=.80, bottom=.19, left=.065, right=.91, hspace=.52, wspace=.25)
    fig.suptitle("K3 timing control: weakening early class contrast did not improve fit", fontsize=18, fontweight="bold", y=.98)
    fig.text(.5, .937, "150 ownTRAIN images · 20 participants · 3,000 human observations · paired native R1", ha="center", fontsize=12)
    styles = (("human", "Human", "o", "-"), ("baseline", "Protected baseline", "s", "--"),
              ("early_half", "Early contrast ×0.5", "^", ":"))
    handles = [Line2D([0], [0], color=COLORS[key], marker=marker, ls=ls, label=name, lw=2)
               for key, name, marker, ls in styles]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .904), ncol=3, frameon=False)
    noises = np.array([g[0] for g in groups[::3]]) * 100
    for label, ax in enumerate(axes[0]):
        for key, name, marker, ls in styles:
            values = matrices[key][label::3, label] * 100
            ax.plot(noises, values, color=COLORS[key], marker=marker, ls=ls, lw=2, ms=6)
        ax.axhline(100 / 3, color="#A8AFB7", ls=":", lw=1)
        ax.set(title=f"{NAMES[label]} · choice accuracy", xlabel="Gray-pixel noise (%)", ylim=(0, 100),
               xlim=(66, 94), xticks=noises, yticks=np.arange(0, 101, 20))
        ax.grid(alpha=.18)
        if label == 0:
            ax.set_ylabel("Correct responses (%)")
    for ax, (key, name, _, _) in zip(axes[1], styles):
        matrix = matrices[key].reshape(5, 3, 5).mean(axis=0) * 100
        image = ax.imshow(matrix, vmin=0, vmax=100, cmap="Blues", aspect="auto")
        short = {"human": "Human responses", "baseline": "Baseline responses", "early_half": "Early-half responses"}[key]
        ax.set(title=short, xticks=range(5),
               xticklabels=(*NAMES, "Tie", "No decision"), yticks=range(3), yticklabels=NAMES,
               xlabel="Chosen class / outcome")
        ax.tick_params(axis="x", labelsize=9)
        if key == "human":
            ax.set_ylabel("True class")
        for i in range(3):
            for j in range(5):
                ax.text(j, i, f"{matrix[i, j]:.1f}", ha="center", va="center",
                        fontsize=10, color="white" if matrix[i, j] > 55 else "#233649")
    cbar = fig.colorbar(image, cax=fig.add_axes((.93, .19, .013, .255)))
    cbar.set_label("Response frequency (%)")
    ref, new = choice["reference"], choice["candidate"]
    foot = ("Intervention: halve class contrast only during simulation 50–350 ms; later input 350–1050 ms is unchanged.\n"
            f"Original choice guards failed: JSD {ref['metrics']['choice_jsd']:.5f} → {new['metrics']['choice_jsd']:.5f}; "
            f"accuracy discrepancy {100*ref['metrics']['accuracy_mae']:.2f} → {100*new['metrics']['accuracy_mae']:.2f} percentage points.\n"
            "Frozen connector and full 2,000-neuron Wang. Ten images/class/noise; one native trajectory/image.\n"
            "No promotion. Observer fitting was skipped. OwnTRAIN pilot only; no held evaluation, uncertainty bands or final R10 claim.")
    fig.text(.065, .115, foot, va="top", fontsize=10.2, color="#526373", linespacing=1.6)
    return save(fig, output, "K3_temporal_accuracy_and_responses")


def neural_figure(output, matrices, rows):
    baseline, early = rows["baseline"], rows["early_half"]
    label = np.array([r["label"] for r in baseline])
    noise = np.array([r["noise_level"] for r in baseline])
    latency = np.array([[r["L_s"] for r in arm] for arm in (baseline, early)]) * 1000
    gap = np.array([[r["gap_hz"] for r in arm] for arm in (baseline, early)])
    changed = np.array([a["choice"] != b["choice"] for a, b in zip(baseline, early)])
    fig, axes = plt.subplots(2, 2, figsize=(12.3, 10.5))
    fig.subplots_adjust(top=.86, bottom=.15, left=.08, right=.95, hspace=.38, wspace=.3)
    fig.suptitle("Neural activity changed; most decisions and pooled bias persisted", fontsize=17, fontweight="bold", y=.98)
    fig.text(.5, .937, f"{changed.sum()}/150 choices changed · latency changed on {np.count_nonzero(latency[0] != latency[1])}/150 images "
             f"· rate gap changed on {np.count_nonzero(gap[0] != gap[1])}/150", ha="center", fontsize=11.5)
    for ax, values, title, unit in ((axes[0, 0], latency, "Selected neural latency", "ms"),
                                     (axes[0, 1], gap, "Winner–runner-up rate gap", "Hz")):
        maximum = (1000 if unit == "ms" else max(50, 10 * np.ceil(values.max() / 10)))
        ax.plot([0, maximum], [0, maximum], color="#9BA7B0", ls="--", lw=1)
        for k, color in enumerate(CLASS_COLORS):
            keep = label == k
            ax.scatter(values[0, keep], values[1, keep], s=28, c=color, alpha=.6,
                       edgecolors="white", linewidths=.4, label=NAMES[k])
        ax.scatter(values[0, changed], values[1, changed], s=85, facecolors="none", edgecolors="#131B24", linewidths=1)
        ax.set(title=title, xlabel=f"Baseline ({unit})", ylabel=f"Early-half ({unit})", xlim=(0, maximum), ylim=(0, maximum))
        ax.grid(alpha=.16)
    axes[0, 0].legend(loc="upper left", frameon=False, fontsize=9)
    ax = axes[1, 0]
    x, width = np.arange(3), .24
    for offset, key, name in ((-1, "human", "Human"), (0, "baseline", "Baseline"), (1, "early_half", "Early-half")):
        frequencies = matrices[key].mean(axis=0)[:3] * 100
        bars = ax.bar(x + offset * width, frequencies, width, color=COLORS[key], label=name)
        ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)
    ax.set(title="Pooled class-choice frequencies", ylabel="Responses (%)", xticks=x, xticklabels=NAMES, ylim=(0, 100))
    ax.grid(axis="y", alpha=.16)
    ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper center")
    ax = axes[1, 1]
    levels = sorted(set(noise))
    counts, totals = np.zeros((3, 5), int), np.zeros((3, 5), int)
    for k in range(3):
        for j, level in enumerate(levels):
            keep = (label == k) & (noise == level)
            counts[k, j], totals[k, j] = changed[keep].sum(), keep.sum()
    require((totals == 10).all(), "Exactly ten paired images per class/noise required")
    percentages = 100 * counts / totals
    image = ax.imshow(percentages, cmap="Oranges", vmin=0, vmax=100, aspect="auto")
    ax.set(title="Changed winners: count / paired images", xlabel="Gray-pixel noise (%)",
           xticks=range(5), xticklabels=[f"{x*100:.0f}" for x in levels], yticks=range(3), yticklabels=NAMES)
    for i in range(3):
        for j in range(5):
            ax.text(j, i, f"{counts[i,j]}/{totals[i,j]}\n({percentages[i,j]:.0f}%)", ha="center", va="center", fontsize=9.5)
    fig.text(.08, .095, "Circles outline images whose chosen class changed. Each dot is one actual paired native trajectory.\n"
             "Latency is the circuit's selected neural readout time, not human decisionTimes or reactionTimes.\n"
             "Rate gap is a neural measurement, not calibrated confidence. Pilot R1; no human time/confidence fit was performed.",
             fontsize=10.2, color="#526373", linespacing=1.6, va="top")
    return save(fig, output, "K3_temporal_paired_neural_diagnostics"), counts.tolist()


def plot(run, review_path, output):
    cpu, tick = time.process_time(), time.monotonic()
    run, review_path, output = map(lambda p: Path(p).resolve(), (run, review_path, output))
    require(not output.exists(), "Preserve every plot delivery and its provenance")
    review, independent, choice, groups, matrices, rows = load(run, review_path)
    output.mkdir(parents=True, exist_ok=False)
    style()
    figures = choice_figure(output, choice, groups, matrices)
    neural, changed_counts = neural_figure(output, matrices, rows)
    figures.extend(neural)
    table = output / "accuracy_by_class_noise.csv"
    with table.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("class", "noise_percent", "human_accuracy_percent", "baseline_accuracy_percent", "early_half_accuracy_percent"))
        writer.writeheader()
        for i, (noise, label) in enumerate(groups):
            writer.writerow({"class": NAMES[label], "noise_percent": round(noise*100),
                             **{f"{k}_accuracy_percent": 100 * v[i, label] for k, v in matrices.items()}})
    # PNGs are opened and checked after writing; visual render inspection is a
    # separate step and must never be claimed from this file check alone.
    from PIL import Image
    render = []
    for spec in figures:
        if spec["path"].endswith(".png"):
            with Image.open(spec["path"]) as image:
                image.load()
                require(image.width >= 1800 and image.height >= 1500, "Scientific figure resolution is insufficient")
                render.append(dict(path=spec["path"], pixels=list(image.size), image_decodes=True))
    manifest = dict(schema="goal37_temporal_closed_diagnostic_figures_v1", status="generated_pending_visual_review",
                    created_at=datetime.now(timezone.utc).isoformat(), script=bind(__file__), scientific_review=bind(review_path),
                    independent_review=review["independent_review"], native_bank=review["native_bank"], choice=review["choice_result"],
                    endpoints=choice["merged_endpoints"], figures=figures, numeric_table=bind(table), png_decode_checks=render,
                    participants=20, human_ownTRAIN_observations=3000, unique_noisy_images=150, native_paths=300,
                    neural_repeats_per_image=1, class_order=list(NAMES), accuracy_axis_percent=[0, 100],
                    winner_changes_by_class_noise=changed_counts, no_promotion=True, observer_fitting_performed=False,
                    human_raw_table_opened=False, held_human_outcomes_read=False, new_fits=0, new_simulations=0,
                    neural_latency_is_human_time=False, rate_gap_is_calibrated_confidence=False,
                    actual_plot_process_seconds=time.process_time()-cpu, plot_wall_seconds=time.monotonic()-tick,
                    human_fit_accepted=False, goal_complete=False)
    write(output / "manifest.json", manifest)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "review", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = plot(args.run, args.review, args.output)
    print(json.dumps({k: result[k] for k in ("status", "native_paths", "human_ownTRAIN_observations", "actual_plot_process_seconds")}))
