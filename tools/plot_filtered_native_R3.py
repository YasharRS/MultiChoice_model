"""Render the reviewed K3 R3 comparison without fitting or simulation."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import fmean, stdev
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.plot_filtered_native_progress import checked, close, human_cells, pin, require


def collect(prepared_path, qualification_path, review_path):
    sources = {}
    prepared = checked(pin(prepared_path), sources)
    qualification = checked(pin(qualification_path), sources)
    review = checked(pin(review_path), sources)
    require(review["status"] == "native_and_scalar_passed_uncertainty_gate_refused_head_lock"
            and review["original_bank"]["sha256"] == qualification["selected_native_bank"]["sha256"]
            and Path(review["original_bank"]["path"]).resolve()
            == Path(qualification["selected_native_bank"]["path"]).resolve(),
            "Require the independently reviewed, unqualified current R3 snapshot")
    target = checked(prepared["tasks"]["3class"]["target"], sources)
    clock = checked(prepared["tasks"]["3class"]["reference_lock"], sources)
    require(target["target_sha256"] == qualification["target_sha256"]
            and clock["DT_slope"] == 1. and not clock["fitted_DT_regression"],
            "Frozen target and additive-only clock required")
    humans, human_validation = human_cells(target, sources)
    bank = checked(qualification["selected_native_bank"], sources)
    require(bank["status"] == "independently_verified_native_bank"
            and bank["baseline_replay_passed"] and len(bank["records"]) == 2,
            "Require the complete verified reference and scaling pair")
    arms = []
    maximum_delta = human_validation["maximum_target_mean_absolute_difference"]
    for index, record in enumerate(bank["records"]):
        checked(record["native_validation"], sources)
        rows = checked(record["endpoints"], sources)
        score = qualification["aggregate_reference" if index == 0 else "aggregate_candidate"]
        require(record["repeat_ids"] == score["repeats"] == [0, 1, 2]
                and len(rows) == score["native_paths"] == 1620
                and score["actual_native_objective"] and score["complete_coverage"]
                and score["DT_offset_s"] == clock["DT_offset_s"], "Actual paired R3 coverage changed")
        seen, grouped = set(), defaultdict(list)
        for row in rows:
            key = row["index"], row["repeat"]
            require(key not in seen and row["repeat"] in (0, 1, 2)
                    and target["image_metadata"][str(row["index"])]
                    == [row["source_id"], row["noise_level"], row["label"]],
                    "Native image, source, class, noise or repeat mismatch")
            seen.add(key)
            grouped[row["noise_level"], row["label"]].append(row)
        require(seen == {(image, repeat) for image in range(540) for repeat in (0, 1, 2)},
                "Every image must have three actual native endpoints")
        cells = []
        for scored, human in zip(score["conditions"], target["cells"], strict=True):
            key = human["noise_level"], human["label"]
            require((scored["noise_level"], scored["label"]) == key, "Condition order changed")
            part = grouped[key]
            unique = [row for row in part if row["choice"] >= 0]
            require(len(part) == 108 and unique, "Full native condition support required")
            means = {"accuracy": sum(row["choice"] == key[1] for row in part)/len(part),
                     "DT": fmean(row["L_s"]+clock["DT_offset_s"] for row in unique)}
            for endpoint, expected in (("accuracy", scored["model_accuracy"]), ("DT", scored["model"]["DT"])):
                maximum_delta = max(maximum_delta, close(means[endpoint], expected, "Native score reconstruction differs"))
            per_repeat = {"accuracy": [], "DT": []}
            for repeat in (0, 1, 2):
                sub = [row for row in part if row["repeat"] == repeat]
                valid = [row for row in sub if row["choice"] >= 0]
                require(len(sub) == 36 and valid, "Each native repeat needs all images and measurable DT")
                per_repeat["accuracy"].append(sum(row["choice"] == key[1] for row in sub)/len(sub))
                per_repeat["DT"].append(fmean(row["L_s"]+clock["DT_offset_s"] for row in valid))
            cells.append(dict(noise_level=key[0], label=key[1], **{
                endpoint: dict(mean=means[endpoint], SEM=stdev(values)/math.sqrt(3),
                               repeat_means=values, actual_repeats=3)
                for endpoint, values in per_repeat.items()}))
        arms.append(dict(id=record["id"], class_gain_spec=record["class_gain_spec"], cells=cells,
                         metrics=score["metrics"], J=score["objective"]["J"]))
    return dict(schema="reviewed_filtered_K3_R3_plot_data_v1", human=humans, native=arms,
                classes=target["classes"], noise_levels=target["noise_levels"],
                accuracy_margin=target["margins"]["accuracy"], DT_offset_s=clock["DT_offset_s"],
                human_validation=human_validation, maximum_score_absolute_difference=maximum_delta,
                sources=list(sources.values()), accepted=False,
                head_qualified=qualification["bridge_stage_qualified"],
                tie_delta=qualification["paired_guards"]["tie_fraction"])


def render(data, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    figure, axes = plt.subplots(3, 2, figsize=(13, 11), sharex=True, sharey="col")
    figure.subplots_adjust(left=.09, right=.98, top=.83, bottom=.16, hspace=.36, wspace=.23)
    figure.suptitle("Three-choice task | actual native R3 comparison", x=.53, y=.975,
                   fontsize=19, fontweight="bold")
    figure.text(.53, .938, "540 images × 3 actual streams · 20 people · selected DT3+C1 cohort",
                ha="center", fontsize=12)
    reference, working = data["native"]
    figure.text(.53, .902,
                f"Accuracy MAE: original {100*reference['metrics']['accuracy_mae']:.2f} pp → "
                f"scaled input {100*working['metrics']['accuracy_mae']:.2f} pp   |   "
                f"HH limit {100*data['accuracy_margin']:.2f} pp", ha="center", fontsize=12)
    styles = [(data["human"], "Human", "#182a3b", "o", "-"),
              (reference["cells"], "Original t11 · R3", "#89929e", "^", "--"),
              (working["cells"], "Fixed Dog/Horse scaling · R3", "#008d99", "s", "--")]
    handles = []
    for row, label in enumerate(data["classes"]):
        for column, endpoint in enumerate(("accuracy", "DT")):
            ax = axes[row, column]
            factor = 100 if endpoint == "accuracy" else 1
            for cells, title, color, marker, line in styles:
                selected = sorted((cell for cell in cells if cell["label"] == row), key=lambda c: c["noise_level"])
                artist = ax.errorbar([cell["noise_level"] for cell in selected],
                                     [factor*cell[endpoint]["mean"] for cell in selected],
                                     yerr=[factor*cell[endpoint]["SEM"] for cell in selected],
                                     color=color, marker=marker, linestyle=line, linewidth=1.9,
                                     markersize=5, capsize=3, elinewidth=1.1, label=title)
                if row == 0 and column == 0:
                    handles.append(artist)
            ax.set_title(label.capitalize()+" · "+("choice accuracy" if endpoint == "accuracy" else "mean DT"))
            ax.grid(color="#d9dde3", alpha=.6, linewidth=.7)
            ax.set_xticks(data["noise_levels"])
            ax.set_xticklabels([f"{100*noise:g}" for noise in data["noise_levels"]])
            if endpoint == "accuracy":
                ax.set_ylim(0, 104)
                ax.axhline(100/3, color="#aab0b8", linestyle=":", linewidth=1)
                ax.set_ylabel("Correct responses (%)")
            else:
                ax.set_ylabel("Reported DT (s)")
            if row == 2:
                ax.set_xlabel("Gray-pixel noise (%)")
    figure.legend(handles, [style[1] for style in styles], loc="upper center",
                  bbox_to_anchor=(.53, .878), ncol=3, frameon=False)
    figure.text(.09, .108, "Error bars: between-person SEM (human, n=20); across actual native repeat means (model, n=3).",
                color="#4b5868", fontsize=10)
    figure.text(.09, .083, f"DT uses the unchanged +{1000*data['DT_offset_s']:.2f} ms offset, slope 1. "
                "Ties/omissions stay accuracy errors; DT is conditional on unique decisions.", color="#4b5868", fontsize=9)
    figure.text(.09, .058, "Not accepted: accuracy remains above HH limit; tie-rate uncertainty prevented the original head lock.",
                color="#96421f", fontsize=10)
    figure.text(.09, .033, "Full-cohort descriptive reconstruction; no new fitting, simulation, smoothing or parameter selection in this figure.",
                color="#4b5868", fontsize=9)
    for extension in ("png", "svg"):
        figure.savefig(output/f"K3_R3_native_accuracy_DT.{extension}", dpi=170, facecolor="white")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--qualification", required=True, type=Path)
    parser.add_argument("--review", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    require(not args.output.exists(), "Keep each immutable figure version")
    data = collect(args.prepared, args.qualification, args.review)
    require(not data["head_qualified"], "This figure's explicit unqualified snapshot changed")
    args.output.mkdir(parents=True)
    (args.output/"plot_data.json").write_text(json.dumps(data, indent=2)+"\n", encoding="utf-8")
    render(data, args.output)
    manifest = dict(schema="reviewed_filtered_K3_R3_figure_bundle_v1", code=pin(__file__),
                    validation=dict(maximum_score_absolute_difference=data["maximum_score_absolute_difference"],
                                    human=data["human_validation"]),
                    files=[pin(p) for p in args.output.iterdir()], no_new_fit_or_neural_run=True, accepted=False)
    (args.output/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(dict(output=str(args.output), validation=manifest["validation"], files=len(manifest["files"]))))


if __name__ == "__main__":
    main()
