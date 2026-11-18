"""Plot a measured circuit R3 pair, without fitting or selecting parameters.

Means are rebuilt from the selected human CSV and native endpoints. The native
centres and objective must reproduce the saved qualification report. Human and
neural SEMs are separate; W0 rotations are not independent master-seed draws.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import fmean, stdev
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.plot_filtered_native_progress import checked, close, pin, require


def verified_replay(bank):
    flags = {"filtered_wang_verified_intrinsic_bank_v1": "baseline_selected_replay_passed",
             "filtered_wang_verified_exploratory_intrinsic_bank_v1": "baseline_working_replay_passed"}
    require(bank.get("schema") in flags, "Only the two registered intrinsic bank schemas are accepted")
    require(bank.get("status") == "independently_verified_native_bank"
            and bank.get(flags[bank["schema"]]) is True, "The schema-specific reference replay did not pass")


def human_cells(target, sources):
    receipt = target["input_pins"]["dataset"]
    require(pin(receipt["path"]) == receipt, "Selected human CSV changed")
    sources[receipt["path"]] = receipt
    groups = {endpoint: defaultdict(lambda: defaultdict(list)) for endpoint in ("accuracy", "DT")}
    people, images, trials = set(), set(), set()
    with Path(receipt["path"]).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            index, label, noise = int(row["vision_sample_index"]), int(row["true_label_vision"]), float(row["noise_level"])
            require(row["task"] == target["task"] and row["class_name"] == target["classes"][label]
                    and target["image_metadata"][str(index)] == [row["source_id"], noise, label]
                    and row["trial_id"] not in trials, "Human row alignment differs")
            people.add(row["subject_id"])
            images.add(index)
            trials.add(row["trial_id"])
            for endpoint, flag, field in (("accuracy", "valid_choice", "choice_vision"),
                                          ("DT", "valid_DT", "decision_time_s")):
                require(row[flag] in ("True", "False"), "Explicit endpoint flags required")
                if row[flag] == "True":
                    value = float(int(row[field]) == label) if endpoint == "accuracy" else float(row[field])
                    require(math.isfinite(value) and (endpoint == "accuracy" or value > 0), "Invalid valid endpoint")
                    groups[endpoint][noise, label][row["subject_id"]].append(value)
    require(len(people) == target["participants"] == 20 and images == set(range(target["images"]))
            and len(trials) == target["observations"], "Complete selected human cohort required")
    cells, delta = [], 0.0
    for cell in target["cells"]:
        key = cell["noise_level"], cell["label"]
        result = dict(noise_level=key[0], label=key[1])
        for endpoint in ("accuracy", "DT"):
            require(set(groups[endpoint][key]) == people, "Every cell must retain the same people")
            values = [fmean(groups[endpoint][key][person]) for person in sorted(people)]
            require(len(values) == 20, "Every cell must contain all 20 people")
            mean = fmean(values)
            expected = cell["choice"][key[1]] if endpoint == "accuracy" else cell["DT"]
            delta = max(delta, close(mean, expected, "Human mean does not reproduce target"))
            count = sum(len(v) for v in groups[endpoint][key].values())
            require(count == cell["valid_observations"]["choice" if endpoint == "accuracy" else "DT"],
                    "Endpoint support differs")
            result[endpoint] = dict(mean=mean, SEM=stdev(values)/math.sqrt(20), person_means=values, observations=count)
        cells.append(result)
    return cells, delta


def native_cells(target, clock, rows, score):
    require(score["repeats"] == [0, 1, 2] and score["complete_coverage"] and score["actual_native_objective"]
            and score["DT_offset_s"] == clock["DT_offset_s"], "Complete actual R3 with the fixed clock required")
    require(len(rows) == 3*target["images"] and len(score["conditions"]) == len(target["cells"]),
            "Wrong R3 support")
    seen, grouped = set(), defaultdict(list)
    for row in rows:
        pair = row["index"], row["repeat"]
        require(pair not in seen and row["repeat"] in (0, 1, 2)
                and target["image_metadata"][str(row["index"])] == [row["source_id"], row["noise_level"], row["label"]],
                "Native image/repeat/class/noise alignment differs")
        seen.add(pair)
        grouped[row["noise_level"], row["label"]].append(row)
    require(seen == {(i, r) for i in range(target["images"]) for r in (0, 1, 2)}, "Incomplete actual R3")
    cells, delta = [], 0.0
    for human, saved in zip(target["cells"], score["conditions"], strict=True):
        key = human["noise_level"], human["label"]
        require(key == (saved["noise_level"], saved["label"]), "Scored condition order differs")
        part = grouped[key]
        valid = [r for r in part if r["choice"] >= 0]
        require(valid and len(part) == 108, "Expected 36 images per condition and actual measurable DT")
        means = dict(accuracy=sum(r["choice"] == key[1] for r in part)/len(part),
                     DT=fmean(r["L_s"]+clock["DT_offset_s"] for r in valid))
        delta = max(delta, close(means["accuracy"], saved["model_accuracy"], "Native accuracy centre differs"),
                    close(means["DT"], saved["model"]["DT"], "Native DT centre differs"))
        repeats = {"accuracy": [], "DT": []}
        for rep in (0, 1, 2):
            subset = [r for r in part if r["repeat"] == rep]
            unique = [r for r in subset if r["choice"] >= 0]
            require(len(subset) == 36 and unique, "Each actual repeat must be complete and have measurable DT")
            repeats["accuracy"].append(sum(r["choice"] == key[1] for r in subset)/36)
            repeats["DT"].append(fmean(r["L_s"]+clock["DT_offset_s"] for r in unique))
        cells.append(dict(noise_level=key[0], label=key[1], **{
            name: dict(mean=means[name], SEM=stdev(v)/math.sqrt(3), repeat_means=v)
            for name, v in repeats.items()}))
    acc = fmean(abs(c["accuracy"]["mean"]-h["choice"][h["label"]]) for c, h in zip(cells, target["cells"], strict=True))
    dt = fmean(abs(c["DT"]["mean"]-h["DT"]) for c, h in zip(cells, target["cells"], strict=True))
    delta = max(delta, close(acc, score["metrics"]["accuracy_mae"], "Accuracy MAE differs"),
                close(dt, score["metrics"]["DT_mean_mae_s"], "DT MAE differs"),
                close(max(acc/target["margins"]["accuracy"], dt/target["margins"]["DT"]),
                      score["objective"]["J"], "Objective differs"))
    return cells, delta


def collect(prepared_path, bank_path, qualification_path):
    sources = {}
    prepared = checked(pin(prepared_path), sources)
    bank = checked(pin(bank_path), sources)
    review = checked(pin(qualification_path), sources)
    verified_replay(bank)
    task = bank["source_identity"]["task"]
    require(task in ("3class", "4class") and len(bank["records"]) == 2
            and all(record["task"] == task for record in bank["records"]),
            "A verified two-arm native circuit bank is required")
    target = checked(prepared["tasks"][task]["target"], sources)
    clock = checked(prepared["tasks"][task]["reference_lock"], sources)
    require(target["task"] == review["task"] == task and target["target_sha256"] == review["target_sha256"]
            and clock["DT_slope"] == 1. and not clock["fitted_DT_regression"], "Task, target or fixed clock differs")
    human, maximum_delta = human_cells(target, sources)
    arms = []
    for record, score_key in zip(bank["records"], ("aggregate_reference", "aggregate_candidate"), strict=True):
        require(record["repeat_ids"] == [0, 1, 2] and record["native_controls_eligible"], "Actual eligible R3 record required")
        checked(record["native_validation"], sources)
        rows = checked(record["endpoints"], sources)
        cells, delta = native_cells(target, clock, rows, review[score_key])
        maximum_delta = max(maximum_delta, delta)
        arms.append(dict(id=record["id"], parameters=record["intrinsic_parameters"], cells=cells,
                         metrics=review[score_key]["metrics"], J=review[score_key]["objective"]["J"]))
    return dict(task=task, classes=target["classes"], images=target["images"], observations=target["observations"],
                noise_levels=target["noise_levels"], human=human, native=arms, DT_offset_s=clock["DT_offset_s"],
                accuracy_margin=target["margins"]["accuracy"], maximum_score_absolute_difference=maximum_delta,
                pooled_weighting="Equal class weights within each noise level; person/repeat labels aligned across cells.",
                sampling_design=review.get("sampling_design", review.get("working_head_theta0", {}).get("sampling_design")),
                sources=list(sources.values()), accepted=False, confidence_evaluated=False)


def render(data, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    k = len(data["classes"])
    for pooled in (False, True):
        figure, axes = plt.subplots(1 if pooled else k, 2, figsize=(13, 8 if pooled else 3*k+2), squeeze=False, sharex=True, sharey="col")
        figure.subplots_adjust(left=.09, right=.98, top=.77 if pooled else .83, bottom=.25 if pooled else .16, hspace=.36, wspace=.23)
        figure.suptitle(f"{k}-choice task | measured native R3 circuit comparison", y=.98, fontsize=18, fontweight="bold")
        figure.text(.53, .935 if pooled else .94, f"{data['images']} images × 3 actual streams · 20 people · selected DT3+C1 cohort", ha="center")
        ref, candidate = data["native"]
        figure.text(.53, .89 if pooled else .905, f"Accuracy MAE: {100*ref['metrics']['accuracy_mae']:.2f} → {100*candidate['metrics']['accuracy_mae']:.2f} pp | HH limit {100*data['accuracy_margin']:.2f} pp", ha="center")
        styles = [(data["human"], "Human", "#182a3b", "o", "-"),
                  (ref["cells"], "Fixed input + reference circuit", "#89929e", "^", "--"),
                  (candidate["cells"], "Same input + tested circuit", "#008d99", "s", "--")]
        handles = []
        for row in range(1 if pooled else k):
            for col, endpoint in enumerate(("accuracy", "DT")):
                ax = axes[row, col]
                for cells, title, color, marker, line in styles:
                    selected = sorted((c for c in cells if pooled or c["label"] == row), key=lambda c: c["noise_level"])
                    values, errors = [], []
                    for noise in data["noise_levels"]:
                        part = [c[endpoint] for c in selected if c["noise_level"] == noise]
                        values.append(fmean(c["mean"] for c in part))
                        field = "person_means" if title == "Human" else "repeat_means"
                        draws = [fmean(v) for v in zip(*(c[field] for c in part), strict=True)]
                        errors.append(stdev(draws)/math.sqrt(len(draws)))
                    factor = 100 if endpoint == "accuracy" else 1
                    artist = ax.errorbar([100*n for n in data["noise_levels"]], [factor*v for v in values],
                        yerr=[factor*v for v in errors], color=color, marker=marker, linestyle=line,
                        linewidth=1.9, markersize=5, capsize=3, elinewidth=1.1, label=title)
                    if row == 0 and col == 0:
                        handles.append(artist)
                ax.set_title(("Pooled (equal class weights)" if pooled else data["classes"][row].capitalize())+" · "+("choice accuracy" if endpoint == "accuracy" else "mean DT"))
                ax.grid(color="#d9dde3", alpha=.6, linewidth=.7)
                ax.set_xticks([100*n for n in data["noise_levels"]])
                ax.set_ylabel("Correct responses (%)" if endpoint == "accuracy" else "Reported DT (s)")
                if endpoint == "accuracy":
                    ax.set_ylim(0, 104)
                    ax.axhline(100/k, color="#aab0b8", linestyle=":", linewidth=1)
                if pooled or row == k-1:
                    ax.set_xlabel("Gray-pixel noise (%)")
        time_top = max(1., math.ceil(10*max(c["DT"]["mean"]+c["DT"]["SEM"]
                       for cells, *_ in styles for c in cells))/10)
        for row_axes in axes:
            row_axes[1].set_ylim(0, time_top)
        figure.legend(handles, [s[1] for s in styles], loc="upper center", bbox_to_anchor=(.53, .855 if pooled else .88), ncol=3, frameon=False)
        bottom = .175 if pooled else .108
        figure.text(.09, bottom, "Bars: human between-person SEM (20 people); native descriptive SEM across 3 actual repeat means.", fontsize=9, color="#4b5868")
        design = "W0 repeats rotate one master-seed stream bank; these are not three independent master seeds." if k == 4 else "K3 repeats use three actual master seeds; neural and human uncertainty are shown separately."
        figure.text(.09, bottom-.032 if pooled else bottom-.025, design, fontsize=9, color="#4b5868")
        figure.text(.09, bottom-.064 if pooled else bottom-.050, f"DT: fixed +{1000*data['DT_offset_s']:.2f} ms, slope 1. Ties/omissions stay errors; DT requires unique decisions.", fontsize=9, color="#4b5868")
        figure.text(.09, bottom-.096 if pooled else bottom-.075, "Descriptive fit of the same filtered cohort; tested candidate is not a final accepted R10 model. No new fit or selection.", fontsize=9, color="#96421f")
        for ext in ("png", "svg"):
            figure.savefig(output/f"{data['task']}_native_R3_{'pooled' if pooled else 'by_class'}.{ext}", dpi=170, facecolor="white")
        plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prepared", "bank", "qualification", "output"):
        parser.add_argument("--"+name, required=True, type=Path)
    args = parser.parse_args()
    require(not args.output.exists(), "Use a fresh immutable figure directory")
    data = collect(args.prepared, args.bank, args.qualification)
    args.output.mkdir(parents=True)
    (args.output/"plot_data.json").write_text(json.dumps(data, indent=2)+"\n", encoding="utf8")
    render(data, args.output)
    manifest = dict(schema="filtered_native_intrinsic_R3_figures_v1", code=pin(__file__),
                    maximum_score_absolute_difference=data["maximum_score_absolute_difference"],
                    files=[pin(p) for p in args.output.iterdir()], no_new_fit_or_simulation=True, accepted=False)
    (args.output/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf8")
    print(json.dumps(dict(output=str(args.output), files=len(manifest["files"]), maximum_score_absolute_difference=data["maximum_score_absolute_difference"])))


if __name__ == "__main__":
    main()
