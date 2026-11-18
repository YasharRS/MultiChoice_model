"""Plot pinned K3 R1 native progress; never fit, simulate, or call a service.

Human means and between-person SEMs are reconstructed locally from the selected
CSV using endpoint-specific flags. Native curves come from checked score files;
their accuracy and additive-clock DT are independently checked against endpoints.
Only new files in a previously nonexistent output directory are written.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean, stdev


NOISES = [0.68, 0.74, 0.8, 0.86, 0.92]
TOLERANCE = 1e-12
MAX_BYTES = 2 * 1024 * 1024


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pin(path):
    path = Path(path).resolve()
    raw = path.read_bytes()
    return dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def checked(receipt, sources):
    actual = pin(receipt["path"])
    require(actual["sha256"] == receipt["sha256"]
            and actual["bytes"] == receipt.get("bytes", actual["bytes"]),
            "Changed pinned source: " + actual["path"])
    sources[actual["path"]] = actual
    return json.loads(Path(actual["path"]).read_text(encoding="utf-8-sig"))


def close(a, b, message):
    delta = abs(a - b)
    require(delta <= TOLERANCE, message)
    return delta


def human_cells(target, sources):
    receipt = target["input_pins"]["dataset"]
    actual = pin(receipt["path"])
    require(actual == receipt, "Selected human CSV pin changed")
    sources[actual["path"]] = actual
    grouped = {name: defaultdict(lambda: defaultdict(list)) for name in ("accuracy", "DT")}
    people, images, trials = set(), set(), set()
    counts = defaultdict(int)
    with Path(actual["path"]).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            label = int(row["true_label_vision"])
            noise = float(row["noise_level"])
            index = int(row["vision_sample_index"])
            subject = row["subject_id"]
            require(row["task"] == "3class" and row["class_name"] == target["classes"][label]
                    and target["image_metadata"][str(index)] == [row["source_id"], noise, label]
                    and row["trial_id"] not in trials, "Human row identity mismatch")
            people.add(subject)
            images.add(index)
            trials.add(row["trial_id"])
            key = noise, label
            for endpoint, flag, field in (("accuracy", "valid_choice", "choice_vision"),
                                          ("DT", "valid_DT", "decision_time_s")):
                require(row[flag] in ("True", "False"), "Explicit endpoint validity required")
                if row[flag] == "False":
                    continue
                value = (float(int(row[field]) == label) if endpoint == "accuracy"
                         else float(row[field]))
                require(math.isfinite(value) and (endpoint == "accuracy" or value > 0),
                        "Invalid endpoint-valid value")
                grouped[endpoint][key][subject].append(value)
                counts[endpoint] += 1
    require(len(people) == target["participants"] == 20
            and images == set(range(target["images"])) == set(range(540))
            and len(trials) == target["observations"] == 10785
            and counts["accuracy"] == target["endpoint_valid_counts"]["choice"] == 10785
            and counts["DT"] == target["endpoint_valid_counts"]["DT"] == 10785,
            "Full selected human cohort/endpoint counts changed")
    cells, maximum_delta = [], 0.0
    for cell in target["cells"]:
        key = cell["noise_level"], cell["label"]
        result = dict(noise_level=key[0], label=key[1])
        for endpoint, expected in (("accuracy", cell["choice"][key[1]]), ("DT", cell["DT"])):
            per_person = [fmean(values) for values in grouped[endpoint][key].values()]
            require(len(per_person) == 20, "Twenty people required in every endpoint cell")
            mean = fmean(per_person)
            maximum_delta = max(maximum_delta, close(mean, expected, "Human mean differs from target"))
            result[endpoint] = dict(mean=mean, SEM=stdev(per_person)/math.sqrt(len(per_person)),
                                    participants=len(per_person),
                                    observations=sum(map(len, grouped[endpoint][key].values())))
            expected_count = cell["valid_observations"]["choice" if endpoint == "accuracy" else "DT"]
            require(result[endpoint]["observations"] == expected_count, "Human cell count mismatch")
        cells.append(result)
    return cells, dict(participants=len(people), images=len(images), retained_rows=len(trials),
                      endpoint_rows=dict(counts), maximum_target_mean_absolute_difference=maximum_delta)


def native_record(record, target, lock, sources):
    metadata = record["metadata"]
    require(metadata["actual_native_measurement"] is True and metadata["synthetic"] is False
            and metadata["fantasy"] is False and metadata["native_controls_eligible"] is True
            and metadata["native_validated"] is True and metadata["neurons"] == 3000
            and metadata["stimulus_duration_ms"] == 500.0 and metadata["threshold_hz"] == 25.0
            and metadata["geometry_sha256"] == lock["geometry"]["geometry_sha256"]
            and metadata["protocol_sha256"] == lock["native_protocol"]["protocol_sha256"]
            and record["repeat_ids"] == [0], "Verified complete native R1 required")
    bank = checked(record["native_bank"], sources)
    validation = checked(record["native_validation"], sources)
    require(bank["status"] == "independently_verified_native_bank"
            and bank["baseline_replay_passed"] is True
            and validation["actual_native_execution"] is True
            and validation["synthetic"] is False and validation["fantasy"] is False
            and validation["seed_slot_and_full_coverage_verified"] is True,
            "Native verification did not pass")
    bank_row = next(row for row in bank["records"] if row["id"] == record["id"])
    require(bank_row["class_gain_spec"] == record["class_gain_spec"]
            and bank_row["endpoints"] == record["endpoints"]
            and bank_row["native_controls_eligible"] is True, "Native bank record mismatch")
    score = checked(record["score"], sources)
    rows = checked(record["endpoints"], sources)
    require(score["target_sha256"] == target["target_sha256"]
            and score["DT_offset_s"] == lock["DT_offset_s"]
            and score["repeats"] == [0] and score["native_paths"] == len(rows) == 540
            and score["complete_coverage"] is True and score["actual_native_objective"] is True
            and score["confidence_scored"] is False, "Native score identity mismatch")
    grouped, indexes = defaultdict(list), set()
    for row in rows:
        require(row["repeat"] == 0 and row["index"] not in indexes
                and target["image_metadata"][str(row["index"])]
                == [row["source_id"], row["noise_level"], row["label"]], "Native endpoint identity mismatch")
        indexes.add(row["index"])
        grouped[row["noise_level"], row["label"]].append(row)
    require(indexes == set(range(540)), "All 540 native images required")
    cells, accuracy_errors, dt_errors, maximum_delta = [], [], [], 0.0
    for native, human in zip(score["conditions"], target["cells"], strict=True):
        key = human["noise_level"], human["label"]
        require((native["noise_level"], native["label"]) == key, "Native condition order changed")
        part = grouped[key]
        unique = [row for row in part if row["choice"] >= 0]
        require(len(part) == 36 and unique, "Every native cell needs all 36 images and actual DT")
        accuracy = sum(row["choice"] == key[1] for row in part)/len(part)
        dt = fmean(row["L_s"] + lock["DT_offset_s"] for row in unique)
        for left, right in ((accuracy, native["model_accuracy"]), (dt, native["model"]["DT"]),
                            (human["choice"][key[1]], native["human_accuracy"]),
                            (human["DT"], native["human"]["DT"])):
            maximum_delta = max(maximum_delta, close(left, right, "Endpoint reconstruction differs from score"))
        accuracy_errors.append(abs(accuracy - native["human_accuracy"]))
        dt_errors.append(abs(dt - native["human"]["DT"]))
        cells.append(dict(noise_level=key[0], label=key[1], accuracy=accuracy, DT=dt,
                          images=len(part), unique_decisions=len(unique)))
    metrics = dict(accuracy_mae=fmean(accuracy_errors), DT_mean_mae_s=fmean(dt_errors))
    for name, value in metrics.items():
        maximum_delta = max(maximum_delta, close(value, score["metrics"][name], "Score metric mismatch"))
    objective = max(metrics["accuracy_mae"]/target["margins"]["accuracy"],
                    metrics["DT_mean_mae_s"]/target["margins"]["DT"])
    maximum_delta = max(maximum_delta, close(objective, score["objective"]["J"], "Score J mismatch"))
    return dict(id=record["id"], class_gain_spec=record["class_gain_spec"], cells=cells,
                metrics=score["metrics"], J=objective, repeat_ids=[0],
                native_paths=len(rows), maximum_score_absolute_difference=maximum_delta)


def collect(prepared_path, history_path):
    sources = {}
    prepared_receipt, history_receipt = pin(prepared_path), pin(history_path)
    prepared, history = checked(prepared_receipt, sources), checked(history_receipt, sources)
    require(history["prepared_run"] == prepared_receipt and history["task"] == "3class"
            and len(history["records"]) == 3 and history["accepted"] is False
            and prepared["accepted"] is False, "Expected unaccepted three-record K3 progress snapshot")
    target = checked(prepared["tasks"]["3class"]["target"], sources)
    lock = checked(prepared["tasks"]["3class"]["reference_lock"], sources)
    require(target["classes"] == ["cow", "dog", "horse"] and target["noise_levels"] == NOISES
            and target["target_sha256"] == history["target_sha256"]
            and lock["offset_frozen_for_all_candidates"] is True and lock["DT_slope"] == 1.0
            and lock["fitted_DT_regression"] is False
            and lock["fitted_probabilistic_choice_readout"] is False, "Target or additive-clock contract changed")
    for name, receipt in target["input_pins"].items():
        if name != "dataset":
            checked(receipt, sources)
    humans, human_validation = human_cells(target, sources)
    natives = [native_record(record, target, lock, sources) for record in history["records"]]
    reference = next(row for row in natives if row["class_gain_spec"]["coordinates"] == [0., 0.])
    winner = min(natives, key=lambda row: row["J"])
    require(winner["class_gain_spec"]["coordinates"] == [0., .05]
            and reference["id"] == "reference-zero" and winner["id"] == "v2-plus005"
            and lock["baseline_score"]["sha256"] == history["records"][0]["score"]["sha256"],
            "Pinned current R1 winner or reference changed")
    sources[str(Path(__file__).resolve())] = pin(__file__)
    return dict(schema="filtered_K3_native_progress_figure_v1", created_UTC=datetime.now(timezone.utc).isoformat(),
                task="3class", title="Raw native fit | K3", classes=target["classes"], noise_levels=NOISES,
                human=humans, reference=reference, current_R1_winner=winner,
                all_measured_R1_costs=[dict(id=row["id"], J=row["J"], class_gain_spec=row["class_gain_spec"])
                                       for row in natives],
                DT_offset_s=lock["DT_offset_s"], DT_slope=1., fitted_choice_readout=False,
                human_aggregation="Arithmetic within-person cell means, then equal-person arithmetic mean",
                human_uncertainty="Between-person sample standard deviation of the 20 means / sqrt(20)",
                endpoint_flags={"accuracy": "valid_choice", "DT": "valid_DT"},
                native_DT_rule="Mean measured latency + one frozen reference offset; unique decisions only",
                native_accuracy_rule="Correct choices / all 36 images per cell; ties/timeouts retain error mass",
                native_uncertainty="R1 only; no neural-repeat SEM available; R3/R10 validation pending",
                evaluation_scope="Descriptive reconstruction of the same filtered cohort",
                accepted=False, R3_pending_at_snapshot=True, R10_confirmation_pending=True,
                new_simulations=0, new_fits=0, external_API_calls=0,
                validation=dict(tolerance=TOLERANCE, human=human_validation,
                                maximum_native_score_absolute_difference=max(
                                    row["maximum_score_absolute_difference"] for row in natives)),
                sources=sorted(sources.values(), key=lambda row: row["path"]))


def render(data, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MultipleLocator

    ink, muted, teal, gray, grid = "#172F3C", "#536471", "#008A83", "#87939D", "#E4E9EC"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "text.color": ink,
                         "axes.labelcolor": ink, "xtick.color": muted, "ytick.color": muted,
                         "svg.fonttype": "none", "svg.hashsalt": "filtered-K3-native-progress-v1"})
    fig, axes = plt.subplots(3, 2, figsize=(8.4, 9.5), sharex=True, facecolor="white")
    fig.subplots_adjust(left=.115, right=.965, top=.765, bottom=.16, hspace=.25, wspace=.30)
    fig.text(.115, .95, "Raw native fit  |  K3", fontsize=22, weight="bold")
    fig.text(.115, .918, "Filtered same-cohort reconstruction", fontsize=12, color=muted)
    ref, winner = data["reference"], data["current_R1_winner"]
    fig.text(.115, .883, f"Native objective J  {ref['J']:.3f} → {winner['J']:.3f}    |    "
             f"accuracy MAE  {100*ref['metrics']['accuracy_mae']:.2f} → "
             f"{100*winner['metrics']['accuracy_mae']:.2f} pp", fontsize=10)
    fig.text(.115, .858, f"Current R1 DT MAE  {1000*winner['metrics']['DT_mean_mae_s']:.2f} ms"
             "    |    not accepted; R3 validation pending", fontsize=9.5, color=muted)
    fig.legend(handles=[Line2D([], [], color="#15191D", marker="o", markersize=4,
                               label="Human mean ± SEM (20 people)"),
                        Line2D([], [], color=gray, marker="^", markerfacecolor="white", linestyle="--",
                               markersize=4, label="Native reference · R1"),
                        Line2D([], [], color=teal, marker="s", markersize=4,
                               label="Current native winner · R1")],
               loc="upper left", bbox_to_anchor=(.105, .835), ncol=2, frameon=False,
               columnspacing=1.5, handlelength=2.1, fontsize=8.5)
    dt_extents = [cell["DT"]["mean"] + sign*cell["DT"]["SEM"]
                  for cell in data["human"] for sign in (-1, 1)]
    dt_extents.extend(cell["DT"] for model in (ref, winner) for cell in model["cells"])
    low = max(0., math.floor((min(dt_extents)-.018)/.05)*.05)
    high = math.ceil((max(dt_extents)+.018)/.05)*.05
    require(high > low, "Nonempty DT range required")
    for label, name in enumerate(data["classes"]):
        human = [cell for cell in data["human"] if cell["label"] == label]
        for column, endpoint in enumerate(("accuracy", "DT")):
            ax = axes[label, column]
            factor = 100 if endpoint == "accuracy" else 1
            ax.set_axisbelow(True)
            ax.grid(axis="y", color=grid, linewidth=.7)
            for model, color, marker, dash in ((ref, gray, "^", "--"), (winner, teal, "s", "-")):
                cells = [cell for cell in model["cells"] if cell["label"] == label]
                ax.plot(NOISES, [factor*cell[endpoint] for cell in cells], color=color, marker=marker,
                        linestyle=dash, linewidth=1.5, markersize=4.2,
                        markerfacecolor="white" if model is ref else color, zorder=2)
            ax.errorbar(NOISES, [factor*cell[endpoint]["mean"] for cell in human],
                        yerr=[factor*cell[endpoint]["SEM"] for cell in human], color="#15191D",
                        marker="o", markersize=4, linewidth=1.35, elinewidth=1, capsize=2.5, zorder=4)
            ax.set_xlim(.665, .935)
            ax.set_xticks(NOISES, labels=[".68", ".74", ".80", ".86", ".92"])
            if endpoint == "accuracy":
                ax.set_ylim(0, 100)
                ax.set_yticks([0, 25, 50, 75, 100])
                ax.set_ylabel(name.capitalize(), fontsize=11, weight="bold", labelpad=12)
            else:
                ax.set_ylim(low, high)
                ax.yaxis.set_major_locator(MultipleLocator(.1 if high-low > .35 else .05))
            if label == 0:
                ax.set_title("Accuracy (%)" if column == 0 else "Mean decision time (s)",
                             fontsize=11, weight="bold", loc="left", pad=11)
            if label == 2:
                ax.set_xlabel("Noise level", labelpad=8)
            ax.tick_params(length=3, width=.6, labelsize=8.5)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color("#BBC5CC")
                ax.spines[side].set_linewidth(.6)
    fig.text(.115, .097, "540 images · 10,785 retained human choice/DT rows · endpoint-specific validity", fontsize=9)
    fig.text(.115, .073, "Human error bars: between-person SEM. Native curves: R1; no model error bars yet.",
             fontsize=8.7, color=muted)
    fig.text(.115, .051, f"One fixed DT offset (+{data['DT_offset_s']:.6f} s), same for both curves; "
             "no fitted choice readout.", fontsize=8.7, color=muted)
    fig.text(.115, .029, "Winner: dog ×1.05127, horse ×0.95123 (cow unchanged). Neural-repeat SEM awaits R3/R10.",
             fontsize=8.7, color=muted)
    fig.savefig(output/"K3_native_progress.png", dpi=180, facecolor="white")
    fig.savefig(output/"K3_native_progress.svg", facecolor="white")
    plt.close(fig)
    return dict(accuracy_percent_limits=[0, 100], shared_DT_seconds_limits=[low, high],
                human_error_bars="between-person SEM", model_error_bars=None,
                drawn_native_repeat_count=1, no_smoothing_or_interpolation_fit=True)


def run(prepared, history, output):
    data = collect(prepared, history)
    output = output.resolve()
    require(not output.exists(), "Use a new output directory; existing scientific records are not overwritten")
    output.mkdir(parents=True, exist_ok=False)
    data["plot_settings"] = render(data, output)
    caption = (
        "K3 raw native progress: filtered same-cohort reconstruction, not an accepted fit.\n"
        "Rows: cow, dog, horse. Columns: accuracy (%) and mean decision time (s), across five noise levels.\n"
        "Black: equal-person human means ± between-person SEM (20 people), using valid_choice and valid_DT.\n"
        "Gray: zero native reference R1. Teal: current R1 winner, class log-gain coordinates [0, 0.05]\n"
        "(cow ×1, dog ×1.0512710964, horse ×0.9512294245). All 540 images and 10,785 retained human rows.\n"
        f"Both native DT curves use the same frozen additive offset, +{data['DT_offset_s']:.14f} s; slope 1.\n"
        "Native accuracy retains ties/timeouts as errors; DT averages unique measured decisions only.\n"
        "R1 curves have no neural-repeat SEM; that uncertainty awaits actual R3/R10 repeats.\n"
        "No fitted choice readout, new fit, simulation, or external API call. R3 validation pending at snapshot.\n"
        f"Human target mean max absolute difference: {data['validation']['human']['maximum_target_mean_absolute_difference']:.3g}.\n"
        f"Native endpoint/score max absolute difference: {data['validation']['maximum_native_score_absolute_difference']:.3g}.\n"
        f"Validation tolerance: {TOLERANCE:g}. Exact input and output hashes are in manifest.json.\n")
    (output/"caption_and_validation.txt").write_text(caption, encoding="utf-8", newline="\n")
    data["outputs"] = [pin(path) for path in sorted(output.iterdir())]
    data["output_bytes_excluding_manifest"] = sum(row["bytes"] for row in data["outputs"])
    manifest = output/"manifest.json"
    manifest.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)+"\n",
                        encoding="utf-8", newline="\n")
    total = sum(path.stat().st_size for path in output.iterdir())
    require(total < MAX_BYTES, "Figure bundle exceeds 2 MiB limit")
    return dict(output=str(output), total_bytes=total, manifest=pin(manifest),
                human_validation=data["validation"]["human"],
                native_validation=data["validation"]["maximum_native_score_absolute_difference"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.prepared, args.history, args.output), indent=2))


if __name__ == "__main__":
    main()
