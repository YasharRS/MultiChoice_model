"""Render sealed held-source Wang curves and export accepted native R10 settings locally."""

from argparse import ArgumentParser
from pathlib import Path
import json
import math

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from behavioral.research.roshan_native_protocol import at_threshold
from behavioral.research.wang_accuracy_dt_stage import (
    NOISES, activity_identity, image_ids_for_phase, verify_compact_plan,
)
from tools import fit_postlock_wang_confidence as confidence
from tools.final_wang_kaggle_gpu import native_geometry, trial_identity
from tools.finalize_wang_accuracy_dt_held import FINAL_SCHEMA, LOCK_SCHEMA, R10
from tools.plan_wang_accuracy_dt_search import BANK_SCHEMA
from tools.propose_final_wang_fit import bind, checked, circuit, require, save


CURVES_SCHEMA = "wang_accuracy_dt_held_curves_v1"
RELEASE_SCHEMA = "wang_accuracy_dt_500ms_parameter_release_v1"
TASKS = {"3class": "t11", "4class": "W0"}
ARMS = ("human", "reference", "candidate", "no_image")
NATIVE_ARMS = ARMS[1:3]
SCORED_ARMS = ARMS[1:]
STATUSES = {"held_wang_fit_accepted", "held_wang_fit_rejected"}
LIMITS = {"accuracy": (0., 1.), "DT_s": (0., math.inf), "confidence": (0., 100.)}
BLOCK_LIMITS = {"human": 20, "reference": 10, "candidate": 10, "no_image": 0}
UNCERTAINTY = {
    "statistic": "descriptive_SEM_across_finite_block_means",
    "human_blocks": "participants",
    "native_blocks": "actual_matched_neural_repeats",
    "no_image_blocks": "deterministic_TRAIN_summary",
}
STYLES = {
    "human": dict(color="#172d42", marker="o", linestyle="-", linewidth=1.9),
    "reference": dict(color="#746b84", marker="s", linestyle="--", linewidth=1.35),
    "candidate": dict(color="#087f85", marker="D", linestyle="-", linewidth=1.65),
    "no_image": dict(color="#a36e37", marker="^", linestyle=":", linewidth=1.35),
}


def series(document, endpoint, rows, max_blocks):
    shape = (rows, len(NOISES))
    arrays = {}
    for key in ("mean", "sem", "blocks"):
        values = np.asarray(document[key], dtype=object)
        require(values.shape == shape, "Expected pooled-first class rows with five noise levels")
        if key == "blocks":
            require(all(type(x) is int and 0 <= x <= max_blocks for x in values.flat),
                    "Uncertainty block counts exceed this arm's available participants or repeats")
        else:
            lower, upper = LIMITS[endpoint] if key == "mean" else (0., math.inf)
            require(all(x is None or (type(x) in (int, float) and math.isfinite(x) and lower <= x <= upper)
                        for x in values.flat), "Curve data must be finite in the registered endpoint units")
        arrays[key] = np.asarray(values, dtype=float)
    require(np.allclose(arrays["mean"][0], arrays["mean"][1:].mean(axis=0), rtol=0., atol=1e-12, equal_nan=True),
            "Pooled means must give each true class equal weight")
    has_error = np.isfinite(arrays["sem"])
    require(not np.any(has_error & (~np.isfinite(arrays["mean"]) | (arrays["blocks"] < 2))),
            "An SEM requires a measured mean and at least two blocks")
    return arrays


def conditions(rows, classes):
    expected = [(label, noise) for label in range(len(classes)) for noise in NOISES]
    keyed = {(row["label"], row["noise_level"]): row for row in rows}
    require(len(rows) == len(expected) and set(keyed) == set(expected),
            "The held report must contain every registered class and noise cell once")
    return [keyed[key] for key in expected]


def agree(table, values, classes):
    means = np.asarray(values, dtype=float).reshape(len(classes), len(NOISES))
    require(np.allclose(table["mean"][1:], means, rtol=0., atol=1e-12, equal_nan=True),
            "Curve means disagree with their independently scored held report")


def verified_confidence(curves, report, lock, plotted):
    pin = curves.get("confidence")
    if pin is None:
        return {"status": "unavailable"}
    scored = checked(pin)
    map_pin = scored["confidence_lock"]
    mapping = checked(map_pin)
    choice_pin = mapping["choice_lock"]
    decision = checked(choice_pin)
    info = report.get("confidence", {})
    require(scored["schema"] == confidence.SCORE_SCHEMA and scored["task"] == curves["task"]
            and scored["status"] in {"held_scored", "incomplete_held_confidence_cell_coverage"}
            and scored["selection_reopened"] is False and scored["native_choices_modified"] is False
            and mapping["schema"] == confidence.CONFIDENCE_SCHEMA and mapping["status"] == "confidence_locked"
            and mapping["task"] == curves["task"] and scored["choice_lock"] == choice_pin
            and decision["schema"] == confidence.CHOICE_SCHEMA and decision["train_lock"] == curves["train_lock"]
            and decision["confidence_used_in_selection"] is False
            and decision["parameters"] == lock["candidate_parameters"]
            and decision["threshold_hz"] == lock["candidate_threshold_hz"]
            and decision["held_native_sha256"] == scored["held_native_sha256"]
            and scored["held_identity"]["image_indices"] == lock["split"]["held_image_ids"]
            and scored["map_family"] == mapping["map"]["kind"]
            and (not info or info.get("held_report") == pin),
            "Held confidence must belong to the same choice lock and its TRAIN-fitted mapping")
    classes = curves["classes"]
    rows = conditions(scored["summary"]["cells"], classes)
    for arm, field in (("human", "human_mean"), ("candidate", "model_mean")):
        agree(plotted[arm]["confidence"], [row[field] for row in rows], classes)
    return dict(status=scored["status"], held_report=pin, lock=map_pin, map=mapping["map"])


def load_fit(path, expected_sha256=None):
    curves_pin = bind(path)
    require(expected_sha256 is None or curves_pin["sha256"] == expected_sha256,
            "Held curve SHA256 differs from the supplied receipt")
    curves = checked(curves_pin)
    task = curves["task"]
    require(curves["schema"] == CURVES_SCHEMA and task in TASKS and tuple(curves["noise_levels"]) == NOISES,
            "Supply exact sealed held curves for the registered 500 ms study")
    train_pin, report_pin = curves["train_lock"], curves["held_accuracy_dt"]
    report, lock = checked(report_pin), checked(train_pin)
    require(report["schema"] == FINAL_SCHEMA and report["status"] in STATUSES
            and report["accepted"] is (report["status"] == "held_wang_fit_accepted")
            and report["actual_repeats"] == list(R10) and report["held_human_outcomes_used"] is True
            and report["training_selection_reopened"] is False
            and report["train_lock"] == train_pin and report["task"] == lock["task"] == task
            and lock["schema"] == LOCK_SCHEMA and lock["status"] == "train_choice_frozen"
            and lock["held_human_outcomes_used"] is False and lock["confidence_in_selection"] is False
            and report["parameters"] == lock["candidate_parameters"]
            and report["threshold_hz"] == lock["candidate_threshold_hz"] and report["DT_offset_s"] == lock["DT_offset_s"],
            "Held report must be a scored R10 comparison of the frozen TRAIN setting")
    comparison = report["comparison"]
    accepted = (comparison["J"] is not None
                and all(comparison["endpoints_within_pooled_human_margins"].values())
                and all(comparison["matched_reference_choice_guards"].values())
                and comparison["joint_better_than"]["no_image"])
    require(report["accepted"] is accepted, "Held verdict disagrees with its registered acceptance checks")

    registration = checked(lock["registration"])
    base = registration["tasks"][task]
    preflight = checked(lock["preflight"])
    require(preflight["registration"] == lock["registration"]
            and lock["split"] == base["split"]
            and bind(base["capsule"]["path"]) == base["capsule"],
            "Release requires the registered preflight, source split, and unchanged sensory capsule")
    plan = checked(lock["paired_plan"])
    plan_id = verify_compact_plan(plan, task)
    classes = curves["classes"]
    target = checked(lock["train_target"])
    require(classes == target["classes"] and len(classes) == int(task[0])
            and tuple(target["noise_levels"]) == NOISES
            and report["held_stimuli"] == len(lock["split"]["held_image_ids"])
            and plan_id["registration_sha256"] == lock["registration"]["sha256"],
            "Class labels, held coverage, or the registration of the paired seed/slot plan changed")
    geometry = native_geometry(base, task)
    physical = base["native_protocol"]
    require(geometry["geometry_sha256"] == lock["geometry_sha256"] and physical["threshold_hz"] == 25.
            and physical["stimulus_duration_ms"] == 500. and physical["rate_dose"] == "preserve_expected_events",
            "Release must retain the full native geometry and registered 500 ms sensory input")

    trials, native_requests = [], {}
    full_indices = image_ids_for_phase(plan, "all")
    for arm in NATIVE_ARMS:
        parameters = circuit(lock[f"{arm}_parameters"]).to_dict()
        threshold = lock[f"{arm}_threshold_hz"]
        logical = at_threshold(physical, threshold)
        bank = checked(report[arm])
        require(bank["schema"] == BANK_SCHEMA and bank["status"] == "independently_verified_native_bank"
                and bank["native_controls_eligible"] is True and bank["task"] == task
                and bank["phase"] == "all" and bank["image_ids"] == full_indices
                and bank["registration"] == lock["registration"] and bank["repeat_ids"] == list(R10)
                and bank["geometry_sha256"] == geometry["geometry_sha256"]
                and bank["paired_plan"]["sha256"] == lock["paired_plan"]["sha256"]
                and bind(bank["paired_plan"]["path"]) == bank["paired_plan"]
                and bank["parameters"] == parameters and bank["threshold_hz"] == threshold
                and bank["protocol_sha256"] == logical["protocol_sha256"]
                and bank["physical_trial_identity"] == activity_identity(
                    parameters, geometry, physical, plan["phase_manifest_sha256"])
                and bank["trial_identity"] == trial_identity(parameters, geometry, logical)
                and bind(bank["endpoints"]["path"]) == bank["endpoints"],
                "R10 bank does not match the release's physical streams, parameters, or readout")
        native_requests[arm] = bank["requests"]
        checked(native_requests[arm])
        trials.append(dict(id=arm, parameters=parameters, repeat_ids=list(R10),
                           threshold_hz=threshold, thresholds_hz=[threshold]))

    endpoints, uncertainty = curves["arms"], curves["uncertainty"]
    require(set(endpoints) == set(ARMS) and all(uncertainty.get(k) == v for k, v in UNCERTAINTY.items()),
            "Supply every comparison arm and the registered uncertainty units")
    plot_data = {}
    for arm, available in endpoints.items():
        keys = {"accuracy", "DT_s"}
        if curves.get("confidence") is not None and arm in ("human", "candidate"):
            keys.add("confidence")
        require(set(available) == keys, "Only verified human and selected Wang confidence may accompany the comparison")
        plot_data[arm] = {name: series(available[name], name, len(classes)+1, BLOCK_LIMITS[arm]) for name in keys}
    for arm in SCORED_ARMS:
        rows = conditions(report["held_arms"][arm]["conditions"], classes)
        for side, data in (("human", plot_data["human"]), ("model", plot_data[arm])):
            agree(data["accuracy"], [row[f"{side}_accuracy"] for row in rows], classes)
            agree(data["DT_s"], [row[side]["DT"] for row in rows], classes)
    confidence_info = verified_confidence(curves, report, lock, plot_data)

    release = dict(schema=RELEASE_SCHEMA, status=report["status"], accepted=accepted, task=task, input=TASKS[task],
                   classes=classes, total_neurons=geometry["total_neurons"], parameters=report["parameters"],
                   threshold_hz=report["threshold_hz"], DT_offset_s=report["DT_offset_s"],
                   actual_repeats=list(R10), held_stimuli=report["held_stimuli"],
                   independent_population_validation=False, comparison=comparison, confidence=confidence_info,
                   registration=lock["registration"], preflight=lock["preflight"], source_capsule=base["capsule"],
                   geometry=geometry, paired_plan=lock["paired_plan"], phase_manifest_sha256=plan["phase_manifest_sha256"],
                   native_protocol=physical, selected_readout=at_threshold(physical, report["threshold_hz"]),
                   train_lock=train_pin, held_accuracy_dt=report_pin, held_curves=curves_pin,
                   reference_R10=report["reference"], candidate_R10=report["candidate"],
                   native_requests=native_requests, uncertainty=uncertainty)
    if trials[0]["parameters"] == trials[1]["parameters"] and trials[0]["threshold_hz"] == trials[1]["threshold_hz"]:
        trials = [trials[1]]
    return release, plot_data, trials


def draw_curve(ax, noise, row, data, arm, label, scale):
    means, sem = data["mean"][row] * scale, data["sem"][row] * scale
    style = STYLES[arm]
    ax.plot(noise, means, markersize=3.6, label=label, **style)
    available = np.isfinite(means) & np.isfinite(sem)
    if available.any():
        ax.errorbar(noise[available], means[available], yerr=sem[available], fmt="none",
                    color=style["color"], linewidth=.9, capsize=2.3, alpha=.9)


def render(model, data, path, *, confidence_panel=False):
    names = ["Pooled", *[label.title() for label in model["classes"]]]
    noise = np.asarray(NOISES) * 100
    columns = ("confidence",) if confidence_panel else ("accuracy", "DT_s")
    arms = ("human", "candidate") if confidence_panel else ARMS
    labels = dict(human="Human", reference="Wang reference", candidate="Selected Wang",
                  no_image="No-image control")
    axis_titles = dict(accuracy="Choice accuracy (%)", DT_s="Mean decision time (ms)",
                       confidence="Confidence (0–100)")
    state = "Accepted accuracy and DT fit" if model["accepted"] else "Accuracy and DT criteria not met"
    confidence_status = model["confidence"]["status"]
    if confidence_panel:
        scope = f"Mapping fitted on TRAIN  ·  {model['held_stimuli']} held images"
        if confidence_status == "incomplete_held_confidence_cell_coverage":
            scope += "  ·  Incomplete coverage"
    else:
        scope = f"{state}  ·  {model['held_stimuli']} held images  ·  10 paired native repeats"
        if confidence_status == "unavailable":
            scope += "  ·  Held confidence unavailable"
    fig, axes = plt.subplots(len(names), len(columns), figsize=(5.1 * len(columns) + 1.2, 1.48 * len(names) + 2.2),
                             sharex=True, sharey="col", squeeze=False)
    try:
        title = "Held-source confidence" if confidence_panel else "Held-source accuracy and decision time"
        fig.text(.08, .985, f"{model['input']}  |  {title}", va="top", fontsize=18, weight="bold", color="#172d42")
        fig.text(.08, .936, scope, va="top", fontsize=9.3, color="#415565")
        for r, name in enumerate(names):
            for c, endpoint in enumerate(columns):
                ax = axes[r, c]
                factor = {"accuracy": 100., "DT_s": 1000., "confidence": 1.}[endpoint]
                for arm in arms:
                    draw_curve(ax, noise, r, data[arm][endpoint], arm, labels[arm], factor)
                ax.xaxis.set_ticks(noise)
                ax.grid(axis="y", color="#e1e6ea", linewidth=.8)
                ax.spines[["top", "right"]].set_visible(False)
                ax.tick_params(colors="#415565", labelsize=9)
                if r == 0:
                    ax.set_title(axis_titles[endpoint], fontsize=10, loc="left", pad=5, weight="bold")
                if c == 0:
                    ax.set_ylabel(name, fontsize=9, weight="semibold")
                if r == len(names)-1:
                    ax.set_xlabel("Image noise (%)", fontsize=9)
        for c, endpoint in enumerate(columns):
            if endpoint in ("accuracy", "confidence"):
                low, high = axes[0, c].get_ylim()
                axes[0, c].set_ylim(min(low, 0), max(high, 100))
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(.074, .912),
                   frameon=False, ncol=len(arms), fontsize=8.9)
        note = "Bars show participant SEM for humans and repeat SEM for Wang. Gaps indicate missing means."
        if not confidence_panel:
            note += " The no-image control uses a fixed TRAIN summary."
        fig.text(.08, .016, note, fontsize=7.9, color="#415565")
        fig.subplots_adjust(left=.13, right=.97, bottom=.095, top=.825, hspace=.31, wspace=.23)
        with path.open("xb") as destination:
            fig.savefig(destination, format="png", dpi=170)
    finally:
        plt.close(fig)
    return bind(path)


def export(curves_path, output, *, expected_sha256=None):
    model, data, trials = load_fit(curves_path, expected_sha256)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    name = model["input"]
    model["plots"] = {"accuracy_dt": render(model, data, output / f"{name}_held_accuracy_dt.png")}
    if model["confidence"]["status"] != "unavailable":
        model["plots"]["confidence"] = render(model, data, output / f"{name}_held_confidence.png", confidence_panel=True)
    if model["accepted"]:
        trial_pin = save(output / f"{name}_wang500_trials.json", trials)
        model["native_R10_trials"] = trial_pin
        model["local_prepare_argv"] = [
            "python", "-m", "tools.deploy_wang_accuracy_dt", "prepare",
            "--preflight", model["preflight"]["path"], "--task", model["task"],
            "--phase", "all", "--trials", trial_pin["path"], "--root", "<fresh_local_output>",
        ]
        model["reproduction"] = (
            "Use a checkout with the attested native code and the unchanged local preflight/capsule. "
            "The local prepare command builds a private notebook only. To use a verified owned alternative "
            "input route, append --input-route <receipt>. Production runs and publication are separate actions. "
            "DT and confidence are applied downstream and are not runtime circuit parameters."
        )
        filename = f"{name}_wang500_parameters.json"
    else:
        filename = f"{name}_wang500_rejected_setting.json"
    return save(output / filename, model)


def main():
    cli = ArgumentParser(description=__doc__, epilog=(
        "Plots use the saved means and SEM values. An accepted report also exports a trials file for "
        "python -m tools.deploy_wang_accuracy_dt prepare --phase all --trials FILE. "
        "This command neither submits a notebook nor publishes model artifacts."
    ))
    cli.add_argument("curves", type=Path, help="Path to the sealed held_curves.json for one task")
    cli.add_argument("--sha256", help="Optional expected digest from the held-curves producer")
    cli.add_argument("--output", type=Path, required=True, help="Local destination with no existing release for this task")
    args = cli.parse_args()
    print(json.dumps(export(args.curves, args.output, expected_sha256=args.sha256)))


if __name__ == "__main__":
    main()
