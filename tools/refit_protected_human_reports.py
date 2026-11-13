"""Refit mean human reports on the archived t11 and W0 circuits."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import time

from tools.fit_goal38_full_corpus_choice_reporting import TASKS, load_endpoints, observed
import numpy as np
from scipy.optimize import least_squares
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from behavioral.pilot.observation import make_native, predict as previous_predict, quadrature
from behavioral.research.pooled_observation import fit_staged, make_target
from behavioral.research.pooled_protocol import CLASSES, NOISES, read_rows, training_signature
from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.fit_goal38_noise_conditioned_observer import (
    ENDPOINTS, METRICS, WEIGHTS, human_image_means, noise_anchor, pool, standardize_train,
)
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.score_goal38_descriptive_native import GOAL_WORK, WORK, checked, new_path, require
from tools.validate_goal38_reporting_folds import CONTEXTS, partition


REFERENCE_FILES = {
    "reference": ("full_corpus_choice_reporting_registration_03.json",
                  "ff1a4e1405fbae4e15f704724769cc0a33764fdedcb53805470cff5bd8f02fcb"),
    "choice_comparison": ("full_corpus_choice_reporting_03/comparison.json",
                          "9ef38a2dc2606a1d46f868c8ac53453faa41df09cf874adc789f4d4417c616b5"),
    "independent_review": ("full_corpus_choice_reporting_review_01/independent_review.json",
                           "061e402c4dddcf67f89547def28c11c2ce6dbcfe9f753e65861954b041a383ee"),
}
PROTOCOL = "a66fc488cf004c2e5ac901cb6a610832ca799befbf8ab0bbff03d07472541518"
IDENTITIES = {"3class": "t11", "4class": "W0"}
SETTING = {"3class": "joint-2ea97de7c3e9", "4class": "case-baseline"}
FEATURES = ("log_neural_latency", "log1p_decision_gap_Hz", "log_mean_causal_winner_minus_rival")
LIMITS = np.repeat([.7, .7, 2.], len(FEATURES))
TOL = 1e-10
WATCHDOG = 30


def register(output):
    refs = {key: dict(path=str(GOAL_WORK / path), sha256=digest)
            for key, (path, digest) in REFERENCE_FILES.items()}
    for ref in refs.values():
        checked(ref)
    protocol = dict(path=str(WORK / "pooled_human_fit_20261101/protocol_01.json"), sha256=PROTOCOL)
    checked(protocol)
    require(read(checked(refs["choice_comparison"]))["registration"] == refs["reference"]
            and read(checked(refs["independent_review"]))["comparison"] == refs["choice_comparison"],
            "Reviewed archives do not refer to the same choice report")
    output.mkdir()
    return save_new(output / "registration.json", dict(
        schema="t11_w0_noise_trajectory_mean_reports_v1", recorded_at=now(), source=bind(__file__),
        dependencies={**refs, "protocol": protocol}, identities=IDENTITIES, features=FEATURES,
        loss_weights=WEIGHTS, coefficient_bounds=LIMITS.tolist(), watchdog_seconds=WATCHDOG,
        estimand="Balanced arithmetic means, with image-level residuals as a secondary training term.",
        fit="Common functional form, task-specific weights, anchored to ownTRAIN means for each recorded noise level.",
        inference="Neural state through the decision tick and recorded noise; no true label, ID or human outcome.",
        fold_control="Same original source/subject folds; refit both observers only on ownTRAIN. "
                     "An equal-class noise-only report uses identical support. Frozen upstream models retain development history.",
        descriptive_selection="Keep the new observer only if all three full-corpus report MAEs are no worse than the prior "
                              "observer. Keep archived choice probabilities and original ties/timeouts. "
                              "Fold evaluations are diagnostic and never decide the descriptive selection.",
        repetitions_per_stimulus=1, new_neural_paths=0))


def feature_view(rows, k, groups, features):
    native = make_native(rows, k)
    active = [rows[i] for i in native.valid_indices]
    image = np.asarray([r["index"] for r in active], dtype=int)
    condition = {g: i for i, g in enumerate(groups)}
    group = np.asarray([condition[r["noise_level"], r["label"]] for r in active])
    noise = np.asarray([NOISES.index(r["noise_level"]) for r in active])
    weights = native.weights[native.valid_indices]
    totals = np.bincount(group, weights=weights, minlength=len(groups))
    require(native.groups == groups and np.all(totals > 0), "Incomplete original report support")
    mean_log_rates = features[image, 3]
    winners = np.asarray([r["choice"] for r in active])
    is_winner = np.arange(k)[None, :] == winners[:, None]
    mean_gap = (mean_log_rates[np.arange(len(image)), winners]
                - np.max(np.where(is_winner, -np.inf, mean_log_rates), axis=1))
    x = np.column_stack((native.log_latency, native.log_gap, mean_gap))
    require(np.isfinite(x).all(), "Invalid archived causal state")
    return dict(native=native, active=active, image=image, group=group, group_total=totals,
                noise=noise, weights=weights, features=x)


def report_values(theta, design, anchors):
    dt_log_scale, finish_log_scale, confidence_shift = (design @ theta.reshape(3, len(FEATURES)).T).T
    dt = anchors[:, 0] * np.exp(dt_log_scale)
    finish = (anchors[:, 1] - anchors[:, 0]) * np.exp(finish_log_scale)
    confidence = 100 * expit(logit(anchors[:, 2] / 100) + confidence_shift)
    return np.column_stack((dt, dt + finish, confidence))


def fit_observer(train, target, view):
    anchors = noise_anchor(target)
    offset, scale = standardize_train(view["features"], view)
    noise, groups, weights = (view[key] for key in ("noise", "group", "weights"))
    design = (view["features"] - offset[noise]) / scale[noise]
    human = np.column_stack([target.means[k] for k in ENDPOINTS])
    images, inverse = human_image_means(train, view)
    image_total = np.bincount(inverse, weights=weights, minlength=len(images))
    valid = np.isfinite(images)
    norms = np.asarray([target.norms[key] for key in ENDPOINTS])
    group_factor = np.sqrt(WEIGHTS["condition_means"] / human.size)
    image_factor = np.sqrt(WEIGHTS["image_means"] / valid.sum())
    deadline = time.monotonic() + WATCHDOG
    started = time.thread_time()

    def objective(theta):
        if time.monotonic() >= deadline:
            raise TimeoutError("Trajectory calibration watchdog expired")
        values = report_values(theta, design, anchors[noise])
        condition_mean = pool(values, groups, weights, view["group_total"])
        image_mean = pool(values, inverse, weights, image_total)
        return np.r_[group_factor * ((condition_mean - human) / norms).ravel(),
                     image_factor * ((image_mean - images) / norms)[valid],
                     np.sqrt(WEIGHTS["ridge"]) * theta]

    zeros = np.zeros(len(LIMITS))
    initial = objective(zeros)
    zero_loss = float(initial @ initial / 2)
    fit = least_squares(objective, zeros, bounds=(-LIMITS, LIMITS), max_nfev=300,
                        ftol=1e-10, xtol=1e-10, gtol=1e-9)
    converged = (fit.success and np.isfinite(fit.x).all() and np.isfinite(fit.cost)
                 and fit.optimality <= 1e-6 and fit.cost <= zero_loss + 1e-12)
    result = dict(status="converged" if converged else "invalid", message=str(fit.message),
                  zero_loss=zero_loss, loss=float(fit.cost), evaluations=int(fit.nfev),
                  optimality=float(fit.optimality), process_seconds=time.thread_time() - started,
                  anchors=anchors.tolist())
    if converged:
        result.update(weights=fit.x.tolist(), offset=offset.tolist(), scale=scale.tolist())
    return result


def load_task(task, n, human, reference, choice_comparison):
    spec = reference["tasks"][task]
    native = load_endpoints(spec["endpoints"], n)
    require(all(r["task"] == task and r["setting"]["id"] == SETTING[task] for r in native),
            "Wrong protected neural setting")
    archive = read(checked(choice_comparison["results"][task]["result"]))
    with np.load(checked(archive["arrays"]), allow_pickle=False) as source:
        features = source["features"]
        unique = source["valid_paths"]
        probabilities = source["trajectory_and_noise_probabilities_given_unique"]
    k = int(task[0])
    require(features.shape == (n, 4, k) and np.array_equal(unique, [r["choice"] >= 0 for r in native])
            and np.isnan(features[~unique]).all() and np.isfinite(features[unique]).all()
            and probabilities.shape == (unique.sum(), k) and np.all(probabilities >= 0)
            and np.allclose(probabilities.sum(axis=1), 1, atol=TOL, rtol=0),
            "Choice reports or native support changed")
    observed(human, native, k)
    reports = np.zeros((n, k + 2))
    reports[unique, :k] = probabilities
    for i in np.flatnonzero(~unique):
        require(native[i]["tie"] != native[i]["timeout"], "Unexpected missing response state")
        reports[i, k + int(native[i]["timeout"])] = 1
    return native, features, reports


def fit_context(human, native, features, k, norms, archived_observer=None):
    target = make_target(human, k, norms=norms)
    view = feature_view(native, k, target.groups, features)
    start = time.thread_time()
    previous = archived_observer
    if previous is None:
        try:
            previous = fit_staged(target, view["native"], "parametric",
                                  deadline=time.monotonic() + WATCHDOG)
        except TimeoutError as exc:
            previous = dict(status="timed_out", message=str(exc))
    previous = {key: value for key, value in previous.items() if key != "training"}
    previous["refit_process_seconds"] = time.thread_time() - start if archived_observer is None else 0.
    try:
        fitted = fit_observer(human, target, view)
    except TimeoutError as exc:
        fitted = dict(status="timed_out", message=str(exc), anchors=noise_anchor(target).tolist())
    return dict(previous=previous, candidate=fitted, train_signature=training_signature(human),
                train_trials=len(human), train_native_paths=len(native), unique_native_paths=len(view["active"]))


def fit_task(task, human, native, features, spec, protocol, output, registration):
    folder = output / task
    folder.mkdir()
    records = {}
    with reserve(WORK / "cpu_fit_slots", timeout=30):
        for grouping, fold in sorted(CONTEXTS):
            name = f"{grouping}_{fold}"
            split, train, (use, _) = partition(protocol, human, native, grouping, fold)
            rows = [r for r, take in zip(native, use, strict=True) if take]
            result = fit_context(train, rows, features, int(task[0]), split["norms"])
            require(result["train_signature"] == split["train_signature"], "Incorrect observer fold")
            records[name] = save_new(folder / (name + ".json"), result)
            print(task, name, result["candidate"]["status"], result["previous"]["status"], flush=True)
        original = read(checked(spec["observer"]))["fit"]
        full = fit_context(human, native, features, int(task[0]), spec["norm"], original)
        records["all_data"] = save_new(folder / "all_data.json", full)
        print(task, "all_data", full["candidate"]["status"], flush=True)
    return save_new(folder / "fit_lock.json", dict(task=task, registration=registration,
        fit_records=records, fold_observers_trained_without_held_outcomes=True,
        upstream_and_full_corpus_choice_reporting_were_not_refit_by_fold=True, recorded_at=now()))


def view_predictions(fit, view):
    candidate, previous = fit["candidate"], fit["previous"]
    noise = view["noise"]
    anchors = np.asarray(candidate["anchors"])[noise]
    result = {"noise_only": anchors}
    if previous["status"] == "converged":
        require(previous["confidence"]["kind"] == "parametric", "Unmatched previous observer")
        pred = previous_predict(previous["theta"], view["native"])
        result["previous"] = np.column_stack((np.exp(pred["DT"]).mean(1),
                                             np.exp(pred["RT"]).mean(1), pred["C"].mean(1)))
    if candidate["status"] == "converged":
        design = (view["features"] - np.asarray(candidate["offset"])[noise]) / np.asarray(candidate["scale"])[noise]
        result["candidate"] = report_values(np.asarray(candidate["weights"]), design, anchors)
    for values in result.values():
        require(np.isfinite(values).all() and np.all(values[:, 0] > 0) and np.all(values[:, 1] >= values[:, 0])
                and np.all((values[:, 2] >= 0) & (values[:, 2] <= 100)), "Invalid report values")
    return result


def evaluate_context(fit, human, native, k, features, norms):
    target = make_target(human, k, norms=norms)
    view = feature_view(native, k, target.groups, features)
    values = view_predictions(fit, view)
    means = {"human": np.column_stack([target.means[key] for key in ENDPOINTS])}
    for name, y in values.items():
        means[name] = pool(y, view["group"], view["weights"], view["group_total"])
    scores = {name: dict(zip(METRICS, np.abs(y - means["human"]).mean(axis=0), strict=True))
              for name, y in means.items() if name != "human"}
    return target, means, scores, view, values


def summarize_folds(folds):
    summaries = {}
    for grouping in ("source", "subject"):
        views = [folds[f"{grouping}_{i}"]["mean_absolute_error"] for i in range(5)]
        summaries[grouping] = {
            arm: {"valid_folds": sum(arm in view for view in views),
                  "mean_absolute_error": {key: float(np.mean([view[arm][key] for view in views]))
                                          for key in METRICS} if all(arm in view for view in views) else None}
            for arm in ("previous", "candidate", "noise_only")}
    return summaries


def evaluate_task(task, human, native, features, reports, spec, protocol, review, lock_ref, output):
    lock = read(checked(lock_ref))
    k = int(task[0])
    folds = {}
    for grouping, fold in sorted(CONTEXTS):
        name = f"{grouping}_{fold}"
        split, _, (_, use) = partition(protocol, human, native, grouping, fold)
        hold = set(split["validation_ids"])
        test = [r for r in human if r[grouping + "_id"] in hold]
        rows = [r for r, take in zip(native, use, strict=True) if take]
        fit = read(checked(lock["fit_records"][name]))
        require(len(test) == split["validation_rows"] and fit["train_signature"] == split["train_signature"],
                "Observer fit does not belong to the frozen partition")
        _, _, scores, _, _ = evaluate_context(fit, test, rows, k, features, split["norms"])
        folds[name] = dict(observations=len(test), native_paths=len(rows), mean_absolute_error=scores,
                           fit_status={arm: fit[arm]["status"] for arm in ("previous", "candidate")})
    full_fit = read(checked(lock["fit_records"]["all_data"]))
    require(full_fit["train_signature"] == training_signature(human), "Wrong full calibration cohort")
    target, means, scores, view, values = evaluate_context(full_fit, human, native, k, features, spec["norm"])
    choice_metrics = review["fitted"]["trajectory_and_noise"]["metrics"]
    require(all(abs(scores["previous"][metric] - choice_metrics[metric]) <= TOL for metric in METRICS),
            "Independent original calibration did not replay")
    require(len(target.rows) == review["original_observations"] == 20 * len(native)
            and len(view["active"]) == review["unique_native_decisions"], "Original cohort or support changed")
    selected = "candidate" if ("candidate" in scores and all(scores["candidate"][metric]
                 <= scores["previous"][metric] + TOL for metric in METRICS)) else "previous"
    predictions = np.full((len(native), len(ENDPOINTS)), np.nan)
    predictions[view["image"]] = values[selected]
    arrays = output / task / "descriptive_predictions.npz"
    np.savez_compressed(arrays, report_choice_probabilities=reports, time_and_confidence_means=predictions,
                        native_choice=np.array([r["choice"] for r in native]),
                        native_repeat=np.array([r["repeat"] for r in native]))
    rows = []
    for j, (noise, label) in enumerate(target.groups):
        cell = review["cells"][j]
        mask = np.array([r["noise_level"] == noise and r["label"] == label for r in native])
        require((noise, label) == (cell["noise_level"], cell["label"])
                and abs(reports[mask, label].mean() - cell["fitted_report_accuracy"]) <= TOL
                and np.allclose(means["human"][j], [cell["human_" + e] for e in ENDPOINTS], atol=TOL, rtol=0),
                "Verified choice or target cell did not replay")
        rows.append(dict(task=task, noise_level=noise, label=label, human_accuracy=cell["human_accuracy"],
                         native_accuracy=cell["original_native_accuracy"], calibrated_accuracy=cell["fitted_report_accuracy"],
                         **{f"{arm}_{key}": float(y[j, i]) for arm, y in {**means, "selected": means[selected]}.items()
                            for i, key in enumerate(ENDPOINTS)}))
    full = dict(observations=len(human), stimuli=len(native), unique_decisions=len(view["active"]),
        selected_observer=selected, mean_absolute_error=scores,
        choice_metrics={key: float(value) for key, value in choice_metrics.items() if key not in METRICS},
        raw_choice_accuracy_mae=review["original"]["accuracy_mae"], predictions=bind(arrays),
        norms=spec["norm"], fit_lock=lock_ref)
    return dict(full=full, fold_summary=summarize_folds(folds), folds=folds), rows


def render(rows, results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(2, 4, figsize=(14, 6.4), sharex=True, sharey="col", layout="constrained")
    titles = ("Choice accuracy (%)", "Mean DT (s)", "Mean RT (s)", "Mean confidence (0–100)")
    colors = {"human": "#202d41", "selected": "#087e8b", "previous": "#7b8796"}
    for i, (task, n) in enumerate(TASKS.items()):
        cells = [row for row in rows if row["task"] == task]
        for j, name in enumerate(("accuracy", *ENDPOINTS)):
            ax = axes[i, j]
            fields = (("human_accuracy", "calibrated_accuracy", "native_accuracy") if j == 0
                      else (f"human_{name}", f"selected_{name}", f"previous_{name}"))
            for arm, field, marker, style in zip(colors, fields, ("o", "s", "^"), ("-", "-", "--"), strict=True):
                y = [np.mean([row[field] for row in cells if row["noise_level"] == noise]) for noise in NOISES]
                ax.plot(np.multiply(NOISES, 100), np.multiply(y, 100 if j == 0 else 1), marker=marker, ls=style,
                        color=colors[arm], linewidth=2, markersize=5, zorder=3 if arm == "human" else 2)
            ax.set_title(titles[j] if i == 0 else "")
            ax.grid(axis="y", alpha=.18)
            ax.spines[["right", "top"]].set_visible(False)
            ax.set_xticks(np.multiply(NOISES, 100))
            if i == 1:
                ax.set_xlabel("Gray-pixel noise (%)")
        chosen = results[task]["full"]["selected_observer"]
        axes[i, 0].set_ylabel(f"{IDENTITIES[task]} · {n} stimuli\n{chosen.capitalize()} report")
    fig.suptitle("SNN → Wang · Same-cohort descriptive fit\n20 participants per task · 25,200 observations · one recorded path per stimulus",
                 fontsize=16, fontweight="semibold")
    handles = [Line2D([0], [0], color=colors[name], lw=2, ls="--" if name == "previous" else "-", label=label)
               for name, label in zip(colors, ("Human", "Calibrated reports", "Raw choices / previous time and confidence"), strict=True)]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def run(output):
    output = new_path(output)
    registration = register(output)
    refs = read(checked(registration))["dependencies"]
    reference = read(checked(refs["reference"]))
    comparison = read(checked(refs["choice_comparison"]))
    review = read(checked(refs["independent_review"]))
    protocol = read(checked(refs["protocol"]))["tasks"]
    all_human = read_rows(checked(reference["trials"]))
    require(len(all_human) == review["original_observations"] == 25200, "Missing original human observations")
    humans = {task: [r for r in all_human if r["task"] == task] for task in TASKS}
    data = {task: load_task(task, n, humans[task], reference, comparison) for task, n in TASKS.items()}
    # Initialize the shared Sobol quadrature before the two fitting workers.
    quadrature(0)
    with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=2) as executor:
        jobs = {task: executor.submit(fit_task, task, humans[task], *data[task][:2],
                                      reference["tasks"][task], protocol[task], output, registration) for task in TASKS}
        locks = {task: job.result() for task, job in jobs.items()}
    results, cells = {}, []
    for task, (native, features, reports) in data.items():
        results[task], rows = evaluate_task(task, humans[task], native, features, reports, reference["tasks"][task],
                                             protocol[task], review["results"][task], locks[task], output)
        for row in rows:
            row["class_name"] = CLASSES["three" if task == "3class" else "four"][row["label"]]
        cells.extend(rows)
    csv_path = output / "class_noise_curves.csv"
    with csv_path.open("x", encoding="utf8", newline="") as stream:
        fields = list(dict.fromkeys(key for row in cells for key in row))
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(cells)
    figure = output / "descriptive_fit.png"
    render(cells, results, figure)
    return save_new(output / "comparison.json", dict(
        status="reviewed_same_corpus_descriptive_calibration", registration=registration, recorded_at=now(), tasks=results,
        class_noise_curves=bind(csv_path), figure=bind(figure), observed_trials=len(all_human), new_neural_paths=0,
        choice_predictions_changed=False, fold_scores_cover_observer_only=True, final_validated_fit=False))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(run(args.output))
