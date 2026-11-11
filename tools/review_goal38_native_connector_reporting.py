"""Independently replay a matched shared-connector descriptive reporting result."""

from argparse import ArgumentParser
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np
from scipy.special import expit, ndtri
from scipy.stats import qmc

from behavioral.research.case_locked_readout import apply_policy
from decision.readout import causal_rates
from tools.kaggle_parallel_vision import now, state_lock, write_json
from tools.protected_kinetic_api import bind, read, sha
from tools.windows_artifact_inventory import WindowsArtifactInventory


SCHEMA = "goal38_shared_connector_and_matched_reporting_descriptive_v1"
NOISE_LEVELS = (.68, .74, .8, .86, .92)
TIMES = {"DT": ("decision_time_s", "valid_DT", "DT_mean_mae_s"),
         "RT": ("reaction_time_s", "valid_RT", "RT_mean_mae_s"),
         "C": ("confidence_0_100", "valid_C", "C_mean_mae")}
CHOICE_MARGINS = {"choice_jsd": "choice_jsd", "accuracy_mae": "accuracy"}
MARGINS = dict(CHOICE_MARGINS, **{spec[2]: tag for tag, spec in TIMES.items()})


def require(test, message):
    if not test:
        raise ValueError(message)


def checked(binding):
    path = Path(binding["path"]).resolve(strict=True)
    require(sha(path) == binding["sha256"], f"Bound artifact changed: {path.name}")
    return path


def checked_json(binding):
    return read(checked(binding))


def loaded_arrays(binding):
    with np.load(checked(binding), allow_pickle=False) as z:
        return {name: z[name] for name in z.files}


def max_difference(left, right, tolerance=1e-11):
    a, b = np.asarray(left), np.asarray(right)
    require(a.shape == b.shape and np.array_equal(np.isfinite(a), np.isfinite(b))
            and np.array_equal(np.isnan(a), np.isnan(b)), "Independent array geometry or support differs")
    use = np.isfinite(a)
    err = float(np.max(np.abs(a[use] - b[use]))) if use.any() else 0.
    require(err <= tolerance, f"Independent replay differs: {err:.5g} > {tolerance:.5g}")
    return err


def metrics_error(left, right):
    return max(max_difference(value, right[name]) for name, value in left.items())


def native_endpoints(binding, n):
    with checked(binding).open(encoding="utf-8") as stream:
        rows = sorted((json.loads(line) for line in stream), key=lambda row: row["index"])
    require([row["index"] for row in rows] == list(range(n)), "Incomplete R0 endpoint support")
    return rows


def original_human(rows, native, codes, k):
    keys = {(r["source_id"], r["noise_level"]): r["index"] for r in native}
    subjects = {r["subject_id"] for r in rows}
    require(len(keys) == len(native) and len(subjects) == 20 and len(rows) == 20 * len(native),
            "Every original participant and presented stimulus is required")
    counts = np.zeros((len(native), k))
    per_subject = defaultdict(lambda: defaultdict(list))
    seen = set()
    categories = np.eye(k + 2)
    for row in rows:
        i = keys[row["source_id"], float(row["noise_level"])]
        member = i, row["subject_id"]
        require(member not in seen and int(row["true_label_vision"]) == native[i]["label"],
                "Human image, class or participant alignment changed")
        seen.add(member)
        cell = codes[i], row["subject_id"]
        if row["valid_choice"] == "True":
            label = int(row["choice_vision"])
            require(0 <= label < k, "Invalid human choice")
            counts[i, label] += 1
            per_subject["choice"][cell].append(categories[label])
        for tag, (field, flag, _) in TIMES.items():
            if row[flag] == "True":
                per_subject[tag][cell].append(float(row[field]))
    require(np.all(counts.sum(axis=1) > 0), "Missing original stimulus choice target")
    means = {}
    for tag, entries in per_subject.items():
        by_cell = defaultdict(list)
        for (cell, _), values in entries.items():
            by_cell[cell].append(np.mean(values, axis=0))
        require(set(by_cell) == set(range(5*k)), "An original human class/noise condition is absent")
        means[tag] = np.array([np.mean(by_cell[cell], axis=0) for cell in range(5*k)])
    return counts / counts.sum(axis=1, keepdims=True), means


def actual_candidate_features(bank, native, k):
    """Reproduce physical decisions and build features with integer prefix sums."""
    job, = checked_json(bank["jobs_manifest"])["jobs"]
    deployment = checked_json(bank["terminal_state"])["jobs"][job["job"]]
    path = checked(bank["inventory"])
    inv = WindowsArtifactInventory(path, job, deployment, path.parent.parent)
    require(not inv.unavailable and len(inv.verified) == bank["published_files_rehashed"]
            and deployment["status"] == "COMPLETE" and deployment["version_number"] == 1,
            "Complete rehashed exact-v1 candidate output required")
    batches = defaultdict(list)
    for row in native:
        physical = row["physical_native_path"]
        require(physical["ref"] == job["kernel_slug"] and physical["version"] == 1 and row["repeat"] == 0,
                "Foreign native path")
        batches[physical["batch"]].append(row)
    out = np.full((len(native), 4, k), np.nan)
    for batch, members in batches.items():
        with np.load(inv.get(f"human_outputs/batches/batch_{batch:04d}/activity.npz"), allow_pickle=False) as z:
            counts, clock = z["pool_counts"], z["time_ms"]
        decisions = apply_policy(causal_rates(counts, dt_ms=.1, pool_size=240, window_ms=50),
                                 clock, job["decision_readout"], window_ms=1000.)
        for row in members:
            slot = row["slot"]
            require(all(row[key] == decisions[key][slot] for key in ("choice", "tie", "timeout")),
                    "Stored native choice or rejection differs from physical counts")
            if row["choice"] < 0:
                continue
            end = int(round((50. + 1000*row["L_s"])/.1))
            max_difference(decisions["crossing_time_ms"][slot], .1*end, 1e-8)
            max_difference(decisions["confidence_rate_gap_hz"][slot], row["gap_hz"], 1e-8)
            prefix = np.pad(np.cumsum(counts[slot, :, :end+1], axis=1, dtype=np.int64), ((0, 0), (1, 0)))
            ticks = np.arange(500, end+1)
            rate = (prefix[:, ticks+1] - prefix[:, ticks+1-500]) / 12.
            out[row["index"]] = np.stack((np.arange(k) == row["choice"], np.log1p(rate[:, -1]),
                                          np.log1p(rate[:, max(0, end-1000)]), np.log1p(rate.mean(axis=1))))
    return out, len(batches)


def jensen_shannon(human, model):
    mid = (human + model) / 2.
    def relative_entropy(x):
        ratio = np.divide(x, mid, out=np.ones_like(x), where=x > 0)
        return np.sum(x * np.log2(ratio), axis=1)
    return float(np.mean((relative_entropy(human) + relative_entropy(model)) / 2.))


def metrics(human, model, k):
    rows = np.arange(len(human))
    return dict(choice_jsd=jensen_shannon(human, model),
                accuracy_mae=float(np.mean(np.abs(human[rows, rows % k] - model[rows, rows % k]))),
                max_response_bias=float(np.max(np.abs(np.mean(human - model, axis=0)[:k]))),
                tie_fraction=float(np.mean(model[:, k])), timeout_fraction=float(np.mean(model[:, k+1])))


def continuous(rows, unique, groups, calibration, q):
    require(calibration["status"] == "converged" and calibration["confidence"]["kind"] == "parametric",
            "The exact existing own-arm numeric observer must be valid")
    theta = np.asarray(calibration["theta"])
    max_difference(theta, calibration["parameters"]["vector"], 0)
    l = np.maximum(np.array([row["L_s"] for row, valid in zip(rows, unique, strict=True) if valid]), .0001)
    g = np.array([row["gap_hz"] for row, valid in zip(rows, unique, strict=True) if valid])
    dt = l * np.exp(theta[0] + theta[1]*q[:, 0]).mean()
    rt = dt + np.exp(theta[2] + theta[3]*q[:, 1]).mean()
    confidence = 100.*expit(theta[4] + theta[5]*np.log1p(g)[:, None] + theta[6]*q[:, 2]).mean(axis=1)
    selected = groups[:, unique]
    total = selected.sum(axis=1)
    require(np.all(total > 0), "A continuous condition lacks a unique native response")
    return {tag: (selected @ value) / total for tag, value in zip(TIMES, (dt, rt, confidence), strict=True)}


def joint(values, norms):
    norm = {name: values[name] / norms[key] for name, key in MARGINS.items()}
    return ((norm["choice_jsd"] + norm["accuracy_mae"])/2.
            + (norm["DT_mean_mae_s"] + norm["RT_mean_mae_s"])/2. + norm["C_mean_mae"]) / 3.


def replay_report(name, fit, arrays, rows, unique, raw, groups, humans, fractions, norms, config):
    k = len(humans["choice"][0]) - 2
    feature = arrays["features"][unique, :1] if name == "winner_and_noise" else arrays["features"][unique]
    flat = feature.reshape(len(feature), -1)
    offset, scale, weights = (arrays[name+"_"+key] for key in ("offset", "scale", "weights"))
    max_difference(offset, flat.mean(axis=0))
    max_difference(scale, np.maximum(flat.std(axis=0), .15))
    require(weights.shape == (2 + 2*flat.shape[-1], k) and np.max(np.abs(weights)) <= config["weight_bound"],
            "Reporting coefficient dimensions or bound differ")
    z = (flat-offset) / scale
    noise = (np.array([row["noise_level"] for row in rows])[unique]-.8)/.12
    design = np.hstack((np.ones((len(z), 1)), z, noise[:, None], z*noise[:, None]))

    def probabilities(w):
        logits = design @ w
        u = np.exp(logits-logits.max(axis=1, keepdims=True))
        return u / u.sum(axis=1, keepdims=True)

    def distributions(prob):
        full = raw.copy()
        full[unique, :k] = prob
        require(np.array_equal(full[:, k:], raw[:, k:]), "Rejection mass changed")
        return full, groups @ full / 36.

    human = humans["choice"]
    p = probabilities(weights)
    full, model = distributions(p)
    d = max(max_difference(p, arrays[name+"_probabilities_given_unique"]),
            max_difference(model, fit["response_matrix"]))
    if name+"_full_response_distribution" in arrays:
        d = max(d, max_difference(full, arrays[name+"_full_response_distribution"]))
    raw_metrics = metrics(human, model, k)
    dmetric = metrics_error(raw_metrics, fit["metrics"])
    dmetric = max(dmetric, max_difference(joint(fit["metrics"], norms), fit["joint"]))
    limits = {name: fit["metrics"][name] <= norms[scale_name] for name, scale_name in MARGINS.items()}
    require(limits == fit.get("original_margins", fit.get("within_original_limits")),
            "Descriptive margin flags differ")

    def objective(w):
        prob = probabilities(w)
        _, matrix = distributions(prob)
        cells = np.arange(len(human))
        error = matrix[cells, cells % k] - human[cells, cells % k]
        smooth = np.hypot(error, config["accuracy_smoothing"])
        shape = jensen_shannon(human, matrix) / norms["choice_jsd"] + smooth.mean() / norms["accuracy"]
        ce = -np.mean(np.sum(fractions[unique] * np.log(prob), axis=1))
        return .5*shape + config["per_image_choice_CE_weight"]*ce/np.log(k) + .5*config["l2"]*np.sum(w*w)

    history = fit["fit"]
    err = max(max_difference(objective(weights), history["objective"]),
              max_difference(objective(np.zeros_like(weights)), history["start_objective"]))
    require(history["projected_gradient_inf"] <= config["max_projected_gradient"]
            and history["objective"] <= history["start_objective"], "Stored optimizer guard failed")
    return d, dmetric, err, dict(joint=fit["joint"], margins=limits, all_pass=all(limits.values()))


def review_task(task, result, spec, humans, config, q):
    k = int(task[0])
    n = 36*5*k
    bank = checked_json(spec["native_bank"])
    scores = checked_json(spec["candidate_score"])
    protected_fit = checked_json(spec["protected_reporting"])
    norms = spec["margins"]
    require(bank["status"] == "verified" and scores["bank"] == spec["native_bank"] and scores["margins"] == norms
            and result["candidate_native_score"] == spec["candidate_score"]
            and bank["native_data_paths"] == bank["paired_baseline_paths"] == result["actual_paths"] == n,
            "Verified complete paired candidate and protected archives required")
    native = native_endpoints(bank["candidate_endpoint"], n)
    old = native_endpoints(bank["protected_endpoint"], n)
    for a, b in zip(native, old, strict=True):
        require(a["paired_baseline_native_path"] == b["physical_native_path"]
                and all(a[key] == b[key] for key in ("source_id", "noise_level", "label", "repeat", "native_seed", "slot")),
                "Stimulus, slot or stream pairing differs")
    codes = np.array([NOISE_LEVELS.index(row["noise_level"])*k + row["label"] for row in native])
    groups = np.eye(5*k)[codes].T
    require(np.all(groups.sum(axis=1) == 36), "Original class/noise support changed")
    fractions, human = original_human(humans, native, codes, k)
    candidate_arrays, protected_arrays = loaded_arrays(result["arrays"]), loaded_arrays(protected_fit["arrays"])
    max_difference(protected_arrays["full_human_choice_fractions"], fractions)
    max_difference(protected_arrays["human_group_choices"], human["choice"])
    recomputed, batch_count = actual_candidate_features(bank, native, k)
    feature_error = max_difference(recomputed, candidate_arrays["features"])
    summaries, observers = {}, {}
    dmetric = dprob = dcurve = dobjective = 0.
    variants = (("candidate", native, result, candidate_arrays, "raw_native"),
                ("protected_R0", old, protected_fit, protected_arrays, "raw_protected_R0"))
    for arm, rows, composed, arrays, raw_key in variants:
        columns = np.array([row["choice"] if row["choice"] >= 0 else k if row["tie"] else k+1 for row in rows])
        unique = columns < k
        require(np.array_equal(arrays["valid_paths"], unique) and np.array_equal(arrays["group_codes"], codes),
                "Original choice mask or condition grouping changed")
        if arm == "candidate":
            raw_winner = np.array([r["choice"] for r in rows])
            require(np.array_equal(arrays["native_choice"], raw_winner)
                    and np.array_equal(arrays["native_tie"], columns == k)
                    and np.array_equal(arrays["native_timeout"], columns == k+1)
                    and np.array_equal(arrays["image_indices"], np.arange(n))
                    and int(unique.sum()) == result["actual_unique"], "Stored physical choice or rejection changed")
        raw = np.eye(k+2)[columns]
        group_raw = groups @ raw / 36.
        reference_raw = scores["arms"][arm]
        max_difference(group_raw, reference_raw["response_matrix"])
        max_difference(group_raw, arrays["raw_choice" if arm == "candidate" else "reference_group_choices"])
        observer = reference_raw["observation_fit"]
        times = continuous(rows, unique, groups, observer, q)
        observed = dict(metrics(human["choice"], group_raw, k),
                        **{spec[2]:float(np.mean(np.abs(times[tag] - human[tag]))) for tag,spec in TIMES.items()})
        dmetric = max(dmetric, metrics_error(observed, reference_raw["metrics"]),
                      metrics_error(observed, result[raw_key]))
        if arm == "candidate":
            for i, curve in enumerate(result["curves"]):
                require((curve["noise_level"], curve["label"]) == (NOISE_LEVELS[i//k], i%k),
                        "Descriptive class/noise curve ordering changed")
                dcurve = max(dcurve, max_difference(curve["actual_wang_accuracy"], group_raw[i, i%k]),
                             max_difference(curve["human_accuracy"], human["choice"][i, i%k]))
                for tag in TIMES:
                    dcurve = max(dcurve, max_difference(curve["human_"+tag], human[tag][i]),
                                 max_difference(curve["model_"+tag], times[tag][i]))
        summaries[arm] = {}
        for name, fit in composed["arms"].items():
            a, b, c, summary = replay_report(name, fit, arrays, rows, unique, raw, groups, human, fractions, norms, config)
            dprob, dmetric, dobjective = max(dprob, a), max(dmetric, b), max(dobjective, c)
            dmetric = max(dmetric, metrics_error({key: observed[key] for key in MARGINS if key not in CHOICE_MARGINS},
                                                 fit["metrics"]))
            summaries[arm][name] = summary
        observers[arm] = dict(kind=observer["confidence"]["kind"], coefficient_order=observer["parameters"]["order"],
                              unique_paths=int(unique.sum()), ties=int(np.count_nonzero(columns == k)),
                              omissions=int(np.count_nonzero(columns == k+1)), raw_choices_outside_original_margins=[
                                  name for name, key in CHOICE_MARGINS.items() if observed[name] > norms[key]])
    for name, fit in result["arms"].items():
        ref = protected_fit["arms"][name]
        require(fit["protected_same_reporter"] == ref["metrics"] and fit["protected_same_reporter_joint"] == ref["joint"],
                "Stored protected comparison is not equally calibrated")
        dmetric = max(dmetric, metrics_error({key: value - ref["metrics"][key] for key, value in fit["metrics"].items()},
                                             fit["candidate_minus_protected"]))
    return dict(real_candidate_paths=n, matched_protected_paths=n, raw_candidate_batches=batch_count,
                original_observations=len(humans), original_participants=20, matched_observers=observers,
                reporting_arms=summaries, maximum_raw_candidate_feature_replay_error=feature_error,
                maximum_matrix_probability_replay_error=dprob, maximum_behavioral_metric_error=dmetric,
                maximum_curve_mean_error=dcurve, maximum_frozen_objective_error=dobjective)


def review(comparison, digest, output):
    comparison = Path(comparison).resolve()
    require(sha(comparison) == digest, "Exact descriptive comparison SHA256 required")
    report = read(comparison)
    require(report["schema"] == SCHEMA and report["status"] == "complete" and report["observations"] == 25200
            and report["native_repeats_per_stimulus"] == 1 and report["choice_layer_separate_from_raw_wang"]
            and report["learned_class_shared_connector_in_native_model"]
            and not any(report[key] for key in ("original_held_pipeline_changed", "model_promoted", "final_R10", "goal_complete")),
            "Complete same-cohort matched descriptive result required")
    registration = checked_json(report["registration"])
    require(registration["schema"] == SCHEMA and registration["same_cohort_full_corpus_only"]
            and registration["held_outcomes_used"] is False and registration["new_native_repeats"] == 0,
            "Existing descriptive registration required")
    with checked(registration["trials"]).open(encoding="utf-8", newline="") as stream:
        humans = defaultdict(list)
        for row in csv.DictReader(stream):
            humans[row["task"]].append(row)
    require({task:len(rows) for task, rows in humans.items()} == {"3class":10800, "4class":14400},
            "Original full-cohort counts changed")
    q = ndtri(np.clip(qmc.Sobol(d=3, scramble=True, seed=0).random_base2(6), 1e-12, 1-1e-12))
    tasks = {}
    for task, ref in report["results"].items():
        tasks[task] = review_task(task, checked_json(ref["result"]), registration["tasks"][task],
                                  humans[task], registration["config"], q)
    both_margins = all(all(r["all_pass"] for r in task["reporting_arms"]["candidate"].values()) for task in tasks.values())
    worse = all(all(r["joint"] > task["reporting_arms"]["protected_R0"][key]["joint"]
                    for key, r in task["reporting_arms"]["candidate"].items()) for task in tasks.values())
    failures = all(set(task["matched_observers"]["candidate"]["raw_choices_outside_original_margins"]) == set(CHOICE_MARGINS)
                   for task in tasks.values())
    output = Path(output).resolve()
    with state_lock(output):
        require(not output.exists(), "Preserve the previous immutable independent review")
        write_json(output, dict(schema="goal38_matched_native_connector_reporting_independent_audit_v1",
            status="verified", result=bind(comparison), registration=report["registration"], source=bind(__file__),
            original_observations=25200, task_audits=tasks,
            both_composed_candidates_pass_original_margins_descriptively=both_margins,
            raw_choices_fail_both_primary_choice_margins=failures,
            both_composed_candidates_have_higher_joint_error_than_equally_calibrated_protected=worse,
            comparisons_conditional_on_same_full_corpus=True, native_repeats_per_stimulus=1,
            model_parameters_changed=False, new_fits=0, new_native_paths=0,
            held_fold_evaluation_run=False, final_R10=False, goal_complete=False, checked_at=now()))
    return bind(output)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(review(args.comparison, args.sha256, args.output)))

