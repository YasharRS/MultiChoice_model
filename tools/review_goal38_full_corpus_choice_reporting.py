"""Replay the learned reporting layer and independently audit its corpus score."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax, xlogy

from behavioral.pilot.observation import make_native
from behavioral.research.pooled_observation import make_target, score
from behavioral.research.pooled_protocol import read_rows
from tools.kaggle_parallel_vision import now, state_lock, write_json
from tools.protected_kinetic_api import bind, read, sha
from tools.score_goal38_descriptive_native import GOAL_WORK, checked, require

NORM = {"choice_jsd": "choice_jsd", "accuracy_mae": "accuracy", "DT_mean_mae_s": "DT",
        "RT_mean_mae_s": "RT", "C_mean_mae": "C"}
ARMS = ("winner_and_noise", "trajectory_and_noise")


def predict_report_probabilities(features, noise, weights, offset, scale):
    """Apply the fixed shared weights without human targets or recalibration."""
    features, noise = np.asarray(features), np.asarray(noise)
    require(features.ndim == 2 and noise.shape == (len(features),)
            and np.isfinite(features).all() and np.isfinite(noise).all()
            and scale.shape == offset.shape == features.shape[1:] and np.all(scale > 0)
            and weights.shape[0] == 2 * features.shape[1] + 2, "Incompatible reporting features")
    z = (features - offset) / scale
    eta = (noise - .8) / .12
    parts = weights[1:1 + z.shape[1]], weights[-z.shape[1]:]
    logits = weights[0] + z @ parts[0] + eta[:, None] * (weights[1 + z.shape[1]] + z @ parts[1])
    return softmax(logits, axis=1)


def accuracy_distance(human, prediction, labels):
    middle = (human + prediction) / 2.
    mask = middle > 0
    kl = lambda a: np.sum(xlogy(a[mask], a[mask] / middle[mask]))
    rows = np.arange(len(labels))
    return dict(choice_jsd=float((kl(human) + kl(prediction)) / (2. * np.log(2.) * len(labels))),
                accuracy_mae=float(np.mean(np.abs(human[rows, labels] - prediction[rows, labels]))),
                max_response_bias=float(np.max(np.abs(np.mean(human - prediction, axis=0)[:len(human[0]) - 2]))),
                tie_fraction=float(prediction[:, -2].mean()), timeout_fraction=float(prediction[:, -1].mean()))


def independent_features(spec, saved, task):
    reference = {}
    with checked(spec["endpoints"]).open(encoding="utf8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["repeat"] == 0:
                require(row["index"] not in reference, "Duplicate reference endpoint")
                reference[row["index"]] = row
    seen, worst = set(), 0.
    features = saved["features"]
    for group in read(checked(spec["input_review"]))["actual_old_raw_groups"]:
        with np.load(checked(group["activity"]), allow_pickle=False) as archive:
            counts, clock = archive["pool_counts"], archive["time_ms"]
        require(counts.shape == (20, int(task[0]), 30000)
                and np.allclose(clock, np.arange(30000) / 10., rtol=0, atol=1e-10), "Wrong actual native geometry")
        for i in group["indices"]:
            row = reference[i]
            p = row["physical_native_path"]
            require(i not in seen and p["version"] == 1 and p["ref"] == group["protected_ref"]
                    and p["batch"] == group["protected_batch"] and p["slot"] == row["slot"],
                    "Archive identity differs")
            seen.add(i)
            if row["choice"] < 0:
                require(np.isnan(features[i]).all() and not saved["valid_paths"][i], "Missing decisions became reports")
                continue
            tick = int(round(500 + 10000 * row["L_s"]))
            slot = counts[p["slot"], :, :tick + 1]
            cumulative = np.pad(np.cumsum(slot, axis=-1, dtype=np.int64), ((0, 0), (1, 0)))
            stops = np.arange(501, tick + 2)
            rolling = (cumulative[:, stops] - cumulative[:, stops - 500]) / 12.
            decoded = np.stack((np.arange(slot.shape[0]) == row["choice"], np.log1p(rolling[:, -1]),
                                np.log1p(rolling[:, max(0, rolling.shape[1] - 501)]),
                                np.log1p(rolling.mean(axis=1))))
            require(saved["valid_paths"][i], "An original native decision disappeared")
            worst = max(worst, float(np.abs(decoded - features[i]).max()))
    require(seen == set(reference) == set(range(len(features))) and worst < 2e-13,
            "Causal feature replay failed")
    return [reference[i] for i in range(len(reference))], worst


def score_task(record, spec, rows):
    k, name = int(record["task"][0]), record["task"]
    with np.load(checked(record["arrays"]), allow_pickle=False) as source:
        a = dict(source)
    endpoints, max_feature_error = independent_features(spec, a, name)
    valid = a["valid_paths"]
    target = make_target(rows, k, norms=spec["norm"])
    native = make_native(endpoints, k)
    require(np.allclose(a["human_group_choices"], target.matrix, atol=1e-13, rtol=0)
            and np.allclose(a["reference_group_choices"], native.matrix, atol=1e-13, rtol=0),
            "Original human or reference response matrix differs")
    actual = score(target, native, read(checked(spec["observer"]))["fit"])
    original = accuracy_distance(target.matrix, native.matrix, [g[1] for g in target.groups])
    original.update({n: actual[n] for n in ("DT_mean_mae_s", "RT_mean_mae_s", "C_mean_mae")})
    require(all(abs(original[n] - record["reference"][n]) <= 1e-12 for n in original),
            "Reference score did not replay")

    by_condition = {cell: j for j, cell in enumerate(target.groups)}
    codes = [by_condition[r["noise_level"], r["label"]] for r in endpoints]
    require(np.array_equal(codes, a["group_codes"]), "Condition order changed")
    noise = np.asarray([r["noise_level"] for r in endpoints])
    reviews = {}
    for arm in ARMS:
        arows = a["features"][valid, :1] if arm == ARMS[0] else a["features"][valid]
        probability = predict_report_probabilities(arows.reshape(len(arows), -1), noise[valid],
                        a[arm + "_weights"], a[arm + "_offset"], a[arm + "_scale"])
        require(np.max(np.abs(probability - a[arm + "_probabilities_given_unique"])) <= 1e-13
                and np.allclose(probability.sum(1), 1., atol=1e-13, rtol=0), "Weight replay failed")
        distributions = np.zeros((len(endpoints), k + 2))
        distributions[valid, :k] = probability
        for i, r in enumerate(endpoints):
            if not valid[i]:
                distributions[i, k + int(not r["tie"])] = 1.
        matrix = np.stack([distributions[np.asarray(codes) == j].mean(0) for j in range(len(by_condition))])
        metrics = accuracy_distance(target.matrix, matrix, [g[1] for g in target.groups])
        metrics.update({n: original[n] for n in ("DT_mean_mae_s", "RT_mean_mae_s", "C_mean_mae")})
        fit = record["arms"][arm]
        require(all(abs(metrics[n] - fit["metrics"][n]) <= 1e-12 for n in metrics)
                and np.allclose(matrix, fit["response_matrix"], atol=1e-13, rtol=0)
                and fit["fit"]["projected_gradient_inf"] <= 1e-4, "Replayed fitted report differs")
        passed = {n: metrics[n] <= spec["norm"][key] for n, key in NORM.items()}
        require(passed == fit["within_original_limits"], "Separate endpoint checks differ")
        reviews[arm] = dict(metrics=metrics, original_margin_checks=passed, passed_all=all(passed.values()),
                            response_matrix=matrix.tolist())
    cells = []
    for j, curve in enumerate(actual["curves"]):
        label = target.groups[j][1]
        cells.append(dict(noise_level=curve["noise_level"], label=label, human_accuracy=curve["human_accuracy"],
                          original_native_accuracy=curve["model_accuracy"],
                          fitted_report_accuracy=reviews["trajectory_and_noise"]["response_matrix"][j][label],
                          **{f"{side}_{n}": curve[side][n] for n in ("DT", "RT", "C") for side in ("human", "model")}))
    return dict(task=name, native_R0_paths=len(endpoints), original_observations=len(rows),
                unique_native_decisions=int(valid.sum()), maximum_independent_feature_error=max_feature_error,
                original=original, fitted=reviews, cells=cells)


def review(comparison, digest, output):
    require(sha(comparison) == digest, "Exact complete comparison required")
    d = read(comparison)
    plan = read(checked(d["registration"]))
    all_rows = read_rows(checked(plan["trials"]))
    require(len(all_rows) == 25200 and len(d["results"]) == 2, "Original full corpus required")
    output = output.resolve()
    require(output.is_relative_to(GOAL_WORK.resolve()) and not output.exists(), "Use a fresh scoped review directory")
    results = {}
    for task, rec in d["results"].items():
        require(rec["status"] == "complete", "Only valid fitted reports may be scored")
        results[task] = score_task(read(checked(rec["result"])), plan["tasks"][task],
                                   [r for r in all_rows if r["task"] == task])
    with state_lock(output.with_suffix(".lock")):
        require(not output.exists(), "Review already exists")
        output.mkdir()
        report = output / "independent_review.json"
        write_json(report, dict(status="verified_descriptive_prototype", recorded_at=now(), source=bind(__file__),
                    comparison=bind(comparison), results=results, original_observations=25200,
                    original_neural_decisions_retained=True, human_reports_learned_on_same_corpus=True,
                    expected_report_distributions=True, native_repeats_per_stimulus=1,
                    new_neural_runs=0, held_generalization_established=False, goal_complete=False))
        with (output / "class_noise_curves.csv").open("x", newline="", encoding="utf8") as stream:
            fields = ["task", *list(results["3class"]["cells"][0])]
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for task, values in results.items():
                writer.writerows(dict(task=task, **row) for row in values["cells"])
    return bind(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(review(args.comparison, args.sha256, args.output)))

