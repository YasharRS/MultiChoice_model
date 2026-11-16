"""Fit stimulus-only sparse Conv3 first-event input for joint full-Wang pilots."""
from argparse import ArgumentParser
from collections import defaultdict
import csv
import json
from hashlib import sha256
from pathlib import Path

from tools.prepare_goal47_regional_rates import (
    OUT as GOAL47, PANEL_SHA256, TICKS, TICK_SECONDS, VISUAL_CACHE_HASHES, WORK,
    bind, checked, fixed, rates, read, require, save_json, task_inputs,
)

import numpy as np
from scipy.optimize import nnls

from behavioral.research.pooled_observation import FIELDS, endpoint_valid, truth
from bridge.frozen_case_data import load_case


OUTPUT = WORK / "conv3_wang_joint_fit_20261113_01"
PREFIXES = ((5, 10), (5, 15))
SIZES = (8, 16, 32)
RIDGES = (.05, .5)
FOLDS = 3
EARLY = 10
RATES_SHA256 = {
    "3class": "51aa8f6f9405671b39a0c21db892c04ea3ea1c212c4dc1af28192ea7274f1676",
    "4class": "c77f80bd407d56a66b0bef9e9a3cef079a8969a8b2f7e55e10e6cd2f93aea601",
}
WIDTHS = np.diff(TICKS) * TICK_SECONDS


def select_scope(task, panel, protocol):
    spec = panel["tasks"][task]
    fold = protocol["tasks"][task]["folds"]["source"][0]
    training = set(fold["train_ids"])
    reserved = set(spec["screen_sources"]) | set(spec["confirm_sources"])
    require(reserved <= training and not training & set(fold["validation_ids"])
            and spec["train_signature"] == fold["train_signature"], "Goal47 panel is not inside source_0 TRAIN")
    rows = read(checked(spec["fixture"]))["rows"]
    rows = sorted((row for row in rows if row["source_id"] in training - reserved), key=lambda row: row["index"])
    folds = {}
    for label in range(int(task[0])):
        names = {r["source_id"] for r in rows if r["label"] == label}
        ranked = sorted(names, key=lambda name: sha256(f"joint-conv3-v1|{task}|{name}".encode()).digest())
        require(len(ranked) >= FOLDS, "Each class needs all three discovery folds")
        folds.update({name: i % FOLDS for i, name in enumerate(ranked)})
    coverage = defaultdict(set)
    for row in rows:
        coverage[row["source_id"]].add(row["noise_level"])
    require(set(coverage) == set(folds) == training - reserved and len(rows) == len(folds)*5
            and all(levels == set(panel["noise_levels"]) for levels in coverage.values()),
            "Discovery must retain all five noises of each non-panel TRAIN source")
    return rows, folds


def observed_targets(protocol, task, rows):
    identities = {(r["source_id"], r["noise_level"]): i for i, r in enumerate(rows)}
    k = int(task[0])
    counts = np.zeros((len(rows), k), dtype=np.int64)
    sums = np.zeros((len(rows), len(FIELDS)))
    support = np.zeros_like(sums, dtype=np.int64)
    observed = set()
    dataset = protocol["dataset"]
    path = checked(dict(path=dataset["trials_path"], sha256=dataset["trials_sha256"]))
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for raw in csv.DictReader(stream):
            if raw["task"] != task:
                continue
            key = raw["source_id"], float(raw["noise_level"])
            if key not in identities or not truth(raw["source_context_valid"]):
                continue
            i = identities[key]
            identity = i, raw["subject_id"]
            require(identity not in observed and int(raw["true_label_vision"]) == rows[i]["label"],
                    "Repeated participant or mismatched source label")
            observed.add(identity)
            if endpoint_valid(raw, "choice"):
                choice = int(raw["choice_vision"])
                require(0 <= choice < k, "Choice is outside the task")
                counts[i, choice] += 1
            for j, (name, field) in enumerate(FIELDS.items()):
                if endpoint_valid(raw, name):
                    value = float(raw[field])
                    sums[i, j] += np.log(value) if name in ("DT", "RT") else value
                    support[i, j] += 1
    require(np.all(counts.sum(axis=1) == 20) and np.all(support > 0),
            "Discovery image is missing choices or a time/confidence target")
    # Preserve endpoint masks. Log of time is only an input-strength proxy, never the native score.
    return counts / counts.sum(axis=1, keepdims=True), sums / support, len(observed)


def remove_cell_means(values, cells):
    residual = values.copy()
    for cell in np.unique(cells):
        mask = cells == cell
        residual[mask] -= residual[mask].mean(axis=0)
    return residual


def relevance(x, choices, strength, cells):
    y = np.column_stack((choices, strength))

    def covariance(a, b):
        a = a - a.mean(axis=0)
        b = b - b.mean(axis=0)
        xscale = np.sqrt(np.square(a).mean(axis=0))
        yscale = np.sqrt(np.square(b).mean(axis=0))
        scale = float(len(a)) * xscale[:, None] * yscale
        return np.divide(a.T @ b, scale, where=scale > 0, out=np.zeros((a.shape[1], b.shape[1])))

    shared = covariance(x, y)
    residual = covariance(remove_cell_means(x, cells), remove_cell_means(y, cells))
    return np.sqrt((.35 * np.square(shared) + .65 * np.square(residual)).mean(axis=1))


def strength_proxy(times, train):
    center = times[train].mean(axis=0)
    scale = times[train].std(axis=0)
    standardized = np.divide(times - center, scale, where=scale > 0, out=np.zeros_like(times))
    score = np.clip(.20 * (standardized[:, 2] - .5 * standardized[:, :2].sum(axis=1)), -.75, .75)
    return np.exp(score)


def fit_weights(cumulative, choices, times, cells, train, prefixes, size, ridge, spatial):
    strength = strength_proxy(times, train)
    early = cumulative[train][:, [i - 1 for i in prefixes]].mean(axis=1)
    ranks = relevance(early, choices[train], strength[train], cells[train])
    if spatial == "channel":
        features = np.sort(np.argsort(-ranks, kind="stable")[:size])
    else:
        regions = ranks.reshape(400, 9)
        best_region = regions.argmax(axis=1)
        channels = np.argsort(-regions[np.arange(400), best_region], kind="stable")[:size]
        features = np.sort(9*channels + best_region[channels])
    rows = cumulative[train][:, [i - 1 for i in prefixes]][:, :, features].reshape(-1, size)
    xscale = np.sqrt(np.square(rows).mean(axis=0))
    xscale = np.where(xscale > 0, xscale, 1.)
    x = rows / xscale
    targets = np.repeat(choices[train] * strength[train, None], len(prefixes), axis=0)
    design = np.vstack((x, np.identity(size) * np.sqrt(ridge * len(x))))
    y = np.vstack((targets, np.zeros((size, choices.shape[1]))))
    weights = np.column_stack([nnls(design, column)[0] for column in y.T]) / xscale[:, None]
    return features, weights, strength


def evaluate_proxy(cumulative, train, test, features, weights, choices, strength, labels):
    evidence = (cumulative[:, EARLY-1, features] @ weights).clip(min=0.)
    total = evidence.sum(axis=1)
    predicted = np.divide(evidence, total[:, None], where=total[:, None] > 0,
                          out=np.full_like(evidence, 1. / choices.shape[1]))
    squared = np.square(predicted[test] - choices[test])
    option_error = squared.sum(axis=1).mean()
    accuracy_error = squared[np.arange(len(test)), labels[test]].mean()
    divisor = float(total[train].mean())
    strength_error = (np.square(total[test] / divisor - strength[test]).mean() if divisor > 0 else 1e6)
    return np.array((option_error, accuracy_error, strength_error), dtype=np.float64)


def save_arrays(path, arrays):
    with path.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    with np.load(path, allow_pickle=False) as saved:
        require(set(saved.files) == set(arrays), "Serialized connector array schema differs")
        for name, expected in arrays.items():
            np.testing.assert_array_equal(saved[name], expected)
    return bind(path)


def run(task, output, spatial="region"):
    panel_path = GOAL47 / "panel_01.json"
    panel = fixed(panel_path, PANEL_SHA256)
    protocol = read(checked(panel["protocol"]))
    inputs = task_inputs(task, panel_path)
    rows, folds = select_scope(task, panel, protocol)
    ids = np.array([r["index"] for r in rows], dtype=np.int64)
    labels = np.array([r["label"] for r in rows], dtype=np.int64)
    group = np.array([folds[r["source_id"]] for r in rows], dtype=np.int64)
    noise = [r["noise_level"] for r in rows]
    cells = labels * len(panel["noise_levels"]) + np.searchsorted(panel["noise_levels"], noise)
    visual_path = WORK / f"iterative_human_fit/20261031t201300z/frozen_case_analysis_{task}/verified/comparison.json"
    visual_ref = dict(path=str(visual_path), sha256=VISUAL_CACHE_HASHES[task])
    checked(visual_ref)
    receipt_path = GOAL47 / f"rates_{task}.json"
    reference = fixed(receipt_path, RATES_SHA256[task])
    require(reference["task"] == task and reference["status"] == "rate_package_verified"
            and reference["panel"] == inputs["panel"] and reference["identity"] == inputs["identity"],
            "Original reference receipt is not aligned to the exact panel")
    source_snapshot = output / f"{task}_connector_producer.py"
    with source_snapshot.open("xb") as stream:
        stream.write(Path(__file__).read_bytes())
    producer = bind(source_snapshot)
    registration_file = output / f"{task}_connector_registration.json"
    save_json(registration_file, dict(schema="joint_conv3_connector_registration_v1", task=task,
        status="locked_before_behavioral_targets", source=producer, panel=inputs["panel"],
        original_visual=visual_ref, original_rates=bind(receipt_path), discovery_sources_by_fold=folds,
        discovery_indices=ids.tolist(), screen_indices=inputs["screen"], confirm_indices=inputs["confirm"],
        prefixes=PREFIXES, feature_budgets=SIZES, lambda_grid=RIDGES,
        model="nonnegative ridge of choice proportions times fixed log DT/log RT/confidence strength proxy; no intercept",
        spatial=spatial, rank="35% broad, 65% within class/noise covariance",
        packet="original first-event counts at existing coarse clock; no synthetic sub-bin timing"))
    case = load_case(visual_path, "trained", "test_noisy", "regional_sum")
    require(case["provenance"]["checkpoint_sha256"] == inputs["identity"]["checkpoint_sha256"]
            and tuple(case["classes"]) == tuple(inputs["identity"]["classes"]), "Original Conv3 identity differs")
    for index in (*ids.tolist(), *inputs["indices"].tolist()):
        require(all(case["rows"][index][key] == inputs["rows"][index][key]
                    for key in ("source_id", "noise_level", "label")), "Original Conv3 row order differs")
    times = case["matrices"]["times"]
    raw = times[(ids[:, None] * 30 + np.arange(30)).ravel()].toarray().reshape(len(ids), 30, 3600)
    cumulative = np.cumsum(raw if spatial == "region" else raw.reshape(len(ids), 30, 400, 9).sum(axis=-1), axis=1)
    del raw
    choices, targets, observations = observed_targets(protocol, task, rows)
    scores = []
    for prefixes in PREFIXES:
        for size in SIZES:
            for ridge in RIDGES:
                fold_scores = []
                for fold in range(FOLDS):
                    train, test = np.flatnonzero(group != fold), np.flatnonzero(group == fold)
                    features, weights, strength = fit_weights(cumulative, choices, targets, cells, train, prefixes, size, ridge, spatial)
                    fold_scores.append(evaluate_proxy(cumulative, train, test, features, weights, choices, strength, labels))
                means = np.mean(fold_scores, axis=0)
                # All are dimensionless together; final actual-Wang objective is independent of this warm proposal.
                score = float(means @ [1., 1., .25])
                scores.append(dict(prefixes=prefixes, size=size, ridge=ridge, proxy_loss=score,
                                   fold_components=np.asarray(fold_scores).tolist()))
    best = min(scores, key=lambda row: (row["proxy_loss"], row["size"]))
    features, weights, _ = fit_weights(cumulative, choices, targets, cells, np.arange(len(ids)),
                                      best["prefixes"], best["size"], best["ridge"], spatial)
    require(np.isfinite(weights).all() and np.all(weights >= 0.) and np.all(weights.sum(axis=0) > 0.),
            "Every choice population needs positive fitted support")
    direct_train = (cumulative[:, EARLY-1, features] @ weights).sum(axis=1)
    train_reference = rates(inputs["model"].sparse_transform(case, ids), inputs["gain"], inputs["contrast"])
    ref_dose = (train_reference[:, :EARLY] * WIDTHS[None, :EARLY, None]).sum(axis=(1, 2))
    valid = (direct_train > 0.) & (ref_dose > 0.)
    require(int(valid.sum()) > len(ids) // 2, "Connector is silent on too many TRAIN sources")
    gain = float(np.median(ref_dose[valid]) / np.median(direct_train[valid]))
    weights *= gain
    indices = inputs["indices"]
    if spatial == "channel":
        # Expand a shared channel coefficient back onto the original nine regions for exact event delivery.
        features = (features[:, None] * 9 + np.arange(9)[None, :]).ravel()
        weights = np.repeat(weights, 9, axis=0)
    counts_raw = times[(indices[:, None] * 30 + np.arange(30)).ravel()][:, features].toarray()
    require(np.all(counts_raw == np.rint(counts_raw)) and np.all((0 <= counts_raw) & (counts_raw <= 25)),
            "Invalid original pooled first-event count")
    counts = counts_raw.astype(np.uint16).reshape(len(indices), 30, len(features))
    np.testing.assert_array_equal(counts.reshape(counts_raw.shape), counts_raw)
    direct_hz = (counts @ weights) / WIDTHS[None, :, None]
    np.testing.assert_allclose((direct_hz * WIDTHS[None, :, None]).sum(axis=1), counts.sum(axis=1) @ weights,
                               rtol=2e-15, atol=2e-12)
    require(np.isfinite(direct_hz).all() and np.all((0. <= direct_hz) & (direct_hz*TICK_SECONDS <= 1.)),
            "Fixed TRAIN gain exceeds valid per-tick Bernoulli rate domain")
    with np.load(checked(reference["rates"]), allow_pickle=False) as data:
        np.testing.assert_array_equal(data["index"], indices)
        np.testing.assert_array_equal(data["tick_edges"], TICKS)
        baseline = data["reference_hz"]
    require(baseline.dtype == direct_hz.dtype == np.float64 and baseline.shape == direct_hz.shape
            and np.isfinite(baseline).all() and np.all((0. <= baseline) & (baseline*TICK_SECONDS <= 1.)),
            "Verified original sensory rate bank is out of domain")
    event_arrays = dict(index=indices, tick_edges=TICKS, event_counts=counts, event_weights=weights,
                        feature_channel=features // 9, feature_region=features % 9)
    rate_arrays = dict(index=indices, tick_edges=TICKS, reference_hz=baseline, direct_hz=direct_hz)
    doses = (direct_hz[:, :EARLY] * WIDTHS[None, :EARLY, None]).sum(axis=(1, 2))
    original_doses = (baseline[:, :EARLY] * WIDTHS[None, :EARLY, None]).sum(axis=(1, 2))
    receipt = dict(schema="joint_conv3_connector_v1", task=task, status="connector_inputs_verified",
        identity=inputs["identity"], panel=inputs["panel"], source=producer, registration=bind(registration_file),
        reference_rates=bind(receipt_path), screen_indices=inputs["screen"], confirm_indices=inputs["confirm"],
        rates=save_arrays(output / f"{task}_connector_rates.npz", rate_arrays),
        events=save_arrays(output / f"{task}_connector_events.npz", event_arrays),
        spatial=spatial, selected=best, all_proxy_scores=scores, discovery_images=len(ids), discovery_source_count=len(folds),
        discovery_human_observations=observations, generated_from="original trained Conv3 regional first events",
        true_spike_times_available_only_as_bins=True, literal_full_wang_score_present=False,
        raw_human_records_included=False, human_response_targets_included=False, blank_rate_zero=True,
        fixed_train_gain=gain, whole_rate_max_Hz=float(direct_hz.max()),
        early_input_dose_median_direct=float(np.median(doses)), early_input_dose_median_reference=float(np.median(original_doses)),
        panel_images_no_early_direct_events=int((doses == 0.).sum()), exact_selected_event_counts_verified=True,
        event_weight_units="expected events per source event per Wang target cell; same coupling rate twin",
        physical_rate_equation="direct_hz = (event_counts @ event_weights) / physical_bin_duration_seconds")
    save_json(output / f"{task}_connector.json", receipt)
    return receipt


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=tuple(RATES_SHA256))
    parser.add_argument("--output-directory", type=Path, default=OUTPUT)
    parser.add_argument("--spatial", choices=("region", "channel"), default="region",
                        help="Use the strongest region of each channel, or pool all nine regions with shared weights")
    args = parser.parse_args()
    out = args.output_directory.resolve()
    out.mkdir(parents=True, exist_ok=True)
    report = run(args.task, out, args.spatial)
    print(json.dumps({key: report[key] for key in ("status", "task", "rates", "events", "selected", "whole_rate_max_Hz")}), flush=True)
