"""Test one visual-label rival geometry on original four-choice ownTRAIN images."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter, process_time

from tools import audit_goal39_image_choice_localization as probe
from tools.audit_goal40_k4_global_sensory_signal import partition
from tools import goal39_k4_archive as archive
from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require

import numpy as np
from scipy.optimize import minimize_scalar
from threadpoolctl import threadpool_limits


OUT = archive.WORK / "pooled_human_fit_20261112_v45"
OLD = archive.WORK / "pooled_human_fit_20261112_v39"
PLAN = OUT / "K4_visual_rival_affinity_registration_01.json"
PRETARGET = OUT / "K4_visual_rival_affinity_pretarget_01.json"
FEATURES = OUT / "K4_visual_rival_affinity_scores_01.npz"
REPORT = OUT / "K4_visual_rival_affinity_01.json"
SCHEMA = "goal45_K4_visual_label_rival_affinity_v1"
LIMIT = 16.


def registration():
    prior_ref = bind(OLD / "frozen_clip_choice_01.json")
    local_ref = bind(OLD / "image_choice_localization_01.json")
    features_ref = bind(OLD / "k4_frozen_clip_features_01/features_manifest.json")
    require(prior_ref["sha256"] == "73eabc7cfd4f2c26f742acc333b110551b3e68f2ea63040219d13c2bbdd94d50"
            and local_ref["sha256"] == "4a4559c00dca368190b6cb34f3cf6180bc7604449d4df006f8d6c8b3c19a95e1"
            and features_ref["sha256"] == "3fee568c4f115d2ddc4913f215f7c8dc4c62bc992e080aac924b72c172d337e9",
            "Need the exact W0 and previously scored external visual archives")
    prior, local, features = map(read, (checked(prior_ref), checked(local_ref), checked(features_ref)))
    task = archive.TASK
    scope = local["tasks"][task]["provenance"]
    require(prior["tasks"][task]["feature_manifest"] == features_ref and not features["human_outcomes_read"]
            and not prior["held_outcomes_read"] and not local["held_outcomes_read"]
            and scope["train_signature"] == archive.TRAIN_SIGNATURE
            and scope["identity"]["checkpoint_sha256"] == archive.CHECKPOINT_SHA256
            and scope["protocol"]["sha256"] == archive.PROTOCOL_SHA256,
            "The original source_0 ownTRAIN visual and target identities differ")
    return dict(schema=SCHEMA, status="locked_before_alternative_specific_outcomes", task=task, context="source_0",
                source=bind(__file__), grouped_probe=bind(probe.__file__), previous=prior_ref,
                original_localization=local_ref, visual_manifest=features_ref, visual=features["data"],
                pixels=features["pixel_manifest"], protocol=scope["protocol"], targets=scope["targets"],
                inspection=scope["source_inspection"], images=560, original_observations=11200,
                training="Build unit CLIP centroids per visual class on each complementary source partition's "
                         "68% views. All four affinities are fixed before ownTRAIN choice scoring. Center relative "
                         "wrong-option affinities using only complementary rows of the same visual class and noise.",
                test="One shared nonnegative slope per group, fit by conditional wrong-choice log loss on "
                     "complementary ownTRAIN. Base odds are the original class/noise-only wrong frequencies. "
                     "Tilt them toward visual centroid affinity without changing the implied correct mass. "
                     "Only a diagnostic, conditional on the known true class. The true label is unavailable to Wang.",
                slope_bounds=[0., LIMIT], shuffle_seed=probe.SEED, permutations=probe.PERMUTATIONS,
                guards="Positive wrong-alternative Brier gain pooled and in all three groups against class/noise, "
                       "paired source-profile shuffle tail <= .05 and positive binary Brier gain in both "
                       "Cup/Pear directions at 92%. A pass nominates only a subsequent label-blind spike cue test.",
                held_outcomes_allowed=False, raw_human_rows_allowed=False, native_or_gpu_allowed=False)


def visual_design(lock):
    protocol = read(checked(lock["protocol"]))
    samples = read(checked(lock["inspection"]))["features"]["samples"]
    fold = protocol["tasks"][archive.TASK]["folds"]["source"][0]
    train = set(fold["train_ids"])
    require(not train & set(fold["validation_ids"]), "Source held and ownTRAIN overlap")
    ids = np.array([i for i, row in enumerate(samples) if row["source_id"] in train])
    labels, noise, cells, groups, _, shuffles = partition(samples, ids, protocol)
    sources = np.array([samples[i]["source_id"] for i in ids])
    pixels = read(checked(lock["pixels"]))
    require(pixels["status"] == "original_JPEGs_verified" and pixels["version"] == 32
            and sorted(row["index"] for row in pixels["rows"]) == ids.tolist(),
            "The exact visual embeddings must use all original ownTRAIN JPEGs")
    with np.load(checked(lock["visual"]), allow_pickle=False) as saved:
        for name, expected in (("indices", ids), ("sources", sources), ("labels", labels), ("noise", noise)):
            np.testing.assert_array_equal(saved[name], expected)
        x = saved["features"].astype(np.float64)
    require(x.shape == (560, 512) and np.isfinite(x).all(), "Invalid frozen visual geometry")
    np.testing.assert_allclose(np.linalg.norm(x, axis=1), 1., atol=2e-6, rtol=0.)
    rival = ~np.eye(4, dtype=bool)[labels]
    score = np.empty((3, 560, 4))
    for group in range(3):
        fit = groups != group
        centroid = np.stack([x[fit & (noise == .68) & (labels == i)].mean(axis=0) for i in range(4)])
        norms = np.linalg.norm(centroid, axis=1, keepdims=True)
        require((norms > 0.).all(), "Empty complementary centroid")
        scores = x @ (centroid / norms).T
        for cell in range(20):
            rows = cells == cell
            scores[rows] -= scores[rows & fit].mean(axis=0)
        score[group] = np.where(rival, scores, 0.)
    return ids, labels, noise, cells, groups, shuffles, score, rival


def tilt(probability, score, slope):
    shifted = probability * np.exp(slope[:, None, None] * score)
    return shifted / shifted.sum(axis=2, keepdims=True)


def fit_slope(counts, prior, score):
    """The derivative is monotone; fit all pre-registered permutations together."""
    wrong = counts.sum(axis=2)
    observed = (counts * score).sum(axis=(1, 2))

    def derivative(slope):
        return (wrong * (tilt(prior, score, slope) * score).sum(axis=2)).sum(axis=1) - observed

    low, high = np.zeros(len(counts)), np.full(len(counts), LIMIT)
    at_lower, at_upper = derivative(low) >= 0., derivative(high) <= 0.
    for _ in range(29):
        center = (low + high) / 2.
        positive = derivative(center) > 0.
        low, high = np.where(positive, low, center), np.where(positive, center, high)
    slope = np.where(at_lower, 0., np.where(at_upper, LIMIT, (low + high) / 2.))

    def objective(value):
        normalizer = (prior[0] * np.exp(value * score)).sum(axis=1)
        return float(wrong[0] @ np.log(normalizer) - value * observed[0])

    independent = minimize_scalar(objective, bounds=(0., LIMIT), method="bounded", options={"xatol": 1e-9})
    require(independent.success and abs(objective(slope[0]) - min(objective(0.), objective(LIMIT), independent.fun)) < 1e-7,
            "Observed slope does not reproduce the scalar bounded optimum")
    return slope


def compare(y, score, rival, cells, groups, labels, noise):
    wrong_y = y * rival
    wrong = wrong_y.sum(axis=2)
    probabilities = np.divide(wrong_y, wrong[:, :, None], out=np.zeros_like(y), where=wrong[:, :, None] > 0.)
    base, predicted = np.empty_like(y), np.empty_like(y)
    slopes = []
    for group in range(3):
        fit, check = groups != group, groups == group
        cell_counts = np.stack([wrong_y[:, fit & (cells == i)].sum(axis=1) for i in range(20)], axis=1)
        mass = cell_counts.sum(axis=2, keepdims=True)
        uniform = np.stack([rival[np.flatnonzero(cells == i)[0]] / 3. for i in range(20)])
        prior = np.divide(cell_counts, mass, out=np.broadcast_to(uniform, cell_counts.shape).copy(), where=mass > 0.)
        slope = fit_slope(wrong_y[:, fit], prior[:, cells[fit]], score[group, fit])
        slopes.append(float(slope[0]))
        base[:, check] = prior[:, cells[check]]
        predicted[:, check] = tilt(base[:, check], score[group, check], slope)
    require(not predicted[:, ~rival].any() and np.allclose(predicted.sum(axis=2), 1.),
            "Conditional rival distribution failed its support or mass check")
    null_loss = (base - probabilities) ** 2 * wrong[:, :, None]
    new_loss = (predicted - probabilities) ** 2 * wrong[:, :, None]
    gains = (null_loss - new_loss).sum(axis=(1, 2)) / wrong.sum(axis=1)
    focal = {}
    for label, alternate in ((2, 3), (3, 2)):
        take = (labels == label) & (noise == .92)
        divisor = wrong[0, take].sum()
        focal[f"{archive.CLASSES[label]}_to_{archive.CLASSES[alternate]}"] = dict(
            baseline=float(null_loss[0, take, alternate].sum() / divisor),
            candidate=float(new_loss[0, take, alternate].sum() / divisor),
            gain=float((null_loss[0, take, alternate] - new_loss[0, take, alternate]).sum() / divisor))
    folds = [float((null_loss[0, groups == i] - new_loss[0, groups == i]).sum() / wrong[0, groups == i].sum())
             for i in range(3)]
    tail = float((1 + np.count_nonzero(gains[1:] >= gains[0] - 1e-15)) / len(gains))
    gates = dict(pooled=gains[0] > 1e-12, all_groups=min(folds) > 1e-12, grouped_tail=tail <= .05,
                 both_focal=all(row["gain"] > 1e-12 for row in focal.values()))
    return dict(baseline=float(null_loss[0].sum()/wrong[0].sum()), candidate=float(new_loss[0].sum()/wrong[0].sum()),
                pooled_gain=float(gains[0]), grouped_shuffle_tail=tail, fold_gains=folds, focal=focal, slopes=slopes,
                gates={key:bool(value) for key, value in gates.items()}, supports_spike_cue=all(gates.values()))


def run(digest):
    ref = bind(PLAN)
    lock = read(checked(ref))
    require(ref["sha256"] == digest and lock == registration()
            and not any(p.exists() for p in (PRETARGET, FEATURES, REPORT)), "Use the unchanged prospective plan once")
    start, wall = process_time(), perf_counter()
    with reserve(archive.WORK / "cpu_fit_slots", timeout=60), threadpool_limits(limits=1):
        ids, labels, noise, cells, groups, shuffles, score, rival = visual_design(lock)
        with FEATURES.open("xb") as stream:
            np.savez_compressed(stream, indices=ids, affinity=score, labels=labels, noise=noise, groups=groups)
        before = save_new(PRETARGET, dict(registration=ref, visual_scores=bind(FEATURES), images=len(ids),
                                         human_choice_values_opened=False, recorded_at=now()))
        with np.load(checked(lock["targets"]), allow_pickle=False) as store:
            full = store["full"]
        mass = full.sum(axis=1)
        np.testing.assert_array_equal(np.flatnonzero(mass), ids)
        counts = np.rint(full[ids] * 11200).astype(np.int64)
        np.testing.assert_allclose(full[ids], counts / 11200., rtol=0., atol=1e-12)
        np.testing.assert_array_equal(counts.sum(axis=1), 20)
        require(counts.sum() == 11200 and counts.min() >= 0, "The original ownTRAIN counts differ")
        result = compare((counts / 20.)[shuffles], score, rival, cells, groups, labels, noise)
        prior = read(checked(lock["previous"]))["tasks"][archive.TASK]["metrics"]["wrong_alternative"]
        np.testing.assert_allclose(result["baseline"], prior["baseline_loss"], rtol=0., atol=1e-12)
    return save_new(REPORT, dict(schema=SCHEMA, registration=ref, pretarget=before, status="ownTRAIN_complete",
        observations=11200, images=560, result=result, prior_CLIP_ridge=prior["probe_loss"],
        actual_process_seconds=process_time()-start, wall_seconds=perf_counter()-wall,
        raw_human_rows_read=False, held_outcomes_read=False, new_native_paths=0, fit_accepted=False, recorded_at=now()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "run"))
    parser.add_argument("--digest")
    args = parser.parse_args()
    if args.action == "register":
        print(save_new(PLAN, registration()))
    else:
        print(run(args.digest))
