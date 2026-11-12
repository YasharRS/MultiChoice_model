"""Prospective matched K4 geometry diagnostic on exact source_0 ownTRAIN."""
from argparse import ArgumentParser
from pathlib import Path

from tools import audit_goal39_image_choice_localization as probe
from tools import audit_goal39_raw_regional_signal as raw
from tools import goal39_k4_archive as archive

import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist, pdist

from bridge.frozen_case_data import load_case
from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


SCHEMA = "goal39_k4_regional_rbf_geometry_v1"
TASK = "4class"
PRIOR_NAME = "raw_regional_signal_01.json"
ALPHA = .05


def register(output):
    require(output.resolve().is_relative_to(probe.OUT.resolve()), "Use a scoped Goal 39 path")
    prior_path = probe.OUT / PRIOR_NAME
    prior = read(prior_path)
    require(prior["schema"] == raw.SCHEMA and prior["status"] == "ownTRAIN_raw_region_signal_complete"
            and prior["held_outcomes_read"] is False, "Exact preceding regional probe required")
    source_lock = read(checked(prior["registration"]))
    manifest = source_lock["manifests"][TASK]
    require(manifest["sha256"] == raw.MANIFESTS[TASK][0], "Protected K4 archive changed")
    return save_new(output, dict(
        schema=SCHEMA, status="locked_before_geometry_scoring", source=bind(__file__),
        prior=bind(prior_path), manifest=manifest, adapter=bind(archive.__file__), raw_helper=bind(raw.__file__),
        probe=bind(probe.__file__), task=TASK, outer_context="source_0 ownTRAIN",
        primary="Wrong-alternative Brier, weighted by observed number of wrong human choices",
        geometry="For each class and inner fold use three fixed causal epoch summaries of regional "
                 "cumulative first spikes. Center by complementary TRAIN noise means, scale by TRAIN "
                 "residual RMS, use Gaussian kernel exp(-d2/median_positive_TRAIN_pair_d2). "
                 "Project kernel and targets off training noise means; fixed ridge 1. "
                 "Use the same probability clipping and renormalization as the earlier linear probe.",
        comparison="Same inner folds and all 499 source-block permutations for the new geometry, "
                   "archived regional linear recipe, and class/noise-only means. Primary conjunction "
                   "requires positive Brier gain versus both controls at .05 on this common-profile "
                   "shuffle, positive fold gains versus class/noise in all three folds, and "
                   "non-increased pooled difficulty Brier versus both controls.",
        multiplicity="Two one-sided tests form a conjunction; difficulty is a descriptive guard.",
        inference="A whole five-noise outcome profile is permuted within class and inner source fold. "
                  "Paired kernel-difference tail is against no image alignment, not a conditional null "
                  "given that the linear representation already carries some signal. True class is a "
                  "diagnostic stratum, not a model input.",
        permutations=probe.PERMUTATIONS, ridge=probe.RIDGE, alpha=ALPHA,
        held_outcomes_allowed=False, recorded_at=now()))


def nonlinear_operators(x, label, cell, inner):
    for target_class in np.unique(label):
        belongs = label == target_class
        for fold in range(3):
            train = np.flatnonzero(belongs & (inner != fold))
            valid = np.flatnonzero(belongs & (inner == fold))
            baseline = (cell[valid, None] == cell[None, train]).astype(float)
            require(np.all(baseline.sum(1) > 0), "Complementary TRAIN noise cell is empty")
            baseline /= baseline.sum(1, keepdims=True)
            cell_projection = (cell[train, None] == cell[None, train]).astype(float)
            cell_projection /= cell_projection.sum(1, keepdims=True)
            residual_projection = np.eye(len(train)) - cell_projection
            train_x = residual_projection @ x[train]
            valid_x = x[valid] - baseline @ x[train]
            scale = np.sqrt(np.mean(train_x ** 2, axis=0))
            active = scale > 1e-12
            train_x = train_x[:, active] / scale[active]
            valid_x = valid_x[:, active] / scale[active]
            distances = pdist(train_x, metric="sqeuclidean")
            positive = distances[distances > 0.]
            require(len(positive) > 0, "No positive TRAIN pair distances")
            bandwidth2 = float(np.median(positive))
            kernel = np.exp(-cdist(train_x, train_x, metric="sqeuclidean") / bandwidth2)
            cross = np.exp(-cdist(valid_x, train_x, metric="sqeuclidean") / bandwidth2)
            gram = residual_projection @ kernel @ residual_projection
            gram.flat[::len(train)+1] += probe.RIDGE
            centered_cross = (cross - baseline @ kernel) @ residual_projection
            transfer = solve(gram, centered_cross.T, assume_a="pos").T
            operator = baseline + transfer @ residual_projection
            require(np.allclose(operator.sum(1), 1., atol=1e-12, rtol=0.)
                    and np.allclose(operator @ cell_projection, baseline, atol=1e-12, rtol=0.),
                    "Nonlinear residual operator must preserve each noise-cell constant")
            yield train, valid, baseline, operator, bandwidth2


def scores(x, y, label, cell, inner):
    baseline = np.empty_like(y)
    linear = np.empty_like(y)
    nonlinear = np.empty_like(y)
    bandwidths = []
    linear_operators = probe.prediction_operators(x, label, cell, inner)
    for lin, rbf in zip(linear_operators, nonlinear_operators(x, label, cell, inner), strict=True):
        train, valid, control, linear_op = lin
        rt, rv, rc, nonlinear_op, bandwidth2 = rbf
        require(np.array_equal(train, rt) and np.array_equal(valid, rv) and np.array_equal(control, rc),
                "Geometry arms do not share fold/train baseline")
        bandwidths.append(dict(label=int(label[valid[0]]), fold=int(inner[valid[0]]), squared_distance=bandwidth2))
        baseline[:, valid] = control @ y[:, train]
        linear[:, valid] = probe.probabilities(linear_op @ y[:, train], baseline[:, valid])
        nonlinear[:, valid] = probe.probabilities(nonlinear_op @ y[:, train], baseline[:, valid])
    baseline_d, baseline_a, wrong = probe.losses(baseline, y, label)
    linear_d, linear_a, _ = probe.losses(linear, y, label)
    nonlinear_d, nonlinear_a, _ = probe.losses(nonlinear, y, label)
    metrics = {}
    for name, b, l, r, weights in (
        ("difficulty", baseline_d, linear_d, nonlinear_d, np.ones_like(wrong)),
        ("wrong_alternative", baseline_a, linear_a, nonlinear_a, wrong),
    ):
        mass = weights.sum(1)
        require(np.all(mass > 0.), "Endpoint has no observed weight")
        absolute = {arm: float(values[0].sum() / mass[0])
                    for arm, values in (("class_noise", b), ("regional_linear", l), ("regional_rbf", r))}
        contrasts = {}
        for arm, values in (("class_noise", b), ("regional_linear", l)):
            diff = values - r
            gain = diff.sum(1) / mass
            fold_gains = {}
            for fold in range(3):
                mask = inner == fold
                require(weights[0, mask].sum() > 0., "No endpoint weight in inner fold")
                fold_gains[str(fold)] = float(diff[0, mask].sum() / weights[0, mask].sum())
            contrasts[arm] = dict(gain=float(gain[0]), fold_gains=fold_gains,
                                  null_q95=float(np.quantile(gain[1:], .95)),
                                  permutation_tail_fraction=float((1+(gain[1:] >= gain[0]).sum())/len(gain)))
        metrics[name] = dict(loss=absolute, contrasts=contrasts)
    return metrics, bandwidths


def run(registration, digest, output):
    lock = read(registration)
    require(bind(registration)["sha256"] == digest and lock["schema"] == SCHEMA
            and lock["status"] == "locked_before_geometry_scoring"
            and lock["source"] == bind(__file__) and lock["held_outcomes_allowed"] is False,
            "Exact prospective geometry registration required")
    require(output.resolve().is_relative_to(probe.OUT.resolve()) and not output.exists(), "Use a new scoped result")
    for key, module in (("adapter", archive), ("raw_helper", raw), ("probe", probe)):
        require(bind(module.__file__) == lock[key], "A bound source file changed")
    prior = read(checked(lock["prior"]))["tasks"][TASK]["outcomes"]
    with reserve(probe.WORK / "cpu_fit_slots", timeout=30):
        data = archive.load()
        _, target, labels, cell, inner, blocks = probe.prepare(data, 4, archive.TRAIN_IMAGES)
        case = load_case(checked(lock["manifest"]), "trained", "test_noisy", "regional_sum")
        require(case["provenance"]["checkpoint_sha256"] == archive.CHECKPOINT_SHA256, "Wrong Conv3 weights")
        for i, source, label, noise in zip(data["ids"], data["sources"], labels, data["noise"], strict=True):
            row = case["rows"][i]
            require((row["row_index"], row["source_id"], row["label"], row["noise_level"]) ==
                    (i, source, label, noise), "Regional input identity changed")
        x = raw.raw_epochs(case["matrices"]["times"], data["ids"], data["lengths"])
        del case
        shuffled = probe.permutations(blocks, len(target))
        require(np.all(cell[shuffled] == cell) and np.all(inner[shuffled] == inner), "Shuffle left the source block")
        metrics, bandwidths = scores(x, target[shuffled], labels, cell, inner)
    for endpoint, result in metrics.items():
        require(np.isclose(prior[endpoint]["probe_loss"], result["loss"]["regional_linear"], atol=1e-13, rtol=0.)
                and np.isclose(prior[endpoint]["baseline_loss"], result["loss"]["class_noise"], atol=1e-13, rtol=0.),
                "Matched linear or class/noise reference did not reproduce")
    primary = metrics["wrong_alternative"]["contrasts"]
    guards = dict(
        positive_primary_vs_both=all(v["gain"] > 0. for v in primary.values()),
        primary_tail_at_most_alpha_vs_both=all(v["permutation_tail_fraction"] <= ALPHA for v in primary.values()),
        primary_positive_all_source_folds=all(v > 0. for v in primary["class_noise"]["fold_gains"].values()),
        difficulty_nonworse_vs_both=all(v["gain"] >= -1e-12 for v in metrics["difficulty"]["contrasts"].values()),
    )
    return save_new(output, dict(schema=SCHEMA, status="ownTRAIN_matched_geometry_complete",
        registration=bind(registration), task=TASK, ownTRAIN_images=archive.TRAIN_IMAGES,
        ownTRAIN_human_observations=archive.TRAIN_IMAGES * archive.HUMANS_PER_IMAGE,
        metrics=metrics, bandwidths=bandwidths, guards=guards, diagnostic_guard_pass=all(guards.values()),
        held_outcomes_read=False, new_native_paths=0, connector_or_wang_fits=0, recorded_at=now()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    register_cmd = sub.add_parser("register")
    run_cmd = sub.add_parser("run")
    run_cmd.add_argument("--registration", type=Path, required=True)
    run_cmd.add_argument("--sha256", required=True)
    for command in (register_cmd, run_cmd):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(register(args.output) if args.action == "register" else run(args.registration, args.sha256, args.output))
