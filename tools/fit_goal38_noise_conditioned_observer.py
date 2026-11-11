"""Test whether causal evidence or native Wang state improves time and confidence beyond noise."""

from argparse import ArgumentParser
import json
from pathlib import Path
import time

from tools.compare_goal38_sensory_reporting import load_plan, save_new
from tools.validate_goal38_reporting_folds import CONTEXTS, TASKS, WORK, checked, inputs, new_path, partition, require
import numpy as np
from scipy.optimize import least_squares
from scipy.special import expit, logit

from behavioral.pilot.observation import make_native
from behavioral.research.pooled_observation import make_target
from behavioral.research.pooled_protocol import NOISES
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read, sha


SCHEMA = "goal38_noise_conditioned_observer_v1"
ENDPOINTS = ("DT", "RT", "C")
METRICS = ("DT_mean_mae_s", "RT_mean_mae_s", "C_mean_mae")
FIELDS = ("decision_time_s", "reaction_time_s", "confidence_0_100")
ARMS = ("sensory_features", "wang_features")
WEIGHTS = dict(condition_means=.75, image_means=.25, ridge=.015)
LIMITS = (.7, .7, .7, .7, 2., 2.)
WATCHDOG = 30


def register(sensory_registration, digest, locks, output):
    plan, _ = load_plan(sensory_registration, digest)
    tasks = {}
    for task, path in zip(TASKS, locks, strict=True):
        d = read(path)
        require(d["task"] == task and d["status"] == "locked_sensory_TRAIN"
                and d["registration"] == bind(sensory_registration), "Exact matched sensory inputs required")
        tasks[task] = dict(sensory_TRAIN=bind(path), old_held=plan["tasks"][task]["held"])
    return save_new(new_path(output), dict(schema=SCHEMA, status="registered_before_observer_fit", source=bind(__file__),
        sensory_registration=bind(sensory_registration), tasks=tasks, noise_levels=NOISES, recorded_at=now(), loss_weights=WEIGHTS,
        bounds=LIMITS, watchdog_seconds=WATCHDOG, maximum_evaluations=300,
        baseline="Equal-class arithmetic means at each recorded noise level, using ownTRAIN human responses. "
                 "Both six-coefficient alternatives equal the noise-only baseline at zero.",
        features=dict(sensory_features="log1p total and leading-minus-second physical input dose in mean Hz over 1000ms",
                      wang_features="log latency in seconds protected at one physical tick, log1p decision-time top-rate gap in Hz"),
        calibration="OwnTRAIN noise-specific centering/scaling and shared residual weights. Positive elapsed report "
                    "means with RT>=DT and sigmoid confidence. Same native unique-report support for both alternatives.",
        interpretation="Arithmetic mean predictions only. Completion interval is an empirical output. "
                       "The sensory arm uses known stimulus noise and fixed-window evidence; report availability is matched to Wang.",
        no_new_simulations=True, no_choice_changes=True))


def read_registration(path, digest):
    d = read(path)
    require(sha(path) == digest and d["source"] == bind(__file__) and d["schema"] == SCHEMA
            and d["status"] == "registered_before_observer_fit" and d["loss_weights"] == WEIGHTS, "Exact observer protocol required")
    ref = d["sensory_registration"]
    _, original = load_plan(checked(ref), ref["sha256"])
    return d, original


def sensory_inputs(task, spec):
    source = read(checked(spec["tasks"][task]["sensory_TRAIN"]))
    with np.load(checked(source["sensory_cache"]), allow_pickle=False) as z:
        rates = np.average(z["rates_hz"], axis=1, weights=np.diff(z["relative_bin_edges_ms"]))
    top = np.partition(rates, -2, axis=1)
    return np.log1p(np.column_stack((rates.sum(1), top[:, -1] - top[:, -2])))


def report_view(target, rows, sensory):
    native = make_native(rows, target.k)
    active = [rows[i] for i in native.valid_indices]
    require(active and native.groups == target.groups, "Native response support differs from human task")
    cells = {c: i for i, c in enumerate(target.groups)}
    image = np.array([r["index"] for r in active], dtype=int)
    noise = np.array([NOISES.index(r["noise_level"]) for r in active])
    group = np.array([cells[r["noise_level"], r["label"]] for r in active])
    w = native.weights[native.valid_indices]
    group_total = np.bincount(group, weights=w, minlength=len(cells))
    require(np.all(group_total > 0), "At least one measured neural report required per class/noise cell")
    return dict(rows=rows, active=active, image=image, noise=noise, group=group, weights=w, group_total=group_total,
                features={ARMS[0]: sensory[image], ARMS[1]: np.column_stack((native.log_latency, native.log_gap))})


def noise_anchor(target):
    groups = np.array([g[0] for g in target.groups])
    means = np.array([[np.mean(target.means[k][groups == noise]) for k in ENDPOINTS] for noise in NOISES])
    require(np.isfinite(means).all() and np.all(means[:, 0] > 0) and np.all(means[:, 1] > means[:, 0])
            and np.all((means[:, 2] > 0) & (means[:, 2] < 100)), "Noise-only anchor outside positive report domain")
    return means


def standardize_train(features, view):
    offsets, scales = [], []
    for j in range(len(NOISES)):
        use = view["noise"] == j
        weights = view["weights"][use]
        x = features[use]
        offset = np.average(x, axis=0, weights=weights)
        scale = np.sqrt(np.average((x - offset) ** 2, axis=0, weights=weights))
        offsets.append(offset)
        scales.append(np.maximum(scale, .05))
    return np.array(offsets), np.array(scales)


def predict(theta, design, anchors):
    correction = design @ theta.reshape(3, 2).T
    dt = anchors[:, 0] * np.exp(correction[:, 0])
    finish = (anchors[:, 1] - anchors[:, 0]) * np.exp(correction[:, 1])
    confidence = 100 * expit(logit(anchors[:, 2] / 100) + correction[:, 2])
    return np.column_stack((dt, dt + finish, confidence))


def pool(values, codes, weights, total):
    return np.column_stack([np.bincount(codes, weights=weights * x, minlength=len(total)) / total for x in values.T])


def human_image_means(train, view):
    indices, inverse = np.unique(view["image"], return_inverse=True)
    code = {i: j for j, i in enumerate(indices)}
    source = {(r["source_id"], r["noise_level"]): code[r["index"]] for r in view["active"]}
    sums = np.zeros((len(indices), 3))
    counts = np.zeros_like(sums)
    for row in train:
        idx = source.get((row["source_id"], row["noise_level"]))
        if idx is None:
            continue
        for j, (label, field) in enumerate(zip(ENDPOINTS, FIELDS, strict=True)):
            if row["valid_" + label]:
                sums[idx, j] += row[field]
                counts[idx, j] += 1
    require(np.any(counts > 0, axis=0).all(), "Missing training image-level report data")
    return np.divide(sums, counts, where=counts > 0, out=np.full_like(sums, np.nan)), inverse


def fit_arm(train, target, view, features, anchors, norms):
    offset, scale = standardize_train(features, view)
    noise, groups, weights = (view[k] for k in ("noise", "group", "weights"))
    design = (features - offset[noise]) / scale[noise]
    human = np.column_stack([target.means[k] for k in ENDPOINTS])
    images, inverse = human_image_means(train, view)
    image_total = np.bincount(inverse, weights=weights, minlength=len(images))
    valid = np.isfinite(images)
    normal = np.array([norms[k] for k in ENDPOINTS])
    group_factor = np.sqrt(WEIGHTS["condition_means"] / human.size)
    image_factor = np.sqrt(WEIGHTS["image_means"] / valid.sum())
    deadline = time.monotonic() + WATCHDOG
    began = time.thread_time()

    def objective(theta):
        if time.monotonic() >= deadline:
            raise TimeoutError("Local observer watchdog")
        y = predict(theta, design, anchors[noise])
        g = pool(y, groups, weights, view["group_total"])
        i = pool(y, inverse, weights, image_total)
        return np.r_[group_factor * ((g - human) / normal).ravel(),
                     image_factor * ((i - images) / normal)[valid], np.sqrt(WEIGHTS["ridge"]) * theta]

    initial = np.zeros(6)
    initial_residual = objective(initial)
    try:
        result = least_squares(objective, initial, bounds=(-np.array(LIMITS), np.array(LIMITS)), max_nfev=300,
                               ftol=1e-10, xtol=1e-10, gtol=1e-9)
    except TimeoutError as exc:
        return dict(status="invalid", reason=str(exc), process_seconds=time.thread_time()-began)
    initial_cost = float(initial_residual @ initial_residual / 2)
    ok = (result.success and np.isfinite(result.x).all() and np.isfinite(result.cost) and result.optimality <= 1e-6
          and result.cost <= initial_cost + 1e-12)
    report = dict(status="converged" if ok else "invalid", objective=float(result.cost), zero_objective=initial_cost,
        solver_success=bool(result.success), message=str(result.message), optimality=float(result.optimality),
        evaluations=int(result.nfev), process_seconds=time.thread_time()-began, training_images=len(images),
        unique_training_neural_paths=len(view["active"]))
    if ok:
        report.update(weights=result.x.tolist(), offset=offset.tolist(), scale=scale.tolist())
    return report


def fit(registration, digest, task, output):
    d, plan = read_registration(registration, digest)
    output = new_path(output)
    output.mkdir()
    with reserve(WORK / "cpu_fit_slots", timeout=30):
        protocol, human, native = inputs(plan, task)
        sensory = sensory_inputs(task, d)
        fits = {}
        for grouping, number in sorted(CONTEXTS):
            name = f"{grouping}_{number}"
            spec, train, (learn, _) = partition(protocol, human, native, grouping, number)
            norms = spec["norms"]
            target = make_target(train, int(task[0]), norms=norms)
            rows = [r for r, use in zip(native, learn, strict=True) if use]
            view = report_view(target, rows, sensory)
            anchors = noise_anchor(target)
            results = {arm: fit_arm(train, target, view, view["features"][arm], anchors, norms) for arm in ARMS}
            fits[name] = save_new(output / (name + ".json"), dict(context=name, train_signature=spec["train_signature"],
                fitted=results, noise_anchor=anchors.tolist(), train_native_paths=len(rows), train_human_rows=len(train)))
            print(task, name, {a:r["status"] for a,r in results.items()}, flush=True)
    return save_new(output / "TRAIN_lock.json", dict(schema=SCHEMA, status="sealed_observer_TRAIN", task=task,
                    registration=bind(registration), fits=fits, held_outcomes_used=False, recorded_at=now()))


def evaluate(registration, digest, lock_path, lock_digest, output):
    d, plan = read_registration(registration, digest)
    lock = read(lock_path)
    require(sha(lock_path) == lock_digest and lock["registration"] == bind(registration)
            and lock["status"] == "sealed_observer_TRAIN" and not lock["held_outcomes_used"], "Exact ownTRAIN observer weights required")
    task = lock["task"]
    protocol, human, native = inputs(plan, task)
    sensory = sensory_inputs(task, d)
    prior = read(checked(d["tasks"][task]["old_held"]))
    folds = {}
    for grouping, number in sorted(CONTEXTS):
        name = f"{grouping}_{number}"
        spec, _, (_, use) = partition(protocol, human, native, grouping, number)
        rec = read(checked(lock["fits"][name]))
        require(rec["train_signature"] == spec["train_signature"], "Observer fitting partition changed")
        held_ids = set(spec["validation_ids"])
        held = [r for r in human if r[grouping + "_id"] in held_ids]
        target = make_target(held, int(task[0]), norms=spec["norms"])
        selected = [r for r, take in zip(native, use, strict=True) if take]
        view = report_view(target, selected, sensory)
        old = prior["folds"][name]
        require(len(held) == spec["validation_rows"] == old["observations"] and np.array_equal(target.matrix, old["human_response_matrix"])
                and len(selected) == old["native_and_reporting"]["paths"], "Original observer comparison population changed")
        anchors = np.asarray(rec["noise_anchor"])
        h = np.column_stack([target.means[k] for k in ENDPOINTS])
        offsets = np.array([NOISES.index(g[0]) for g in target.groups])
        no_image = anchors[offsets]
        baseline = np.abs(no_image - h).mean(axis=0)
        require(np.allclose(baseline, [old["no_image"]["metrics"][k] for k in METRICS], atol=1e-12, rtol=0),
                "Original no-image means did not replay")
        result = {}
        for arm in ARMS:
            a = rec["fitted"][arm]
            if a["status"] != "converged":
                result[arm] = dict(status="invalid_preserved", fit=a)
                continue
            noise = view["noise"]
            x = (view["features"][arm] - np.array(a["offset"])[noise]) / np.array(a["scale"])[noise]
            y = predict(np.array(a["weights"]), x, anchors[noise])
            require(np.all(np.isfinite(y)) and np.all(y[:, 0] > 0) and np.all(y[:, 1] >= y[:, 0])
                    and np.all((y[:, 2] >= 0) & (y[:, 2] <= 100)), "Predicted time or confidence outside its domain")
            group = pool(y, view["group"], view["weights"], view["group_total"])
            error = np.abs(group - h).mean(axis=0)
            result[arm] = dict(status="scored", means=group.tolist(), mae=dict(zip(METRICS, error)),
                beats_noise={k: bool(e < b) for k, e, b in zip(METRICS, error, baseline, strict=True)},
                inside_human_limits={k: bool(e <= spec["norms"][n]) for k, n, e in zip(METRICS, ENDPOINTS, error, strict=True)})
        reference = old["native_and_reporting"]["views"]["native_winner"]["metrics"]
        folds[name] = dict(human_means=h.tolist(), groups=target.groups, observations=len(held), unique_native_paths=len(view["active"]),
            matched_observers=result, noise_only_mae=dict(zip(METRICS, baseline)), noise_only_means=no_image.tolist(),
            original_Wang_observer_mae={k: reference[k] for k in METRICS}, limits={k:spec["norms"][n] for k,n in zip(METRICS, ENDPOINTS)})
    return save_new(new_path(output), dict(schema=SCHEMA, status="held_observation_comparison", task=task, folds=folds,
        registration=bind(registration), TRAIN_lock=bind(lock_path), scored_choice_changes=0, new_native_paths=0,
        model_promoted=False, recorded_at=now()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    stage = parser.add_subparsers(dest="stage", required=True)
    make = stage.add_parser("register")
    make.add_argument("--sensory-registration", type=Path, required=True)
    make.add_argument("--sensory-sha256", required=True)
    make.add_argument("--sensory-locks", type=Path, nargs=2, required=True)
    build = stage.add_parser("fit")
    build.add_argument("--task", choices=TASKS, required=True)
    evaluate_args = stage.add_parser("evaluate")
    evaluate_args.add_argument("--TRAIN-lock", type=Path, required=True)
    evaluate_args.add_argument("--TRAIN-sha256", required=True)
    for subparser in (make, build, evaluate_args):
        subparser.add_argument("--output", type=Path, required=True)
    for subparser in (build, evaluate_args):
        subparser.add_argument("--registration", type=Path, required=True)
        subparser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    if args.stage == "register":
        result = register(args.sensory_registration, args.sensory_sha256, args.sensory_locks, args.output)
    elif args.stage == "fit":
        result = fit(args.registration, args.sha256, args.task, args.output)
    else:
        result = evaluate(args.registration, args.sha256, args.TRAIN_lock, args.TRAIN_sha256, args.output)
    print(json.dumps(result))
