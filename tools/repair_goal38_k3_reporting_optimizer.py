"""Retry only the two exhausted K3 ownTRAIN reporting fits with the same loss."""

from argparse import ArgumentParser
import json
from pathlib import Path
import time

from tools.validate_goal38_reporting_folds import (
    ARMS, CONFIG, CONTEXTS, WORK, checked, design, inputs, load_registration, new_path, own_train_fractions, partition, require,
)
import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax, rel_entr

from behavioral.pilot.observation import make_native
from behavioral.research.pooled_observation import make_target
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now, state_lock, write_json
from tools.protected_kinetic_api import bind, read, sha


SCHEMA = "goal38_k3_reporting_solver_repair_v1"
REPAIR = {"source_1", "source_2"}
OPTIONS = dict(maxiter=1200, maxfun=8000, gtol=1.e-8, ftol=1.e-14, maxls=40)
WATCHDOG = 30


def register(original, output):
    output = new_path(output)
    d = read(original)
    require(d["task"] == "3class" and d["status"] == "locked_ownTRAIN_fits" and not d["held_outcomes_used"],
            "Original sealed K3 TRAIN result required")
    load_registration(checked(d["registration"]), d["registration"]["sha256"])
    failed = {}
    for key, ref in d["folds"].items():
        a = read(checked(ref))["fits"]
        require(a[ARMS[0]]["status"] == "converged", "No exact simpler solution for warm start")
        if a[ARMS[1]]["status"] == "invalid":
            require("maximum number of function evaluations" in a[ARMS[1]]["error"], "Unverified failure cause")
            failed[key] = a[ARMS[1]]
    require(set(failed) == REPAIR, "Only the two exhausted K3 TRAIN attempts can be retried")
    with state_lock(output):
        require(not output.exists(), "Repair registration already exists")
        write_json(output, dict(schema=SCHEMA, status="locked_before_retry", source=bind(__file__),
            original=bind(original), recorded_at=now(), failed=failed,
            method="Same objective, feature scaling, bounds and acceptance. Lift the converged winner-only model into "
                   "the trajectory feature space, then one bounded analytic-gradient L-BFGS-B attempt per failed context.",
            options=OPTIONS, watchdog_seconds_per_attempt=WATCHDOG, unchanged_successful_fits=True, new_held_outcomes=False))
    return bind(output)


def context_data(protocol, human, native, features, grouping, number):
    spec, train, (learn, _) = partition(protocol, human, native, grouping, number)
    endpoints = [r for r, keep in zip(native, learn, strict=True) if keep]
    norms = dict(spec["norms"], accuracy=spec["accuracy_margin"])
    target = make_target(train, 3, norms=norms)
    fractions = own_train_fractions(train, endpoints, 3)
    locked = make_native(endpoints, 3)
    conditions = {c: i for i, c in enumerate(target.groups)}
    codes = np.array([conditions[r["noise_level"], r["label"]] for r in endpoints])
    sizes = np.bincount(codes, minlength=len(conditions))
    valid = np.array([r["choice"] >= 0 for r in endpoints])
    noise = np.array([r["noise_level"] for r in endpoints])[valid]
    fixed = locked.matrix.copy()
    fixed[:, :3] = 0.
    return target, norms, features[learn][valid], noise, codes[valid], sizes, fixed, fractions[valid]


def objective(x, target, norms, groups, sizes, fixed, fractions):
    human = target.matrix
    k = target.k
    cells = np.arange(len(human))
    labels = np.array([cell[1] for cell in target.groups])
    js = 4 * len(human) * np.log(2) * norms["choice_jsd"]
    acc = 2 * len(human) * norms["accuracy"]
    ce = CONFIG["per_image_choice_CE_weight"] / (np.log(k) * len(x))
    scale = sizes[groups, None]

    def value_and_gradient(flat):
        log_probability = log_softmax(x @ flat.reshape(x.shape[1], k), axis=1)
        p = np.exp(log_probability)
        model = fixed.copy()
        np.add.at(model[:, :k], groups, p / scale)
        middle = (human + model) / 2
        residual = model[cells, labels] - human[cells, labels]
        error = np.hypot(residual, CONFIG["accuracy_smoothing"])
        penalty = CONFIG["l2"]
        value = (np.sum(rel_entr(human, middle) + rel_entr(model, middle)) / js + error.sum() / acc
                 - ce * np.sum(fractions * log_probability) + penalty * (flat @ flat) / 2)
        dmodel = np.log(model[:, :k] / middle[:, :k]) / js
        dmodel[cells, labels] += residual / (acc * error)
        dp = dmodel[groups] / scale
        dlogits = p * (dp - (p * dp).sum(1, keepdims=True)) + ce * (p - fractions)
        return float(value), (x.T @ dlogits).ravel() + penalty * flat

    return value_and_gradient


def projected_norm(point, gradient, limit):
    g = gradient.copy()
    g[((point <= -limit) & (g > 0)) | ((point >= limit) & (g < 0))] = 0.
    return float(np.abs(g).max())


def retry(data, original):
    target, norms, features, noise, codes, sizes, fixed, fractions = data
    x, offset, scale = design(features, noise, ARMS[1])
    k = target.k
    simple = original[ARMS[0]]
    warm = np.zeros((x.shape[1], k))
    old = np.asarray(simple["weights"])
    d = (x.shape[1] - 2) // 2
    keep = [0, *range(1, k + 1), 1 + d, *range(2 + d, 2 + d + k)]
    require(np.array_equal(offset[:k], simple["offset"]) and np.array_equal(scale[:k], simple["scale"]),
            "Cannot embed the exact simpler TRAIN predictor")
    warm[keep] = old
    loss = objective(x, target, norms, codes, sizes, fixed, fractions)
    initial = loss(warm.ravel())[0]
    zero = loss(np.zeros(warm.size))[0]
    require(abs(initial - simple["fit"]["objective"]) < 1.e-11, "Warm start must exactly replay simpler TRAIN loss")
    deadline = time.monotonic() + WATCHDOG
    cpu = time.thread_time()
    calls = 0

    def budgeted(point):
        nonlocal calls
        if time.monotonic() >= deadline:
            raise TimeoutError("Local fit watchdog")
        calls += 1
        return loss(point)

    limit = CONFIG["weight_bound"]
    try:
        fit = minimize(budgeted, warm.ravel(), jac=True, method="L-BFGS-B",
                       bounds=[(-limit, limit)] * warm.size, options=OPTIONS)
    except TimeoutError as exc:
        return dict(status="invalid", error=str(exc), evaluations=calls, process_seconds=time.thread_time()-cpu)
    value, gradient = loss(fit.x)
    residual = projected_norm(fit.x, gradient, limit)
    record = dict(status="invalid", solver_success=bool(fit.success), message=str(fit.message),
                  evaluations=calls, iterations=int(fit.nit), start_objective=initial, zero_objective=zero,
                  objective=value, projected_gradient_inf=residual, process_seconds=time.thread_time()-cpu)
    if (fit.success and np.isfinite(fit.x).all() and np.isfinite([value, residual]).all()
            and residual <= CONFIG["max_projected_gradient"] and value <= min(initial, zero)):
        return dict(status="converged", weights=fit.x.reshape(warm.shape).tolist(), offset=offset.tolist(), scale=scale.tolist(),
                    fit=dict(record, status="converged"), process_seconds=record["process_seconds"])
    return record


def run(registration, digest, output):
    repair = read(registration)
    require(sha(registration) == digest and repair["source"] == bind(__file__) and repair["schema"] == SCHEMA
            and repair["status"] == "locked_before_retry" and set(repair["failed"]) == REPAIR,
            "Exact repair preregistration required")
    original = read(checked(repair["original"]))
    task = original["task"]
    plan = load_registration(checked(original["registration"]), original["registration"]["sha256"])
    output = new_path(output)
    output.mkdir()
    with reserve(WORK / "cpu_fit_slots", timeout=30):
        protocol, human, rows = inputs(plan, task)
        native = rows[:plan["tasks"][task]["images"]]
        with np.load(checked(original["native_data"]), allow_pickle=False) as z:
            features = z["features"][:len(native)]
        previous = read(checked(original["folds"]["source_0"]))["fits"][ARMS[1]]
        target, norms, values, noise, codes, sizes, fixed, fractions = context_data(protocol, human, native, features, "source", 0)
        x, _, _ = design(values, noise, ARMS[1])
        loss = objective(x, target, norms, codes, sizes, fixed, fractions)
        point = np.array(previous["weights"]).ravel()
        value, gradient = loss(point)
        direction = np.random.default_rng(0).normal(size=len(point))
        direction /= np.linalg.norm(direction)
        derivative_error = abs((loss(point+1.e-6*direction)[0] - loss(point-1.e-6*direction)[0]) / 2.e-6 - gradient @ direction)
        parity = abs(value-previous["fit"]["objective"])
        require(parity < 1.e-11 and derivative_error < 2.e-7, "Independent objective parity failed")
        folds = dict(original["folds"])
        for grouping, number in sorted(CONTEXTS):
            key = f"{grouping}_{number}"
            if key not in REPAIR:
                continue
            record = read(checked(folds[key]))
            data = context_data(protocol, human, native, features, grouping, number)
            new = retry(data, record["fits"])
            path = output / f"{key}.json"
            updated = dict(record, fits=dict(record["fits"], **{ARMS[1]: new}), original_attempt=folds[key])
            write_json(path, updated)
            folds[key] = bind(path)
            print(f"K3 {key}: {new['status']}", flush=True)
    lock = output / "TRAIN_lock.json"
    write_json(lock, dict(original, folds=folds, repair=bind(registration), objective_parity_error=parity,
                          directional_derivative_error=derivative_error, original_lock=repair["original"],
                          new_native_runs=0, repair_scored_held=False))
    return bind(lock)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    stage = parser.add_subparsers(dest="stage", required=True)
    make = stage.add_parser("register")
    make.add_argument("--original", type=Path, required=True)
    repair = stage.add_parser("run")
    repair.add_argument("--registration", type=Path, required=True)
    repair.add_argument("--sha256", required=True)
    for group in (make, repair):
        group.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(register(args.original, args.output) if args.stage == "register"
                     else run(args.registration, args.sha256, args.output)))
