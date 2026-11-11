"""Compare matched direct Conv3 evidence and full-Wang choice reporting."""

from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path
import time

from tools.validate_goal38_reporting_folds import (
    CONFIG, CONTEXTS, TASKS, WORK, checked, design, inputs, load_registration, new_path,
    own_train_fractions, partition, require,
)
import numpy as np
from scipy.optimize import minimize

from behavioral.pilot.observation import balanced_weights, choice_matrix
from behavioral.research.pooled_observation import make_target
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now, state_lock, write_json
from tools.protected_kinetic_api import bind, read, sha
from tools.repair_goal38_k3_reporting_optimizer import objective, projected_norm
from tools.review_goal38_full_corpus_choice_reporting import predict_report_probabilities
from tools.score_goal38_descriptive_native import choice_only


SCHEMA = "goal38_direct_sensory_reporting_v1"
ARMS = ("matched_clock", "fixed_window")
WINDOW_MS = 1000.
CAUSAL_WINDOW_MS = 50.
DT_MS = .1
OPTIONS = dict(maxiter=4000, maxfun=8000, gtol=1.e-8, ftol=1.e-14, maxls=40)
WATCHDOG = 30
METRICS = dict(choice_jsd="choice_jsd", accuracy_mae="accuracy")
FIT_REVIEW_STATUS = "independently_recounted_original_held_folds"


def save_new(path, payload):
    with state_lock(path):
        require(not path.exists(), "Use a new scoped record")
        write_json(path, payload)
    return bind(path)


def register(state_path, output):
    state = read(state_path)
    review = read(checked(state["original_fold_review"]))
    require(review["status"] == FIT_REVIEW_STATUS and review["metrics_replayed"] == 300
            and not review["model_promoted"], "Independently verified held Wang comparison required")
    plan_ref = state["original_fold_registration"]
    load_registration(checked(plan_ref), plan_ref["sha256"])
    sources = [bind(p) for p in (Path(__file__), Path(design.__code__.co_filename), Path(partition.__code__.co_filename),
                                Path(objective.__code__.co_filename), Path(predict_report_probabilities.__code__.co_filename))]
    refs = {}
    for task in TASKS:
        locked = state["original_fold_TRAIN_locks"][task]
        train = read(checked(locked))
        held = read(checked(review["tasks"][task]["comparison"]))
        require(train["task"] == held["task"] == task and train["registration"] == held["registration"] == plan_ref
                and held["TRAIN_lock"] == locked and not train["full_corpus_weights_used"], "Wang comparison scope changed")
        refs[task] = dict(TRAIN=locked, held=review["tasks"][task]["comparison"])
    return save_new(new_path(output), dict(schema=SCHEMA, status="locked_before_control_fit", recorded_at=now(), sources=sources,
        original_plan=plan_ref, original_review=state["original_fold_review"], tasks=refs, arms=ARMS, fit_config=CONFIG,
        optimizer=OPTIONS, watchdog_seconds=WATCHDOG, features=["leader_indicator", "log1p_trailing_50ms_Hz",
            "log1p_trailing_50ms_Hz_50ms_earlier", "log1p_average_causal_50ms_Hz_since_onset"], causal_window_ms=CAUSAL_WINDOW_MS,
        fixed_cutoff_ms=WINDOW_MS, inputs="Physical class input rates from the verified R10 archive, before neural integration.",
        matched_clock="Use the native decision tick and preserve native omission states. The leading class comes only from "
            "integrated sensory rates; tied or zero leader features are zero. This is a conditional state comparison.",
        fixed_window="Use the registered 1000ms sensory schedule, with independent sensory leader, tie and zero detection. "
            "A deterministic program is scored once per stimulus.",
        fit_scope="Same original per-fold training targets and objective, matched 4K features and interactions. "
            "Fit using R0 only. Matched-clock evaluation uses the exact R10 paths. No full-corpus weights or native winner feature.",
        outcome_scope="Choices and accuracy only. Independent direct evidence has no circuit time or confidence report. "
            "A comparison with sensory evidence does not isolate recurrent synapses from other circuit mechanisms.",
        new_native_runs=0))


def load_plan(registration, digest):
    plan = read(registration)
    require(sha(registration) == digest and plan["schema"] == SCHEMA and plan["status"] == "locked_before_control_fit"
            and plan["sources"][0] == bind(__file__) and plan["fit_config"] == CONFIG and plan["optimizer"] == OPTIONS,
            "Exact locked control protocol required")
    for ref in plan["sources"]:
        checked(ref)
    bound = plan["original_plan"]
    return plan, load_registration(checked(bound), bound["sha256"])


def sensory_programs(native, lock, window_ms):
    """Read exactly one previously verified sensory program per stimulus."""
    bins = np.round(np.linspace(50., 50. + window_ms, 31) / DT_MS) * DT_MS
    grouped = defaultdict(list)
    for row in native:
        p = row["physical_native_path"]
        require(row["repeat"] == 0 and p["version"] == 1 and p["slot"] == row["slot"]
                and p["batch"] == row["batch"] and p["seed"] == row["native_seed"]
                and row["setting"]["window_ms"] == window_ms, "Expected protected R0 sensory program")
        grouped[p["ref"], p["batch"]].append(row)
    proof = lock["rehashed_native_files"]
    k = int(native[0]["task"][0])
    result = np.full((len(native), 30, k), np.nan)
    used = []
    for (ref, batch), rows in grouped.items():
        prefix = f"{ref}/1/human_outputs/batches/batch_{batch:04d}/"
        metadata, activity = (proof[prefix + n] for n in ("batch.json", "activity.npz"))
        used.extend((metadata, activity))
        meta = read(checked(metadata))
        require(meta["index"] == batch and meta["input_window_ms"] == [50., 50. + window_ms]
                and np.allclose(meta["bin_boundaries_ms"], bins, atol=1e-8, rtol=0), "Archived sensory clock changed")
        with np.load(checked(activity), allow_pickle=False) as z:
            rates = z["input_evidence"] * float(z["gain_hz"])
        require(rates.shape == (20, 30, k) and np.isfinite(rates).all() and np.min(rates) >= 0
                and np.max(rates) * DT_MS / 1000 <= 1, "Invalid verified sensory-rate geometry or units")
        for row in rows:
            i, slot = row["index"], row["slot"]
            item = meta["items"][slot]
            require(i < len(native) and np.isnan(result[i]).all() and slot in meta["valid_slots"]
                    and all(item[x] == row[x] for x in ("index", "label", "noise_level", "source_id", "repeat"))
                    and meta["setting"] == row["setting"]
                    and np.allclose(np.average(rates[slot], axis=0, weights=np.diff(bins)), row["input_mean_hz"],
                                    atol=1e-10, rtol=1e-12), "Sensory program does not match stimulus identity")
            result[i] = rates[slot]
    require(np.isfinite(result).all(), "Missing physical sensory program")
    return result, bins - 50., used


def sensory_features(rates, edges, cutoff):
    """Causal expected population-rate summaries from a piecewise constant program."""
    cutoff = np.asarray(cutoff, dtype=float)
    require(rates.ndim == 3 and rates.shape[1] + 1 == len(edges) and cutoff.shape == (len(rates),)
            and np.isfinite(rates).all() and np.min(rates) >= 0
            and np.isfinite(cutoff).all() and np.min(cutoff) >= 0 and edges[0] == 0 and np.all(np.diff(edges) > 0),
            "Malformed causal sensory input")
    t = cutoff[:, None]
    start, end = edges[:-1], edges[1:]
    width = end - start
    h = CAUSAL_WINDOW_MS

    def dose(ms):
        return np.clip(ms - start, 0., width)

    def sum_rate(weights):
        return np.einsum("ib,ibk->ik", weights, rates)

    integral = sum_rate(dose(t))
    now_hz = sum_rate(dose(t) - dose(t - h)) / h
    before_hz = sum_rate(dose(t - h) - dose(t - 2 * h)) / h
    early = dose(t - h)
    late_start, late_end = np.maximum(start, t - h), np.minimum(end, t)
    late = np.maximum(0., late_end - late_start)
    causal_mean = sum_rate(h * early + late * (t - (late_start + late_end) / 2)) / (h * np.maximum(t, DT_MS))
    ranking = np.partition(integral, -2, axis=1)
    silent = ranking[:, -1] == 0.
    # A symmetric tie rule on integrated Hz*ms, independent of class order.
    tied = ~silent & np.isclose(ranking[:, -1], ranking[:, -2], atol=1e-10, rtol=1e-14)
    leader = np.where(silent | tied, -1, np.argmax(integral, axis=1))
    indicator = leader[:, None] == np.arange(rates.shape[-1])
    require(np.min(causal_mean) >= 0, "Causal sensory mean cannot be negative")
    return np.stack((indicator, np.log1p(now_hz), np.log1p(before_hz), np.log1p(causal_mean)), axis=1), leader, tied, silent


def build_views(native, rates, bins):
    valid = np.array([r["choice"] >= 0 for r in native])
    time_ms = np.array([1000 * r["L_s"] for r in native if r["choice"] >= 0])
    indices = np.array([r["index"] for r in native], dtype=int)
    at_clock = np.full((len(native), 4, rates.shape[-1]), np.nan)
    at_clock[valid] = sensory_features(rates[indices[valid]], bins, time_ms)[0]
    fixed, leaders, ties, silence = sensory_features(rates, bins, np.full(len(rates), WINDOW_MS))
    fixed_rows = [dict(r, choice=int(c), tie=bool(t), timeout=bool(z))
                  for r, c, t, z in zip(native[:len(rates)], leaders, ties, silence, strict=True)]
    fixed[leaders < 0] = np.nan
    return {"matched_clock": (native, at_clock), "fixed_window": (fixed_rows, fixed)}


def fit_arm(target, train, rows, features, norms):
    started = time.thread_time()
    group = {cell: i for i, cell in enumerate(target.groups)}
    codes = np.array([group[r["noise_level"], r["label"]] for r in rows])
    sizes = np.bincount(codes, minlength=len(group))
    valid = np.isfinite(features).all(axis=(1, 2))
    if np.any(np.bincount(codes[valid], minlength=len(group)) == 0):
        return dict(status="invalid", reason="no unique response in at least one training condition")
    groups, hard = choice_matrix(rows, target.k, False, balanced_weights(rows, False))
    require(groups == target.groups, "Training response support differs")
    fixed = hard.copy()
    fixed[:, :target.k] = 0
    noise = np.array([r["noise_level"] for r in rows])[valid]
    fractions = own_train_fractions(train, rows, target.k)[valid]
    x, offset, scale = design(features[valid], noise, "trajectory_and_noise")
    loss = objective(x, target, norms, codes[valid], sizes, fixed, fractions)
    start = np.zeros(x.shape[1] * target.k)
    deadline = time.monotonic() + WATCHDOG

    def bounded(point):
        if time.monotonic() >= deadline:
            raise TimeoutError("Direct reporter fit watchdog")
        return loss(point)

    limit = CONFIG["weight_bound"]
    try:
        out = minimize(bounded, start, jac=True, method="L-BFGS-B", bounds=[(-limit, limit)] * len(start), options=OPTIONS)
    except TimeoutError as exc:
        return dict(status="invalid", reason=str(exc), process_seconds=time.thread_time()-started)
    value, gradient = loss(out.x)
    start_value = loss(start)[0]
    gradient_inf = projected_norm(out.x, gradient, limit)
    converged = (out.success and np.isfinite(out.x).all() and np.isfinite([value, gradient_inf]).all()
                 and value <= start_value and gradient_inf <= CONFIG["max_projected_gradient"])
    result = dict(status="converged" if converged else "invalid", solver_success=bool(out.success), message=str(out.message),
                  evaluations=int(out.nfev), iterations=int(out.nit), objective=value, zero_objective=start_value,
                  projected_gradient_inf=gradient_inf, process_seconds=time.thread_time()-started)
    if converged:
        result.update(weights=out.x.reshape(x.shape[1], target.k).tolist(), offset=offset.tolist(), scale=scale.tolist())
    return result


def fit(registration, digest, task, output):
    plan, original = load_plan(registration, digest)
    output = new_path(output)
    output.mkdir()
    started = time.perf_counter()
    with reserve(WORK / "cpu_fit_slots", timeout=30):
        protocol, human, native = inputs(original, task)
        n = original["tasks"][task]["images"]
        previous = read(checked(plan["tasks"][task]["TRAIN"]))
        rates, bins, proof = sensory_programs(native[:n], previous, WINDOW_MS)
        views = build_views(native, rates, bins)
        cache = output / "sensory_features.npz"
        np.savez_compressed(cache, rates_hz=rates, relative_bin_edges_ms=bins,
                            **{arm: a[1] for arm, a in views.items()})
        folds = {}
        for grouping, number in sorted(CONTEXTS):
            context = f"{grouping}_{number}"
            spec, train, (learn, _) = partition(protocol, human, native[:n], grouping, number)
            prior = read(checked(previous["folds"][context]))
            require(prior["train_signature"] == spec["train_signature"], "Mismatched direct/Wang ownTRAIN partition")
            norms = dict(spec["norms"], accuracy=spec["accuracy_margin"])
            target = make_target(train, int(task[0]), norms=norms)
            results = {}
            for arm, (rows, features) in views.items():
                results[arm] = fit_arm(target, train, [r for r, keep in zip(rows[:n], learn, strict=True) if keep],
                                       features[:n][learn], norms)
            folds[context] = save_new(output / f"{context}.json", dict(context=context, train_signature=spec["train_signature"],
                                      fit_stimuli=int(learn.sum()), fits=results))
            print(task, context, {arm: fit["status"] for arm, fit in results.items()}, flush=True)
    return save_new(output / "TRAIN_lock.json", dict(schema=SCHEMA, status="locked_sensory_TRAIN", task=task,
        registration=bind(registration), folds=folds, sensory_cache=bind(cache), source_program_files=proof,
        held_outcomes_used=False, new_native_runs=0, wall_seconds=time.perf_counter()-started))


def evaluate_arm(target, rows, features, record):
    k = target.k
    w = balanced_weights(rows, False)
    groups, hard = choice_matrix(rows, k, False, w)
    require(groups == target.groups, "Held sensory support differs")
    valid = np.array([r["choice"] >= 0 for r in rows])
    require(np.array_equal(np.isfinite(features).all(axis=(1, 2)), valid), "Held omission feature mismatch")
    p = predict_report_probabilities(features[valid].reshape(int(valid.sum()), -1),
        np.array([r["noise_level"] for r in rows])[valid], np.array(record["weights"]),
        np.array(record["offset"]), np.array(record["scale"]))
    result = hard.copy()
    result[:, :k] = 0
    group = {cell: i for i, cell in enumerate(groups)}
    codes = np.array([group[r["noise_level"], r["label"]] for r in rows])
    totals = np.bincount(codes, weights=w, minlength=len(groups))
    np.add.at(result[:, :k], codes[valid], p * (w[valid] / totals[codes[valid]])[:, None])
    require(np.allclose(result.sum(1), 1., atol=1e-13, rtol=0) and np.array_equal(result[:, -2:], hard[:, -2:]),
            "Direct reported choice altered original mass or omissions")
    return result, hard


def evaluate(registration, digest, lock_path, lock_digest, output):
    plan, original = load_plan(registration, digest)
    lock = read(lock_path)
    require(sha(lock_path) == lock_digest and lock["registration"] == bind(registration)
            and lock["status"] == "locked_sensory_TRAIN" and not lock["held_outcomes_used"], "Sealed sensory ownTRAIN fits required")
    task = lock["task"]
    protocol, human, native = inputs(original, task)
    prior = read(checked(plan["tasks"][task]["held"]))
    with np.load(checked(lock["sensory_cache"]), allow_pickle=False) as z:
        views = build_views(native, z["rates_hz"], z["relative_bin_edges_ms"])
        require(all(np.array_equal(x, z[arm], equal_nan=True) for arm, (_, x) in views.items()), "Sensory features failed replay")
    results = {}
    for grouping, number in sorted(CONTEXTS):
        context = f"{grouping}_{number}"
        spec, _, _ = partition(protocol, human, native[:original["tasks"][task]["images"]], grouping, number)
        saved = read(checked(lock["folds"][context]))
        require(spec["train_signature"] == saved["train_signature"], "Held evaluation fold identity changed")
        ids = set(spec["validation_ids"])
        held = [r for r in human if r[grouping + "_id"] in ids]
        require(len(held) == spec["validation_rows"], "Original held outcome count changed")
        norms = dict(spec["norms"], accuracy=spec["accuracy_margin"])
        target = make_target(held, int(task[0]), norms=norms)
        prior_fold = prior["folds"][context]
        require(np.array_equal(target.matrix, prior_fold["human_response_matrix"]), "Held humans differ from native comparison")
        wang = prior_fold["native_and_reporting"]["views"]["trajectory_and_noise"]
        control = {}
        for arm, (rows, values) in views.items():
            fit = saved["fits"][arm]
            if fit["status"] != "converged":
                control[arm] = dict(status="invalid_preserved", reason=fit.get("reason", fit.get("message")))
                continue
            use = np.array([grouping == "subject" or r["source_id"] in ids for r in rows])
            selected = [r for r, include in zip(rows, use, strict=True) if include]
            m, hard = evaluate_arm(target, selected, values[use], fit)
            if arm == "matched_clock":
                require(len(selected) == prior_fold["native_and_reporting"]["paths"]
                        and np.allclose(m[:, -2:], np.asarray(wang["response_matrix"])[:, -2:], atol=1e-13, rtol=0),
                        "Clock-matched trajectories or omissions differ from Wang")
            metrics = choice_only(target, m)
            control[arm] = dict(status="scored", metrics=metrics, response_matrix=m.tolist(),
                direct_hard_metrics=None if arm == "matched_clock" else choice_only(target, hard),
                difference_from_wang={name: metrics[name] - wang["metrics"][name] for name in METRICS},
                within_original_limits={name: metrics[name] <= norms[n] for name, n in METRICS.items()},
                rows=len(selected))
        results[context] = dict(human_observations=len(held), groups=target.groups, human_matrix=target.matrix.tolist(),
            controls=control, wang_report=wang, no_image=prior_fold["no_image"], limits={name: norms[n] for name, n in METRICS.items()})
    return save_new(new_path(output), dict(schema=SCHEMA, status="paired_held_choice_comparison", task=task,
        registration=bind(registration), TRAIN_lock=bind(lock_path), original_held=plan["tasks"][task]["held"], folds=results,
        new_native_runs=0, recurrence_isolated=False, fixed_window_repetitions_per_stimulus=1,
        final_validated_fit=False, recorded_at=now()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    reg_args = commands.add_parser("register")
    reg_args.add_argument("--state", type=Path, required=True)
    fit_args = commands.add_parser("fit")
    fit_args.add_argument("--task", choices=TASKS, required=True)
    test_args = commands.add_parser("evaluate")
    test_args.add_argument("--TRAIN-lock", type=Path, required=True)
    test_args.add_argument("--TRAIN-sha256", required=True)
    for subparser in (reg_args, fit_args, test_args):
        subparser.add_argument("--output", type=Path, required=True)
    for subparser in (fit_args, test_args):
        subparser.add_argument("--registration", type=Path, required=True)
        subparser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    if args.command == "register":
        result = register(args.state, args.output)
    elif args.command == "fit":
        result = fit(args.registration, args.sha256, args.task, args.output)
    else:
        result = evaluate(args.registration, args.sha256, args.TRAIN_lock, args.TRAIN_sha256, args.output)
    print(json.dumps(result))
