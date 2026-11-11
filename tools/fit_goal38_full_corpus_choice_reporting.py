"""Fit a shared descriptive choice-report layer on frozen full Wang paths."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from scipy.optimize import Bounds, minimize
from scipy.special import log_softmax, rel_entr
from threadpoolctl import threadpool_limits

from behavioral.pilot.observation import make_native
from behavioral.research.case_locked_readout import apply_policy
from behavioral.research.pooled_observation import make_target
from behavioral.research.pooled_protocol import read_rows
from decision.readout import causal_rates
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import state_lock, write_json
from tools.protected_kinetic_api import bind, read, sha
from tools.score_goal38_descriptive_native import GOAL_WORK, ROOT, WORK, checked, choice_only, joint, require

SCHEMA = "goal38_full_corpus_choice_reporting_v1"
TASKS = {"3class": 540, "4class": 720}
CONFIG = {"l2": .006, "per_image_choice_CE_weight": .2, "accuracy_smoothing": .001,
          "weight_bound": 8., "maxiter": 650, "max_projected_gradient": .0001}
FEATURES = ("winner_indicator", "rate_at_decision", "rate_50ms_before", "mean_causal_rate_until_decision")
ARMS = ("winner_and_noise", "trajectory_and_noise")
CONTINUOUS = ("DT_mean_mae_s", "RT_mean_mae_s", "C_mean_mae")


def utc():
    return datetime.now(timezone.utc).isoformat()


def registration(state):
    native = read(checked(state["full_corpus_native_inputs"]))
    scores = read(checked(state["native_score_registration"]))
    tasks = {}
    for task, n in TASKS.items():
        branch = native["tasks"][task]
        audit = read(checked(branch["input_review"]))
        reference = checked(state["full_corpus_reference_by_task"][task])
        require(audit["task"] == task and audit["paired_paths"] == n and len(audit["actual_old_raw_groups"]) == n // 20,
                "Expected exact full protected R0 groups")
        require(scores["tasks"][task]["reference"] == audit["endpoints"], "Protected R0 endpoint mismatch")
        tasks[task] = dict(input_review=branch["input_review"], native_plan=branch["plan"], endpoints=audit["endpoints"],
                           observer=bind(reference), norm=scores["tasks"][task]["norms"])
    return dict(schema=SCHEMA, status="registered_before_candidate_fit", recorded_at=utc(),
                goal=state["goal"], source=bind(Path(__file__)), scope="same_cohort_full_corpus_descriptive",
                source_score_registration=state["native_score_registration"], trials=scores["trials"],
                prior_attempts=[bind(GOAL_WORK / f"full_corpus_choice_reporting_{i:02d}" / "comparison.json")
                                for i in (1, 2)],
                config=CONFIG, solver="bounded_trust_region_exact_HVP", tasks=tasks, features=FEATURES, arms=ARMS,
                preserved=("actual neural choice", "original decision tick", "ties", "timeouts", "original DT/RT/C observer"),
                loss="Original normalized pooled choice JSD and smoothed accuracy plus regularized per-image fractional CE",
                inference="Task-wise shared choice-report probabilities from frozen causal neural state and recorded noise. No true-label or image-ID feature.",
                no_new_neural_repeats=True, held_prediction_claim=False)


def load_endpoints(ref, n):
    rows = {}
    with checked(ref).open(encoding="utf8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["repeat"] != 0:
                continue
            i = row["index"]
            require(0 <= i < n and i not in rows and row["split"] == "test_noisy", "Invalid endpoint identity")
            rows[i] = row
    require(set(rows) == set(range(n)), "Missing original presented stimulus")
    return [rows[i] for i in range(n)]


def feature_rows(spec, task):
    n, k = TASKS[task], int(task[0])
    endpoints = load_endpoints(spec["endpoints"], n)
    original = read(checked(spec["input_review"]))
    policy = read(checked(spec["native_plan"]))["decision_readout"]
    result = np.full((n, len(FEATURES), k), np.nan, dtype=np.float64)
    seen = set()
    for group in original["actual_old_raw_groups"]:
        with np.load(checked(group["activity"]), allow_pickle=False) as z:
            counts, time_ms = z["pool_counts"], z["time_ms"]
        require(counts.shape == (20, k, 30000) and counts.dtype.kind in "iu"
                and time_ms.shape == (30000,), "Original native array geometry changed")
        rates = causal_rates(counts, dt_ms=.1, pool_size=240, window_ms=50)
        got = apply_policy(rates, time_ms, policy, window_ms=1000.)
        for i in group["indices"]:
            row = endpoints[i]
            physical = row["physical_native_path"]
            slot = physical["slot"]
            require(i not in seen and physical["ref"] == group["protected_ref"] and physical["version"] == 1
                    and physical["batch"] == group["protected_batch"] and physical["seed"] == row["native_seed"]
                    and 0 <= slot < 20 and row["slot"] == slot and row["task"] == task,
                    "Physical pairing differs")
            require(row["choice"] == got["choice"][slot] and row["tie"] == bool(got["tie"][slot])
                    and row["timeout"] == bool(got["timeout"][slot]), "Locked native decision changed")
            seen.add(i)
            winner = row["choice"]
            if winner < 0:
                continue
            tick = int(round(got["crossing_time_ms"][slot] / .1))
            require(500 <= tick < len(time_ms) and abs(row["L_s"] * 1000. - got["neural_latency_ms"][slot]) <= 1e-8
                    and abs(row["gap_hz"] - got["confidence_rate_gap_hz"][slot]) <= 1e-8,
                    "Locked decision timing or gap changed")
            result[i] = np.stack((np.arange(k) == winner, np.log1p(rates[slot, :, tick]),
                                  np.log1p(rates[slot, :, max(tick - 500, 500)]),
                                  np.log1p(rates[slot, :, 500:tick + 1].mean(axis=1))))
    unique = np.asarray([row["choice"] >= 0 for row in endpoints])
    require(len(seen) == n and np.isfinite(result[unique]).all(), "Full frozen causal feature coverage is required")
    return endpoints, result, unique


def observed(rows, native, k):
    keys = {(r["source_id"], float(r["noise_level"])): i for i, r in enumerate(native)}
    require(len(keys) == len(native), "Stimulus keys must be unique")
    counts = np.zeros((len(native), k))
    observations = np.zeros(len(native), dtype=int)
    subjects = set()
    matches = set()
    for row in rows:
        i = keys[row["source_id"], row["noise_level"]]
        pair = i, row["subject_id"]
        require(pair not in matches and row["true_label_vision"] == native[i]["label"], "Human stimulus identity differs")
        matches.add(pair)
        subjects.add(row["subject_id"])
        observations[i] += 1
        if row["valid_choice"]:
            counts[i, row["choice_vision"]] += 1
    require(len(subjects) == 20 and np.all(observations == 20) and np.all(counts.sum(1) > 0),
            "Every original subject and stimulus is required")
    return counts / counts.sum(axis=1, keepdims=True)


def design(features, noise, arm):
    """Use a single vector per stimulus, with no truth-label or image index column."""
    fields = features[:, :1] if arm == ARMS[0] else features
    fields = fields.reshape(len(fields), -1)
    offset = fields.mean(0)
    scale = np.maximum(fields.std(0), .15)
    z = (fields - offset) / scale
    noise = (noise - .8) / .12
    x = np.column_stack((np.ones(len(z)), z, noise, z * noise[:, None]))
    return x, offset, scale


def fit_report(x, target_fractions, inverse, group_sizes, fixed, target, norms, config):
    k = target.k
    labels = np.asarray([cell[1] for cell in target.groups])
    idx = np.arange(len(labels))
    h = target.matrix
    js_scale = 2. * len(labels) * np.log(2.) * norms["choice_jsd"]
    acc_scale = 2. * len(labels) * norms["accuracy"]
    ce_scale = config["per_image_choice_CE_weight"] / (np.log(k) * len(x))
    reg = config["l2"]
    smooth = config["accuracy_smoothing"]

    def loss(flat, direction=None):
        w = flat.reshape(x.shape[1], k)
        logp = log_softmax(x @ w, axis=1)
        prob = np.exp(logp)
        m = fixed.copy()
        np.add.at(m[:, :k], inverse, prob / group_sizes[inverse, None])
        average = (h + m) / 2.
        error = m[idx, labels] - h[idx, labels]
        smooth_error = np.hypot(error, smooth)
        value = (np.sum(rel_entr(m, average) + rel_entr(h, average)) / (2. * js_scale)
                 + smooth_error.sum() / acc_scale - ce_scale * np.sum(target_fractions * logp)
                 + .5 * reg * float(flat @ flat))
        derivative = np.log(m[:, :k] / average[:, :k]) / (2. * js_scale)
        derivative[idx, labels] += error / (acc_scale * smooth_error)
        g = derivative[inverse] / group_sizes[inverse, None]
        grad_logit = prob * (g - (g * prob).sum(1, keepdims=True)) + ce_scale * (prob - target_fractions)
        if direction is None:
            return float(value), (x.T @ grad_logit).ravel() + reg * flat
        change_logit = x @ direction.reshape(w.shape)
        dp = prob * (change_logit - (prob * change_logit).sum(1, keepdims=True))
        dm = np.zeros_like(m[:, :k])
        np.add.at(dm, inverse, dp / group_sizes[inverse, None])
        dd = dm * (1. / m[:, :k] - .5 / average[:, :k]) / (2. * js_scale)
        dd[idx, labels] += dm[idx, labels] * smooth**2 / (acc_scale * smooth_error**3)
        dg = dd[inverse] / group_sizes[inverse, None]
        centered = g - (g * prob).sum(1, keepdims=True)
        derivative_centered = dg - (dg * prob + g * dp).sum(1, keepdims=True)
        dh = dp * centered + prob * derivative_centered + ce_scale * dp
        return (x.T @ dh).ravel() + reg * direction

    start = np.zeros(x.shape[1] * k)
    bound = config["weight_bound"]
    rng = np.random.default_rng(0)
    probe, direction = rng.normal(0., .2, size=start.size), rng.normal(size=start.size)
    direction /= np.linalg.norm(direction)
    epsilon = 1.e-6
    lower, upper = loss(probe - epsilon * direction), loss(probe + epsilon * direction)
    value_derivative = abs((upper[0] - lower[0]) / (2. * epsilon) - loss(probe)[1] @ direction)
    hessian_error = float(np.max(np.abs((upper[1] - lower[1]) / (2. * epsilon) - loss(probe, direction))))
    require(value_derivative <= 2.e-7 and hessian_error <= 2.e-6,
            "Independent directional derivative and curvature check failed")
    out = minimize(loss, start, jac=True, hessp=loss, method="trust-constr",
                   bounds=Bounds(-bound, bound), options={"maxiter": config["maxiter"], "gtol": 1.e-7})
    grad = out.grad.copy()
    grad[((out.x <= -bound) & (grad > 0)) | ((out.x >= bound) & (grad < 0))] = 0.
    residual = float(np.max(np.abs(grad)))
    require(out.success and residual <= config["max_projected_gradient"] and out.fun <= loss(start)[0],
            f"Invalid optimizer result: {out.message} (projected gradient {residual:.6g})")
    w = out.x.reshape(x.shape[1], k)
    p = np.exp(log_softmax(x @ w, axis=1))
    m = fixed.copy()
    np.add.at(m[:, :k], inverse, p / group_sizes[inverse, None])
    return p, m, w, dict(iterations=int(out.nit), evaluations=int(out.nfev), objective=float(out.fun),
                         start_objective=loss(start)[0], projected_gradient_inf=residual,
                         directional_derivative_error=value_derivative, hessian_vector_error=hessian_error)


def run_task(task, spec, rows, output, config):
    clock = time.thread_time()
    with reserve(WORK / "cpu_fit_slots", timeout=30):
        endpoints, features, unique = feature_rows(spec, task)
        k = int(task[0])
        target = make_target(rows, k, norms=spec["norm"])
        fractions = observed(rows, endpoints, k)
        group = {c: i for i, c in enumerate(target.groups)}
        codes = np.asarray([group[r["noise_level"], r["label"]] for r in endpoints])
        sizes = np.bincount(codes, minlength=len(group))
        require(np.all(sizes == 36), "Original full class/noise strata changed")
        native = make_native(endpoints, k)
        fixed = native.matrix.copy()
        fixed[:, :k] = 0.
        baseline_choice = choice_only(target, native.matrix)
        old = read(checked(spec["observer"]))
        require(old["status"] == "converged" and old["original_observations"] == len(rows),
                "Matched full-corpus observer missing")
        reference = dict(baseline_choice, **{key: old["reference_metrics"][key] for key in CONTINUOUS})
        noise = np.asarray([r["noise_level"] for r in endpoints])[unique]
        report = {}
        saved = dict(features=features, valid_paths=unique, group_codes=codes, full_human_choice_fractions=fractions,
                     human_group_choices=target.matrix, reference_group_choices=native.matrix)
        for arm in ARMS:
            x, offset, scale = design(features[unique], noise, arm)
            p, matrix, w, fit = fit_report(x, fractions[unique], codes[unique], sizes, fixed, target, spec["norm"], config)
            require(np.allclose(matrix.sum(1), 1.) and np.array_equal(matrix[:, k:], native.matrix[:, k:]),
                    "Report model cannot alter ties, omissions or probability mass")
            measures = dict(choice_only(target, matrix), **{key: reference[key] for key in CONTINUOUS})
            limits = dict(choice_jsd="choice_jsd", accuracy_mae="accuracy", DT_mean_mae_s="DT", RT_mean_mae_s="RT", C_mean_mae="C")
            report[arm] = dict(status="converged", fit=fit, metrics=measures, joint=joint(measures, spec["norm"]),
                within_original_limits={name: measures[name] <= spec["norm"][limit] for name, limit in limits.items()},
                response_matrix=matrix.tolist(),
                per_image_choice_ce=float(-np.mean(np.sum(fractions[unique] * np.log(p), axis=1))))
            saved.update({arm + "_weights": w, arm + "_probabilities_given_unique": p,
                          arm + "_offset": offset, arm + "_scale": scale})
        result_path = output / (task + ".npz")
        np.savez_compressed(result_path, **saved)
        result = dict(task=task, status="complete", original_observations=len(rows), native_paths=len(endpoints),
                      original_locked_unique=int(unique.sum()), reference=reference, reference_joint=joint(reference, spec["norm"]),
                      arms=report, arrays=bind(result_path), actual_process_seconds=time.thread_time() - clock)
        path = output / (task + ".json")
        write_json(path, result)
        return bind(path)


def run(path, digest, output):
    require(sha(path) == digest, "Immutable prospective plan required")
    plan = read(path)
    require(plan["schema"] == SCHEMA and plan["source"] == bind(Path(__file__)) and plan["config"] == CONFIG,
            "Registration source or scientific settings changed")
    all_rows = read_rows(checked(plan["trials"]))
    require(len(all_rows) == 25200, "Exact full-corpus trial count required")
    output = output.resolve()
    require(output.is_relative_to(GOAL_WORK.resolve()) and not output.exists(), "Use a fresh scoped output directory")
    with state_lock(output.with_suffix(".lock")), threadpool_limits(limits=1):
        output.mkdir()
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = {task: pool.submit(run_task, task, spec, [r for r in all_rows if r["task"] == task], output, plan["config"])
                    for task, spec in plan["tasks"].items()}
            results = {}
            for task, process in jobs.items():
                try:
                    results[task] = dict(status="complete", result=process.result())
                except Exception as error:
                    results[task] = dict(status="invalid", error=f"{type(error).__name__}: {error}")
                print(json.dumps({task: results[task]}), flush=True)
        p = output / "comparison.json"
        write_json(p, dict(schema=SCHEMA, registration=bind(path), recorded_at=utc(), results=results,
                           original_observations=25200, neural_model_changed=False, new_neural_paths=0,
                           descriptive_only=True, final_validated_fit=False))
        return bind(p)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="action", required=True)
    register = commands.add_parser("register")
    register.add_argument("--output", type=Path, required=True)
    execute = commands.add_parser("run")
    execute.add_argument("--registration", type=Path, required=True)
    execute.add_argument("--sha256", required=True)
    execute.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.action == "register":
        output = args.output.resolve()
        require(output.is_relative_to(GOAL_WORK.resolve()), "Use a scoped registration")
        with state_lock(output):
            require(not output.exists(), "Preserve prospective registration")
            write_json(output, registration(read(ROOT / "research/GOAL38_EXECUTION_20261111.json")))
        result = bind(output)
    else:
        result = run(args.registration, args.sha256, args.output)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()

