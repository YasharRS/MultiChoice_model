"""Score actual native Wang choices with one frozen DT/C map per task."""

from argparse import ArgumentParser
import json
from pathlib import Path
import time

from tools import score_final_wang_fit as old

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from behavioral.pilot.observation import BOUNDS, balanced_weights, make_native, quadrature
from behavioral.research.pooled_observation import _native_group, _pool, endpoint_valid, make_target
from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.prepare_goal47_regional_rates import WORK, bind, checked, read, require


SCHEMA = "final_wang_fixed_DT_C_objective_v1"
ERROR_KEYS = {k: v for k, v in old.ERROR_KEYS.items() if v != "RT"}
GUARDS = old.GUARDS
FORMULA = "(.5*(choice_jsd/mJSD + accuracy_mae/mAcc) + DT_mean_mae_s/mDT + C_mean_mae/mC)/3"
C_MAXFEV = 2000
WATCHDOG_SECONDS = 120.
NEURAL_ZERO_S = .0001
HUMAN_KEYS = ("task", "trial_id", "subject_id", "source_id", "noise_level", "true_label_vision",
              "choice_vision", "decision_time_s", "confidence_0_100", "valid_choice", "valid_DT",
              "valid_C", "source_context_valid")


def target_for(human, k, margins):
    target = make_target([{n: r[n] for n in HUMAN_KEYS if n in r} for r in human], k, norms=margins)
    target.means.pop("RT")
    target.counts.pop("RT")
    require(len(target.rows) == len(human) and len(target.groups) == 5 * k
            and np.isfinite(target.matrix).all() and all(np.isfinite(v).all() for v in target.means.values()),
            "Original behavior inputs or required choice/DT/C support changed")
    return target


def pooled_spec(pooled, task, humans=None):
    spec = pooled["tasks"][task]
    human = (humans or old.trials(pooled["trials"]))[task]
    ids = old.verify_human(human, task, spec["classes"])
    margins = {k: spec["margins"][k] for k in ERROR_KEYS.values()}
    require(all(np.isfinite(v) and v > 0 for v in margins.values()), "Original human–human margins required")
    return spec, ids, target_for(human, old.TASKS[task][0], margins | {"RT": 1.}), margins


def linear_scale(latency, dt):
    """Exact minimizer of equally weighted condition-mae over the fixed bounds."""
    require(np.all(latency > 0) and np.isfinite(latency).all() and np.isfinite(dt).all(),
            "Every condition must have a valid neural DT mean")
    ratio = dt / latency
    order = np.argsort(ratio, kind="stable")
    weights = latency[order]
    midpoint = np.searchsorted(np.cumsum(weights), .5 * weights.sum(), side="left")
    return float(np.clip(ratio[order[midpoint]], *np.exp(BOUNDS[0])))


def means(native, calibration):
    group, weights, total = _native_group(native)
    dt = calibration["DT"]["scale"] * np.exp(native.log_latency)
    values = np.asarray(calibration["C"]["theta"], dtype=float)
    require(values.shape == (3,) and np.all(values >= BOUNDS[4:, 0] - old.TOL)
            and np.all(values <= BOUNDS[4:, 1] + old.TOL)
            and np.exp(BOUNDS[0, 0]) <= calibration["DT"]["scale"] <= np.exp(BOUNDS[0, 1]),
            "Stored calibration parameters are invalid")
    confidence = (100. * expit(values[0] + values[1] * native.log_gap[:, None]
                              + values[2] * quadrature(0)[None, :, 2])).mean(axis=1)
    return {"DT": _pool(dt, group, weights, total), "C": _pool(confidence, group, weights, total)}


def calibrate_once(target, native):
    group, weights, total = _native_group(native)
    pooled_latency = _pool(np.exp(native.log_latency), group, weights, total)
    dt = linear_scale(pooled_latency, target.means["DT"])
    censored = [r for r in target.rows if endpoint_valid(r, "C")]
    confidence = np.array([r["confidence_0_100"] for r in censored], dtype=float)
    bw = balanced_weights(censored, True)
    mean_conf = float(np.average(confidence / 100., weights=bw))
    average_gap = float(np.average(native.log_gap, weights=weights))
    intercept = float(logit(np.clip(mean_conf, 1e-6, 1. - 1e-6)))
    z = quadrature(0)[None, :, 2]
    log_gap = native.log_gap[:, None]
    observed = target.means["C"]
    attempts = []
    for start in ([intercept, 0., 0.], [intercept - average_gap, 1., 1.], [0., 1., .5]):
        started = time.monotonic()
        initial = np.clip(start, BOUNDS[4:, 0], BOUNDS[4:, 1])
        calls = 0

        def objective(theta):
            nonlocal calls
            calls += 1
            if time.monotonic() - started > WATCHDOG_SECONDS:
                raise TimeoutError("Reference confidence calibration watchdog expired")
            estimate = (100. * expit(theta[0] + theta[1] * log_gap + theta[2] * z)).mean(axis=1)
            return float(np.mean(np.abs(_pool(estimate, group, weights, total) - observed)))

        original = objective(initial)
        try:
            solved = minimize(objective, initial, method="Powell", bounds=BOUNDS[4:],
                              options=dict(maxfev=C_MAXFEV, maxiter=60, xtol=1e-4, ftol=1e-5))
            valid = bool(solved.success and np.isfinite(solved.fun) and solved.fun <= original + 1e-8
                         and np.isfinite(solved.x).all() and np.all(solved.x >= BOUNDS[4:, 0] - old.TOL)
                         and np.all(solved.x <= BOUNDS[4:, 1] + old.TOL))
            record = dict(converged=valid, theta=solved.x.tolist(), error=float(solved.fun), message=str(solved.message))
        except (ValueError, RuntimeError, TimeoutError) as error:
            record = dict(converged=False, theta=None, error=None, message=str(error))
        attempts.append(dict(record, initial_error=original, evaluations=calls,
                             wall_seconds=time.monotonic()-started))
    valid = [a for a in attempts if a["converged"]]
    require(bool(valid), "No valid reference confidence calibration")
    selected = min(valid, key=lambda v: v["error"])
    return dict(DT=dict(scale=dt, kind="bounded_arithmetic_mean_neural_latency_multiplier",
                        no_dispersion_estimated_for_mean_model=True,
                        zero_latency_floor_s=NEURAL_ZERO_S, bounds=np.exp(BOUNDS[0]).tolist()),
                C=dict(theta=selected["theta"], kind="bounded_sigmoid_gap_parametric",
                       order=["intercept", "log1p_gap_hz_slope", "dispersion"],
                       attempts=attempts, bounds=BOUNDS[4:].tolist(), observation_quadrature_points=64),
                fit_scope="one archived R1 complete reference per task", reference_paths=len(native.rows),
                numerical_status="converged")


def register(pooled_registration, output):
    pooled_ref = bind(pooled_registration)
    pooled = read(checked(pooled_ref))
    require(pooled["schema"] == old.SCHEMA and pooled["status"] == "registered_before_new_candidate_native_scoring",
            "Original separate pooled cohort/margin registration required")
    for ref in (pooled["protocol"], pooled["archive"], pooled["trials"], *pooled["sources"]):
        checked(ref)
    human = old.trials(pooled["trials"])
    specs = {}
    for task in old.TASKS:
        spec, ids, target, margins = pooled_spec(pooled, task, human)
        endpoints = old.reference_rows(spec, ids, task, 1)
        native = make_native(list(endpoints.values()), target.k)
        with reserve(WORK / "cpu_fit_slots", timeout=120.), threadpool_limits(limits=1):
            frozen = calibrate_once(target, native)
        predicted = means(native, frozen)
        require(all(np.isfinite(v).all() for v in predicted.values()),
                "Reference DT and confidence maps must produce all original condition means")
        specs[task] = dict(archived_baseline=spec["archived_baseline"], margins=margins, calibration=frozen,
                           observations=len(target.rows), class_noise_cells=len(target.groups))
    return save_new(output, dict(
        schema=SCHEMA, status="registered_before_fixed_map_candidate_scoring", scope=old.SCOPE,
        pooled_registration=pooled_ref, sources=[bind(Path(__file__)), bind(Path(old.__file__))],
        objective=FORMULA, error_keys=ERROR_KEYS, choice_guards=list(GUARDS), tolerance=old.TOL, tasks=specs,
        time_endpoint="DT", confidence_map_fixed=True, DT_map_fixed=True, candidate_observer_refits=False,
        RT_in_objective=False, RT_used_to_calibrate=False, reference_tier="R1 for both tasks",
        original_reporting_protocol_changed=False, new_native_paths=0, new_remote_submissions=0,
    ))


def open_lock(registration):
    reference = bind(registration)
    lock = read(checked(reference))
    require(lock["schema"] == SCHEMA and lock["status"] == "registered_before_fixed_map_candidate_scoring"
            and lock["objective"] == FORMULA and lock["error_keys"] == ERROR_KEYS and lock["choice_guards"] == list(GUARDS)
            and lock["RT_used_to_calibrate"] is False and lock["RT_in_objective"] is False
            and lock["candidate_observer_refits"] is False and lock["tolerance"] == old.TOL,
            "Prospectively fixed, separate DT and confidence objective is required")
    for ref in lock["sources"]:
        checked(ref)
    return reference, lock, read(checked(lock["pooled_registration"]))


def loss(metrics, margins):
    if any(metrics.get(k) is None or not np.isfinite(metrics[k]) for k in ERROR_KEYS):
        return None
    scaled = {key: metrics[key] / margins[n] for key, n in ERROR_KEYS.items()}
    choice = .5 * (scaled["choice_jsd"] + scaled["accuracy_mae"])
    return dict(J=float((choice + scaled["DT_mean_mae_s"] + scaled["C_mean_mae"]) / 3.),
                choice=float(choice), DT=float(scaled["DT_mean_mae_s"]), confidence=float(scaled["C_mean_mae"]),
                normalized=scaled)


def arm(target, matrix, predicted, margins, coverage=None):
    metrics = old.choice_only(target, matrix)
    for name, key in (("DT", "DT_mean_mae_s"), ("C", "C_mean_mae")):
        model = predicted[name]
        metrics[key] = float(np.mean(np.abs(target.means[name] - model))) if np.isfinite(model).all() else None
    return dict(metrics=metrics, objective=loss(metrics, margins),
                conditions=old.curves(target, dict(matrix=matrix, means=predicted), coverage))


def native_arm(target, endpoints, calibration, margins):
    native = make_native(list(endpoints.values()), target.k)
    observed = {g: [0, 0] for g in target.groups}
    for r in native.rows:
        g = observed[r["noise_level"], r["label"]]
        g[0] += 1
        g[1] += r["choice"] >= 0
    report = arm(target, native.matrix, means(native, calibration), margins, observed)
    return dict(report, native_paths=len(native.rows), native_unique_decisions=len(native.valid_indices))


def no_image(target, margins):
    models, estimates = [], {"DT": [], "C": []}
    for level, _ in target.groups:
        ids = [i for i, g in enumerate(target.groups) if g[0] == level]
        models.append(target.matrix[ids].mean(0))
        for name in estimates:
            estimates[name].append(target.means[name][ids].mean())
    return arm(target, np.array(models), {n: np.array(v) for n, v in estimates.items()}, margins)


def result(reg_ref, lock, pooled, task, repeats, *, bank=None, human=None):
    spec, ids, target, margins = pooled_spec(pooled, task, human)
    frozen = lock["tasks"][task]
    require(frozen["archived_baseline"] == spec["archived_baseline"] and frozen["margins"] == margins,
            "Registered exact reference and pooled margins changed")
    reference = old.reference_rows(spec, ids, task, repeats, bank.get("reference_endpoints") if bank else None)
    controls = {"reference": native_arm(target, reference, frozen["calibration"], margins),
                "no_image": no_image(target, margins)}
    settings = spec["archived_setting"]
    if bank is not None:
        require(bank["task"] == task and bank["status"] == "verified" and bank["repeats_per_image"] == repeats
                and bank["native_controls_eligible"] is True, "All exact native controls must pass")
        candidate = old.validate_native(old.rows(bank["endpoints"]), task, ids, spec["matched_conditions"], repeats)
        settings = next(iter(candidate.values()))["setting"]
        require(all(r["setting"] == settings for r in candidate.values()), "One actual native candidate identity required")
        old.pair(candidate, reference)
        controls["candidate"] = native_arm(target, candidate, frozen["calibration"], margins)
    primary = controls.get("candidate", controls["reference"])
    loss_value = primary["objective"]
    complete = loss_value is not None and controls["reference"]["objective"] is not None
    deltas = {name: primary["metrics"][name] - controls["reference"]["metrics"][name] for name in GUARDS}
    nonworse = {name: change <= old.TOL for name, change in deltas.items()}
    limits = {n: primary["metrics"][n] is not None and primary["metrics"][n] <= margins[m] + old.TOL
              for n, m in ERROR_KEYS.items()}
    gains = {name: bool(complete and value["objective"] is not None
                        and loss_value["J"] < value["objective"]["J"] - old.TOL)
             for name, value in controls.items() if name != "candidate"}
    eligible = complete and all(nonworse.values()) and all(gains.values())
    return dict(
        task=task, repeats=repeats, status="scored" if complete else "invalid_missing_behavior_endpoint",
        registration=reg_ref, scope=old.SCOPE, J=loss_value["J"] if complete else None,
        complete_coverage=True, actual_native_objective=complete, candidate_setting=settings,
        guard_deltas=deltas, matched_reference_choice_guards=nonworse, margins=margins, arms=controls,
        endpoints_within_pooled_human_margins=limits, joint_better_than=gains,
        original_observations=len(target.rows), eligible_for_promotion=eligible,
        pooled_fit_accepted=bool(repeats == 10 and eligible and all(limits.values())),
        observer_refits=0, RT_scored=False, independent_prediction_established=False, goal_complete=False,
    )


def archive_rescore(registration, old_search_path, output):
    reg_ref, lock, pooled = open_lock(registration)
    history_ref = bind(old_search_path)
    history = read(checked(history_ref))
    require(history["schema"] == "final_wang_search_inputs_v1"
            and history["objective_registration"] == lock["pooled_registration"],
            "Use the already validated compatible R1 archive manifest")
    human = old.trials(pooled["trials"])
    output.mkdir(parents=False, exist_ok=False)
    tasks = {}
    for task, spec in history["tasks"].items():
        measured = []
        for index, entry in enumerate(spec["measurements"]):
            archived = read(checked(entry["score"]))
            require(entry["repeat_ids"] == [0] and archived["task"] == task and archived["complete_coverage"]
                    and archived["registration"] == history["objective_registration"],
                    "Reject unrelated, unpaired or incomplete historical archive records")
            bound_bank = archived.get("bank")
            bank = read(checked(bound_bank)) if bound_bank else None
            report = result(reg_ref, lock, pooled, task, 1, bank=bank, human=human)
            if bound_bank:
                report["bank"] = bound_bank
            else:
                report["reference"] = pooled["tasks"][task]["archived_baseline"]
            ref = save_new(output / f"{task}_{index:02d}.json", dict(report, archived_prior_score=entry["score"]))
            if report["actual_native_objective"]:
                measured.append(dict(parameters=entry["parameters"], repeat_ids=[0], score=ref))
        require(bool(measured), "At least the exact archived R1 incumbent must score")
        tasks[task] = dict(spec, measurements=measured)
    return save_new(output / "search_inputs.json", dict(
        schema=history["schema"], objective_registration=reg_ref, tasks=tasks, archive_history=history_ref,
        prior_objective_costs_reused=False, new_neural_paths=0, new_observer_fits=0,
    ))


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("register", "baseline", "score", "archive"):
        action = commands.add_parser(command)
        action.add_argument("--output", type=Path, required=True)
        if command == "register":
            action.add_argument("--pooled-registration", type=Path, required=True)
        else:
            action.add_argument("--registration", type=Path, required=True)
        if command == "baseline":
            action.add_argument("--task", choices=tuple(old.TASKS), required=True)
            action.add_argument("--repeats", type=int, choices=(1, 3, 10), required=True)
        elif command == "score":
            action.add_argument("--bank", type=Path, required=True)
        elif command == "archive":
            action.add_argument("--old-search", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "register":
        out = register(args.pooled_registration, args.output)
    elif args.command == "archive":
        out = archive_rescore(args.registration, args.old_search, args.output)
    else:
        ref, lock, pooled = open_lock(args.registration)
        if args.command == "score":
            bank = read(args.bank)
            report = result(ref, lock, pooled, bank["task"], bank["repeats_per_image"], bank=bank)
            report["bank"] = bind(args.bank)
        else:
            report = result(ref, lock, pooled, args.task, args.repeats)
        out = save_new(args.output, report)
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
