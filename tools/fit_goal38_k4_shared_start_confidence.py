"""Compare K4 confidence maps from one protected start on exact paired Goal38 R0 paths."""

from argparse import ArgumentParser
from datetime import datetime, timezone
import json
from pathlib import Path
import time

# The original scorer sets native library thread limits before numerical imports.
from tools.score_goal38_descriptive_native import (
    BANK_SCHEMA, GOAL_WORK, ROOT, SCHEMA, SCOPE, WATCHDOG, WORK, checked, endpoints, joint,
    new_path, require,
)
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits

from behavioral.pilot.observation import BOUNDS, make_native, quadrature
from behavioral.research.pooled_observation import _mae, _native_group, _pool, predict_means
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import state_lock, write_json
from tools.protected_kinetic_api import bind, read, sha


TASK = "4class"
COUNT = 720
ARMS = ("protected_R0", "candidate")
SWAP = GOAL_WORK / "K4_frozen_observer_swap_01.json"
SWAP_SHA = "a8def5a17a398c674088622b832d3b117a32c826d4d7428be6c3a4099b5f3071"
REVIEW_SHA = "460bc146323e3c05d4336b95a616d7e3796489b3be309ca88a0fa665712ea8e2"
OPTIONS = dict(maxfev=2000, maxiter=60, xtol=1e-4, ftol=1e-5)
OBJECTIVE_TOL = 1e-8
REPLAY_TOL = 1e-10
PARAMETRIC = {"kind": "parametric"}


def compare_arm(native, observed, norms, original, start, swap):
    started, cpu = time.monotonic(), time.process_time()
    deadline = started + WATCHDOG
    prior = np.asarray(original["observation_fit"]["theta"], dtype=float)
    truth = observed[:, 2]
    group, weights, total = _native_group(native)
    gap, z = native.log_gap[:, None], quadrature(0)[None, :, 2]

    def error(values):
        predicted = (100 * expit(values[0] + values[1] * gap + values[2] * z)).mean(axis=1)
        return _mae(truth, _pool(predicted, group, weights, total), norms["C"])

    def replay(values):
        theta = np.r_[prior[:4], values]
        means = predict_means(native, theta, PARAMETRIC)
        for name in ("DT", "RT"):
            saved = [row["model"][name] for row in original["curves"]]
            require(np.allclose(means[name], saved, rtol=0, atol=REPLAY_TOL),
                    "Archived time map or native paths differ")
        confidence = _mae(truth, means["C"], norms["C"])
        require(confidence["observed_groups"] == 20 and confidence["missing_model_groups"] == 0,
                "Expected all 20 class/noise confidence cells")
        return confidence, means["C"]

    previous, previous_means = replay(prior[4:])
    initial, initial_means = replay(start)
    require(abs(previous["raw"] - original["metrics"]["C_mean_mae"]) <= REPLAY_TOL
            and np.allclose(previous_means, [r["model"]["C"] for r in original["curves"]],
                            rtol=0, atol=REPLAY_TOL)
            and abs(initial["raw"] - swap["C_mean_mae"]) <= REPLAY_TOL
            and np.allclose(initial_means, [r["model"] for r in swap["confidence_by_class_noise"]],
                            rtol=0, atol=REPLAY_TOL), "Archived confidence and shared anchor replay differ")
    result = dict(fixed_time_theta=prior[:4].tolist(), original_confidence_theta=prior[4:].tolist(),
                  original_metrics=original["metrics"], shared_start=initial, original_confidence=previous,
                  native_unique_choices=int(len(native.valid_indices)))
    calls = 0

    def objective(values):
        nonlocal calls
        if time.monotonic() >= deadline:
            raise TimeoutError("Matched confidence watchdog")
        calls += 1
        return error(values)["standardized"]

    try:
        fit = minimize(objective, start.copy(), method="Powell", bounds=BOUNDS[4:], options=OPTIONS)
    except TimeoutError as exc:
        return dict(result, status="watchdog", message=str(exc), evaluations=calls,
                    process_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-started)
    accepted = bool(fit.success and np.isfinite(fit.fun) and fit.fun <= initial["standardized"] + OBJECTIVE_TOL)
    result.update(status="converged" if accepted else "nonconverged_or_regressed", solver_success=bool(fit.success),
                  message=str(fit.message), evaluations=calls, iterations=int(fit.nit),
                  attempted_objective=float(fit.fun) if np.isfinite(fit.fun) else None,
                  attempted_confidence_theta=fit.x.tolist() if np.isfinite(fit.x).all() else None)
    if accepted:
        final, final_means = replay(fit.x)
        require(abs(final["standardized"]-fit.fun) <= REPLAY_TOL,
                "Original confidence prediction and optimization objective disagree")
        metrics = dict(original["metrics"], C_mean_mae=final["raw"])
        result.update(confidence_theta=fit.x.tolist(), fitted_confidence=final, metrics=metrics,
                      confidence_delta_from_start=final["raw"]-initial["raw"],
                      confidence_delta_from_original=final["raw"]-previous["raw"],
                      joint_with_original_choice_accuracy_weights=joint(metrics, norms),
                      curves=[dict(noise_level=noise, label=label, human=float(truth[i]),
                                   original=float(previous_means[i]), shared_start=float(initial_means[i]),
                                   fitted=float(final_means[i])) for i, (noise, label) in enumerate(native.groups)])
    return dict(result, process_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-started)


def run(output):
    output = new_path(output)
    require(sha(SWAP) == SWAP_SHA, "Exact frozen observer-swap diagnostic required")
    swap = read(SWAP)
    review = read(checked(swap["review"]))
    score = read(checked(review["score"]))
    bank = read(checked(score["bank"]))
    lock = read(checked(score["registration"]))
    spec = lock["tasks"][TASK]
    require(swap["schema"] == "goal38_K4_observer_swap_diagnostic_v1" and swap["status"] == "verified"
            and swap["review"]["sha256"] == REVIEW_SHA and review["schema"] == "goal38_descriptive_native_score_review_v1"
            and review["status"] == "verified" and score["status"] == "scored_descriptive"
            and score["schema"] == "goal38_descriptive_native_score_v1" and bank["schema"] == BANK_SCHEMA
            and bank["status"] == "verified" and bank["readout_eligible"] is True and bank["task"] == TASK
            and review["task"] == score["task"] == TASK and swap["scope"] == review["scope"] == score["scope"] == SCOPE
            and score["original_held_pipeline_changed"] is False and review["held_generalization_established"] is False
            and review["bank"] == score["bank"] and review["native_paths"] == score["native_paths_per_arm"]
            == bank["native_data_paths"] == bank["paired_baseline_paths"] == spec["images"] == COUNT
            and review["human_observations"] == swap["original_observations"] == score["original_observations"] == 20*COUNT
            and lock["schema"] == SCHEMA and spec["max_nfev"] == OPTIONS["maxfev"]
            and lock["parametric_observer"]["seconds_per_arm"] == WATCHDOG and score["margins"] == spec["norms"],
            "Original independently verified K4 scope, margins or matched budget differs")
    for key in ARMS:
        prior = score["arms"][key]["observation_fit"]
        require(prior["status"] == "converged" and prior["confidence"] == PARAMETRIC
                and prior["training"]["human_trials"] == 20*COUNT
                and sum(prior["training"]["human_valid_counts"]["C"]) == 20*COUNT,
                "Verified original fit and pooled confidence support required")
    protected = endpoints(bank["protected_endpoint"], TASK, set(range(COUNT)))
    candidate = endpoints(bank["candidate_endpoint"], TASK, set(range(COUNT)))
    require(protected == endpoints(spec["reference"], TASK, set(range(COUNT)))
            and all(row["paired_baseline_native_path"] == protected[i]["physical_native_path"]
                    and all(row[k] == protected[i][k] for k in ("source_id", "noise_level", "label", "slot", "native_seed"))
                    for i,row in candidate.items()), "Physical paired paths differ")
    natives = {key: make_native(list(rows.values()), 4) for key, rows in zip(ARMS, (protected, candidate))}
    old_arms = score["arms"]
    curves = old_arms["protected_R0"]["curves"]
    observed = np.array([[row["human"][n] for n in ("DT", "RT", "C")] for row in curves], dtype=float)
    require(len(curves) == 20 and np.isfinite(observed).all()
            and all(native.groups == [(r["noise_level"], r["label"]) for r in old_arms[key]["curves"]]
                    and [r["human"] for r in old_arms[key]["curves"]] == [r["human"] for r in curves]
                    and np.array_equal(native.matrix, old_arms[key]["response_matrix"]) for key, native in natives.items()),
            "Confidence cells or fixed choice matrices differ")
    start = np.array(old_arms["protected_R0"]["observation_fit"]["theta"][4:], dtype=float)
    source_paths = ("tools/score_goal38_descriptive_native.py", "behavioral/research/pooled_observation.py",
                    "behavioral/pilot/observation.py")
    sources = [bind(Path(__file__)), *(bind(ROOT / name) for name in source_paths)]
    require(all(ref in lock["sources"] for ref in sources[1:]), "Original objective or numerical sources changed")
    with state_lock(output):
        require(not output.exists(), "Preserve the first exact matched confidence result")
        with reserve(WORK/"cpu_fit_slots", timeout=30), threadpool_limits(limits=1):
            fitted = {key: compare_arm(natives[key], observed, spec["norms"], old_arms[key], start,
                                       swap["observer_by_native_arm"][key]["protected_R0"]) for key in ARMS}
        both = all(arm["status"] == "converged" for arm in fitted.values())
        record = dict(schema="goal38_K4_shared_start_confidence_v1",
                      status="verified" if both else "incomplete_preserved", scope=SCOPE, task=TASK,
                      created_at=datetime.now(timezone.utc).isoformat(), observer_swap=bind(SWAP), review=swap["review"],
                      score=review["score"], bank=score["bank"], registration=score["registration"], sources=sources,
                      original_human_observations=20*COUNT, native_paths_per_arm=COUNT, new_native_paths=0,
                      used_verified_pooled_human_means=True, raw_human_rows_read=False, held_generalization_established=False,
                      original_held_pipeline_changed=False, original_choice_guards=score["protected_R0_nonworse_choice"],
                      frozen_time_readout_and_native_paths=True, starts_per_arm=1, matched_start=start.tolist(),
                      confidence_objective="original normalized mean absolute class/noise confidence error",
                      bounds=BOUNDS[4:].tolist(), confidence_scale=spec["norms"]["C"], solver="Powell",
                      solver_options=OPTIONS, seconds_per_arm=WATCHDOG, sobol_integration_points=64,
                      integration_points_are_not_native_repetitions=True, attempted_fits=len(fitted), arms=fitted,
                      actual_process_seconds=sum(arm["process_seconds"] for arm in fitted.values()),
                      candidate_eligible_as_final_model=False, goal_complete=False)
        if both:
            old, new = (fitted[k] for k in ARMS)
            record["candidate_minus_matched_protected"] = {
                key: new["metrics"][key]-old["metrics"][key] for key in old["metrics"]
            }
            joint_key = "joint_with_original_choice_accuracy_weights"
            record["candidate_minus_matched_protected_joint"] = new[joint_key]-old[joint_key]
        write_json(output, record)
    return bind(output)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.output)))


if __name__ == "__main__":
    main()
