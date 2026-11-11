"""Retry the sealed pre-dwell readout with exact scalar winner-only bisection."""

from argparse import ArgumentParser
import json
from pathlib import Path
import time
from types import FunctionType

from tools import fit_goal38_k3_pre_dwell_readout as pre

import numpy as np


SCHEMA = "goal38_K3_pre_dwell_scalar_technical_repair_v1"
ORIGINAL_SOURCE = "7ad37cf7456a6fbc79587f21d9a27acd6c3edc495c6664bfb1e84bfd89cf12f7"
ORIGINAL_REGISTRATION = "38869645ccefd311b51c5b4f7d18c09766d9f85055f11a3540b9c7893f68b785"
FAILED_RESULT = "ce4339aca762164e1edae8e0fa564513547a9d0a8e4c9f49902856a03d37cb2a"
REPAIR = "Use the previous exact bounded derivative bisection for the scalar winner-only comparator; leave the candidate's two-dimensional optimizer, objective, starting rule and all guards unchanged."


def register(output):
    cpu, wall = time.process_time(), time.perf_counter()
    refs = dict(
        original_source=pre.previous.ref(Path(pre.__file__), ORIGINAL_SOURCE),
        original_registration=pre.previous.ref(pre.OUT/"K3_pre_dwell_readout_registration_01.json", ORIGINAL_REGISTRATION),
        failed_result=pre.previous.ref(pre.OUT/"K3_pre_dwell_readout_01.json", FAILED_RESULT))
    pre.previous.checked(refs["original_source"])
    original, failure = (pre.read(refs[name]) for name in ("original_registration", "failed_result"))
    pre.previous.need(original["source"] == refs["original_source"] and original["policy"] == pre.POLICY
                      and failure["registration"] == refs["original_registration"]
                      and failure["status"] == "registered_optimizer_failed_no_candidate_score"
                      and failure["held_outcomes_read"] is False and "candidate_expected" not in failure,
                      "Expected the immutable pre-dwell technical failure")
    invalid = [(fold["fold"], name, arm) for fold in failure["fits"] for name, arm in fold["arms"].items()
               if not arm["valid"]]
    pre.previous.need(len(invalid) == 1, "Expected one demonstrated failed fit")
    fold, name, attempt = invalid[0]
    pre.previous.need(fold == 2 and name == "winner_only" and attempt["status"] == 2
                      and attempt["message"].startswith("ABNORMAL")
                      and [key for key, passed in attempt["checks"].items() if not passed] == ["solver_success"]
                      and attempt["projected_gradient_inf"] <= pre.KKT_TOLERANCE
                      and pre.MAX_COEFFICIENT == pre.previous.BETA_MAX,
                      "Failure differs from the near-optimum scalar line-search stop")
    return pre.bound.publish(output, dict(
        schema=SCHEMA, status="technical_repair_sealed_before_replay", refs=refs,
        source=pre.bound.archive.bind(__file__), exact_bisection_source=pre.bound.archive.bind(pre.previous.__file__),
        cause="Winner-only fold 2 returned ABNORMAL despite passing finite, bound, no-worse and box-KKT checks.",
        failed_fold=fold, failed_arm=name, failed_projected_gradient=attempt["projected_gradient_inf"],
        failed_process_seconds=failure["process_seconds"], failed_wall_seconds=failure["wall_seconds"],
        policy=REPAIR, original_scientific_policy=pre.POLICY, one_retry_only=True,
        held_outcomes_allowed=False, native_or_target_arrays_opened=False,
        process_seconds=time.process_time()-cpu, wall_seconds=time.perf_counter()-wall))


def repaired_fit(features, ready, target, start):
    if features.shape[-1] != 1:
        return pre.fit(features, ready, target, start)
    objective, mass = pre.conditional_objective(features, ready, target)
    initial_loss, _ = objective(start)
    try:
        exact = pre.previous.fit_beta(features[..., 0], ready, target)
    except ValueError as error:
        return dict(valid=False, checks=dict(solver_success=False), status=2,
                    message=str(error), method="exact_bounded_derivative_bisection")
    theta = np.array([exact["beta"]])
    loss, gradient = objective(theta)
    residual = float(np.max(np.abs(theta - np.clip(theta-gradient, 0., pre.MAX_COEFFICIENT))))
    finite = bool(np.isfinite([initial_loss, loss, residual]).all() and np.isfinite(gradient).all())
    checks = dict(solver_success=True, finite=finite,
                  inside_bounds=bool(np.all((0. <= theta) & (theta <= pre.MAX_COEFFICIENT))),
                  no_worse_than_start=finite and loss <= initial_loss+pre.TOLERANCE,
                  box_KKT=finite and residual <= pre.KKT_TOLERANCE,
                  same_objective_as_original=finite and abs(loss-exact["end_loss"]) <= pre.TOLERANCE)
    return dict(valid=all(checks.values()), checks=checks, status=0,
                message="Exact bounded derivative optimum", method="exact_bounded_derivative_bisection",
                parameters=theta.tolist() if finite else None, gradient=gradient.tolist() if finite else None,
                projected_gradient_inf=residual if finite else None, conditional_training_mass=mass,
                start_loss=initial_loss if finite else None, loss=loss if finite else None,
                scalar_optimum=exact["optimum"])


def replay(registration, digest, output, proof):
    cpu, wall = time.process_time(), time.perf_counter()
    binding = pre.bound.archive.bind(registration)
    repair = pre.read(binding)
    pre.previous.need(binding["sha256"] == digest and repair["schema"] == SCHEMA
                      and repair["status"] == "technical_repair_sealed_before_replay"
                      and repair["source"] == pre.bound.archive.bind(__file__) and repair["policy"] == REPAIR
                      and repair["exact_bisection_source"] == pre.bound.archive.bind(pre.previous.__file__)
                      and repair["original_scientific_policy"] == pre.POLICY
                      and repair["refs"]["original_registration"]["sha256"] == ORIGINAL_REGISTRATION
                      and repair["refs"]["original_source"]["sha256"] == ORIGINAL_SOURCE
                      and repair["refs"]["failed_result"]["sha256"] == FAILED_RESULT
                      and not output.exists() and not proof.exists(),
                      "Expected the exact one-time scalar repair registration")
    for ref in repair["refs"].values():
        pre.previous.checked(ref)
    original = pre.evaluate
    scientific_runner = FunctionType(original.__code__, {**original.__globals__, "fit": repaired_fit})
    result = scientific_runner(pre.previous.checked(repair["refs"]["original_registration"]),
                               ORIGINAL_REGISTRATION, output)
    measured = pre.read(result)
    return pre.bound.publish(proof, dict(
        schema=SCHEMA, status="technical_repair_execution_preserved", registration=binding,
        source=repair["source"], failed_result=repair["refs"]["failed_result"], result=result,
        science_status=measured["status"], all_fits_valid=measured["all_fits_valid"],
        original_scientific_policy_unchanged=True, candidate_2D_solver_unchanged=True,
        new_native_paths=0, held_outcomes_read=False, model_promoted=False, goal_complete=False,
        process_seconds=time.process_time()-cpu, wall_seconds=time.perf_counter()-wall))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="command", required=True)
    actions.add_parser("register").add_argument("--output", type=Path, required=True)
    run = actions.add_parser("replay")
    run.add_argument("--registration", type=Path, required=True)
    run.add_argument("--sha256", required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--proof", type=Path, required=True)
    args = parser.parse_args()
    result = register(args.output) if args.command == "register" else replay(
        args.registration, args.sha256, args.output, args.proof)
    print(json.dumps(result))
