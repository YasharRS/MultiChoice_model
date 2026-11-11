"""Inspect or run one grouped K4 signed-score dual-supervision comparator.

This is a new training objective. Its softmax is never a Wang input or a
qualification score. Only the original per-bin rectified evidence is scored.
"""
from __future__ import annotations

from argparse import ArgumentParser
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import time

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from behavioral.research.dual_supervision_bridge import visual_counts
from behavioral.research.human_spike_bridge import evidence, qualify
from tools.continue_goal37_dual_supervision import (
    MISSING, WORK, load_targets, require, reviewed_archive, validation_score,
)
from tools.cpu_fit_slots import reserve
from tools.fit_dual_supervision_bridge import binding, checked, mean_scores, read
from tools.kaggle_parallel_vision import state_lock, write_json
from tools.vision_artifacts import RESERVE_BYTES

LAMBDAS = (0., .25)
PLAN_SCHEMA = "goal37_k4_convex_dual_plan_v1"
RESULT_SCHEMA = "goal37_k4_convex_dual_inner_result_v1"
OUTPUT_BYTES = 2**20
TOLERANCE = 1e-12


def objective(weights, human_design, human_targets, visual_design, visual_targets, prior, alpha, mixing):
    """Both design matrices use the original q95 and duration-weighted signed scores."""
    w = np.asarray(weights).reshape(prior.shape)
    delta = w - prior

    def term(design, targets):
        logits = design @ w
        log_probability = logits - logsumexp(logits, axis=1, keepdims=True)
        residual = targets.sum(axis=1, keepdims=True) * np.exp(log_probability) - targets
        return -float(np.sum(targets * log_probability)), design.T @ residual

    human_ce, grad = term(human_design, human_targets)
    visual_ce, visual_grad = term(visual_design, visual_targets)
    penalty = alpha * float(np.sum(delta**2))
    return (human_ce + mixing * visual_ce + penalty,
            grad + mixing * visual_grad + 2 * alpha * delta,
            dict(human_CE=human_ce, visual_CE=visual_ce, prior_penalty=penalty))


def design(phi, lengths, scale):
    """The scale is constant across images and both losses."""
    lengths = np.asarray(lengths, dtype=np.float64)
    require(phi.ndim == 3 and lengths.shape == (phi.shape[1],) and np.isfinite(lengths).all()
            and np.all(lengths > 0) and np.isfinite(scale) and scale > 0, "Invalid causal design or fixed q95")
    values = np.einsum("itf,t->if", phi, lengths / (lengths.sum() * scale))
    require(np.isfinite(values).all(), "Nonfinite projected feature")
    return values


def fit_attempt(x, counts, clean_x, visual, prior, *, mixing, reg):
    ids = counts.sum(axis=1) > 0
    x, counts = x[ids], counts[ids] / counts.sum()
    alpha = reg["alpha"]
    args = (x, counts, clean_x, visual, prior, alpha, mixing)
    start_cpu, start_wall = time.process_time(), time.monotonic()
    initial_loss, _, _ = objective(prior, *args)
    record = dict(initial_loss=initial_loss, evaluations=0, mixing=mixing,
                  solver_options=reg["optimizer_options"], gradient_limit=reg["acceptance_gradient_inf"])

    def fun(flat):
        if time.monotonic() - start_wall >= reg["fit_seconds"]:
            raise TimeoutError("Registered inner attempt exceeded its wall time")
        record["evaluations"] += 1
        value, gradient, _ = objective(flat, *args)
        return value, gradient.ravel()

    w = None
    try:
        result = minimize(fun, prior.ravel(), method="L-BFGS-B", jac=True, options=reg["optimizer_options"])
        proposed = result.x.reshape(prior.shape)
        if np.isfinite(proposed).all():
            w = proposed
        value, gradient, terms = objective(proposed, *args)
        grad_inf = float(np.max(np.abs(gradient)))
        accepted = (w is not None and result.success and np.isfinite(value) and value <= initial_loss + TOLERANCE
                    and np.isfinite(grad_inf) and grad_inf <= reg["acceptance_gradient_inf"])
        record.update(status="converged" if accepted else "invalid_nonconverged_or_worse",
                      solver_success=bool(result.success), iterations=int(result.nit), message=str(result.message),
                      loss=value if np.isfinite(value) else None,
                      gradient_inf=grad_inf if np.isfinite(grad_inf) else None)
        if accepted:
            # L2 supplies strong convexity 2*alpha, so this is an upper bound on F(W)-min F.
            record.update(training_terms=terms, convex_optimality_gap_bound=float(np.sum(gradient**2) / (4 * alpha)))
    except TimeoutError as error:
        record.update(status="deadline", error=str(error))
    record.update(process_seconds=time.process_time() - start_cpu, wall_seconds=time.monotonic() - start_wall)
    return record, w


def input_contract(seal, previous):
    archive, reg, inspection, original, _ = reviewed_archive(seal)
    failed = read(previous)
    warm_plan = read(checked(failed["plan"]))
    require(failed["schema"] == "goal37_K4_dual_warm_continuation_result_v1"
            and failed["status"] == "complete_inner_continuation"
            and failed["prior_original_review"] == archive["original_review_seal"]
            and warm_plan["original_producer"] == archive["original_producer"]
            and failed["outer_held_targets_read"] is False and failed["new_native_jobs"] == 0
            and len(failed["attempts"]) == len(MISSING), "Terminal matching failed warm control required")
    missing = set()
    for row in failed["attempts"]:
        record = read(checked(row["record"]))
        require(row["status"] == record["status"] == "invalid_nonconverged_or_worse"
                and "validation_human_CE" not in record and "diagnostic" not in record,
                "The original warm continuation had a valid or differently failed cell")
        missing.add((record["inner_fold"], record["mixing"]))
        checked(row["model"])
    require(missing == set(MISSING), "The four archived cells must match exactly")
    features = inspection["features"]
    return dict(original_review=archive["original_review_seal"], previous_result=binding(previous),
                original_registration=archive["registration"], original_producer=archive["original_producer"],
                prior_costs=archive["prior_costs"], original_charged_CPU_seconds=archive["original_charged_CPU_seconds"],
                warm_controller_CPU_seconds=failed["controller_process_seconds_including_attempts"],
                input_inspection=archive["input_inspection"], targets=archive["targets"],
                bridge_helpers=binding(Path(__file__).with_name("continue_goal37_dual_supervision.py")),
                frozen_q95=features["baseline_scale95"], native_gain=features["native_gain"],
                alpha=reg["alpha"], solver_options=reg["optimizer_options"], gradient_limit=reg["acceptance_gradient_inf"],
                fit_seconds=reg["fit_seconds"], worker_watchdog_seconds=reg["worker_watchdog_seconds"]), reg, inspection, original


def inspect(seal, previous, plan_path, output):
    cpu = time.process_time()
    output = output.resolve()
    require(output.is_relative_to(WORK.resolve()) and not output.exists() and not plan_path.exists(),
            "A fresh output under work and an unused plan path are required")
    contract, _, inspection, _ = input_contract(seal, previous)
    train, valid = load_targets(inspection)
    features = inspection["features"]
    with_shapes = [np.load(features[key]["path"], mmap_mode="r", allow_pickle=False).shape for key in ("phi", "clean_phi")]
    free = shutil.disk_usage(output.anchor).free
    plan = dict(schema=PLAN_SCHEMA, status="verified_inputs_no_fit", recorded_at=datetime.now(timezone.utc).isoformat(),
                source=binding(__file__), **contract, context="source_0", task="4class", lambdas=list(LAMBDAS),
                fit_attempts=6, output_directory=str(output), output_allowance_bytes=OUTPUT_BYTES,
                save_reserve_bytes=RESERVE_BYTES, free_bytes_at_inspection=free,
                fits_in_current_space=free >= RESERVE_BYTES + OUTPUT_BYTES,
                projected_design_bytes=sum(shape[0] * shape[2] * 8 for shape in with_shapes),
                inner_image_counts=[dict(train=int((tr.sum(1) > 0).sum()), valid=int((va.sum(1) > 0).sum()))
                                    for tr, va in zip(train, valid, strict=True)],
                training_objective="Human TRAIN multinomial CE + lambda*clean visual TRAIN multinomial CE + alpha*L2 to original prior. Each loss has unit target mass. Logits are duration-weighted mean signed causal RFF256 scores / fixed clean TRAIN q95. No intercept.",
                comparator_reason="The preceding hard-rectified likelihood did not meet the original gradient guard after four warm continuations. Earlier native conditional softmax and activity-gated softplus tested different targets or actual evidence links.",
                physical_diagnostic="Original duration-integrated raw per-bin rectified evidence at fixed q95 and gain. Softmax is only the signed-score training objective. No per-image rescaling.",
                screen_rule="All six fits valid. lambda=.25 wins mean physical validation human CE up to the existing 1e-12 tie rule and strictly improves both choice JSD and accuracy MAE over matched lambda=0. Existing visual guards must also pass. This source_0 inner screen is insufficient for native qualification.",
                final_refits=0, native_jobs=0, outer_held_targets_read=False,
                inspection_process_seconds=time.process_time() - cpu)
    write_json(plan_path, plan)
    return plan


def summarize(records, original, scale):
    require(len(records) == 6, "All six original inner cells are required")
    complete = all(row["status"] == "converged" for row in records)
    result = dict(all_six_converged=complete, source_0_inner_screen_passed=False)
    if not complete:
        return result
    rows = {mixing: [row for row in records if row["mixing"] == mixing] for mixing in LAMBDAS}
    means = {mixing: float(np.mean([r["validation_human_CE"] for r in rows[mixing]])) for mixing in LAMBDAS}
    scores = {mixing: mean_scores([r["diagnostic"] for r in rows[mixing]]) for mixing in LAMBDAS}
    control, candidate = scores[0.], scores[.25]
    visual = original["contexts"][0]["visual_inner_diagnostic"]
    rate = max(row["maximum_step_probability"] for row in rows[.25])
    better = all(candidate[key] < control[key] - TOLERANCE for key in ("choice_jsd", "accuracy_mae"))
    ce_pass = means[.25] <= means[0.] + TOLERANCE
    visual_pass = qualify(candidate, visual, positive_scale=scale, maximum_step_probability=rate, k=4)
    result.update(mean_physical_validation_human_CE={str(k): v for k, v in means.items()},
                  mean_physical_diagnostics={str(k): v for k, v in scores.items()},
                  visual_inner_diagnostic=visual, selected_mixing=.25 if ce_pass else 0.,
                  selected_improves_lambda0_choices=better, candidate_passes_original_visual_inner_guards=visual_pass,
                  candidate_maximum_step_probability=rate,
                  source_0_inner_screen_passed=bool(ce_pass and better and visual_pass))
    return result


def execute(plan_path, *, resume=False):
    plan = read(plan_path)
    require(plan["schema"] == PLAN_SCHEMA and plan["status"] == "verified_inputs_no_fit"
            and plan["source"] == binding(__file__) and plan["lambdas"] == list(LAMBDAS)
            and plan["fit_attempts"] == 6, "Exact prospective no-fit plan required")
    contract, reg, inspection, original = input_contract(checked(plan["original_review"]), checked(plan["previous_result"]))
    require(all(plan[key] == value for key, value in contract.items()), "Bound inputs changed since inspection")
    output = Path(plan["output_directory"]).resolve()
    require(output.is_relative_to(WORK.resolve()), "Output escaped project work")
    state_path = output / "comparison.json"
    commands = [(i, mix, f"inner{i}_l{str(mix).replace('.', 'p')}") for i in range(3) for mix in LAMBDAS]
    with state_lock(output.with_suffix(".lock")):
        if output.exists():
            require(resume, "Output already exists. Use resume only after checking saved attempts.")
            state = read(state_path)
            require(state["plan"] == binding(plan_path) and state["schema"] == RESULT_SCHEMA,
                    "Existing comparison belongs to a different plan")
            require(set(state["attempts"]) <= {key for _, _, key in commands}
                    and {p.stem for p in output.glob("*_intent.json")} == {key + "_intent" for key in state["attempts"]},
                    "Uncertain in-flight attempt requires independent reconciliation")
            for row in state["attempts"].values():
                checked(row["record"])
                if row["model"]:
                    checked(row["model"])
            if state["status"] == "complete":
                return state
        else:
            require(not resume, "No existing run to resume")
            output.mkdir(parents=True, exist_ok=False)
            state = dict(schema=RESULT_SCHEMA, plan=binding(plan_path), attempts={}, charged_controller_process_seconds=0.,
                         final_refits=0, new_native_jobs=0, outer_held_targets_read=False,
                         incumbent_promoted=False, human_fit_accepted=False, goal_complete=False)
        state.pop("error", None)
        state.update(status="running", updated_at=datetime.now(timezone.utc).isoformat())
        write_json(state_path, state)
        tick, cpu = time.monotonic(), time.process_time()
        try:
            require(shutil.disk_usage(output.anchor).free >= RESERVE_BYTES + OUTPUT_BYTES, "Insufficient output and save reserve")
            f = inspection["features"]
            phi = np.load(f["phi"]["path"], mmap_mode="r", allow_pickle=False)
            clean = np.load(f["clean_phi"]["path"], mmap_mode="r", allow_pickle=False)
            prior = np.load(f["prior"]["path"], allow_pickle=False)
            train, valid = load_targets(inspection)
            lengths = np.asarray(f["lengths_s"])
            labels = np.array([row["label"] for row in f["samples"]])
            noise = np.array([row["noise_level"] for row in f["samples"]])
            clean_rows = read(checked(inspection["clean_visual_samples"]))
            visual = visual_counts(np.array([r["label"] for r in clean_rows if r["noise_level"] == 0.]), 4)
            scale = f["baseline_scale95"]
            own_masks = (train + valid).sum(2) > 0
            own = own_masks[0]
            require(np.all(own_masks == own) and int(own.sum()) == 560, "Exact original ownTRAIN support required")
            own_phi = phi[own]
            x = np.zeros((len(phi), phi.shape[2]), dtype=np.float64)
            x[own], clean_x = design(own_phi, lengths, scale), design(clean, lengths, scale)
            with reserve(WORK / "cpu_fit_slots", timeout=30):
                for fold, mixing, key in commands:
                    if key in state["attempts"]:
                        continue
                    require(time.monotonic() - tick + reg["fit_seconds"] + 5 < reg["worker_watchdog_seconds"],
                            "Insufficient worker time for another full registered attempt")
                    write_json(output / (key + "_intent.json"), dict(plan=state["plan"], pid=os.getpid(),
                                                                     inner_fold=fold, mixing=mixing))
                    print(json.dumps(dict(status="fitting", inner_fold=fold, mixing=mixing,
                                          attempts_complete=len(state["attempts"]))), flush=True)
                    record, weights = fit_attempt(x, train[fold], clean_x, visual, prior, mixing=mixing, reg=reg)
                    record.update(inner_fold=fold, stage="inner")
                    if record["status"] == "converged":
                        record.update(validation_score(weights, phi, valid[fold], lengths, labels, noise))
                        require(len(record["diagnostic"]["groups"]) == 20, "All original class-noise groups are required")
                        peak = max(float(evidence(own_phi, weights).max()), float(evidence(clean, weights).max()))
                        record["maximum_step_probability"] = peak * 40 * f["native_gain"] / scale * .0001
                    model = None
                    if weights is not None:
                        path = output / (key + "_model.npz")
                        with path.open("xb") as stream:
                            np.savez_compressed(stream, weights=weights)
                        model = binding(path)
                    path = output / (key + "_record.json")
                    write_json(path, record)
                    state["attempts"][key] = dict(record=binding(path), model=model)
                    state["updated_at"] = datetime.now(timezone.utc).isoformat()
                    write_json(state_path, state)
            records = [read(checked(row["record"])) for row in state["attempts"].values()]
            state.update(status="complete", **summarize(records, original, scale))
        except Exception as error:
            state.update(status="stopped_requires_review", error=type(error).__name__ + ": " + str(error))
            raise
        finally:
            state["charged_controller_process_seconds"] += time.process_time() - cpu
            state["charged_attempt_process_seconds"] = sum(read(checked(row["record"]))["process_seconds"]
                                                          for row in state["attempts"].values())
            state["updated_at"] = datetime.now(timezone.utc).isoformat()
            write_json(state_path, state)
    return state


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("inspect")
    for arg in ("review-seal", "previous-result", "plan-output", "fit-output"):
        prepare.add_argument("--" + arg, required=True, type=Path)
    run = commands.add_parser("execute")
    run.add_argument("--plan", required=True, type=Path)
    run.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.command == "inspect":
        result = inspect(args.review_seal, args.previous_result, args.plan_output, args.fit_output)
        print(json.dumps(dict(status=result["status"], plan=binding(args.plan_output),
                              fits_in_current_space=result["fits_in_current_space"])))
    else:
        result = execute(args.plan, resume=args.resume)
        print(json.dumps(dict(status=result["status"], source_0_inner_screen_passed=result["source_0_inner_screen_passed"])))


if __name__ == "__main__":
    main()
