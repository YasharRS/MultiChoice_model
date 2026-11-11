"""K4 ownTRAIN Gauss–Newton diagnostic with a clean visual Brier constraint."""

from argparse import ArgumentParser
import json
from pathlib import Path
import shutil
import time

from tools import fit_goal37_k4_physical_brier as base

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from threadpoolctl import threadpool_limits

from behavioral.research import human_spike_bridge as bridge
from behavioral.research.dual_supervision_bridge import visual_counts
from tools.continue_goal37_dual_supervision import load_targets
from tools.cpu_fit_slots import reserve
from tools.fit_dual_supervision_bridge import binding, checked, read
from tools.kaggle_parallel_vision import state_lock, write_json
from tools.vision_artifacts import RESERVE_BYTES


REVIEW = base.WORK / "K4_physical_brier_GN_independent_01.json"
REVIEW_SHA256 = "b2063bdf483199622518f37716d78e8d73dec8c61fed07bea3743cfd8a3a63f1"
SCHEMA = "goal37_k4_constrained_physical_brier_plan_v1"
LOCAL_VISUAL_TOL = 1e-11
KKT_TOL = 1e-8
MAX_EXPANSIONS = 16
MAX_BISECTIONS = 48
WATCHDOG = 90.0


def sources():
    return [binding(Path(__file__)), *base.source_bindings()]


def verified_prior():
    base.require(binding(REVIEW)["sha256"] == REVIEW_SHA256, "Original independent Brier review differs")
    review = read(REVIEW)
    base.require(review["schema"] == "goal37_K4_physical_brier_GN_independent_v1"
                 and review["status"] == "verified" and not review["held_human_outcomes_read"]
                 and review["new_fits"] == 0 and review["new_native_paths"] == 0
                 and not review["summary"]["dual_supervision_screen_passed"],
                 "Require verified negative Brier controls without held access")
    previous = read(checked(review["registration"]))
    producer = read(checked(review["producer_result"]))
    original = read(checked(previous["inspection"]))
    base.require(producer["registration"] == review["registration"] and len(producer["attempts"]) == 6
                 and all(row["status"] == "accepted_one_step" for row in producer["attempts"])
                 and previous["source_bindings"] == base.source_bindings()
                 and previous["frozen_q95"] == original["features"]["baseline_scale95"]
                 and previous["frozen_gain"] == original["features"]["native_gain"],
                 "Original reviewed Brier design, features, or controls changed")
    return review, previous, original


def register(path, output):
    started = time.process_time()
    path, output = base.artifact(path), base.artifact(output)
    review, prior, original = verified_prior()
    base.require(shutil.disk_usage(base.WORK).free >= RESERVE_BYTES + base.FORECAST_BYTES, "Insufficient save reserve")
    record = dict(
        schema=SCHEMA, status="registered_before_constrained_steps", recorded_at=base.utc(),
        sources=sources(), previous_review=binding(REVIEW), previous_result=review["producer_result"],
        previous_registration=review["registration"], prior_costs=binding(REVIEW),
        inspection=prior["inspection"], protocol=original["protocol"], context=original["contexts"][0],
        output=str(output), task="4class", frozen_q95=prior["frozen_q95"], frozen_gain=prior["frozen_gain"],
        alpha=base.ALPHA, backtracking=list(base.STEPS), attempts=3,
        method="One convex constrained Gauss–Newton direction per original source_0 inner fold, exact radial gauge, "
               "human Brier plus ridge minimized with visual Brier local quadratic increase <= 0.",
        dual={"initial_upper": 1., "max_bracket_expansions": MAX_EXPANSIONS, "max_bisections": MAX_BISECTIONS,
              "local_visual_tolerance": LOCAL_VISUAL_TOL, "kkt_tolerance": KKT_TOL},
        watchdog_wall_seconds=WATCHDOG,
        acceptance="First fixed backtrack strictly reducing exact nonlinear ownTRAIN human Brier plus ridge, with "
                   "clean visual TRAIN Brier <= W0, no additional zero paths in either TRAIN scope, valid physical "
                   "Hz, and an exact all-zero feature probe. An inactive visual constraint is a closed control.",
        validation="Original physical CPU diagnostic choice guards and nonworse aggregate human CE and maximum "
                   "absolute response-frequency error (true classes balanced within noise, averaged across folds) "
                   "relative to W0. Prior fixed-lambda controls descriptive only. No validation-informed step.",
        raw_rates="Wang input is always unnormalized nonnegative evidence at the frozen clean visual TRAIN q95.",
        held_human_outcomes_read=False, raw_human_rows_opened=False, final_refits=0, new_native_paths=0,
        registration_process_seconds=time.process_time()-started,
    )
    with state_lock(path):
        base.require(not path.exists(), "Preserve first prospective registration")
        write_json(path, record)
    return binding(path)


def solve_constrained(human, visual, prior, deadline):
    hh, gh, gauge_h = human
    hv, gv, gauge_v = visual
    h = hh.copy()
    h.flat[::len(h)+1] += base.ALPHA
    radial = prior.T.ravel()
    radial = radial / np.linalg.norm(radial)
    n = len(radial)
    evaluated = []

    def evaluate(dual):
        if time.monotonic() >= deadline:
            raise TimeoutError("Constrained solve watchdog expired")
        gram = h + dual*hv
        gradient = gh + dual*gv
        factor = cho_factor(gram, check_finite=True)
        raw, gauge = cho_solve(factor, np.column_stack((-gradient, radial))).T
        lagrange = float(np.dot(radial, raw) / np.dot(radial, gauge))
        direction = raw - lagrange*gauge
        visual_change = float(direction @ hv @ direction + 2.*gv @ direction)
        evaluated.append(dict(multiplier=dual, visual_quadratic_change=visual_change))
        return direction, lagrange, visual_change

    direction, radial_dual, unconstrained_visual = evaluate(0.)
    if unconstrained_visual <= LOCAL_VISUAL_TOL:
        dual = 0.
        active = False
        visual_change = unconstrained_visual
    else:
        active = True
        low, high = 0., 1.
        for _ in range(MAX_EXPANSIONS):
            direction, radial_dual, visual_change = evaluate(high)
            if visual_change <= 0.:
                break
            low, high = high, 2.*high
        else:
            raise ValueError("Visual constraint dual bracket did not close")
        for _ in range(MAX_BISECTIONS):
            if abs(visual_change) <= LOCAL_VISUAL_TOL and high*abs(visual_change) <= KKT_TOL:
                break
            middle = (low + high)/2.
            mid_direction, mid_radial, mid_change = evaluate(middle)
            if mid_change > 0.:
                low = middle
            else:
                high, direction, radial_dual, visual_change = middle, mid_direction, mid_radial, mid_change
        dual = high

    stationarity = h @ direction + gh + dual*(hv @ direction + gv) + radial_dual*radial
    relative = float(np.linalg.norm(stationarity) / max(np.linalg.norm(gh + dual*gv), 1e-15))
    radial_error = abs(float(radial @ direction))
    complementarity = abs(dual*visual_change)
    human_change = float(direction @ h @ direction + 2.*gh @ direction)
    base.require(np.isfinite(direction).all() and np.isfinite(human_change)
                 and relative <= KKT_TOL and radial_error <= KKT_TOL and dual >= 0.
                 and visual_change <= LOCAL_VISUAL_TOL and complementarity <= KKT_TOL,
                 "Constrained direction violates KKT or radial-gauge checks")
    proof = dict(constraint_active=active, dual_multiplier=dual, radial_multiplier=radial_dual,
                 stationarity_relative_residual=relative, radial_residual=radial_error,
                 complementarity_residual=complementarity, visual_quadratic_change=visual_change,
                 unconstrained_visual_quadratic_change=unconstrained_visual, human_quadratic_change=human_change,
                 human_jacobian_gauge_error=gauge_h, visual_jacobian_gauge_error=gauge_v,
                 dual_evaluations=evaluated)
    return direction.reshape(prior.T.shape).T, proof


def exact_scores(weights, prior, noisy, clean, human_targets, visual_targets, lengths, scale, gain):
    _, hp, ht, h_rates = base.physical(weights, noisy, lengths, scale, gain)
    _, vp, vt, v_rates = base.physical(weights, clean, lengths, scale, gain)
    human = base.brier(hp, ht, *human_targets)
    visual = base.brier(vp, vt, *visual_targets)
    penalty = base.ALPHA * float(np.sum((weights-prior)**2))
    zero = bridge.evidence(np.zeros((1, len(lengths), weights.shape[0])), weights)
    return dict(human_Brier=human, clean_visual_Brier=visual, regularizer=penalty,
                human_regularized_Brier=human+penalty, human_physical=h_rates, visual_physical=v_rates,
                zero_feature_probe_exact=bool(np.count_nonzero(zero) == 0)), (ht, vt)


def attempt(human, visual, prior, noisy, clean, targets, clean_targets, lengths, scale, gain, deadline):
    delta, proof = solve_constrained(human, visual, prior, deadline)
    initial, totals = exact_scores(prior, prior, noisy, clean, targets, clean_targets, lengths, scale, gain)
    rows = []
    result = dict(status="inactive_constraint" if not proof["constraint_active"] else "no_accepted_step",
                  step=None, initial=initial, search=rows, solver=proof)
    if not proof["constraint_active"]:
        return result, None, delta
    for step in base.STEPS:
        if time.monotonic() >= deadline:
            raise TimeoutError("Constrained exact backtracking watchdog expired")
        candidate = prior + step*delta
        value, new_totals = exact_scores(candidate, prior, noisy, clean, targets, clean_targets, lengths, scale, gain)
        additional = [int(np.count_nonzero((old > 0.) & (new == 0.))) for old, new in zip(totals, new_totals)]
        guards = dict(
            human_regularized_Brier_decreases=value["human_regularized_Brier"] < initial["human_regularized_Brier"] - base.TOL,
            visual_Brier_nonworse=value["clean_visual_Brier"] <= initial["clean_visual_Brier"],
            no_additional_zero_paths=not any(additional), exact_zero_probe=value["zero_feature_probe_exact"],
            finite_physical_rates=all(0. <= value[key]["maximum_step_probability"] <= 1.
                                     for key in ("human_physical", "visual_physical")),
        )
        accepted = all(guards.values())
        rows.append(dict(step=step, accepted=accepted, **value, additional_zero_paths=additional, guards=guards))
        if accepted:
            result.update(status="accepted_one_step", step=step)
            return result, candidate, delta
    return result, None, delta


def bias_by_noise(result):
    diagnostic = result["diagnostics"]
    cells = np.asarray(diagnostic["groups"])
    residual = np.asarray(diagnostic["model_matrix"])[:, :4] - np.asarray(diagnostic["human_matrix"])[:, :4]
    return {str(level): np.mean(residual[cells[:, 0] == level], axis=0).tolist() for level in np.unique(cells[:, 0])}


def summarize(rows, scale):
    def average(items):
        diagnostic = [row["diagnostics"] for row in items]
        keys = ("choice_jsd", "accuracy_mae", "argmax_balanced_accuracy")
        result = {key: float(np.mean([row[key] for row in diagnostic])) for key in keys}
        bias = [bias_by_noise(row) for row in items]
        mean_bias = {noise: np.mean([row[noise] for row in bias], axis=0).tolist() for noise in bias[0]}
        return dict(result, recall=np.mean([row["recall"] for row in diagnostic], axis=0).tolist(),
                    human_CE=float(np.mean([row["validation_human_CE"] for row in items])),
                    human_Brier=float(np.mean([row["validation_human_Brier"] for row in items])),
                    signed_response_frequency_error_by_noise=mean_bias,
                    maximum_absolute_response_frequency_error=float(np.max(np.abs(list(mean_bias.values())))),
                    maximum_step_probability=max(row["physical"]["maximum_step_probability"] for row in items))
    baseline = average([row["validation_W0"] for row in rows])
    candidate_rows = [row["validation"] for row in rows if row["status"] == "accepted_one_step"]
    candidate = average(candidate_rows) if len(candidate_rows) == 3 else None
    gates = dict(all_three_steps_accepted=candidate is not None)
    if candidate is not None:
        gates.update(
            original_choice_guards=bridge.qualify(candidate, baseline, positive_scale=scale,
                maximum_step_probability=candidate["maximum_step_probability"], k=4),
            validation_CE_nonworse=candidate["human_CE"] <= baseline["human_CE"] + base.TOL,
            response_frequency_bias_nonworse=candidate["maximum_absolute_response_frequency_error"]
                <= baseline["maximum_absolute_response_frequency_error"] + base.TOL,
        )
    return dict(visual_prior=baseline, candidate=candidate, guards=gates, screen_passed=all(gates.values()))


def run(path, digest):
    started, wall = time.process_time(), time.monotonic()
    base.require(binding(path)["sha256"] == digest, "Prospective registration hash differs")
    plan = read(path)
    review, previous, original = verified_prior()
    base.require(plan["schema"] == SCHEMA and plan["status"] == "registered_before_constrained_steps"
                 and plan["sources"] == sources() and plan["previous_review"] == binding(REVIEW)
                 and plan["previous_result"] == review["producer_result"]
                 and plan["previous_registration"] == review["registration"]
                 and plan["inspection"] == previous["inspection"] and plan["alpha"] == base.ALPHA
                 and plan["backtracking"] == list(base.STEPS) and plan["attempts"] == 3
                 and plan["watchdog_wall_seconds"] == WATCHDOG, "Prospective constrained design changed")
    output = base.artifact(plan["output"])
    protocol = read(checked(plan["protocol"]))["tasks"]["4class"]["folds"]["source"][0]
    feature = original["features"]
    samples = feature["samples"]
    train_ids = set(protocol["train_ids"])
    ids = np.array([sample["source_id"] in train_ids for sample in samples])
    train, valid = load_targets(original)
    base.require(original["contexts"] == [plan["context"]]
                 and protocol["train_signature"] == plan["context"]["train_signature"]
                 and int(ids.sum()) == 560 and np.all(((train+valid).sum(2) > 0.) == ids)
                 and [int(np.count_nonzero(row.sum(1))) for row in train] == [360, 380, 380],
                 "Original source-grouped ownTRAIN partitions changed")
    noisy = np.load(checked(feature["phi"]), mmap_mode="r", allow_pickle=False)[ids]
    clean = np.load(checked(feature["clean_phi"]), mmap_mode="r", allow_pickle=False)
    prior = np.load(checked(feature["prior"]), allow_pickle=False)
    with np.load(checked(feature["fixed_visual_mapping"]), allow_pickle=False) as visual_model:
        base.require(np.array_equal(prior, visual_model["weights"]), "Exact visual head differs")
    visual_rows = read(checked(original["clean_visual_samples"]))
    visual_targets = base.balanced_targets(
        visual_counts(np.array([row["label"] for row in visual_rows if row["noise_level"] == 0.]), 4))
    train, valid = train[:, ids], valid[:, ids]
    labels, noises = (np.asarray([row[key] for row in samples])[ids] for key in ("label", "noise_level"))
    lengths = np.asarray(feature["lengths_s"])
    scale, gain = plan["frozen_q95"], plan["frozen_gain"]
    base.require(noisy.shape == (560, 30, 256) and clean.shape == (1496, 30, 256) and prior.shape == (256, 4)
                 and all(x.dtype == np.float64 and np.isfinite(x).all() for x in (noisy, clean, prior))
                 and scale == feature["baseline_scale95"] and gain == feature["native_gain"],
                 "Exact frozen head, scale or feature geometry differs")
    deadline = wall + WATCHDOG
    with state_lock(output.with_suffix(".lock")), reserve(base.ROOT.parent / "work" / "cpu_fit_slots", timeout=30), threadpool_limits(limits=1):
        base.require(shutil.disk_usage(base.WORK).free >= RESERVE_BYTES + base.FORECAST_BYTES, "Insufficient save reserve")
        output.mkdir()
        visual = base.normal_equations(clean, prior, lengths, visual_targets)
        rows = []
        for fold in range(3):
            cpu = time.process_time()
            ti, vi = train[fold].sum(1) > 0., valid[fold].sum(1) > 0.
            x, vx = noisy[ti], noisy[vi]
            targets = base.balanced_targets(train[fold, ti])
            score_args = (vx, labels[vi], noises[vi], lengths, valid[fold, vi], scale, gain)
            prefix = output / f"fold{fold}"
            write_json(prefix.with_suffix(".intent.json"), dict(plan=binding(path), fold=fold, recorded_at=base.utc()))
            row = dict(fold=fold, validation_W0=base.validation(prior, *score_args))
            try:
                if time.monotonic() >= deadline:
                    raise TimeoutError("Constrained fold watchdog expired")
                human = base.normal_equations(x, prior, lengths, targets)
                result, weights, delta = attempt(human, visual, prior, x, clean, targets, visual_targets,
                                                 lengths, scale, gain, deadline)
                model = prefix.with_suffix(".npz")
                np.savez_compressed(model, direction=delta, **({"weights": weights} if weights is not None else {}))
                row.update(result, weights=binding(model))
                if weights is not None:
                    row["validation"] = base.validation(weights, *score_args)
            except (np.linalg.LinAlgError, ValueError, FloatingPointError, TimeoutError) as error:
                row.update(status="invalid_preserved", error_type=type(error).__name__, error=str(error))
            row["attempt_process_seconds"] = time.process_time()-cpu
            record = prefix.with_suffix(".json")
            write_json(record, row)
            rows.append(dict(row, record=binding(record)))
            print(json.dumps(dict(fold=fold, status=row["status"], step=row.get("step"))), flush=True)
        document = dict(
            schema="goal37_k4_constrained_physical_brier_result_v1", status="complete", recorded_at=base.utc(),
            registration=binding(path), source_bindings=sources(), prior_costs=plan["prior_costs"],
            previous_review=binding(REVIEW), previous_fixed_lambda_controls=review["summary"]["by_lambda"],
            attempts=rows, summary=summarize(rows, scale),
            task="4class", context="source_0", ownTRAIN_images=560, ownTRAIN_observations=11200,
            clean_visual_TRAIN_images=1496, held_human_outcomes_read=False, raw_human_rows_opened=False,
            native_qualified=False, new_native_paths=0, final_refits=0, human_fit_accepted=False, goal_complete=False,
            actual_process_seconds=time.process_time()-started, actual_wall_seconds=time.monotonic()-wall,
        )
        path = output / "comparison.json"
        write_json(path, document)
        return binding(path)


def main():
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for command in ("register", "run"):
        child = sub.add_parser(command)
        child.add_argument("--registration", type=Path, required=True)
        if command == "register":
            child.add_argument("--output", type=Path, required=True)
        else:
            child.add_argument("--registration-sha256", required=True)
    args = parser.parse_args()
    result = (register(args.registration, args.output) if args.action == "register"
              else run(args.registration, args.registration_sha256))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
