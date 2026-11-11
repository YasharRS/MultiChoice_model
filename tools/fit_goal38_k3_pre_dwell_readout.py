"""Cross-fit a fixed-clock K3 readout with graded evidence before the dwell."""

from argparse import ArgumentParser
import json
from pathlib import Path
import time
from types import FunctionType

from tools import fit_goal38_k3_same_time_stochastic_readout as previous
from tools.replay_goal38_k3_same_time_readout_diagnostics import scoped_report

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp


bound = previous.bound
OUT = previous.OUTPUT
SCHEMA = "goal38_K3_pre_dwell_readout_registration_v1"
JOINT = "18d8e94d5106bc964ba986600716dd486e8b9fa78982a5776f4fe3bd99b88751"
OLD_LOCK = "cd49c33d50280c7e97db0743a599a79223c36afef0104a8d678ee530c766576a"
OLD_RESULT = "2c97ea301f820c823a386c3af3b954ba16b29b5a3da51651324ac70d993a2993"
OLD_REPAIR = "23e1f7e612e8a1edeb8875550dc0eb7fefd8c87d43eb602f07c3bd9142a87d59"
AMBIGUITY = "b7f1ab6716fe8e1a1a9e104c9699fa52c0e0a3e3926a6086d82b8c065b5de928"
HISTORY_TICKS = 2000
MAX_COEFFICIENT = 20.
KKT_TOLERANCE = 2e-8
TOLERANCE = previous.ATOL
METRICS = ("choice_jsd", "accuracy_mae", "max_response_bias", "fractional_target_Brier")
ARMS = ("winner_only", "pre_dwell")
POLICY = dict(
    clocks=bound.RULE, pre_dwell_ticks=HISTORY_TICKS,
    feature="Per-population share of the sum of causal rolling counts over the 200 ms before the original dwell. Sum over all three populations; use uniform evidence only if all are zero. No clock changes, labels, noise, image identifiers or target inputs.",
    model="Softmax on the original simultaneously eligible populations of alpha times the original winner indicator plus beta times the pre-dwell share. Winner-only refits alpha with beta fixed to zero.",
    scope="Same 420 original source_0 ownTRAIN R0 paths, 3 pre-existing inner source groups. Conditional log score on eligible pooled choices in each inner training split. Score expected probabilities once out of fold against the original deterministic and saved dwell controls.",
    coefficient_bounds=[0., MAX_COEFFICIENT], projected_gradient_tolerance=KKT_TOLERANCE,
    optimizer="L-BFGS-B, analytic gradient, ftol 1e-15, gtol 1e-12, maxiter 500. Winner-only starts at zero, pre-dwell starts at the fitted winner-only point. Require solver success, finite exact reevaluation, feasible bounds, no worsening from start and a checked box KKT residual.",
    guards="Original choice/accuracy margins and nonworse pooled bias, both metrics strictly improve versus prior original, uniform and final-dwell arms. Preserve original timeouts and ties. Apply the existing ambiguity-branch easy and Cow92 guards. Separately report comparison with the matched winner-only control.",
)


def read(ref):
    return previous.read(previous.checked(ref))


def register(output):
    cpu, wall = time.process_time(), time.perf_counter()
    refs = {
        "joint_witness": previous.ref(OUT / "K3_joint_fixed_time_diagnostic_01.json", JOINT),
        "prior_registration": previous.ref(OUT / "K3_same_time_stochastic_readout_registration_01.json", OLD_LOCK),
        "prior_result": previous.ref(OUT / "K3_same_time_stochastic_readout_01.json", OLD_RESULT),
        "prior_repair": previous.ref(OUT / "K3_same_time_stochastic_readout_repair_execution_01.json", OLD_REPAIR),
        "focal_guards": previous.ref(OUT / "K3_same_time_ambiguity_01.json", AMBIGUITY),
    }
    witness, plan, old, repair, focal = (read(ref) for ref in refs.values())
    previous.need(witness["primary"]["status"] == witness["secondary"]["status"] == "constructive_witness_found"
                  and not witness["held_outcomes_read"] and witness["candidate_readout_selected"] is False
                  and witness["support"] == plan["inputs"]["same_time_bound"]
                  and plan["train_signature"] == previous.SIGNATURE and plan["outer_held_allowed"] is False
                  and plan["source"] == bound.archive.bind(previous.__file__)
                  and repair["result"] == refs["prior_result"] and old["registration"] == refs["prior_registration"]
                  and not old["outer_held_outcomes_read"] and focal["comparator"] == refs["prior_result"]
                  and not focal["held_outcomes_read"], "Require the exact prior witness, readout and guards")
    refs.update(plan["inputs"])
    refs["scoped_reporter"] = bound.archive.bind(scoped_report.__code__.co_filename)
    for ref in refs.values():
        previous.checked(ref)
    return bound.publish(output, dict(
        schema=SCHEMA, status="sealed_before_native_or_target_arrays", source=bound.archive.bind(__file__),
        recorded_at=bound.archive.utc_now(), refs=refs, task="3class", context="source_0",
        policy=POLICY, train_signature=previous.SIGNATURE, original_margins=plan["original_margins"],
        easy_MAE_limit=focal["optimistic_necessary_guard"]["easy_MAE_limit"],
        dog_floor=focal["optimistic_necessary_guard"]["cow92_required_dog_share"],
        human_cow92_dog=witness["human_cow92_dog"],
        native_or_target_arrays_opened=False, outer_held_allowed=False,
        process_seconds=time.process_time()-cpu, wall_seconds=time.perf_counter()-wall))


def relative_history(rolling, tick):
    end = tick - bound.RULE["dwell_elapsed_ticks"]
    begin = end - HISTORY_TICKS
    previous.need(begin - (bound.RULE["trailing_rate_ticks"] - 1) >= bound.RULE["onset_tick"],
                  "Pre-dwell window includes pre-onset raw counts")
    sums = rolling[:, begin:end].sum(1, dtype=np.int64)
    return sums / sums.sum() if sums.sum() else np.full(3, 1./3)


def pre_dwell_scores(rolling, tick, choice):
    eligible = bound.eligible_now(rolling, tick, choice)
    if choice < 0:
        return dict(eligible=eligible, scores=None)
    evidence = relative_history(rolling, tick)
    suffix_changed = rolling.copy()
    suffix_changed[:, tick+1:] += 1
    previous.need(np.array_equal(evidence, relative_history(suffix_changed, tick))
                  and eligible == bound.eligible_now(suffix_changed, tick, choice),
                  "Post-decision suffix altered the readout inputs")
    return dict(eligible=eligible, scores=evidence)


def physical_inputs(plan, refs):
    # Use the exact prior archive/slot and grouping checks with only its feature callback replaced.
    original = previous.physical_paths
    namespaces = {**original.__globals__, "dwell_scores": pre_dwell_scores}
    return FunctionType(original.__code__, namespaces)(plan, refs)


def conditional_objective(features, ready, target):
    resolved = ready.any(1)
    x, available, counts = features[resolved], ready[resolved], target[resolved]
    eligible = np.where(available, counts, 0.)
    mass = eligible.sum(1)
    previous.need(np.any((available.sum(1)>1) & (mass>0.)), "No eligible competitive target information")

    def loss_gradient(theta):
        logits = np.where(available, x @ theta, -np.inf)
        normalizer = logsumexp(logits, axis=1)
        probability = np.exp(logits-normalizer[:, None])
        loss = np.dot(mass, normalizer) - np.sum(eligible * (x @ theta))
        gradient = np.einsum("nk,nkd->d", mass[:, None]*probability-eligible, x)
        return float(loss), gradient

    return loss_gradient, float(mass.sum())


def fit(features, ready, target, start):
    objective, mass = conditional_objective(features, ready, target)
    initial_loss, _ = objective(start)
    result = minimize(objective, start, method="L-BFGS-B", jac=True,
                      bounds=[(0., MAX_COEFFICIENT)] * len(start),
                      options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 500})
    theta = np.asarray(result.x)
    loss, gradient = objective(theta)
    residual = float(np.max(np.abs(theta - np.clip(theta-gradient, 0., MAX_COEFFICIENT))))
    finite = bool(np.isfinite([initial_loss, loss, residual]).all() and np.isfinite(theta).all()
                  and np.isfinite(gradient).all())
    checks = dict(solver_success=bool(result.success), finite=finite,
                  inside_bounds=bool(np.all((0. <= theta) & (theta <= MAX_COEFFICIENT))),
                  no_worse_than_start=finite and loss <= initial_loss+TOLERANCE,
                  box_KKT=finite and residual <= KKT_TOLERANCE)
    return dict(
        valid=all(checks.values()), checks=checks, status=int(result.status), message=str(result.message),
        parameters=theta.tolist() if finite else None, gradient=gradient.tolist() if finite else None,
        projected_gradient_inf=residual if finite else None, iterations=int(result.nit),
        conditional_training_mass=mass, start_loss=initial_loss if finite else None,
        loss=loss if finite else None)


def choice_metrics(result):
    return {key: result[key] for key in METRICS}


def easy_mae(result):
    return float(np.mean([row["accuracy_mae"] for row in result["cells"] if row["noise"] <= .74]))


def dog_share(result):
    focal, = (row for row in result["cells"] if row["class_name"] == "cow" and row["noise"] == .92)
    return focal["model_distribution"][1]


def evaluate(registration, digest, output):
    cpu, wall = time.process_time(), time.perf_counter()
    registration = bound.archive.bind(registration)
    reg = read(registration)
    previous.need(registration["sha256"] == digest and reg["schema"] == SCHEMA
                  and reg["status"] == "sealed_before_native_or_target_arrays"
                  and reg["source"] == bound.archive.bind(__file__) and reg["policy"] == POLICY
                  and reg["native_or_target_arrays_opened"] is False
                  and reg["outer_held_allowed"] is False and not output.exists(),
                  "Require the exact prospective registration and fresh result")
    refs = reg["refs"]
    for ref in refs.values():
        previous.checked(ref)
    prior = read(refs["bound_registration"])
    saved = read(refs["prior_result"])
    ids, labels, noise, inner, choice, ready, history, _, files = physical_inputs(prior, refs)
    previous.need(files == 81 and np.isfinite(history).all() and np.all(history >= 0.)
                  and np.allclose(history[ready.any(1)].sum(1), 1., rtol=0., atol=TOLERANCE),
                  "Expected exact 81-file causal pre-dwell archive")
    with np.load(previous.checked(refs["targets"]), allow_pickle=False) as data:
        full, train, valid = (data[key] for key in ("full", "inner_train", "inner_valid"))
    previous.need(full.shape == (540, 3) and train.shape == valid.shape == (3, 540, 3)
                  and all(a.dtype == np.float64 and np.isfinite(a).all() and (a >= 0.).all()
                          for a in (full, train, valid))
                  and np.array_equal(np.flatnonzero(full.sum(1)), ids),
                  "Only original pooled ownTRAIN target arrays may enter scoring")
    counts = full[ids]
    weights = counts.sum(1)
    shares = counts / weights[:, None]
    previous.need(abs(weights.sum()-1.) <= TOLERANCE
                  and np.allclose(20*shares, np.rint(20*shares), atol=1e-10, rtol=0.),
                  "Original 20 observations per image changed")
    target = np.pad(shares, ((0, 0), (0, 2)))
    baseline = np.eye(5)[np.where(choice >= 0, choice, 4)]
    features = np.stack((baseline[:, :3], history), axis=2)
    oof = {name: np.zeros_like(baseline) for name in ARMS}
    fits, valid_fit = [], True
    for fold in range(3):
        test = inner == fold
        learn = ~test
        old_fold = saved["fits"][fold]
        previous.need(old_fold["fold"] == fold and old_fold["training_paths"] == int(learn.sum())
                      and old_fold["validation_paths"] == int(test.sum()), "Comparator fold identity changed")
        for scoped, use in ((train[fold], learn), (valid[fold], test)):
            previous.need(np.array_equal(np.flatnonzero(scoped.sum(1)), ids[use]),
                          "An inner validation source entered the fitting weights")
            chosen = scoped[ids[use]]
            previous.need(np.allclose(chosen/chosen.sum(1, keepdims=True), shares[use], atol=TOLERANCE, rtol=0.),
                          "An original inner target fraction changed")
        row = dict(fold=fold, training_paths=int(learn.sum()), validation_paths=int(test.sum()),
                   saved_dwell_controls=old_fold["oof"], arms={})
        fits.append(row)
        start = np.zeros(1)
        for dimension, name in enumerate(ARMS, 1):
            current = features[..., :dimension]
            fitted = fit(current[learn], ready[learn], train[fold, ids[learn]], start)
            row["arms"][name] = fitted
            if not fitted["valid"]:
                valid_fit = False
                break
            theta = np.asarray(fitted["parameters"])
            start = np.r_[theta, 0.]
            value, mass = conditional_objective(current[test], ready[test], valid[fold, ids[test]])
            held_loss, _ = value(theta)
            prediction = previous.choice_shares(current[test] @ theta, ready[test], 1.)
            oof[name][test] = prediction
            fitted.update(conditional_inner_validation_loss=held_loss/mass,
                          conditional_inner_validation_mass=mass,
                          original_fold_metrics=scoped_report(prediction, target[test], weights[test], labels[test], noise[test]))
        if not valid_fit:
            break
    report = dict(schema="goal38_K3_pre_dwell_readout_ownTRAIN_v1", registration=registration,
                  source=bound.archive.bind(__file__), task="3class", context="source_0",
                  original_paths=len(ids), original_observations=8400, archive_files_rehashed=files,
                  causal_suffix_checks=int((choice>=0).sum()), original_decision_clock_preserved=True,
                  original_timeouts=2, original_ties=0, fits=fits, all_fits_valid=valid_fit,
                  held_outcomes_read=False, raw_human_rows_read=False, new_native_paths=0,
                  model_promoted=False, goal_complete=False)
    report["status"] = "registered_optimizer_failed_no_candidate_score"
    if valid_fit:
        scores = {name: previous.report_choice(p, target, weights, labels, noise) for name, p in oof.items()}
        scores["original"] = previous.report_choice(baseline, target, weights, labels, noise)
        reference = scores["original"]
        controls = saved["expected_shares"]
        previous.need(all(abs(reference[key]-controls["original"][key]) <= TOLERANCE for key in METRICS),
                      "Original control metrics did not replay")
        previous.need(all(score["tie_fraction"] == 0. and abs(score["zero_fraction"]-2/420) <= TOLERANCE
                          for score in scores.values()), "Original omission support changed")
        candidate, matched = scores["pre_dwell"], scores["winner_only"]
        margins = reg["original_margins"]
        old_dog, human_dog, dog = dog_share(controls["fitted_eligible"]), reg["human_cow92_dog"], dog_share(candidate)
        gates = dict(
            choice_margin=candidate["choice_jsd"] <= margins["choice_jsd"]+TOLERANCE,
            accuracy_margin=candidate["accuracy_mae"] <= margins["accuracy"]+TOLERANCE,
            choice_improves_all_prior=all(candidate["choice_jsd"] < c["choice_jsd"]-TOLERANCE for c in controls.values()),
            accuracy_improves_all_prior=all(candidate["accuracy_mae"] < c["accuracy_mae"]-TOLERANCE for c in controls.values()),
            pooled_bias_no_worse=candidate["max_response_bias"] <= reference["max_response_bias"]+TOLERANCE,
            easy_MAE_no_worse=easy_mae(candidate) <= reg["easy_MAE_limit"]+TOLERANCE,
            cow92_dog_improves=dog >= reg["dog_floor"]-TOLERANCE and abs(dog-human_dog) < abs(old_dog-human_dog)-TOLERANCE,
            original_ties_and_timeouts_preserved=True)
        report.update(status="original_choice_guards_passed_ownTRAIN_only" if all(gates.values())
                      else "original_choice_guards_not_passed",
                      candidate_expected=scores, prior_dwell_controls={name: choice_metrics(r) for name, r in controls.items()},
                      expected_guards=gates, easy_MAE={name: easy_mae(r) for name, r in scores.items()},
                      cow92_dog={"human": human_dog, "saved_dwell": old_dog, **{name: dog_share(r) for name,r in scores.items()}},
                      candidate_minus_matched={key: candidate[key]-matched[key] for key in METRICS})
    report.update(process_seconds=time.process_time()-cpu, wall_seconds=time.perf_counter()-wall)
    return bound.publish(output, report)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    subcommands = cli.add_subparsers(dest="command", required=True)
    subcommands.add_parser("register").add_argument("--output", type=Path, required=True)
    run = subcommands.add_parser("evaluate")
    run.add_argument("--registration", type=Path, required=True)
    run.add_argument("--sha256", required=True)
    run.add_argument("--output", type=Path, required=True)
    arguments = cli.parse_args()
    result = register(arguments.output) if arguments.command == "register" else evaluate(
        arguments.registration, arguments.sha256, arguments.output)
    print(json.dumps(result))
