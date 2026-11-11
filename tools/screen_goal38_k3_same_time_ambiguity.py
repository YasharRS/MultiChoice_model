"""Screen one continuous ambiguity readout at the archived Wang decision tick."""

from argparse import ArgumentParser
import json
from pathlib import Path
import time
import warnings

from tools import fit_goal38_k3_same_time_stochastic_readout as previous

import numpy as np
from scipy.optimize import OptimizeWarning, linprog


bound = previous.bound
OUT = bound.OUTPUT
ATOL = previous.ATOL
LP_TOL = 1.e-9
MIN_DOG_GAIN = 1.e-6
LEVELS = (.68, .74, .80, .86, .92)
GROUPS = [(level, label) for level in LEVELS for label in range(3)]
FOCAL = GROUPS.index((.92, 0))
ORIGINAL_LOCK = "cd49c33d50280c7e97db0743a599a79223c36afef0104a8d678ee530c766576a"
GLOBAL_RESULT = "2c97ea301f820c823a386c3af3b954ba16b29b5a3da51651324ac70d993a2993"
GLOBAL_REPAIR = "23e1f7e612e8a1edeb8875550dc0eb7fefd8c87d43eb602f07c3bd9142a87d59"
SCHEMA = "goal38_K3_same_time_ambiguity_registration_v1"
POLICY = dict(
    physical_clock=bound.RULE,
    mixture="For original resolved winner w, e_k is mean rolling count excess above 240 during the 501 original dwell samples, positive only for simultaneously eligible k. For strongest eligible rival r, A=2e_r/(e_w+e_r), with A=0 for no rival; Q=e/sum(e). P=(1-lambda*A)*delta_w+lambda*A*Q. Lambda in [0,1]. Original timeout is unchanged.",
    inputs="The observation formula takes only exact archived causal counts and original decision state. It receives no stimulus class, identity, noise, human outcome, or future activity.",
    physical_preflight="Describe A and maximal per-path transfer on unchanged physical paths; 68/74 and Cow92 are reporting strata only. Compare all condition coefficients without retaining any per-image alternative choice.",
    feasibility="Use only already published original ownTRAIN cell fractions. An optimistic LP with three freely chosen inner-validation coefficients in [0,1] must jointly satisfy overall MAE human-human margin, reference 68/74 macro MAE, and Cow92 dog share greater than the previous global fit by at least 1e-6. LP coefficients are discarded; infeasible terminates before target arrays or any fitting.",
    training="One shared scalar per archived inner fold, fit on that fold's source-group training rows by bounded convex conditional log score. Outside-eligible and timeout targets carry no conditional fitting information. Full target choices remain in validation. Use the exact old counts, weighting, folds and original margins.",
    acceptance="Strictly improve expected choice JSD and MAE against original, uniform eligible and global fitted. Pass both original human-human margins. Pooled bias no worse than original; 68/74 macro MAE no worse than original; Cow92 dog share approaches human and exceeds global fitted by at least 1e-6. Preserve two original timeouts and zero ties.",
    finite="Original physical path keyed common Gumbel-max, same population uniforms as both previous arms. This is an observation draw, with zero additional neural realizations.",
    scope="Same-cohort R0 ownTRAIN source_0. Only new observation scalar is cross-fitted; the existing connector already used this outer training set. No held data, confidence/timing calibration, simulation, or model promotion.",
)


def lock(output):
    cpu, wall = time.process_time(), time.perf_counter()
    inputs = dict(
        original_registration=previous.ref(OUT / "K3_same_time_stochastic_readout_registration_01.json", ORIGINAL_LOCK),
        global_result=previous.ref(OUT / "K3_same_time_stochastic_readout_01.json", GLOBAL_RESULT),
        global_repair=previous.ref(OUT / "K3_same_time_stochastic_readout_repair_execution_01.json", GLOBAL_REPAIR),
    )
    original, result, repair = [previous.read(previous.checked(ref)) for ref in inputs.values()]
    previous.need(result["registration"] == inputs["original_registration"] and repair["result"] == inputs["global_result"]
                  and original["source"] == bound.archive.bind(previous.__file__)
                  and original["train_signature"] == previous.SIGNATURE and original["outer_held_allowed"] is False
                  and result["outer_held_outcomes_read"] is False and result["original_images"] == 420
                  and result["status"] == "original_choice_guards_not_passed", "Require the exact negative prior branch")
    inputs.update(original["inputs"])
    for ref in inputs.values():
        previous.checked(ref)
    return bound.publish(output, dict(schema=SCHEMA, status="sealed_before_physical_or_target_arrays",
        source=bound.archive.bind(__file__), inputs=inputs, policy=POLICY, original_margins=original["original_margins"],
        recorded_at=bound.archive.utc_now(), task="3class", context="source_0", original_paths=420,
        target_arrays_read=False, outer_held_allowed=False, registration_process_seconds=time.process_time()-cpu,
        registration_wall_seconds=time.perf_counter()-wall))


def physical_mixture(choice, ready, score):
    active = choice >= 0
    original = np.eye(5)[np.where(active, choice, 4)]
    strength = np.where(ready, score - 1., 0.)  # Express excess in units of 240 counts.
    rows = np.flatnonzero(active)
    winner = strength[rows, choice[active]]
    rival = np.where(original[:, :3] == 0., strength, 0.).max(1)[active]
    previous.need(np.all(winner > rival) and np.all(rival >= 0.) and np.all(strength[ready] > 0.),
                  "Exact recorded leader must dominate during its decision dwell")
    a = np.zeros(len(choice))
    a[active] = 2.*rival/(winner+rival)
    q = strength[active]/strength[active].sum(1, keepdims=True)
    delta = np.zeros_like(original)
    delta[active, :3] = a[active, None] * (q - original[active, :3])
    full = original+delta
    previous.need(np.array_equal(a > 0., ready.sum(1) > 1) and np.all(a < 1.)
                  and np.all(full >= 0.) and np.array_equal(full[:, :3] > 0., ready)
                  and np.allclose(full.sum(1), 1., atol=ATOL, rtol=0.)
                  and np.array_equal(full[:, 3:], original[:, 3:]), "Invalid physical mixture support")
    return original, delta, a


def _summary(values):
    return dict(mean=float(np.mean(values)), quantiles_10_50_90=np.quantile(values, [.1, .5, .9]).tolist())


def physical_summary(labels, noise, ambiguity, delta):
    rows = {}
    for name, use in (("all", np.ones(len(labels), bool)), ("easy_68_74", noise <= .74),
                      ("cow92", (noise == .92) & (labels == 0))):
        rows[name] = dict(paths=int(use.sum()), ambiguity=_summary(ambiguity[use]),
                          winner_probability_transferred_at_lambda_one=_summary(delta[use, :3].clip(0.).sum(1)))
    return rows


def necessary_guard(original, delta, labels, noise, inner, prior, margins):
    offsets, weights, dog_weights, aggregates = [], [], [], []
    old = prior["expected_shares"]
    for index, (level, label) in enumerate(GROUPS):
        cell = (noise == level) & (labels == label)
        old_cell = old["original"]["cells"][index]
        previous.need(int(cell.sum()) == old_cell["images"] == 28 and old_cell["human_observations"] == 560
                      and (old_cell["noise"], old_cell["class_name"]) == (level, previous.CLASSES[label])
                      and np.allclose(original[cell].mean(0), old_cell["model_distribution"], rtol=0., atol=ATOL),
                      "Original ownTRAIN cell identities or hard baseline differ")
        by_fold = np.array([delta[cell & (inner == f)].sum(0)/28. for f in range(3)])
        offsets.append(original[cell, label].mean()-old_cell["human_distribution"][label])
        weights.append(by_fold[:, label])
        if index == FOCAL:
            dog_weights = by_fold[:, 1]
            focal_base = float(original[cell, 1].mean())
        aggregates.append(dict(class_name=previous.CLASSES[label], noise=level,
                               base_accuracy_error=float(offsets[-1]), accuracy_change_per_unit_lambda=by_fold[:, label].tolist()))
    base, coefficients = np.asarray(offsets), np.asarray(weights)
    easy = np.asarray([level <= .74 for level, _ in GROUPS], dtype=float)
    easy_limit = float(np.abs(base[easy.astype(bool)]).mean())
    previous.need(abs(np.abs(base).mean() - old["original"]["accuracy_mae"]) <= ATOL,
                  "Original MAE differs from sealed aggregates")
    global_dog = old["fitted_eligible"]["cells"][FOCAL]["model_distribution"][1]
    dog_floor = global_dog + MIN_DOG_GAIN
    n = len(GROUPS)
    constraints = np.vstack((np.c_[coefficients, -np.eye(n)], np.c_[-coefficients, -np.eye(n)],
                             np.r_[np.zeros(3), np.ones(n)], np.r_[np.zeros(3), easy],
                             np.r_[-dog_weights, np.zeros(n)]))
    limits = np.r_[-base, base, margins["accuracy"] * n, easy_limit * easy.sum(), focal_base - dog_floor]
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Unrecognized options detected", OptimizeWarning)
        solution = linprog(np.zeros(3+n), A_ub=constraints, b_ub=limits,
                           bounds=[(0., 1.)] * 3 + [(0., None)] * n, method="highs-ds",
                           options={"primal_feasibility_tolerance": LP_TOL, "dual_feasibility_tolerance": LP_TOL,
                                    "threads": 1})
    previous.need(solution.status in (0, 2) and bool(solution.success) == (solution.status == 0),
                  f"Unexpected feasibility solver status {solution.status}")
    if solution.success:
        previous.need(np.all(solution.x[:3] >= -LP_TOL) and np.all(solution.x[:3] <= 1.+LP_TOL)
                      and float(np.max(constraints @ solution.x-limits)) <= 4*LP_TOL, "LP witness infeasible")
    low = base + np.minimum(coefficients, 0.).sum(1)
    high = base + np.maximum(coefficients, 0.).sum(1)
    lower_errors = np.maximum(0., np.maximum(low, -high))
    max_dog = float(focal_base + np.maximum(dog_weights, 0.).sum())
    separate_impossible = max_dog < dog_floor - LP_TOL or float(lower_errors.mean()) > margins["accuracy"]+LP_TOL
    previous.need(not (solution.success and separate_impossible), "Inconsistent independent necessary bounds")
    return dict(joint_passed=bool(solution.success), status_code=int(solution.status), solver_message=solution.message,
                retained_LP_coefficients=False, optimistic_joint_conditions=["overall_accuracy_MAE", "68/74_macro_MAE", "cow92_dog_share"],
                overall_MAE_limit=margins["accuracy"], easy_MAE_limit=easy_limit,
                separate_optimistic_minimum_overall_MAE=float(lower_errors.mean()),
                separate_optimistic_minimum_easy_MAE=float(lower_errors[easy.astype(bool)].mean()),
                cow92_original_dog_share=focal_base, cow92_global_dog_share=global_dog,
                cow92_required_dog_share=dog_floor, cow92_optimistic_maximum_dog_share=max_dog,
                cow92_dog_change_per_unit_lambda=dog_weights.tolist(), independently_impossible=bool(separate_impossible),
                affine_condition_rows=aggregates)


def fit_lambda(base, delta, ready, target):
    resolved = ready.any(1)
    winner = base[resolved, :3].astype(bool)
    eligible = ready[resolved]
    counts = target[resolved]
    direct = counts[winner]
    moved = -delta[resolved, :3][winner]
    alternatives = eligible & ~winner
    alternative_counts = counts[alternatives]
    rival_mass = float(alternative_counts.sum())
    probability_slope = delta[resolved, :3][alternatives]
    previous.need(np.all(probability_slope > 0.) and np.all((moved >= 0.) & (moved < 1.)), "Invalid conditional mixture slope")
    def derivative(lam):
        return float(np.sum(direct*moved/(1.-lam*moved))) - rival_mass/lam
    if rival_mass == 0.:
        lam, location = 0., "lower_boundary"
    elif derivative(1.) <= 0.:
        lam, location = 1., "upper_boundary"
    else:
        low, high = 0., 1.
        for _ in range(70):
            middle = (low+high)/2.
            if derivative(middle) < 0.:
                low = middle
            else:
                high = middle
        lam, location = (low+high)/2., "interior"
    at_one = float(-np.dot(direct, np.log1p(-moved)) - np.dot(alternative_counts, np.log(probability_slope)))
    if lam == 0.:
        loss, grad = 0., float(np.dot(direct, moved))
    else:
        loss = float(-np.dot(direct, np.log1p(-lam*moved)) - np.dot(alternative_counts, np.log(lam*probability_slope)))
        grad = derivative(lam)
    previous.need(np.isfinite([loss, grad, at_one]).all() and loss <= at_one+ATOL
                  and (abs(grad) <= ATOL if location == "interior" else grad <= ATOL if lam else grad >= -ATOL),
                  "Single conditional optimum did not verify")
    return dict(lambda_value=lam, solution=location, train_conditional_loss=loss, full_blend_loss=at_one,
                gradient=grad, eligible_rival_target_mass=rival_mass, eligible_total_target_mass=float(counts[eligible].sum()),
                unavailable_resolved_target_mass=float(counts[~eligible].sum()), original_timeout_target_mass=float(target[~resolved].sum()),
                zero_lambda_has_infinite_conditional_loss=rival_mass > 0.)


def fit_and_compare(refs, old, margins, ids, labels, noise, inner, ready, original, delta, physical):
    with np.load(previous.checked(refs["targets"]), allow_pickle=False) as target:
        full, train, valid = (target[key] for key in ("full", "inner_train", "inner_valid"))
    previous.need(full.shape == (540, 3) and train.shape == valid.shape == (3, 540, 3)
                  and all(a.dtype == np.float64 and np.isfinite(a).all() and np.all(a >= 0.) for a in (full, train, valid))
                  and np.array_equal(np.flatnonzero(full.sum(1)), ids), "Invalid sealed ownTRAIN target arrays")
    weights = full[ids].sum(1)
    target = full[ids]/weights[:, None]
    previous.need(np.allclose(20*target, np.rint(20*target), rtol=0., atol=1.e-10) and abs(weights.sum()-1.) <= ATOL,
                  "Human image denominator or balancing changed")
    fits, model = [], original.copy()
    for fold in range(3):
        training = inner != fold
        previous.need(np.array_equal(np.flatnonzero(train[fold].sum(1)), ids[training])
                      and np.array_equal(np.flatnonzero(valid[fold].sum(1)), ids[~training]), "Original group membership changed")
        for counts, use in ((train[fold], training), (valid[fold], ~training)):
            scoped = counts[ids[use]]
            previous.need(np.allclose(scoped/scoped.sum(1, keepdims=True), target[use], atol=ATOL, rtol=0.),
                          "Original inner target fractions changed")
        fit = fit_lambda(original[training], delta[training], ready[training], train[fold, ids[training]])
        model[~training] += fit["lambda_value"]*delta[~training]
        fits.append(dict(fold=fold, training_paths=int(training.sum()), validation_paths=int((~training).sum()), **fit))
    common = previous.common_noise(ids, physical)
    logits = np.full_like(model[:, :3], -np.inf)
    np.log(model[:, :3], where=model[:, :3] > 0., out=logits)
    choices = np.where(ready.any(1), (logits + common).argmax(1), 4)
    finite = np.eye(5)[choices]
    previous.need(np.all(model >= 0.) and np.allclose(model.sum(1), 1., rtol=0., atol=ATOL)
                  and np.all(model[:, :3][~ready] == 0.) and np.array_equal(model[:, 3:], original[:, 3:])
                  and np.array_equal(finite[:, 3:], original[:, 3:]), "Candidate changed eligibility or timeout support")
    target = np.pad(target, ((0, 0), (0, 2)))
    expected, sampled = [previous.report_choice(arm, target, weights, labels, noise) for arm in (model, finite)]
    controls = old["expected_shares"]
    baseline = controls["original"]
    focal = expected["cells"][FOCAL]
    dog = focal["model_distribution"][1]
    human_dog = focal["human_distribution"][1]
    previous_dog = controls["fitted_eligible"]["cells"][FOCAL]["model_distribution"][1]
    guards = dict(
        strict_JSD_improvement=all(expected["choice_jsd"] < c["choice_jsd"]-ATOL for c in controls.values()),
        strict_MAE_improvement=all(expected["accuracy_mae"] < c["accuracy_mae"]-ATOL for c in controls.values()),
        JSD_in_margin=expected["choice_jsd"] <= margins["choice_jsd"]+ATOL,
        MAE_in_margin=expected["accuracy_mae"] <= margins["accuracy"]+ATOL,
        bias_no_worse=expected["max_response_bias"] <= baseline["max_response_bias"]+ATOL,
        easy_MAE_no_worse=float(np.mean([x["accuracy_mae"] for x in expected["cells"] if x["noise"] <= .74]))
        <= float(np.mean([x["accuracy_mae"] for x in baseline["cells"] if x["noise"] <= .74]))+ATOL,
        cow92_dog_improved=dog >= previous_dog+MIN_DOG_GAIN-ATOL and abs(dog-human_dog) < abs(previous_dog-human_dog)-ATOL,
        original_ties_timeouts_preserved=True)
    return dict(fits=fits, analytical_expected=expected, fixed_observation_draw=sampled, expected_guards=guards,
                fitted_metrics_valid=True, original_target_arrays_opened=True)


def evaluate(registration, digest, output):
    cpu, wall = time.process_time(), time.perf_counter()
    locked = bound.archive.bind(registration)
    plan = previous.read(registration)
    previous.need(locked["sha256"] == digest and plan["schema"] == SCHEMA and plan["policy"] == POLICY
                  and plan["source"] == bound.archive.bind(__file__) and plan["target_arrays_read"] is False
                  and plan["outer_held_allowed"] is False and not output.exists(), "Require the exact sealed branch")
    refs = plan["inputs"]
    for ref in refs.values():
        previous.checked(ref)
    archive = previous.read(previous.checked(refs["bound_registration"]))
    ids, labels, noise, inner, choice, ready, score, physical, files = previous.physical_paths(archive, refs)
    original, delta, a = physical_mixture(choice, ready, score)
    old = previous.read(previous.checked(refs["global_result"]))
    margins = plan["original_margins"]
    proof = necessary_guard(original, delta, labels, noise, inner, old, margins)
    measured = dict(fits=[], original_target_arrays_opened=False, fitted_metrics_valid=False)
    status = "closed_optimistic_necessary_guard_failed_no_fit"
    if proof["joint_passed"]:
        measured = fit_and_compare(refs, old, margins, ids, labels, noise, inner, ready, original, delta, physical)
        status = "original_choice_guards_passed_ownTRAIN_only" if all(measured["expected_guards"].values()) else "original_choice_guards_not_passed"
    return bound.publish(output, dict(schema="goal38_K3_same_time_ambiguity_ownTRAIN_v1", status=status, registration=locked,
        source=bound.archive.bind(__file__), original_ownTRAIN_paths=len(ids), original_observations_represented=8400,
        original_archive_files_rehashed=files, original_inner_validation_paths=np.bincount(inner).tolist(),
        original_ties=0, original_timeouts=2, original_decision_clock_unchanged=True, physical_preflight=physical_summary(labels, noise, a, delta),
        optimistic_necessary_guard=proof, comparator=refs["global_result"], **measured,
        raw_human_rows_read=False, held_outcomes_read=False, new_native_paths=0, new_neural_repetitions=0,
        confidence_or_time_fit=False, model_promoted=False, goal_complete=False, written_per_path_alternative_choices=False,
        process_seconds=time.process_time()-cpu, wall_seconds=time.perf_counter()-wall))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    stages.add_parser("register").add_argument("--output", required=True, type=Path)
    run = stages.add_parser("evaluate")
    run.add_argument("--registration", required=True, type=Path)
    run.add_argument("--sha256", required=True)
    run.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(lock(args.output) if args.stage == "register" else evaluate(args.registration, args.sha256, args.output)))
