"""Bound what a common gain mixture can achieve on archived paired K3 R3 choices."""

from argparse import ArgumentParser
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from scipy.optimize import linprog

from behavioral.pilot.observation import make_native
from behavioral.research.pooled_observation import make_target
from behavioral.research.population_gain_fit import checked, metrics, objective
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import write_json
from tools.log_gain_confirmation_choices import ROOT, inputs
from tools.log_gain_native_api import bind, read, sha


ARMS = ("reference", "low", "constant_mean", "high")
SCOPES = ("full_420", "complement_270")
K = 3
TOLERANCE = 1e-12
CERTIFICATE_ALLOWANCE = 1e-9
MAX_CUTS = 24


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(spec):
    path = Path(spec["path"]).resolve(strict=True)
    require(bind(path) == spec, f"Changed registered artifact: {path.name}")
    return path


def read_plan(path, digest):
    require(sha(path) == digest, "Prospective plan digest differs")
    plan = read(path)
    require(plan["schema"] == "goal37_k3_archived_gain_hull_v1"
            and plan["source"] == bind(__file__)
            and plan["arms"] == list(ARMS) and plan["scopes"] == list(SCOPES),
            "Exact gain-hull registration required")
    for key in ("goal", "prior_costs", "historical_result", "historical_review", "union"):
        verify(plan[key])
    return plan


def load_design(plan):
    reg, design, protocol, fold, train, rows, complement = inputs(verify(plan["union"]))
    historical = read(verify(plan["historical_review"]))
    require(historical["status"] == "verified" and historical["native_union"] == plan["union"]
            and historical["original_TRAIN_rows_recounted"] == len(train) == 8400
            and not historical["held_human_outcomes_read"],
            "Original independently reviewed K3 ownTRAIN comparison required")
    require(reg["nonworse_tolerance"] == TOLERANCE and reg["required_choice_loss_improvement"] == .05
            and reg["scopes"] == list(SCOPES) and reg["source0_TRAIN_only"],
            "Original guards, gain threshold and scope must remain fixed")
    groups = (set(fold["train_ids"]), complement)
    margins = fold["human_human_margins"]
    matrices = []
    for name, sources, expected in zip(SCOPES, groups, (420, 270), strict=True):
        humans = [row for row in train if row["source_id"] in sources]
        target = checked(make_target(humans, K, norms=fold["norms"]).matrix, K)
        counts = [list(row for row in rows[arm] if row["source_id"] in sources) for arm in ARMS]
        require(len(humans) == expected * 20 and all(len(arm) == expected * 3 for arm in counts),
                "Matched original participants and three actual paired paths per arm required")
        bank = np.stack([checked(make_native(arm, K).matrix, K) for arm in counts])
        matrices.append((target, bank))
    return matrices, margins, bind(reg["protocol"]["path"])


def js_tangent(human, bank, weights):
    """Finite support plane in simplex coordinates, including structural zeros."""
    interior = .999999 * weights + .000001 / len(bank)
    q = np.einsum("a,aij->ij", interior, bank)
    partial = np.zeros_like(q)
    present = q > 0
    partial[present] = .5 * np.log2(2 * q[present] / (q[present] + human[present])) / len(human)
    slope = np.einsum("ij,aij->a", partial, bank)
    intercept = metrics(human, q, K)["choice_jsd"] - float(slope @ interior)
    return slope, intercept


def score_weights(matrices, margins, weights):
    scores = {}
    for name, (target, bank) in zip(SCOPES, matrices, strict=True):
        candidate = np.einsum("a,aij->ij", weights, bank)
        reference = metrics(target, bank[0], K)
        raw = metrics(target, candidate, K)
        ratio = objective(target, candidate, K, margins) / objective(target, bank[0], K, margins)
        scores[name] = dict(metrics=raw, reference_metrics=reference, loss_ratio=ratio,
                            all_five_guards=all(raw[key] <= reference[key] + TOLERANCE for key in reference))
    return scores


def solve(matrices, margins):
    """Relax the convex JSD constraints and certify a lower bound with LP duals."""
    arms = len(ARMS)
    groups = 5 * K
    block = groups + 1
    size = arms + len(SCOPES) * block + 1
    labels = np.tile(np.arange(K), 5)
    ids = np.arange(groups)
    objective_vector = np.zeros(size)
    objective_vector[-1] = 1.
    simplex = np.zeros(size)
    simplex[:arms] = 1.
    inequalities, bounds = [], []

    def constraint(limit, arm_values=None, coefficients=()):
        row = np.zeros(size)
        if arm_values is not None:
            row[:arms] = arm_values
        for index, coefficient in coefficients:
            row[index] = coefficient
        inequalities.append(row)
        bounds.append(limit)

    for scope, (target, bank) in enumerate(matrices):
        start = arms + scope * block
        js_index = start + groups
        original = metrics(target, bank[0], K)
        for group in ids:
            p = bank[:, group, labels[group]]
            h = target[group, labels[group]]
            for sign in (-1, 1):
                constraint(sign * h, sign * p, ((start + group, -1.),))
        errors = [(i, 1. / groups) for i in range(start, js_index)]
        constraint(original["accuracy_mae"] + TOLERANCE, coefficients=errors)
        constraint(original["choice_jsd"] + TOLERANCE, coefficients=((js_index, 1.),))
        for category in range(K):
            model = bank[:, :, category].mean(1)
            human = target[:, category].mean()
            for sign in (-1, 1):
                constraint(original["max_response_bias"] + TOLERANCE + sign * human, sign * model)
        for category, key in ((K, "tie_fraction"), (K + 1, "timeout_fraction")):
            constraint(original[key] + TOLERANCE, bank[:, :, category].mean(1))
        constraint(0., coefficients=(
            [(i, .5 * value / margins["accuracy"]) for i, value in errors]
            + [(js_index, .5 / margins["choice_jsd"]),
               (-1, -objective(target, bank[0], K, margins))]))

    def add_planes(weights):
        for scope, (target, bank) in enumerate(matrices):
            slope, intercept = js_tangent(target, bank, weights)
            constraint(-intercept, slope, ((arms + scope * block + groups, -1.),))

    add_planes(np.full(arms, 1. / arms))
    incumbent = np.eye(arms)[0]
    add_planes(incumbent)
    best = score_weights(matrices, margins, incumbent)
    upper = 1.
    trace = []
    for iteration in range(MAX_CUTS):
        a, b = np.asarray(inequalities), np.asarray(bounds)
        fit = linprog(objective_vector, A_ub=a, b_ub=b, A_eq=simplex[None], b_eq=[1.],
                      bounds=(0., 1.), method="highs-ds", options={"time_limit": 5.})
        require(fit.success, f"Gain-hull LP failed: {fit.message}")
        require(np.max(a @ fit.x - b) <= 1e-7 and abs(simplex @ fit.x - 1.) <= 1e-7,
                "Relaxed primal violated solver accuracy")
        y = np.minimum(fit.ineqlin.marginals, 0.)
        nu = float(fit.eqlin.marginals[0])
        residual = objective_vector - a.T @ y - simplex * nu
        lower = float(b @ y + nu + np.minimum(residual, 0.).sum() - CERTIFICATE_ALLOWANCE)
        require(np.isfinite(lower) and lower <= min(fit.fun, upper) + 1e-7,
                "Inconsistent relaxed dual bound")
        w = np.maximum(fit.x[:arms], 0.)
        w /= w.sum()
        exact = score_weights(matrices, margins, w)
        feasible = all(s["all_five_guards"] for s in exact.values())
        value = max(s["loss_ratio"] for s in exact.values())
        if feasible and value < upper:
            incumbent, upper, best = w, value, exact
        trace.append(dict(iteration=iteration, relaxed_ratio=float(fit.fun), lower_ratio=lower,
                          evaluated_weights=w.tolist(), exact_ratio=value, exact_guards_passed=feasible))
        if lower > .95 + TOLERANCE or upper <= .95 or upper - lower < 1e-8:
            break
        add_planes(w)
    return dict(best_feasible_weights=dict(zip(ARMS, incumbent.tolist(), strict=True)),
                best_feasible_ratio=upper, best_feasible_scores=best, certified_lower_ratio=lower,
                excludes_original_gain_threshold=bool(lower > .95 + TOLERANCE),
                observed_feasible_marginal_at_threshold=bool(upper <= .95),
                trace=trace,
                last_LP_certificate=dict(A=a.tolist(), b=b.tolist(), equality=simplex.tolist(),
                                         objective=objective_vector.tolist(), inequality_dual=y.tolist(),
                                         equality_dual=nu, variable_bounds=[0., 1.],
                                         numerical_allowance=CERTIFICATE_ALLOWANCE))


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--plan", required=True, type=Path)
    cli.add_argument("--sha256", required=True)
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    plan = read_plan(args.plan, args.sha256)
    output = args.output.resolve()
    require(output.is_relative_to(ROOT.parent / "work") and output.parent.is_dir()
            and not output.exists(), "Require a fresh report in work")
    with reserve(ROOT.parent / "work/cpu_fit_slots", timeout=30):
        cpu, wall = time.process_time(), time.monotonic()
        matrices, margins, protocol = load_design(plan)
        summary = solve(matrices, margins)
        report = dict(schema="goal37_k3_archived_gain_hull_result_v1",
                      recorded_at=datetime.now(timezone.utc).isoformat(), plan=bind(args.plan),
                      protocol=protocol, arms=list(ARMS), scopes=list(SCOPES),
                      target_and_native_marginals={name: dict(human=h.tolist(), components=p.tolist())
                                                   for name, (h, p) in zip(SCOPES, matrices, strict=True)},
                      **summary, actual_process_seconds=time.process_time() - cpu,
                      wall_seconds=time.monotonic() - wall,
                      scope="Archived K3 source_0 TRAIN choice marginals with three actual paths per stimulus/component. "
                            "One class-, image- and noise-shared gain mixture for both scopes. "
                            "Historical full and complement supports are both evaluated after fixing the hull. "
                            "Finite draw performance, novel gains, other heads and other endpoints are outside the bound.",
                      outer_held_outcomes_scored=False, new_native_paths=0,
                      human_fit_accepted=False, goal_complete=False)
        write_json(output, report)
    print(json.dumps({key: report[key] for key in ("certified_lower_ratio", "best_feasible_ratio",
                                                  "excludes_original_gain_threshold")}))


if __name__ == "__main__":
    main()
