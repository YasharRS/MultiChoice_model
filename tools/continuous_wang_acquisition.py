"""Propose real Wang evaluations to reduce behavioral constraint violations."""

from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np

from tools.propose_final_wang_fit import (
    ACCOUNTS, CHOICE_GUARDS, EXPANDED, GUARD_TOLERANCE, INITIAL, SCHEMA, TASKS, bind,
    checked, circuit, coordinates, gaussian_process, measurement_circuit, proposal_pool,
    require, save,
)

ENDPOINTS = (("choice_jsd", "choice_jsd"), ("accuracy_mae", "accuracy"),
             ("DT_mean_mae_s", "DT"), ("C_mean_mae", "C"))


def measured_outputs(record):
    """Keep independently measured behavioral and response constraints separate."""
    arm = record["arms"].get("candidate") or record["arms"]["reference"]
    margins = np.array([record["margins"][margin] for _, margin in ENDPOINTS])
    errors = np.array([arm["metrics"][metric] for metric, _ in ENDPOINTS])
    require(np.isfinite(margins).all() and (margins > 0).all()
            and np.isfinite(errors).all(), "Behavioral fit needs all four fixed margin ratios")
    deltas = np.array([record["guard_deltas"][name] for name in CHOICE_GUARDS])
    no_image = float(record["arms"]["no_image"]["objective"]["J"])
    objective = float(record["J"])
    require(np.isfinite(objective) and np.isfinite(deltas).all() and np.isfinite(no_image) and no_image > 0,
            "Verified objective and choice safeguards required")
    return np.r_[-objective, errors / margins - 1, deltas - GUARD_TOLERANCE, objective / no_image - 1]


def nominal_probabilities(X, passed, pool):
    """Use control-only observations to learn where the spiking circuit responds."""
    if not len(passed) or len(set(passed)) < 2:
        # A single observed class carries no evidence of a boundary in parameter space.
        return np.full(len(pool), (sum(passed) + 1) / (len(passed) + 2))
    from sklearn.gaussian_process import GaussianProcessClassifier
    from sklearn.gaussian_process.kernels import RBF

    # A fixed length prior avoids claiming a well-resolved boundary from the small binary history.
    model = GaussianProcessClassifier(kernel=RBF(.25, length_scale_bounds="fixed"), optimizer=None)
    return model.fit(X, np.asarray(passed, dtype=int)).predict_proba(pool)[:, 1]


def expected_violation_gain(samples, observed_best):
    """Improve the worst normalized violation across the original acceptance constraints."""
    violation = np.maximum(samples[..., 1:], 0).max(axis=-1)
    gain = np.maximum(observed_best - violation, 0).mean(axis=0)
    if np.any(gain > 0):
        return gain
    # When no posterior draw beats the incumbent, favor smaller predicted shortfalls.
    return 1 / (1 + violation.mean(axis=0))


def acquisition(train_x, train_y, pool, pending, seed, diagnostics):
    import torch
    from botorch.acquisition.logei import qLogNoisyExpectedImprovement
    from botorch.acquisition.objective import GenericMCObjective
    from botorch.sampling.normal import SobolQMCNormalSampler

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    # Drop only constant constraints known to pass; all published checks remain in force.
    binding = ~((np.ptp(train_y[:, 1:], axis=0) <= GUARD_TOLERANCE)
                & (train_y[:, 1:].max(axis=0) <= 0))
    outputs = train_y[:, np.r_[True, binding]].copy()
    scales = np.ptp(outputs, axis=0)
    for i, index in enumerate(np.flatnonzero(binding), start=1):
        if 4 <= index < 4 + len(CHOICE_GUARDS):
            outputs[:, i] /= max(float(scales[i]), 1e-4)

    train, model = gaussian_process(train_x, outputs)
    sampler = SobolQMCNormalSampler(torch.Size([128]), seed=seed)
    feasible = np.all(outputs[:, 1:] <= 0, axis=1) if binding.any() else np.ones(len(outputs), dtype=bool)
    each = torch.as_tensor(pool[:, None, :], dtype=torch.double)
    if feasible.any():
        xp = torch.as_tensor(pending, dtype=torch.double) if len(pending) else None
        acq = qLogNoisyExpectedImprovement(
            model, X_baseline=train, X_pending=xp, objective=GenericMCObjective(lambda z, X=None: z[..., 0]),
            constraints=[lambda z, k=k: z[..., k] for k in range(1, outputs.shape[1])] or None,
            sampler=sampler, prune_baseline=False,
        )
        with torch.no_grad():
            values = torch.cat([acq(x) for x in each.split(128)]).cpu().numpy()
        return values, "joint_constrained_qLogNEI"

    best = np.maximum(outputs[:, 1:], 0).max(axis=1).min()
    with torch.no_grad():
        samples = torch.cat([sampler(model.posterior(x)).squeeze(-2) for x in each.split(128)], dim=1).cpu().numpy()
    diagnostics.append(f"Best observed normalized constraint violation: {best:.6g}")
    values = expected_violation_gain(samples, best)
    return np.log(np.maximum(values, np.finfo(float).tiny)), "expected_normalized_violation_improvement"


def propose(history_path, task, accounts, output, *, iteration, trust_half_width=None, nominal_anchor=None):
    """Use a verified snapshot of completed and pending work to issue exact R1 requests."""
    history = bind(history_path)
    document = checked(history)
    require(document["schema"] == SCHEMA and task in TASKS and type(iteration) is int and iteration >= 0
            and accounts and len(accounts) == len(set(accounts)) and set(accounts) <= set(ACCOUNTS),
            "Invalid continuous search request")
    objective = document["objective_registration"]
    checked(objective)
    state = document["tasks"][task]
    expansion = state.get("approved_expansion")
    if expansion:
        checked(expansion["evidence"])
        opened = expansion["parameters"]
        require(bool(opened) and set(opened) <= set(EXPANDED) - set(INITIAL),
                "Only evidenced registered Wang parameters can be added")
        bounds = {**INITIAL, **{key: EXPANDED[key] for key in opened}}
    else:
        bounds = INITIAL
    center = state["incumbent_parameters"]
    current = coordinates(center, center, bounds)
    require(current is not None, "The fixed reference is outside the search bounds")

    def point(parameters, axes=bounds):
        return coordinates(circuit(parameters).to_dict(), center, axes)

    model_center = point(center, EXPANDED)
    columns = [list(EXPANDED).index(axis) for axis in bounds]

    def embed(active):
        covariates = np.broadcast_to(model_center, (len(active), len(model_center))).copy()
        covariates[:, columns] = active
        return covariates

    nominal, measured, outcomes, receipts, in_slice = {}, [], [], [], []
    for observed in state.get("nominal_observations", []):
        x = point(observed["parameters"], EXPANDED)
        if x is not None:
            require(type(observed["passed"]) is bool, "Nominal results need a real boolean outcome")
            key = tuple(x)
            require(key not in nominal or nominal[key] is observed["passed"],
                    "Conflicting nominal evidence needs adjudication")
            nominal[key] = observed["passed"]
    for row in state["measurements"]:
        record = checked(row["score"])
        require(row["repeat_ids"] == [0] and record["task"] == task and record["repeats"] == 1
                and record["registration"] == objective and record["complete_coverage"] is True
                and record["actual_native_objective"] is True and measurement_circuit(record) == row["parameters"],
                "Only compatible independently scored R1 observations are accepted")
        x = point(row["parameters"], EXPANDED)
        if x is None:
            continue
        require(not any(np.array_equal(x, previous) for previous in measured), "Duplicate measured circuit")
        # Earlier behavioral archives did not all retain the registered nominal probe.
        # Treat those control outcomes as unknown while keeping their real costs.
        require(nominal.get(tuple(x), True), "Behavioral score contradicts the nominal control")
        measured.append(x)
        in_slice.append(point(row["parameters"]))
        outcomes.append(measured_outputs(record))
        receipts.append(row["score"])

    hosted_versions = {}
    for snapshot in state.get("hosted_snapshot_feedback", []):
        ref = snapshot["ref"]
        if ref not in hosted_versions or snapshot["version"] > hosted_versions[ref]["version"]:
            hosted_versions[ref] = snapshot
    hosted_reservations = []
    for snapshot in hosted_versions.values():
        proof = checked(snapshot["review"])
        require(proof["task"] == task and proof["local_objective_registration"] == objective
                and proof["kaggle_ref"] == snapshot["ref"] and proof["kaggle_version"] == snapshot["version"]
                and proof["pending"] == snapshot["pending_snapshot"], "Pending hosted evidence changed")
        waiting = proof["pending"]
        if waiting and waiting["repeat_ids"] == [0]:
            hosted_reservations.append(waiting["parameters"])
    pending_parameters = state.get("pending", [])
    pending = [x for p in pending_parameters if (x := point(p)) is not None]
    pending_full = [x for p in pending_parameters if (x := point(p, EXPANDED)) is not None]
    reserved = [x for p in (*state.get("reservations", []), *hosted_reservations) if (x := point(p)) is not None]
    nominal_slice = [x for row in state.get("nominal_observations", []) if (x := point(row["parameters"])) is not None]
    blocked = np.asarray([current, *(x for x in in_slice if x is not None), *pending, *reserved, *nominal_slice])
    seed = 20261116 + 1000 * int(task[0]) + iteration
    region = current
    anchor_proof = None
    if nominal_anchor is not None:
        anchor_rows = [row for row in state.get("nominal_observations", [])
                       if row["parameters"] == nominal_anchor and row["passed"] is True]
        region = point(nominal_anchor)
        require(len(anchor_rows) == 1 and region is not None and trust_half_width is not None
                and 0 < trust_half_width < 1, "A bounded local search requires a verified native-control pass")
        anchor_proof = anchor_rows[0]["receipt"]
        checked(anchor_proof)
    elif trust_half_width is not None and measured:
        violations = np.maximum(np.asarray(outcomes)[:, 1:], 0).max(axis=1)
        eligible = [i for i, x in enumerate(in_slice) if x is not None]
        if eligible:
            region = in_slice[min(eligible, key=lambda i: violations[i])]
    pool = proposal_pool(len(bounds), seed, region, blocked, False, trust_half_width)
    support = None
    if anchor_proof is not None:
        local_nominal = [(x, row["passed"]) for row in state["nominal_observations"]
                         if (x := point(row["parameters"])) is not None]
        known = np.asarray([x for x, _ in local_nominal])
        passed = np.asarray([result for _, result in local_nominal], dtype=bool)
        require(passed.any() and (~passed).any(), "A local feasibility comparison needs both control outcomes")
        distances = np.linalg.norm(pool[:, None, :] - known[None, :, :], axis=-1)
        near_pass = distances[:, passed].min(axis=1)
        near_failure = distances[:, ~passed].min(axis=1)
        keep = near_pass < near_failure
        support = dict(anchor=nominal_anchor, anchor_receipt=anchor_proof,
                       pool_size=len(pool), retained=len(pool[keep]), selected_distances=[])
        pool = pool[keep]
    diagnostics, requests, methods = [], [], []
    nominal_X, passes = np.asarray(list(nominal), dtype=float), list(nominal.values())
    for slot, account in enumerate(accounts, start=1):
        require(len(pool), "No distinct parameter points remain inside the current search region")
        full_pool = embed(pool)
        nominal_p = nominal_probabilities(nominal_X, passes, full_pool)
        if len(measured) >= 4 and np.linalg.matrix_rank(np.asarray(measured) - np.mean(measured, axis=0)) >= 3:
            try:
                values, method = acquisition(np.asarray(measured), np.asarray(outcomes), full_pool, pending_full,
                                             seed, diagnostics)
                require(np.isfinite(values).all(), "The acquisition did not yield finite predictions")
            except (ArithmeticError, RuntimeError, ValueError) as exc:
                diagnostics.append(f"Acquisition fallback: {type(exc).__name__}")
                values, method = np.zeros(len(pool)), "nominal_weighted_sobol_maximin"
        else:
            values, method = np.zeros(len(pool)), "nominal_weighted_sobol_maximin"
        # Greedy batches discourage redundant concurrent work in the restoration phase.
        if method == "nominal_weighted_sobol_maximin":
            distance = np.min(np.linalg.norm(pool[:, None, :] - blocked[None, :, :], axis=-1), axis=1)
            values += np.log(distance)
        elif pending and method != "joint_constrained_qLogNEI":
            distance = np.min(np.linalg.norm(pool[:, None, :] - np.asarray(pending)[None, :, :], axis=-1), axis=1)
            values += np.log(-np.expm1(-.5 * (distance / .15) ** 2))
        selected = pool[int(np.argmax(values + np.log(np.clip(nominal_p, 1e-12, 1))))]
        if support is not None:
            d = np.linalg.norm(known - selected, axis=1)
            support["selected_distances"].append(dict(anchor=float(np.linalg.norm(region - selected)),
                nearest_pass=float(d[passed].min()), nearest_failure=float(d[~passed].min())))
        update = {key: float(low + x * (high - low)) for (key, (low, high)), x in zip(bounds.items(), selected)}
        parameters = replace(circuit(center), **update).to_dict()
        digest = hashlib.sha256(json.dumps(parameters, sort_keys=True).encode()).hexdigest()[:12]
        requests.append(dict(request_id=f"wang-fit-{task[0]}c-i{iteration}-{slot}-{digest}", account=account,
                             profile=ACCOUNTS[account], task=task, parameters=parameters, repeat_ids=[0],
                             search_stage="expanded" if expansion else "initial"))
        methods.append(method)
        pending.append(selected)
        pending_full.append(embed([selected])[0])
        blocked = np.vstack((blocked, selected))
        pool = pool[np.linalg.norm(pool - selected, axis=1) >= .07]

    return save(Path(output), dict(schema="final_wang_native_requests_v1", requests=requests, provenance=dict(
        inputs=history, source=bind(__file__), objective=objective, task=task, iteration=iteration,
        method=methods[0], slot_methods=methods, training_measurements=receipts, diagnostics=diagnostics,
        seeded_nominal_passes=sum(passes), seeded_nominal_failures=len(passes) - sum(passes),
        actual_pending_count=len(pending_parameters), hosted_snapshot_R1_reservations=len(hosted_reservations),
        bounds=bounds, trust_half_width=trust_half_width,
        nominal_local_support=support,
        fitted_surrogate_covariates=list(EXPANDED),
        pending_not_measurements=True)))
