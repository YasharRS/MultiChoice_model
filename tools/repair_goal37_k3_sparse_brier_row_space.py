"""Repair the K3 sparse Brier local solve with exact row-space Cholesky."""

from argparse import ArgumentParser
import json
from pathlib import Path
import shutil
import time

from tools import fit_goal37_k3_sparse_brier as base

import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve
from threadpoolctl import threadpool_limits

from bridge.linear_event_operator import causal_prefix_operator
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import state_lock, write_json
from tools.protected_kinetic_api import bind, read
from tools.vision_artifacts import RESERVE_BYTES


SCHEMA = "goal37_k3_sparse_brier_row_space_repair_plan_v1"
FAILED = base.WORK / "K3_sparse_brier_gn_01" / "comparison.json"
FAILED_SHA = "b3833061c2d6a21f6e890903f140da47bfaecdf76068400ab1608208717d53fd"
FAILED_REG_SHA = "02bf360ec626ba44a979a60f5eb537ea1e5567fb0389b3fd4b689b6c79df3bce"
AUTHORIZATION = base.ROOT / "research" / "EXECUTION_RETRY_AUTHORIZATION_20261102.json"
TANGENT = np.array([[1., -1., 0.], [1., 1., -2.]]) / np.sqrt([[2.], [6.]])
TANGENT_TOL = 1e-12
MAX_ROW_DIMENSION = 570


def sources():
    return [bind(__file__), *base.source_bindings()]


def failed_authority():
    ref = bind(FAILED)
    base.require(ref["sha256"] == FAILED_SHA, "Exact terminal CG failure receipt is required")
    failure = read(FAILED)
    registration = read(base.previous.checked(failure["registration"]))
    authorization = read(AUTHORIZATION)
    base.require(authorization["status"] == "authorized" and authorization["automatic_technical_retry_enabled"] is True,
                 "Existing authorization for cause-verified technical repair required")
    base.require(failure["status"] == "incomplete_or_invalid" and failure["valid_inner_scores"] == 0
                 and not failure["held_human_outcomes_read"] and failure["new_native_paths"] == 0
                 and failure["registration"]["sha256"] == FAILED_REG_SHA
                 and failure["source_bindings"] == registration["sources"] == base.source_bindings()
                 and registration["rule"] == base.rule() and len(failure["folds"]) == 3,
                 "Original fixed Brier attempt is not the registered terminal failure")
    for fold, row in enumerate(failure["folds"]):
        base.previous.checked(row["record"])
        base.previous.checked(row["terminal_weights"])
        first, = row["history"]
        base.require(row["fold"] == fold and row["status"] == "invalid_CG"
                     and first["iteration"] == 0 and first["cg_info"] == first["cg_iterations"] == base.CG_MAXITER
                     and first["cg_relative_residual"] > base.CG_RTOL and first["linearized_adjoint_error"] < 1e-12
                     and "backtracking" not in first and "score" not in row,
                     "Repair applies only to the demonstrated first-equation CG failure")
    return ref, failure, registration


def plan_fields(failure_ref, failure, old):
    return dict(
        source_bindings=sources(), failed_CG_result=failure_ref, failed_CG_registration=failure["registration"],
        prior_costs=failure_ref, retry_authorization=bind(AUTHORIZATION),
        fixed_scientific_and_watchdog_rule=old["rule"], protocol=old["protocol"], ownTRAIN_targets=old["ownTRAIN_targets"],
        original_visual_model=old["original_visual_model"], original_worker_plan=old["original_worker_plan"],
        exact_row_space_method="A is the weighted normalization-tangent Jacobian. For u=W-W0 and weighted residual r, "
                               "solve (A A.T + alpha I)y=A u-r, then direction=A.T y-u. "
                               "A and its normal equation are checked independently using the exact sparse time operator.",
        maximum_row_dimension=MAX_ROW_DIMENSION, tangent_basis=TANGENT.tolist(), tangent_tolerance=TANGENT_TOL,
        normal_equation_relative_residual_limit=base.CG_RTOL,
        attempts=3, scope="Original K3 source_0 ownTRAIN three inner folds",
        changed_behavior="Only the local SPD normal-equation solver. Original Brier, ridge, convergence, step "
                         "sequence, safeguards, initial W0, q95 and comparison scope retained.",
        raw_human_rows_opened=False, held_human_outcomes_read=False, new_native_paths=0, final_refits=0,
    )


def register(path, output):
    start = time.process_time()
    path, output = base.previous.work_path(path), base.previous.work_path(output)
    base.require(not path.exists() and not output.exists(), "Preserve both the original and repaired attempts")
    base.require(shutil.disk_usage(base.WORK).free >= RESERVE_BYTES+base.FORECAST, "Insufficient save reserve")
    data = dict(schema=SCHEMA, status="registered_before_row_space_repair", recorded_at=base.previous.now(),
                output=str(output), **plan_fields(*failed_authority()), synthetic_dense_fixture=synthetic_parity(),
                registration_process_seconds=time.process_time()-start)
    with state_lock(path):
        base.require(not path.exists(), "Preserve the first prospective repair registration")
        write_json(path, data)
    return bind(path)


def row_space_direction(op, scaled, logits, weights, prior, lengths, p, inv, residual, mass):
    """Solve the unchanged regularized normal equation in at most 2n rows."""
    n = len(p)
    active = logits > 0.
    base.require(p.shape == residual.shape == (n, 3) and n > 0 and 2*n <= MAX_ROW_DIMENSION
                 and np.isfinite(residual).all() and np.isfinite(inv).all() and np.isfinite(mass).all()
                 and np.all(inv >= 0.) and np.all(mass > 0.) and np.isclose(mass.sum(), 1., rtol=0., atol=TANGENT_TOL),
                 "Row-space reduction requires finite normalized, weighted K3 observations")
    tangent_error = float(np.max(np.abs(TANGENT@TANGENT.T-np.eye(2))))
    sum_error = float(np.max(np.abs(TANGENT.sum(axis=1))))
    residual_error = float(np.max(np.abs(residual[inv > 0.].sum(axis=1)), initial=0.))
    base.require(max(tangent_error, sum_error, residual_error) <= TANGENT_TOL and base.ALPHA > 0.,
                 "The active probability residual must belong to the orthonormal zero-sum tangent space")
    blocks = base.derivatives(scaled, active, lengths)
    # Each per-image 2×3 map is T (I - p 1.T)/total, times the square-root weight.
    coefficients = (TANGENT[None]-(p@TANGENT.T)[:, :, None])*(np.sqrt(mass)*inv)[:, None, None]
    residual2 = (residual@TANGENT.T)*np.sqrt(mass)[:, None]
    u = weights-prior
    du = np.column_stack([block @ u[:, k] for k, block in enumerate(blocks)])
    right = np.einsum("nak,nk->na", coefficients, du)-residual2
    system = np.zeros((n,2,n,2))
    for k, block in enumerate(blocks):
        s = coefficients[:, :, k]
        system += (block@block.T)[:, None, :, None]*s[:, :, None, None]*s[None, None, :, :]
    system = system.reshape(2*n,2*n)
    system.flat[::2*n+1] += base.ALPHA
    symmetry = float(np.max(np.abs(system-system.T)))
    base.require(np.isfinite(system).all() and np.isfinite(right).all() and symmetry <= TANGENT_TOL*max(1., np.max(np.abs(system))),
                 "Row-space SPD Gram or right-hand side is not finite and symmetric")
    dual = cho_solve(cho_factor(system, check_finite=True), right.ravel(), check_finite=True)
    row_residual = float(np.linalg.norm(system@dual-right.ravel())/max(np.linalg.norm(right), 1e-15))
    coeff = np.einsum("nak,na->nk", coefficients, dual.reshape(n,2))
    direction = np.column_stack([block.T @ coeff[:, k] for k, block in enumerate(blocks)])-u

    # Check the 10,800-D equation without the collapsed Jacobian or row-space Gram.
    dz = (op@direction).reshape(logits.shape)
    ds = np.einsum("ntk,t->nk", dz*active, lengths)
    jac_d = (ds-p*ds.sum(axis=1, keepdims=True))*inv[:, None]
    rhs = base.adjoint(op, active, lengths, base.coefficients(mass[:,None]*residual,p,inv))+base.ALPHA*u
    normal = base.adjoint(op, active, lengths, base.coefficients(mass[:,None]*jac_d,p,inv))+base.ALPHA*direction
    normal_residual = float(np.linalg.norm(normal+rhs)/max(np.linalg.norm(rhs),1e-15))
    slope = float(2.*np.sum(rhs*direction))
    base.require(np.isfinite(direction).all() and np.isfinite(dual).all() and np.isfinite(row_residual)
                 and np.isfinite(normal_residual) and np.isfinite(slope)
                 and row_residual <= base.CG_RTOL and normal_residual <= base.CG_RTOL and slope < 0.,
                 "Direct solve did not satisfy the original finite residual/descent requirement")
    proof = dict(row_dimension=2*n, tangent_orthogonality_error=tangent_error, tangent_zero_sum_error=sum_error,
                 positive_row_residual_sum_error=residual_error, row_gram_symmetry_error=symmetry,
                 row_equation_relative_residual=row_residual, original_normal_equation_relative_residual=normal_residual,
                 nonlinear_directional_derivative=slope)
    return direction, proof


def synthetic_parity():
    rng = np.random.default_rng(528)
    n, d = 7, 10
    data = rng.poisson(.35, size=(n*30, d)).astype(float)
    data[-30:] = 0.
    events = sparse.csr_matrix(data)
    w = rng.uniform(.05, .3, (d, 3))
    prior = w-rng.normal(0., .04, w.shape)
    lengths = np.linspace(.033, .034, 30)
    inverse = rng.uniform(.2, 1., d)
    op = causal_prefix_operator(events, inverse)
    targets = rng.dirichlet([1., 2., 3.], size=n)
    mass = np.arange(1., n+1.)
    mass /= mass.sum()
    z = (op@w).reshape(n, 30, 3)
    _, p, total, inv, residual = base.objective(z, w, prior, lengths, targets, mass, residuals=True)
    base.require(total[-1] == 0. and np.all(total[:-1] > 0.), "Synthetic zero/positive support changed")
    direction, proof = row_space_direction(op, events.multiply(inverse).tocsr(), z, w, prior, lengths, p, inv,
                                          residual, mass)
    columns = []
    for basis in np.eye(w.size):
        dz = (op@basis.reshape(w.shape)).reshape(z.shape)
        dm = np.einsum("ntk,t->nk", dz*(z > 0.), lengths)
        columns.append(((dm-p*dm.sum(1,keepdims=True))*inv[:,None]*np.sqrt(mass)[:,None]).ravel())
    dense_jacobian = np.asarray(columns).T
    hessian = dense_jacobian.T@dense_jacobian+base.ALPHA*np.eye(w.size)
    rhs = dense_jacobian.T@(residual*np.sqrt(mass)[:,None]).ravel()+base.ALPHA*(w-prior).ravel()
    exact = np.linalg.solve(hessian, -rhs)
    np.testing.assert_allclose(direction.ravel(), exact, atol=1e-11, rtol=1e-10)
    return dict(seed=528, zero_evidence_rows=1, nonzero_displacement=True,
                maximum_direction_difference=float(np.max(np.abs(direction.ravel()-exact))), **proof)


def fit(events, counts, prior, inverse, lengths, scale, gain, deadline, emit):
    op = causal_prefix_operator(events, inverse)
    scaled = events.multiply(inverse).tocsr()
    targets, mass = counts/counts.sum(1, keepdims=True), counts.sum(1)/counts.sum()
    weights = prior.copy()
    logits = (op @ weights).reshape(len(counts),30,3)
    metrics, p, totals, inv, residual = base.objective(logits, weights, prior, lengths, targets, mass, residuals=True)
    initial_metrics, initial_totals = metrics, totals
    history = []
    status = "iteration_limit"
    for iteration in range(base.MAX_GN_ITER+1):
        if time.monotonic() >= deadline:
            status = "deadline"
            break
        rhs = base.adjoint(op, logits > 0., lengths, base.coefficients(mass[:,None]*residual,p,inv))+base.ALPHA*(weights-prior)
        gradient_inf = float(2.*np.max(np.abs(rhs)))
        current = dict(iteration=iteration, metrics=metrics, nonlinear_gradient_inf=gradient_inf)
        history.append(current)
        emit(current)
        if gradient_inf <= base.GRADIENT_LIMIT:
            status = "converged" if iteration > 0 and metrics["loss"] < initial_metrics["loss"]-base.TOL else "no_improvement"
            break
        if iteration == base.MAX_GN_ITER:
            break
        try:
            direction, current["row_space"] = row_space_direction(op, scaled, logits, weights, prior, lengths, p, inv,
                                                                   residual, mass)
        except (np.linalg.LinAlgError, ValueError, FloatingPointError) as error:
            current.update(error_type=type(error).__name__, error=str(error))
            status = "invalid_row_space"
            break
        dz = (op @ direction).reshape(logits.shape)
        trials = []
        current["backtracking"] = trials
        for step in base.STEPS:
            if time.monotonic() >= deadline:
                status = "deadline"
                break
            next_w = weights+step*direction
            probe = base.objective(logits+step*dz, next_w, prior, lengths, targets, mass)
            if probe["loss"] >= metrics["loss"]-base.TOL:
                trials.append(dict(step=step, accepted=False, metrics=probe, exact_projection_replayed=False))
                continue
            next_z = (op @ next_w).reshape(logits.shape)
            next_value, next_p, next_total, next_inverse, next_residual = base.objective(
                next_z, next_w, prior, lengths, targets, mass, residuals=True)
            phys = base.physical_proposal(next_value, next_total, initial_totals, scale, gain)
            accepted = bool(phys["valid"] and next_value["loss"] < metrics["loss"]-base.TOL)
            trials.append(dict(step=step, accepted=accepted, metrics=next_value, physical=phys, exact_projection_replayed=True))
            if accepted:
                weights, logits, metrics, p, totals, inv, residual = (
                    next_w, next_z, next_value, next_p, next_total, next_inverse, next_residual)
                break
        else:
            status = "no_accepted_backtrack"
            break
        if status == "deadline":
            break
    return weights, dict(status=status, initial=initial_metrics, history=history, terminal=metrics)


def run_fold(output, fold, counts, times, prior, inverse, lengths, scale, gain, valid, registration, failed_first):
    cpu = time.process_time()
    folder = output/f"fold_{fold}"
    folder.mkdir()
    ids = np.flatnonzero(counts.sum(1) > 0.)
    events = times[(ids[:,None]*30+np.arange(30)).ravel()]
    row = dict(fold=fold, train_images=len(ids), validation_images=int(np.count_nonzero(valid.sum(1))),
               registration=registration, status="running", recorded_at=base.previous.now())
    write_json(folder/"intent.json", row)

    def emit(current):
        if current["iteration"] == 0:
            base.require(current["metrics"] == failed_first["metrics"]
                         and current["nonlinear_gradient_inf"] == failed_first["nonlinear_gradient_inf"],
                         "Starting Brier objective or gradient differs from the CG attempt")
            row["exact_initial_CG_objective_and_gradient_reproduced"] = True
        data = dict(context="source_0", fold=fold, iteration=current["iteration"],
                    loss=current["metrics"]["loss"], gradient_inf=current["nonlinear_gradient_inf"])
        write_json(folder/"progress.json", data)
        print(json.dumps(data), flush=True)

    try:
        weights, result = fit(events, counts[ids], prior, inverse, lengths, scale, gain, time.monotonic()+base.WATCHDOG, emit)
        row.update(result)
        model = folder/"weights.npz"
        base.previous.atomic_npz(model, weights=weights)
        row["terminal_weights"] = bind(model)
        if row["status"] == "converged":
            verify = base.original_train_check(events, weights, prior, inverse, lengths, counts[ids])
            row["original_CSR_terminal_check"] = verify
            if (verify["gradient_inf"] > base.GRADIENT_LIMIT or abs(verify["loss"]-result["terminal"]["loss"]) > 1e-10
                    or verify["loss"] >= result["initial"]["loss"]-base.TOL):
                row["status"] = "invalid_original_CSR_guard"
    except (np.linalg.LinAlgError, ValueError, FloatingPointError, TimeoutError) as error:
        row.update(status="invalid_preserved", error_type=type(error).__name__, error=str(error))
        weights = None
    row["fit_process_seconds"] = time.process_time()-cpu
    write_json(folder/"fit.json",row)
    return row, weights


def run(path, digest):
    started, wall = time.process_time(), time.monotonic()
    ref = bind(path)
    base.require(ref["sha256"] == digest, "Prospective row-space registration SHA256 differs")
    plan = read(path)
    failure_ref, failure, old = failed_authority()
    fields = plan_fields(failure_ref, failure, old)
    base.require(plan["schema"] == SCHEMA and plan["status"] == "registered_before_row_space_repair"
                 and all(plan[key] == value for key, value in fields.items())
                 and plan["synthetic_dense_fixture"]["maximum_direction_difference"] <= 1e-11,
                 "Registered repair or scope differs")
    _, authority = base.authority()
    output = base.previous.work_path(plan["output"])
    with state_lock(output), reserve(base.previous.WORK/"cpu_fit_slots",timeout=30), threadpool_limits(limits=1):
        base.require(not output.exists() and shutil.disk_usage(base.WORK).free >= RESERVE_BYTES+base.FORECAST,
                     "Preserve existing attempts and ensure the save reserve")
        output.mkdir()
        times, prior, inverse, lengths, train, valid, labels, noise, cache = base.previous.load_support(read(base.CE_REG))
        base.original_source_masks(authority, train, valid)
        scale = failure["frozen_visual_prior_clean_q95"]
        gain = float(authority["plan"]["features"]["native_gain"])
        base.require(scale > 0. and gain == failure["gain"], "Original independently streamed visual scale/gain differs")
        runs = [run_fold(output,i,counts,times,prior,inverse,lengths,scale,gain,valid[i],ref,failure["folds"][i]["history"][0])
                for i,counts in enumerate(train)]
        rows, heads = zip(*runs,strict=True)
        eligible = [i for i,row in enumerate(rows) if row["status"] == "converged"]
        if eligible:
            reports = base.clean_physical(cache,prior,[heads[i] for i in eligible],inverse,lengths,scale,gain)
            for i, clean in zip(eligible,reports,strict=True):
                try:
                    base.score_fold(rows[i],heads[i],prior,times,inverse,lengths,valid[i],labels,noise,scale,gain,clean)
                except (ValueError,FloatingPointError) as error:
                    rows[i].update(status="invalid_physical_guard",error_type=type(error).__name__,error=str(error))
        for i,row in enumerate(rows):
            record = output/f"fold_{i}"/"result.json"
            write_json(record,row)
            row["record"] = bind(record)
        scores = [row["score"] for row in rows if "score" in row]
        candidate = base.summarize(scores) if len(scores) == 3 else None
        control = authority["baseline"]["mean_inner"]
        passes = bool(candidate is not None and candidate["choice_jsd"] < control["choice_jsd"]-base.TOL
                      and candidate["accuracy_mae"] < control["accuracy_mae"]-base.TOL
                      and candidate["max_response_bias"] <= control["max_response_bias"]+base.TOL
                      and all(min(row["recall"]) > 0. and row["argmax_balanced_accuracy"] > 1./3. for row in scores))
        document = dict(
            schema="goal37_k3_sparse_brier_row_space_repair_result_v1",
            status="complete_CPU_diagnostic" if candidate is not None else "incomplete_or_invalid",
            registration=ref, source_bindings=sources(), prior_costs=failure_ref,
            task="3class", context="source_0", ownTRAIN_images=420, ownTRAIN_observations=8400, folds=rows,
            valid_inner_scores=len(scores), candidate=candidate, matched_existing_RFF256=control,
            producer_source0_gate_passed=passes, frozen_visual_prior_clean_q95=scale, gain=gain,
            raw_human_rows_opened=False, held_human_outcomes_read=False, final_refits=0, new_native_paths=0,
            native_qualified=False, human_fit_accepted=False, goal_complete=False,
            actual_process_seconds=time.process_time()-started, actual_wall_seconds=time.monotonic()-wall,
        )
        result = output/"comparison.json"
        write_json(result,document)
        return bind(result)


def main():
    parser = ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action",required=True)
    for name in ("register","run"):
        action = actions.add_parser(name)
        action.add_argument("--registration",type=Path,required=True)
        if name == "register":
            action.add_argument("--output",type=Path,required=True)
        else:
            action.add_argument("--registration-sha256",required=True)
    args = parser.parse_args()
    result = (register(args.registration,args.output) if args.action == "register"
              else run(args.registration,args.registration_sha256))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
