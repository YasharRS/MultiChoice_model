"""Safeguarded matrix-free K3 Brier fitting on the exact sparse no-RFF operator."""

from argparse import ArgumentParser
import json
from pathlib import Path
import shutil
import time

from tools import fit_goal37_k3_linear_event as previous

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, cg
from threadpoolctl import threadpool_limits

from behavioral.research.human_spike_bridge import choice_summary, diagnostic_probabilities, inner_assignment
from bridge.linear_event_operator import causal_prefix_operator
from bridge.representation_ablation import design
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import state_lock, write_json
from tools.protected_kinetic_api import bind, read, sha
from tools.run_conv3_rff_ablation import add_bias, summarize, visual_chunks
from tools.vision_artifacts import RESERVE_BYTES


WORK = previous.GOAL_WORK
ROOT = previous.ROOT
CE_SEAL = ROOT / "research" / "GOAL37_K3_LINEAR_EVENT_TERMINAL_20261111.json"
CE_REG = WORK / "K3_linear_event_registration_01.json"
CE_REG_SHA = "0d6086c85502e7f9c542748d7dc63f3c3d83c8f1e270272ffc95f64373902330"
CE_REVIEW_SHA = "6d4eaf1c42270ce8079ca92cf77b5f2963e64b9b65c4aec569e07f7db33b8d56"
SCHEMA = "goal37_k3_sparse_brier_gn_plan_v1"
ALPHA = previous.ALPHA
GRADIENT_LIMIT = 1e-4
CG_RTOL = 1e-7
CG_MAXITER = 100
MAX_GN_ITER = 20
WATCHDOG = 120.
STEPS = tuple(2.**-i for i in range(10))
TOL = 1e-12
FORECAST = 3 * 2**20
CHUNK = 12


def require(ok, message):
    if not ok:
        raise ValueError(message)


def source_bindings():
    return [bind(__file__), bind(previous.__file__), *[bind(ROOT / path) for path in previous.SOURCES]]


def authority():
    terminal = read(CE_SEAL)
    receipt = read(previous.checked(terminal["independent_review"]))
    registration = bind(CE_REG)
    fixture = read(previous.FIXTURE)
    old = previous.historical()
    require(terminal["schema"] == "goal37_k3_linear_event_terminal_seal_v1"
            and terminal["status"] == receipt["status"] == "verified_invalid_all_three_folds"
            and terminal["valid_inner_scores"] == receipt["valid_inner_scores"] == 0
            and terminal["held_human_outcomes_read"] is receipt["held_human_outcomes_read"] is False
            and terminal["independent_review"]["sha256"] == CE_REVIEW_SHA
            and receipt["registration"] == registration and registration["sha256"] == CE_REG_SHA
            and terminal["registered_gradient_limit"] == GRADIENT_LIMIT
            and all(x > GRADIENT_LIMIT for x in terminal["replayed_terminal_gradient_inf"])
            and fixture["status"] == "verified" and fixture["scope"] == "Original ownTRAIN only"
            and fixture["original_linear_model"] == old["prior_fit"]["models"],
            "The exact independently verified CE failures and no-RFF visual fixture are required")
    previous.checked(terminal["result"])
    require(read(CE_REG)["original_linear_model"] == old["prior_fit"]["models"],
            "The Brier screen must start from the same frozen no-RFF visual prior")
    return terminal, old


def rule():
    return dict(alpha=ALPHA, final_nonlinear_gradient_inf_max=GRADIENT_LIMIT, cg_rtol=CG_RTOL,
                cg_maxiter=CG_MAXITER, max_GN_steps=MAX_GN_ITER, watchdog_seconds_per_fold=WATCHDOG,
                fixed_backtracking=list(STEPS), objective_tolerance=TOL, dt_s=.0001)


def register(path, output):
    start = time.process_time()
    path, output = previous.work_path(path), previous.work_path(output)
    terminal, old = authority()
    require(not path.exists() and not output.exists(), "Keep the first registration and attempt")
    require(shutil.disk_usage(WORK).free >= RESERVE_BYTES + FORECAST, "Insufficient save reserve")
    value = dict(
        schema=SCHEMA, status="registered_before_sparse_brier_fit", recorded_at=previous.now(), output=str(output),
        sources=source_bindings(), rule=rule(), terminal_ce_seal=bind(CE_SEAL),
        ce_registration=bind(CE_REG), ce_review=terminal["independent_review"], prior_costs=bind(CE_SEAL),
        k4_motivation=bind(ROOT / "research" / "GOAL37_K4_CONSTRAINED_BRIER_REVIEW_20261111.json"),
        fixture=bind(previous.FIXTURE), protocol=bind(previous.PROTOCOL), original_visual_model=old["prior_fit"]["models"],
        original_worker_plan=old["plan_spec"], ownTRAIN_targets=old["context"]["targets"], scope="3class source_0 ownTRAIN",
        folds=3, expected_train_images=[270, 285, 285], expected_validation_images=[150, 135, 135],
        attempts=3, physical_scale="One positive clean visual TRAIN q95 from the frozen no-RFF visual prior, "
                                  "replayed with exact original CSR; fixed for all heads, images and noises.",
        fit="Same exact causal cumulative regional first-event design, no RFF. Replace normalized CE with Brier "
            "on duration-integrated ReLU evidence, plus original ridge to the fixed visual prior. Zero total "
            "is a zero-class-mass timeout. Run deterministic Gauss–Newton/CG, no other objective, head or α.",
        convergence="Finite CG success and replayed relative normal-equation residual, then first exact nonlinear "
                    "decreasing rate-safe/zero-safe step from the fixed sequence. Only a final nonlinear gradient "
                    "within the original 1e-4 guard plus exact streamed CSR parity may score.",
        diagnostic_gate="Original matched RFF256 ownTRAIN inner JSD, accuracy and max bias guard, with "
                        "positive all-class recall and above-chance balanced accuracy in each original fold.",
        raw_human_rows_opened=False, held_human_outcomes_read=False, new_native_paths=0, final_refits=0,
        registration_process_seconds=time.process_time()-start, forecast_bytes=FORECAST,
    )
    with state_lock(path):
        require(not path.exists(), "Preserve the first prospective registration")
        write_json(path, value)
    return bind(path)


def probabilities(logits, lengths):
    mass = np.einsum("ntk,t->nk", np.maximum(logits, 0.), lengths)
    total = mass.sum(axis=1)
    inverse = np.divide(1., total, out=np.zeros_like(total), where=total > 0.)
    return mass*inverse[:, None], total, inverse


def objective(logits, weights, prior, lengths, targets, mass, *, residuals=False):
    p, total, inverse = probabilities(logits, lengths)
    residual = p-targets
    penalty = ALPHA*float(np.sum((weights-prior)**2))
    brier = float(np.dot(mass, np.sum(residual**2, axis=1)+(total == 0.)))
    out = dict(loss=brier+penalty, brier=brier, regularizer=penalty,
               zero_integrated_paths=int(np.count_nonzero(total == 0.)), max_raw_evidence=float(max(0., logits.max())))
    return (out, p, total, inverse, residual) if residuals else out


def coefficients(q, p, inverse):
    return (q-np.sum(q*p, axis=1, keepdims=True))*inverse[:, None]


def adjoint(op, active, lengths, coeff):
    local = coeff[:, None, :]*active*lengths[None, :, None]
    return op.rmatmat(local.reshape(-1, local.shape[-1]))


def derivatives(scaled_events, active, lengths):
    """Collapse each active cumulative path to its exact first-event suffix sums."""
    n, bins, k = active.shape
    weights = active*lengths[None, :, None]
    suffix = np.cumsum(weights[:, ::-1, :], axis=1)[:, ::-1, :].transpose(2, 0, 1)
    columns = np.tile(np.arange(n*bins), k)
    indptr = np.arange(k*n+1)*bins
    exposure = sparse.csr_matrix((suffix.ravel(), columns, indptr), shape=(k*n,n*bins))
    exposure.eliminate_zeros()
    return (exposure @ scaled_events).toarray().reshape(k, n, -1)


def linearization(op, scaled, logits, weights, prior, lengths, p, inverse, residual, mass):
    active = logits > 0.
    rhs = adjoint(op, active, lengths, coefficients(mass[:, None]*residual, p, inverse)) + ALPHA*(weights-prior)
    blocks = derivatives(scaled, active, lengths)
    n, k = p.shape

    def jac(direction):
        d = np.column_stack([block @ direction[:, option] for option, block in enumerate(blocks)])
        return (d-p*d.sum(axis=1, keepdims=True))*inverse[:, None]

    def jac_t(q):
        q = coefficients(q, p, inverse)
        return np.column_stack([block.T @ q[:, option] for option, block in enumerate(blocks)])

    check = jac_t(mass[:, None]*residual)+ALPHA*(weights-prior)
    transpose_error = float(np.max(np.abs(rhs-check)))
    require(transpose_error <= 1e-10, "Compressed Jacobian differs from original first-event adjoint")
    dweights = mass[:, None]*inverse[:, None]**2*(1.-2.*p+np.sum(p*p, axis=1, keepdims=True))
    diagonal = np.column_stack([np.einsum("n,nf,nf->f", dweights[:, option], block, block)
                                for option, block in enumerate(blocks)]) + ALPHA
    require(n > 0 and k == weights.shape[1] and np.all(diagonal > 0.) and np.isfinite(diagonal).all(),
            "Invalid Gauss–Newton diagonal preconditioner")

    def gram(flat):
        direction = flat.reshape(weights.shape)
        return (jac_t(mass[:, None]*jac(direction))+ALPHA*direction).ravel()

    matrix = LinearOperator((weights.size, weights.size), matvec=gram, dtype=np.float64)
    preconditioner = LinearOperator(matrix.shape, matvec=lambda x: x/diagonal.ravel(), dtype=np.float64)
    return rhs, matrix, preconditioner, transpose_error


def physical_proposal(metrics, totals, initial, scale, gain):
    maximum_step = metrics["max_raw_evidence"]*40.*gain/scale*.0001
    new_zero = int(np.count_nonzero((initial > 0.) & (totals == 0.)))
    return dict(maximum_step_probability=maximum_step, added_zero_paths=new_zero,
                valid=bool(new_zero == 0 and 0. <= maximum_step <= 1.))


def matrix_free_fit(events, counts, prior, inverse, lengths, scale, gain, deadline, emit):
    op = causal_prefix_operator(events, inverse)
    scaled = events.multiply(inverse).tocsr()
    targets, mass = counts/counts.sum(1, keepdims=True), counts.sum(1)/counts.sum()
    weights = prior.copy()
    logits = (op @ weights).reshape(len(counts), 30, 3)
    metrics, p, totals, itotal, residual = objective(logits, weights, prior, lengths, targets, mass, residuals=True)
    initial_metrics, initial_totals = metrics, totals
    history = []
    status = "iteration_limit"
    for iteration in range(MAX_GN_ITER+1):
        if time.monotonic() >= deadline:
            status = "deadline"
            break
        rhs = adjoint(op, logits > 0., lengths, coefficients(mass[:, None]*residual, p, itotal))+ALPHA*(weights-prior)
        gradient_inf = float(2.*np.max(np.abs(rhs)))
        current = dict(iteration=iteration, metrics=metrics, nonlinear_gradient_inf=gradient_inf)
        history.append(current)
        emit(current)
        if gradient_inf <= GRADIENT_LIMIT:
            status = "converged" if iteration > 0 and metrics["loss"] < initial_metrics["loss"]-TOL else "no_improvement"
            break
        if iteration == MAX_GN_ITER:
            break
        rhs, matrix, preconditioner, adjoint_error = linearization(
            op, scaled, logits, weights, prior, lengths, p, itotal, residual, mass)
        cg_iterations = 0

        def callback(_):
            nonlocal cg_iterations
            cg_iterations += 1
            if time.monotonic() >= deadline:
                raise TimeoutError("CG watchdog reached")

        try:
            flat, info = cg(matrix, -rhs.ravel(), M=preconditioner, rtol=CG_RTOL, atol=0.,
                            maxiter=CG_MAXITER, callback=callback)
        except TimeoutError:
            current.update(cg_iterations=cg_iterations, cg_status="deadline")
            status = "deadline"
            break
        relative = float(np.linalg.norm(matrix @ flat + rhs.ravel())/np.linalg.norm(rhs))
        directional = float(rhs.ravel() @ flat)
        current.update(cg_iterations=cg_iterations, cg_info=int(info), cg_relative_residual=relative,
                       linearized_adjoint_error=adjoint_error, nonlinear_directional_derivative=2.*directional)
        if info != 0 or not np.isfinite(flat).all() or relative > CG_RTOL or directional >= 0.:
            status = "invalid_CG"
            break
        direction = flat.reshape(weights.shape)
        dz = (op @ direction).reshape(logits.shape)
        trials = []
        current["backtracking"] = trials
        for step in STEPS:
            if time.monotonic() >= deadline:
                status = "deadline"
                break
            next_w = weights+step*direction
            # Linearity permits a cheap probe, but acceptance uses a fresh exact projection.
            probe = objective(logits+step*dz, next_w, prior, lengths, targets, mass)
            if probe["loss"] >= metrics["loss"]-TOL:
                trials.append(dict(step=step, accepted=False, metrics=probe, exact_projection_replayed=False))
                continue
            next_z = (op @ next_w).reshape(logits.shape)
            next_value, next_p, next_total, next_inverse, next_residual = objective(
                next_z, next_w, prior, lengths, targets, mass, residuals=True)
            phys = physical_proposal(next_value, next_total, initial_totals, scale, gain)
            accepted = bool(phys["valid"] and next_value["loss"] < metrics["loss"]-TOL)
            trials.append(dict(step=step, accepted=accepted, metrics=next_value, physical=phys, exact_projection_replayed=True))
            if accepted:
                weights, logits, metrics, p, totals, itotal, residual = (
                    next_w, next_z, next_value, next_p, next_total, next_inverse, next_residual)
                break
        else:
            status = "no_accepted_backtrack"
            break
        if status == "deadline":
            break
    return weights, dict(status=status, initial=initial_metrics, history=history, terminal=metrics)


def original_logits(events, weights, inverse, fast=None):
    n = events.shape[0]//30
    blocks = []
    for start in range(0, n, CHUNK):
        length = min(CHUNK, n-start)
        x = design(events[start*30:(start+length)*30], np.arange(length), inverse, 0, 1.)
        blocks.append((x @ weights).reshape(length, 30, 3))
    output = np.concatenate(blocks)
    if fast is None:
        fast = (causal_prefix_operator(events, inverse) @ weights).reshape(n, 30, 3)
    difference = float(np.max(np.abs(output-fast)))
    require(np.allclose(output, fast, atol=1e-11, rtol=1e-11) and np.array_equal(output > 0., fast > 0.),
            "Sparse first-event projection differs from exact original CSR/ReLU support")
    return output, difference


def original_train_check(events, weights, prior, inverse, lengths, counts):
    q, mass = counts/counts.sum(1, keepdims=True), counts.sum(1)/counts.sum()
    z, error = original_logits(events, weights, inverse)
    stats, p, _, inv, residual = objective(z, weights, prior, lengths, q, mass, residuals=True)
    coeff = coefficients(mass[:, None]*residual, p, inv)
    gradient = ALPHA*(weights-prior)
    for start in range(0, len(counts), CHUNK):
        stop = min(start+CHUNK, len(counts))
        x = design(events[start*30:stop*30], np.arange(stop-start), inverse, 0, 1.)
        dz = coeff[start:stop, None, :]*(z[start:stop] > 0.)*lengths[None, :, None]
        gradient += x.T @ dz.reshape(-1, 3)
    return dict(stats, gradient_inf=float(2.*np.max(np.abs(gradient))), max_logit_error=error)


def original_source_masks(old, train, valid):
    protocol = read(previous.PROTOCOL)["tasks"]["3class"]["folds"]["source"][0]
    keep = set(protocol["train_ids"])
    selected = [row for row in old["plan"]["features"]["samples"] if row["source_id"] in keep]
    sample_rows = [dict(source_id=row["source_id"], true_label_vision=row["label"]) for row in selected]
    assigned = inner_assignment(sample_rows, "source", 3)
    for i in range(3):
        validation = np.asarray([assigned[row["source_id"]] == i for row in selected])
        require(np.array_equal(valid[i].sum(1) > 0., validation)
                and np.array_equal(train[i].sum(1) > 0., ~validation),
                "Original grouped ownTRAIN masks differ from the archived inner targets")


def clean_physical(cache, prior, heads, inverse, lengths, scale, gain):
    reports = [dict(clean_rows=0, zero_integrated_paths=0, added_zero_paths=0, maximum_step_probability=0.,
                    exact_projection_error=0.) for _ in heads]
    for events, rows in visual_chunks(cache, clean_only=True):
        base, _ = original_logits(events, prior, inverse)
        _, total, _ = probabilities(base, lengths)
        for record, weights in zip(reports, heads, strict=True):
            value, error = original_logits(events, weights, inverse)
            _, candidate_total, _ = probabilities(value, lengths)
            stats = physical_proposal({"max_raw_evidence": float(max(0., value.max()))},
                                      candidate_total, total, scale, gain)
            record["clean_rows"] += len(rows)
            record["zero_integrated_paths"] += int(np.count_nonzero(candidate_total == 0.))
            record["added_zero_paths"] += stats["added_zero_paths"]
            record["maximum_step_probability"] = max(record["maximum_step_probability"], stats["maximum_step_probability"])
            record["exact_projection_error"] = max(record["exact_projection_error"], error)
    for item in reports:
        require(item["clean_rows"] == 1122, "Original clean visual TRAIN support differs")
        item["valid"] = item["added_zero_paths"] == 0 and 0. <= item["maximum_step_probability"] <= 1.
    return reports


def score_fold(row, weights, prior, times, inverse, lengths, valid, labels, noise, scale, gain, clean):
    candidate, projection_error = original_logits(times, weights, inverse)
    baseline, _ = original_logits(times, prior, inverse)
    _, candidate_totals, _ = probabilities(candidate, lengths)
    _, baseline_totals, _ = probabilities(baseline, lengths)
    physical = physical_proposal({"max_raw_evidence": float(max(0., candidate.max()))},
                                 candidate_totals, baseline_totals, scale, gain)
    zero = (causal_prefix_operator(sparse.csr_matrix((30, 3600)), inverse) @ weights)
    valid_zero = np.count_nonzero(np.maximum(zero, 0.)) == 0
    row.update(clean_visual_physical=clean, ownTRAIN_physical=physical, exact_zero_input=bool(valid_zero),
               validation_sparse_original_logit_error=projection_error)
    if not clean["valid"] or not physical["valid"] or not valid_zero:
        row["status"] = "invalid_physical_guard"
        return
    row["score"] = add_bias(choice_summary(valid, diagnostic_probabilities(np.maximum(candidate, 0.), lengths), labels, noise))
    row["direct_visual_prior_score"] = add_bias(choice_summary(
        valid, diagnostic_probabilities(np.maximum(baseline, 0.), lengths), labels, noise))


def run(path, digest):
    started, wall = time.process_time(), time.monotonic()
    reg_ref = bind(path)
    require(reg_ref["sha256"] == digest, "Prospective Brier registration SHA256 differs")
    reg = read(path)
    terminal, old = authority()
    require(reg["schema"] == SCHEMA and reg["status"] == "registered_before_sparse_brier_fit"
            and reg["sources"] == source_bindings() and reg["rule"] == rule()
            and reg["terminal_ce_seal"] == reg["prior_costs"] == bind(CE_SEAL)
            and reg["ce_registration"] == bind(CE_REG) and reg["ce_review"] == terminal["independent_review"]
            and reg["original_visual_model"] == old["prior_fit"]["models"]
            and reg["original_worker_plan"] == old["plan_spec"] and reg["ownTRAIN_targets"] == old["context"]["targets"],
            "The registered source_0 Brier method or input scope differs")
    for key in ("fixture", "protocol", "k4_motivation"):
        previous.checked(reg[key])
    output = previous.work_path(reg["output"])
    with state_lock(output), reserve(previous.WORK / "cpu_fit_slots", timeout=30), threadpool_limits(limits=1):
        require(not output.exists() and shutil.disk_usage(WORK).free >= RESERVE_BYTES+FORECAST,
                "Preserve original output and ensure save reserve")
        output.mkdir()
        times, prior, inverse, lengths, train, valid, labels, noise, cache = previous.load_support(read(CE_REG))
        original_source_masks(old, train, valid)
        scale, = previous.clean_scales(cache, inverse, [prior])
        gain = float(old["plan"]["features"]["native_gain"])
        require(scale is not None and scale > 0. and gain > 0., "Exact original visual prior q95/gain must be positive")
        rows, heads = [], []
        for fold, counts in enumerate(train):
            cpu = time.process_time()
            folder = output / f"fold_{fold}"
            folder.mkdir()
            ids = np.flatnonzero(counts.sum(1) > 0.)
            events = times[(ids[:, None]*30+np.arange(30)).ravel()]
            row = dict(fold=fold, train_images=len(ids), validation_images=int(np.count_nonzero(valid[fold].sum(1))),
                       registration=reg_ref, status="running", recorded_at=previous.now())
            write_json(folder/"intent.json", row)

            def emit(progress):
                data = dict(context="source_0", fold=fold, iteration=progress["iteration"],
                            loss=progress["metrics"]["loss"], gradient_inf=progress["nonlinear_gradient_inf"])
                write_json(folder/"progress.json", data)
                print(json.dumps(data), flush=True)

            try:
                weights, report = matrix_free_fit(events, counts[ids], prior, inverse, lengths, scale, gain,
                                                  time.monotonic()+WATCHDOG, emit)
                row.update(report)
                model = folder/"weights.npz"
                previous.atomic_npz(model, weights=weights)
                row["terminal_weights"] = bind(model)
                if row["status"] == "converged":
                    verify = original_train_check(events, weights, prior, inverse, lengths, counts[ids])
                    row["original_CSR_terminal_check"] = verify
                    if (verify["gradient_inf"] > GRADIENT_LIMIT or abs(verify["loss"]-report["terminal"]["loss"]) > 1e-10
                            or verify["loss"] >= report["initial"]["loss"]-TOL):
                        row["status"] = "invalid_original_CSR_guard"
            except (np.linalg.LinAlgError, ValueError, FloatingPointError, TimeoutError) as error:
                row.update(status="invalid_preserved", error_type=type(error).__name__, error=str(error))
                weights = None
            row["fit_process_seconds"] = time.process_time()-cpu
            write_json(folder/"fit.json", row)
            rows.append(row)
            heads.append(weights)
        eligible = [i for i, row in enumerate(rows) if row["status"] == "converged"]
        if eligible:
            reports = clean_physical(cache, prior, [heads[i] for i in eligible], inverse, lengths, scale, gain)
            for i, clean in zip(eligible, reports, strict=True):
                try:
                    score_fold(rows[i], heads[i], prior, times, inverse, lengths, valid[i], labels, noise, scale, gain, clean)
                except (ValueError, FloatingPointError) as error:
                    rows[i].update(status="invalid_physical_guard", error_type=type(error).__name__, error=str(error))
        for i, row in enumerate(rows):
            path = output/f"fold_{i}"/"result.json"
            write_json(path, row)
            row["record"] = bind(path)
        valid_scores = [row["score"] for row in rows if "score" in row]
        candidate = summarize(valid_scores) if len(valid_scores) == 3 else None
        control = old["baseline"]["mean_inner"]
        passes = bool(candidate is not None and candidate["choice_jsd"] < control["choice_jsd"]-TOL
                      and candidate["accuracy_mae"] < control["accuracy_mae"]-TOL
                      and candidate["max_response_bias"] <= control["max_response_bias"]+TOL
                      and all(min(row["recall"]) > 0. and row["argmax_balanced_accuracy"] > 1./3. for row in valid_scores))
        document = dict(
            schema="goal37_k3_sparse_brier_gn_result_v1", status="complete_CPU_diagnostic" if candidate is not None else "incomplete_or_invalid",
            registration=reg_ref, source_bindings=source_bindings(), prior_costs=reg["prior_costs"],
            task="3class", context="source_0", ownTRAIN_images=420, ownTRAIN_observations=8400, folds=rows,
            valid_inner_scores=len(valid_scores), candidate=candidate, matched_existing_RFF256=control,
            producer_source0_gate_passed=passes, frozen_visual_prior_clean_q95=scale, gain=gain,
            raw_human_rows_opened=False, held_human_outcomes_read=False, final_refits=0, new_native_paths=0,
            native_qualified=False, human_fit_accepted=False, goal_complete=False,
            actual_process_seconds=time.process_time()-started, actual_wall_seconds=time.monotonic()-wall,
        )
        path = output/"comparison.json"
        write_json(path, document)
        return bind(path)


def main():
    cli = ArgumentParser(description=__doc__)
    actions = cli.add_subparsers(dest="action", required=True)
    for name in ("register", "run"):
        action = actions.add_parser(name)
        action.add_argument("--registration", type=Path, required=True)
        if name == "register":
            action.add_argument("--output", type=Path, required=True)
        else:
            action.add_argument("--registration-sha256", required=True)
    args = cli.parse_args()
    result = (register(args.registration, args.output) if args.action == "register"
              else run(args.registration, args.registration_sha256))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
