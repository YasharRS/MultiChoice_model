"""Continue the original K3 no-RFF CE pilot with sparse first-event products."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys
import time

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import scipy
from scipy import sparse
from scipy.optimize import _lbfgsb, _lbfgsb_py

from behavioral.research.human_spike_bridge import choice_summary, diagnostic_probabilities
from bridge.cumulative_kernel import PREFIXES
from bridge.linear_event_operator import causal_prefix_operator
from bridge.representation_ablation import design, fractional_loss_gradient, ridge
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import state_lock, write_json
from tools.protected_kinetic_api import bind, read, sha
from tools.run_conv3_rff_ablation import add_bias, summarize, visual_chunks


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent / "work"
GOAL_WORK = WORK / "pooled_human_fit_20261111_v37"
OLD_RUN = WORK / "conv3_rff_ablation_20261106_02"
OLD_REG = ROOT / "research/CONV3_RFF_ABLATION_20261106_repair02.json"
OLD_SEAL = ROOT / "research/CONV3_RFF_ABLATION_RESULT_20261106.json"
PROTOCOL = WORK / "pooled_human_fit_20261101/protocol_01.json"
PROTOCOL_SHA256 = "a66fc488cf004c2e5ac901cb6a610832ca799befbf8ab0bbff03d07472541518"
SOURCE_TRAIN = "c7a195f91c4bb112ed11280be60c8cbda40eaffb62c1cc2a8e6d403e74f8477d"
DRIVER = ROOT / "tools/linear_lbfgsb_checkpoint.py"
FIXTURE = GOAL_WORK / "K3_linear_event_original_TRAIN_fixture_01.json"
ALPHA = .001
SECONDS = 120.
VERIFY_CHUNK = 12
SAVE_BYTES = (512 + 16) * 2**20
RULE = dict(alpha=ALPHA, bins=30, lengths="original 30 physical bin lengths",
            warm_prefixes=list(PREFIXES), warm_ridge_normal_residual_max=1e-8,
            loss_epsilon=1e-9, ce_watchdog_seconds=SECONDS, ce_ftol=1e-14,
            ce_gtol=1e-7, ce_maxiter=2000, ce_maxls=50,
            ce_maxcor=10, ce_maxfun=15000, ce_gradient_inf_max=1e-4,
            ce_initial_loss_tolerance=1e-12)
SCHEMA = "goal37_K3_exact_noRFF_sparse_continuation_registration_v1"
SOURCES = ("bridge/linear_event_operator.py", "bridge/representation_ablation.py",
           "bridge/cumulative_kernel.py", "tools/run_conv3_rff_ablation.py",
           "behavioral/research/human_spike_bridge.py")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def now():
    return datetime.now(timezone.utc).isoformat()


def checked(ref):
    path = Path(ref["path"]).resolve(strict=True)
    require(bind(path) == ref, "Immutable input changed: " + path.name)
    return path


def work_path(path):
    path = Path(path).resolve()
    require(path.is_relative_to(GOAL_WORK.resolve()) and path.parent.is_dir(),
            "Use an exact Goal37 work destination")
    return path


def runtime():
    return dict(python=sys.version, scipy=scipy.__version__, numpy=np.__version__,
                executable=bind(sys.executable), scipy_driver=bind(_lbfgsb_py.__file__),
                scipy_binary=bind(_lbfgsb.__file__))


def historical():
    old = read(OLD_RUN / "3class/result.json")
    prior_fit, = [row for row in old["candidates"] if row["name"] == "linear_3600"]
    baseline, = [row for row in old["candidates"] if row["name"] == "rff_256"]
    require(old["status"] == "CPU_pilot_complete" and not old["held_outcomes_read"]
            and prior_fit["visual_fit"]["status"] == "converged"
            and prior_fit["status"] == "invalid_or_incomplete"
            and all(cell["fit"]["status"] == "deadline" and cell["fit"]["warm"]["status"] == "converged"
                    and "score" not in cell for cell in prior_fit["inner"])
            and baseline["status"] == "valid_CPU_diagnostic",
            "The original technical deadlines and valid RFF control must remain preserved")
    reg = read(OLD_REG)
    require(reg["fixed_human_alpha"] == ALPHA and reg["per_attempt_watchdog_seconds"] == SECONDS,
            "Original regularizer or watchdog differs")
    for ref in reg["source"].values():
        checked(ref)
    review = read(checked(read(OLD_SEAL)["pilot_reviews"]["3class"]))
    require(review["status"] == "verified_CPU_diagnostic_only" and not review["held_outcomes_read"],
            "Original independently reviewed prior is required")
    plan_spec = reg["tasks"]["3class"]["plan"]
    plan = read(checked(plan_spec))
    context, = [row for row in plan["contexts"] if row["name"] == "source_0"]
    require(context["train_signature"] == SOURCE_TRAIN and sha(PROTOCOL) == PROTOCOL_SHA256,
            "Exact original source_0 partition required")
    return dict(old=old, prior_fit=prior_fit, baseline=baseline, plan=plan, plan_spec=plan_spec, context=context)


def register(output, run_output):
    output, run_output = work_path(output), work_path(run_output)
    require(not output.exists() and not run_output.exists(), "Keep the original attempt and registration")
    old = historical()
    fixture = read(FIXTURE)
    require(fixture["status"] == "verified" and fixture["scope"] == "Original ownTRAIN only"
            and fixture["operator"] == bind(ROOT / "bridge/linear_event_operator.py")
            and fixture["original_linear_model"] == old["prior_fit"]["models"],
            "Actual original TRAIN fixture parity required")
    source_bindings = [bind(__file__), bind(DRIVER), *[bind(ROOT / path) for path in SOURCES]]
    value = dict(schema=SCHEMA, status="registered_before_optimizer", recorded_at=now(),
                 rule=RULE, runtime=runtime(), source_bindings=source_bindings, run_output=str(run_output),
                 original_registration=bind(OLD_REG), original_review=bind(OLD_SEAL),
                 original_K3_run=bind(OLD_RUN / "3class/result.json"),
                 original_K3_independent_review=read(OLD_SEAL)["pilot_reviews"]["3class"],
                 original_linear_model=old["prior_fit"]["models"],
                 original_visual_heads=bind(OLD_RUN / "3class/visual_heads.npz"),
                 original_prior_fit=old["prior_fit"]["visual_fit"], actual_TRAIN_fixture=bind(FIXTURE),
                 prior_costs=bind(OLD_SEAL), protocol=bind(PROTOCOL), source_0_train_signature=SOURCE_TRAIN,
                 worker_plan=old["plan_spec"], first_event_cache=old["plan"]["features"]["spike_cache_proof"],
                 ownTRAIN_targets=old["context"]["targets"], scopes="Original three source_0 inner folds only",
                 held_outcomes_allowed=False, native_runs=0,
                 active_CPU_workers=1, BLAS_threads=1,
                 evidence_link="ReLU of cumulative regional first-event linear scores, unchanged",
                 replacement="Use sparse first events and causal prefix products, with the original cumulative CSR as verifier")
    with state_lock(output):
        require(not output.exists() and not run_output.exists(), "Existing immutable run")
        write_json(output, value)
    return value


def load_support(reg):
    old = historical()
    plan = old["plan"]
    require(old["plan_spec"] == reg["worker_plan"] and old["context"]["targets"] == reg["ownTRAIN_targets"]
            and plan["features"]["spike_cache_proof"] == reg["first_event_cache"],
            "Registration inputs no longer match the original scope")
    with np.load(checked(reg["original_linear_model"]), allow_pickle=False) as archive:
        require(set(archive.files) == {"visual_prior", "inverse_rms", "gamma", "lengths_s"},
                "Failed historical fits must not supply a fitted or warm head")
        prior, inverse, lengths = (archive[key] for key in ("visual_prior", "inverse_rms", "lengths_s"))
    with np.load(checked(reg["original_visual_heads"]), allow_pickle=False) as heads:
        np.testing.assert_array_equal(prior, heads["0"])
    require(prior.shape == (3600, 3) and inverse.shape == (3600,) and lengths.shape == (30,),
            "Original feature/clock geometry required")
    np.testing.assert_array_equal(lengths, np.array(plan["features"]["lengths_s"]))
    fold = read(checked(reg["protocol"]))["tasks"]["3class"]["folds"]["source"][0]
    require(fold["train_signature"] == SOURCE_TRAIN and len(fold["train_ids"]) == 84, "Original source split changed")
    samples = plan["features"]["samples"]
    ids = np.array([i for i, row in enumerate(samples) if row["source_id"] in fold["train_ids"]])
    with np.load(checked(reg["ownTRAIN_targets"]), allow_pickle=False) as archive:
        all_train, all_valid = archive["inner_train"], archive["inner_valid"]
    require(len(ids) == 420 and all_train.shape == all_valid.shape == (3, 540, 3)
            and np.isfinite(all_train).all() and np.isfinite(all_valid).all()
            and not np.any(all_train < 0) and not np.any(all_valid < 0)
            and np.array_equal((all_train + all_valid).sum(axis=(0, 2)) > 0, np.isin(np.arange(540), ids)),
            "Human counts must remain in original TRAIN only")
    train, valid = all_train[:, ids], all_valid[:, ids]
    training_ids = np.count_nonzero(train.sum(axis=2) > 0, axis=1).tolist()
    require(training_ids == [270, 285, 285] and not np.any((train.sum(axis=2)>0) & (valid.sum(axis=2)>0)),
            "Original three grouped inner folds changed")
    expected = {i: samples[i] for i in ids}
    cache = checked(reg["first_event_cache"])
    manifest = read(cache)
    require(manifest["schema"] == "verified_frozen_SNN_cases_v1" and manifest["status"] == "verified"
            and manifest["task"] == "3class", "Exact archived frozen K3 first-event cache required")
    for name in ("jobs_manifest", "inventory", "input_audit"):
        require(sha(manifest[name]) == manifest[name + "_sha256"], "Original frozen cache provenance changed")
    blocks, positions = [], []
    for chunk in manifest["chunks"]:
        rows = read(chunk["rows_path"])
        keep = [(n, row) for n, row in enumerate(rows)
                if row["split"] == "test_noisy" and row["row_index"] in expected]
        if not keep:
            continue
        require(sha(chunk["rows_path"]) == chunk["rows_sha256"] and sha(chunk["array_path"]) == chunk["sha256"],
                "Original TRAIN spike chunk changed")
        for _, row in keep:
            source = expected[row["row_index"]]
            require(all(row[name] == source[name] for name in ("source_id", "label", "noise_level")),
                    "Frozen event source/label/noise order changed")
            positions.append(row["row_index"])
        with np.load(chunk["array_path"], allow_pickle=False) as archive:
            values = archive["trained__regional_sum"][[i for i, _ in keep]]
        require(values.shape == (len(keep), 30, 400, 3, 3) and values.dtype.kind in "iu" and values.min() >= 0,
                "Frozen regional first-event geometry changed")
        blocks.append(sparse.csr_matrix(values.reshape(-1, 3600), dtype=np.float64))
    require(sorted(positions) == ids.tolist(), "Missing or duplicated original TRAIN image")
    order = np.argsort(positions)
    times = sparse.vstack(blocks, format="csr")[(order[:, None] * 30 + np.arange(30)).ravel()]
    require(times.nnz == 8731642, "Historical original TRAIN event sparsity changed")
    labels = np.array([samples[i]["label"] for i in ids])
    noise = np.array([samples[i]["noise_level"] for i in ids])
    return times, prior, inverse, lengths, train, valid, labels, noise, cache


def atomic_npz(path, **arrays):
    temp = path.with_name(path.name + ".tmp")
    with temp.open("wb") as stream:
        np.savez(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def meta_bytes(value):
    return np.frombuffer(json.dumps(value, sort_keys=True, allow_nan=False).encode(), dtype=np.uint8)


def decode(value):
    return json.loads(value.tobytes())


def load_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def streamed_original(times, counts, prior, inverse, lengths, weights, operator):
    """Independently reconstruct bounded, original cumulative CSR batches."""
    n = len(counts)
    fast_z = (operator @ weights).reshape(n, 30, 3)
    old_loss = 0.
    old_gradient = np.zeros_like(prior)
    max_logit_error = 0.
    signs_changed = 0
    logits_aligned = True
    eps = 1e-9
    for start in range(0, n, VERIFY_CHUNK):
        stop = min(start + VERIFY_CHUNK, n)
        original = design(times[start * 30:stop * 30], np.arange(stop - start), inverse, 0, 1.)
        logits = (original @ weights).reshape(stop - start, 30, 3)
        logits_aligned &= bool(np.allclose(logits, fast_z[start:stop], atol=1e-11, rtol=1e-11))
        max_logit_error = max(max_logit_error, float(np.max(np.abs(logits - fast_z[start:stop]))))
        signs_changed += int(np.count_nonzero((logits > 0) != (fast_z[start:stop] > 0)))
        c = counts[start:stop]
        integral = (np.maximum(logits, 0.) * lengths[None, :, None]).sum(axis=1)
        total = integral.sum(axis=1) + 3 * eps
        old_loss -= float(np.sum(c * (np.log(integral + eps) - np.log(total)[:, None])))
        integrated_derivative = c.sum(axis=1)[:, None] / total[:, None] - c / (integral + eps)
        dz = integrated_derivative[:, None, :] * lengths[None, :, None] * (logits > 0.)
        old_gradient += original.T @ dz.reshape(-1, 3)
    delta = weights - prior
    old_loss += ALPHA * float(np.sum(delta**2))
    old_gradient += 2 * ALPHA * delta
    fast_loss, fast_gradient = fractional_loss_gradient(weights, operator, counts, prior, ALPHA, lengths)
    gradient_error = float(np.max(np.abs(old_gradient - fast_gradient)))
    # ReLU's strict sign is a real numerical dependency. Keep it explicit if a
    # proposed head cannot be certified against the historical objective.
    same = bool(logits_aligned and abs(old_loss-fast_loss) <= 1e-10
                and gradient_error <= 1e-9 and signs_changed == 0)
    return dict(status="verified" if same else "invalid_prefix_arithmetic",
                original_loss=old_loss, fast_loss=fast_loss,
                original_gradient_inf=float(np.max(np.abs(old_gradient))),
                fast_gradient_inf=float(np.max(np.abs(fast_gradient))),
                max_gradient_error=gradient_error, max_logit_error=max_logit_error,
                differing_strict_relu_signs=signs_changed, independent_chunk_images=VERIFY_CHUNK)


def warm_start(path, owner, times, counts, prior, inverse, lengths, operator):
    if path.is_file():
        value = load_npz(path)
        proof = decode(value["record"])
        require(proof["identity"] == owner, "Warm checkpoint belongs to another fit")
        return value["weights"], proof
    started = time.process_time()
    x = design(times, np.arange(len(counts)), inverse, 0, 1., PREFIXES)
    mass = counts.sum(axis=1)
    weights, record = ridge(x, np.repeat(counts / mass[:, None], 6, axis=0), ALPHA,
                            prior=prior, row_weights=np.repeat(mass / 6, 6))
    del x
    parity = (streamed_original(times, counts, prior, inverse, lengths, weights, operator)
              if record["status"] == "converged" else None)
    proof = dict(identity=owner, fit=record, parity=parity, actual_process_seconds=time.process_time()-started)
    atomic_npz(path, weights=weights, record=meta_bytes(proof))
    return weights, proof


def clean_scales(cache, inverse, heads):
    positives = [[] for _ in heads]
    clean_images = 0
    for events, rows in visual_chunks(cache, clean_only=True):
        clean_images += len(rows)
        operator = causal_prefix_operator(events, inverse)
        original = design(events, np.arange(len(rows)), inverse, 0, 1.)
        for dest, w in zip(positives, heads, strict=True):
            values = operator @ w
            old_values = original @ w
            np.testing.assert_allclose(values, old_values, atol=1e-11, rtol=1e-11)
            require(np.array_equal(values > 0, old_values > 0), "Clean visual TRAIN strict ReLU support differs")
            dest.append(old_values[old_values > 0])
    require(clean_images == 1122, "Original clean visual TRAIN support changed")
    return [float(np.quantile(np.concatenate(values), .95)) if sum(map(len, values)) else None
            for values in positives]


def fit_fold(output, index, times, counts, prior, inverse, lengths, identity, emit):
    from tools.linear_lbfgsb_checkpoint import solve

    folder = output / f"fold_{index}"
    folder.mkdir(exist_ok=True)
    final_path = folder / "final.npz"
    if final_path.is_file():
        saved = load_npz(final_path)
        record = decode(saved["record"])
        require(record["identity"] == identity, "Final optimizer record belongs to another attempt")
        return saved["weights"], record
    chosen = np.flatnonzero(counts.sum(axis=1) > 0)
    fold_events = times[(chosen[:, None]*30 + np.arange(30)).ravel()]
    c = counts[chosen].copy()
    c /= c.sum()
    operator = causal_prefix_operator(fold_events, inverse)
    emit("warm", fold=index, images=len(chosen), event_nnz=fold_events.nnz)
    warm_path = folder / "warm.npz"
    warm, proof = warm_start(warm_path, identity, fold_events, c, prior, inverse, lengths, operator)
    base = dict(identity=identity, fold=index, warm=bind(warm_path), warm_fit=proof["fit"],
                warm_parity=proof["parity"], warm_actual_process_seconds=proof["actual_process_seconds"])
    if proof["fit"]["status"] != "converged" or proof["parity"]["status"] != "verified":
        record = dict(base, status="invalid_warm_fit")
        atomic_npz(final_path, weights=warm, record=meta_bytes(record))
        return warm, record

    def fun(flat):
        loss, grad = fractional_loss_gradient(flat, operator, c, prior, ALPHA, lengths)
        return loss, grad.ravel()

    checkpoint = folder / "optimizer.npz"
    owner = dict(identity=identity, warm=base["warm"])
    state = None
    if checkpoint.is_file():
        state = load_npz(checkpoint)
        require(decode(state.pop("owner")) == owner, "Optimizer checkpoint does not belong to this fold/warm fit")
    emit("optimizing", fold=index, resumed_checkpoint=state is not None,
         original_initial_loss=proof["parity"]["original_loss"])

    def save(state):
        atomic_npz(checkpoint, owner=meta_bytes(owner), **state)
        emit("optimizer_checkpoint", fold=index, evaluations=int(state["nfev"]), iterations=int(state["nit"]))

    used_wall = float(state["elapsed_wall_seconds"]) if state is not None else 0.
    report, state = solve(fun, warm.ravel(), state=state, checkpoint=save,
                          seconds=max(1e-9, SECONDS - used_wall))
    weights = state["x"].reshape(prior.shape)
    elapsed_cpu = time.process_time()
    parity = (streamed_original(fold_events, c, prior, inverse, lengths, weights, operator)
              if report["status"] == "solver_complete" and np.isfinite(weights).all() else None)
    base.update(solver=report, checkpoint=bind(checkpoint), final_parity=parity,
                final_verification_process_seconds=time.process_time()-elapsed_cpu)
    if report["status"] == "deadline":
        status = "deadline"
    elif (report["success"] and parity is not None and parity["status"] == "verified"
          and np.isfinite(parity["original_loss"]) and parity["original_gradient_inf"] <= 1e-4
          and parity["fast_gradient_inf"] <= 1e-4
          and parity["original_loss"] <= proof["parity"]["original_loss"] + 1e-12
          and parity["fast_loss"] <= proof["parity"]["fast_loss"] + 1e-12):
        status = "converged"
    else:
        status = "invalid_nonconverged_or_worse"
    record = dict(base, status=status)
    atomic_npz(final_path, weights=weights, record=meta_bytes(record))
    emit("fold_terminal", fold=index, status=status)
    return weights, record


def score_terminal(result, times, inverse, lengths, valid, labels, noise, cache, heads):
    eligible = [i for i, record in enumerate(result["folds"]) if record["status"] == "converged"]
    if eligible:
        scales = clean_scales(cache, inverse, [heads[i] for i in eligible])
        operator = causal_prefix_operator(times, inverse)
        gain = float(read(checked(result["worker_plan"]))["features"]["native_gain"])
        for index, q95 in zip(eligible, scales, strict=True):
            record = result["folds"][index]
            w = heads[index]
            fast = (operator @ w).reshape(-1, 30, 3)
            raw_pieces = []
            for start in range(0, len(labels), VERIFY_CHUNK):
                stop = min(start + VERIFY_CHUNK, len(labels))
                original = design(times[start * 30:stop * 30], np.arange(stop - start), inverse, 0, 1.)
                raw_pieces.append((original @ w).reshape(stop - start, 30, 3))
            original = np.concatenate(raw_pieces)
            np.testing.assert_allclose(original, fast, atol=1e-11, rtol=1e-11)
            require(np.array_equal(original > 0, fast > 0), "Validation strict ReLU support differs")
            evidence = np.maximum(original, 0.)
            maximum = float(evidence.max() * 40. * gain * .0001 / q95) if q95 is not None else None
            record.update(clean_visual_TRAIN_q95=q95, maximum_ownTRAIN_Poisson_step_probability=maximum,
                          physical_ownTRAIN_domain_valid=maximum is not None and maximum <= 1.,
                          held_image_physical_domain_verified=False)
            if not record["physical_ownTRAIN_domain_valid"]:
                continue
            score = add_bias(choice_summary(valid[index], diagnostic_probabilities(evidence, lengths), labels, noise))
            record["score"] = score
    scores = [record["score"] for record in result["folds"] if "score" in record]
    if len(scores) != 3:
        return dict(status="terminal_incomplete_or_invalid", mean_inner=None,
                    eligible_for_further_validation=False)
    base = historical()["baseline"]
    baseline = base["mean_inner"]
    candidate = summarize(scores)
    gate = bool(candidate["choice_jsd"] < baseline["choice_jsd"]-1e-12
                and candidate["accuracy_mae"] < baseline["accuracy_mae"]-1e-12
                and candidate["max_response_bias"] <= baseline["max_response_bias"]+1e-12
                and all(min(row["recall"]) > 0 and row["argmax_balanced_accuracy"] > 1/3 for row in scores))
    return dict(status="terminal_valid_CPU_diagnostic", mean_inner=candidate,
                baseline_rff256_mean_inner=baseline, eligible_for_further_validation=gate,
                score_scope="Original source_0 ownTRAIN inner validation only, no native Wang choice claim")


def run(registration, *, resume=False):
    reg = read(registration)
    require(reg["schema"] == SCHEMA and reg["status"] == "registered_before_optimizer"
            and reg["rule"] == RULE and reg["runtime"] == runtime() and reg["held_outcomes_allowed"] is False,
            "Exact original solver, immutable runtime and scope required")
    for ref in (*reg["source_bindings"], reg["prior_costs"], reg["original_K3_run"], reg["actual_TRAIN_fixture"],
                reg["original_K3_independent_review"], reg["original_registration"]):
        checked(ref)
    output = work_path(reg["run_output"])
    with state_lock(output), reserve(WORK / "cpu_fit_slots"):
        journal = output / "result.json"
        if resume:
            require(journal.is_file(), "Resume requires the original preserved run")
            result = read(journal)
            require(result["registration"] == bind(registration)
                    and result["status"] in ("running", "technical_interruption"),
                    "Completed/invalid attempts remain terminal")
            if result["attempts"][-1]["status"] == "running":
                result["attempts"][-1].update(status="interrupted_without_terminal_observation",
                                              uncheckpointed_cost_unknown=True)
        else:
            require(not output.exists(), "Existing run requires an explicit resume")
            require(shutil.disk_usage(output.parent).free >= SAVE_BYTES, "Insufficient checkpoint/save reserve")
            output.mkdir()
            result = dict(schema="goal37_K3_exact_noRFF_sparse_continuation_result_v1",
                          registration=bind(registration), worker_plan=reg["worker_plan"], attempts=[],
                          folds=[], prior_costs=reg["prior_costs"], held_outcomes_read=False, native_runs=0,
                          SNN_retrained=False, time_or_confidence_fitted=False, protected_best_changed=False,
                          human_fit_accepted=False, goal_complete=False)
        attempt = dict(pid=os.getpid(), started_at=now(), status="running", resumed=resume)
        result["attempts"].append(attempt)
        result["status"] = "running"
        write_json(journal, result)
        cpu = time.process_time()
        wall = time.monotonic()

        def emit(phase, **fields):
            value = dict(phase=phase, pid=os.getpid(), updated_at=now(), **fields)
            write_json(output / "progress.json", value)
            print("K3_LINEAR_EVENT " + json.dumps(value), flush=True)

        try:
            emit("loading_hash_checked_ownTRAIN")
            times, prior, inverse, lengths, train, valid, labels, noise, cache = load_support(reg)
            heads = []
            result["folds"] = []
            for index in range(3):
                identity = dict(registration=bind(registration), fold=index,
                                source_0_TRAIN_signature=SOURCE_TRAIN, objective=RULE)
                weights, record = fit_fold(output, index, times, train[index], prior, inverse, lengths, identity, emit)
                record["final_file"] = bind(output / f"fold_{index}/final.npz")
                result["folds"].append(record)
                heads.append(weights)
                write_json(journal, result)
            emit("validating_terminal_scores")
            result.update(score_terminal(result, times, inverse, lengths, valid, labels, noise, cache, heads))
        except (Exception, KeyboardInterrupt) as error:
            result.update(status="technical_interruption", error_type=type(error).__name__, error=str(error))
            raise
        finally:
            attempt.update(status=result["status"], completed_at=now(), actual_process_seconds=time.process_time()-cpu,
                           wall_seconds=time.monotonic()-wall)
            write_json(journal, result)
            emit(result["status"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_subparsers(dest="action", required=True)
    registration = action.add_parser("register")
    registration.add_argument("--output", type=Path, required=True)
    registration.add_argument("--run-output", type=Path, required=True)
    for command in ("run", "resume"):
        action.add_parser(command).add_argument("--registration", type=Path, required=True)
    args = parser.parse_args()
    value = (register(args.output, args.run_output) if args.action == "register"
             else run(args.registration, resume=args.action == "resume"))
    print(json.dumps({key: value.get(key) for key in ("status", "eligible_for_further_validation")}))


if __name__ == "__main__":
    main()
