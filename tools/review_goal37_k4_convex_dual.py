"""Independently replay six K4 inner signed-score fits without an optimizer."""
from argparse import ArgumentParser
from datetime import datetime, timezone
from pathlib import Path
import time

# The archived reviewer establishes one-thread settings before loading NumPy.
from tools.review_dual_supervision_bridge import bind, checked, metrics, probabilities, read
from tools.kaggle_parallel_vision import write_json

import numpy as np


def replay(w, prior, x, c, z, q, alpha, mixing):
    values, gradients = [], []
    for features, targets in ((x, c), (z, q)):
        scores = features @ w
        log_p = scores - np.logaddexp.reduce(scores, axis=1)[:, None]
        residual = np.exp(log_p) * targets.sum(1)[:, None] - targets
        values.append(float(-np.sum(log_p * targets)))
        gradients.append(residual.T @ features)
    penalty = alpha * float(np.linalg.norm(w - prior)**2)
    grad = gradients[0].T + mixing * gradients[1].T + (2 * alpha) * (w - prior)
    return dict(loss=values[0] + mixing * values[1] + penalty,
                human_CE=values[0], visual_CE=values[1], prior_penalty=penalty,
                gradient_inf=float(np.abs(grad).max()),
                convex_optimality_gap_bound=float(np.linalg.norm(grad)**2 / (4 * alpha)))


def review(comparison):
    cpu, wall = time.process_time(), time.monotonic()
    state = read(comparison)
    assert state["schema"] == "goal37_k4_convex_dual_inner_result_v1" and state["status"] == "complete"
    assert not any(state[key] for key in ("final_refits", "new_native_jobs", "outer_held_targets_read",
                                           "incumbent_promoted", "human_fit_accepted", "goal_complete"))
    plan = read(checked(state["plan"]))
    checked(plan["source"])
    checked(plan["bridge_helpers"])
    seal = read(checked(plan["original_review"]))
    verified = read(checked(seal["reusable_review"]))
    original = read(checked(plan["original_producer"]))
    assert verified["status"] == "verified" and verified["producer_run"] == plan["original_producer"] == seal["producer"]
    assert not verified["outer_held_targets_opened"] and not verified["outer_held_outcomes_scored"]
    assert plan["original_registration"] == seal["registration"]
    registration = read(checked(seal["registration"]))
    assert registration["input_inspection"] == plan["input_inspection"]
    assert plan["gradient_limit"] == registration["acceptance_gradient_inf"] == 1e-4
    assert plan["solver_options"] == registration["optimizer_options"] and plan["alpha"] == registration["alpha"] == .01
    previous = read(checked(plan["previous_result"]))
    assert previous["status"] == "complete_inner_continuation"
    assert len(previous["attempts"]) == 4 and all(a["status"] == "invalid_nonconverged_or_worse" for a in previous["attempts"])
    assert plan["warm_controller_CPU_seconds"] == previous["controller_process_seconds_including_attempts"]
    inspection = read(checked(plan["input_inspection"]))
    context, = inspection["contexts"]
    assert context["name"] == "source_0" and context["targets"] == plan["targets"]
    assert plan["task"] == "4class" and plan["lambdas"] == [0., .25]
    target_path = checked(plan["targets"])
    assert target_path.name == "source_0_TRAIN.npz"
    with np.load(target_path, allow_pickle=False) as archive:
        tr, va = archive["inner_train"], archive["inner_valid"]
    own = tr[0].sum(1) + va[0].sum(1) > 0
    assert int(own.sum()) == 560 and np.all(((tr + va).sum(2) > 0) == own)
    assert not np.any((tr.sum(2) > 0) & (va.sum(2) > 0))
    f = inspection["features"]
    assert f["classes"] == ["car", "cow", "cup", "pear"]
    scale, gain = plan["frozen_q95"], plan["native_gain"]
    assert scale == f["baseline_scale95"] > 0 and gain == f["native_gain"] > 0
    phi = np.load(checked(f["phi"]), mmap_mode="r", allow_pickle=False)
    clean = np.load(checked(f["clean_phi"]), mmap_mode="r", allow_pickle=False)
    prior = np.load(checked(f["prior"]), allow_pickle=False)
    lengths = np.array(f["lengths_s"])
    samples = [sample for sample, included in zip(f["samples"], own, strict=True) if included]
    clean_rows = [r for r in read(checked(inspection["clean_visual_samples"])) if r["noise_level"] == 0]
    clean_labels = np.array([r["label"] for r in clean_rows])
    assert len(clean_rows) == 1496 and all(r["split"] == "train_augmented" for r in clean_rows)
    np.testing.assert_array_equal(np.bincount(clean_labels), [374] * 4)
    q = np.eye(4)[clean_labels] / len(clean_rows)
    own_phi = phi[own]
    x = np.average(own_phi, axis=1, weights=lengths) / scale
    z = np.average(clean, axis=1, weights=lengths) / scale
    results = {0.: [], .25: []}
    records = []
    for fold in range(3):
        for mixing in (0., .25):
            key = f"inner{fold}_l{str(mixing).replace('.', 'p')}"
            entry = state["attempts"][key]
            row = read(checked(entry["record"]))
            assert row["inner_fold"] == fold and row["mixing"] == mixing and row["stage"] == "inner"
            assert row["solver_options"] == plan["solver_options"] and row["gradient_limit"] == 1e-4
            c = tr[fold, own] / tr[fold].sum()
            initial = replay(prior, prior, x, c, z, q, .01, mixing)
            np.testing.assert_allclose(initial["loss"], row["initial_loss"], rtol=0, atol=1e-12)
            accepted, exact = False, None
            if entry["model"]:
                with np.load(checked(entry["model"]), allow_pickle=False) as archive:
                    w = archive["weights"]
                assert w.shape == (256, 4) and w.dtype == np.float64 and np.isfinite(w).all()
                exact = replay(w, prior, x, c, z, q, .01, mixing)
                for name in ("loss", "gradient_inf"):
                    np.testing.assert_allclose(exact[name], row[name], rtol=1e-8, atol=2e-12)
                accepted = bool(row["solver_success"] and exact["loss"] <= initial["loss"] + 1e-12
                                and exact["gradient_inf"] <= 1e-4)
            assert accepted == (row["status"] == "converged")
            records.append(dict(key=key, accepted=accepted, independently_replayed=exact, record=entry["record"],
                                model=entry["model"], charged_process_seconds=row["process_seconds"]))
            if not accepted:
                assert "validation_human_CE" not in row and "diagnostic" not in row
                continue
            for name in ("human_CE", "visual_CE", "prior_penalty"):
                np.testing.assert_allclose(exact[name], row["training_terms"][name], rtol=0, atol=1e-12)
            np.testing.assert_allclose(exact["convex_optimality_gap_bound"], row["convex_optimality_gap_bound"],
                                       rtol=1e-6, atol=1e-18)
            assert (np.zeros((1, 30, 256)) @ w == 0).all()
            va_counts = va[fold, own]
            positive = np.maximum(own_phi @ w, 0.)
            totals = (positive * lengths[None, :, None]).sum(1)
            peak = max(float(positive.max()), float(np.maximum(clean @ w, 0.).max()))
            rate = peak * 40 * gain / scale / 10_000
            log_p = np.log(totals + 1e-9) - np.log(totals.sum(1)[:, None] + 4e-9)
            ce = float(-np.sum(va_counts * log_p) / va_counts.sum())
            summary = metrics(va_counts, probabilities(own_phi, w, lengths), samples)
            np.testing.assert_allclose(ce, row["validation_human_CE"], rtol=0, atol=1e-12)
            np.testing.assert_allclose(rate, row["maximum_step_probability"], rtol=0, atol=1e-12)
            for name in summary:
                np.testing.assert_allclose(summary[name], row["diagnostic"][name], rtol=0, atol=1e-12)
            assert len(row["diagnostic"]["groups"]) == 20
            results[mixing].append((ce, summary, rate))
    assert len(state["attempts"]) == 6
    charge = sum(row["charged_process_seconds"] for row in records)
    assert state["charged_attempt_process_seconds"] == charge <= state["charged_controller_process_seconds"]
    all_valid = all(len(rows) == 3 for rows in results.values())
    assert all_valid == state["all_six_converged"]
    final = dict(source_0_inner_screen_passed=False)
    if all_valid:
        ce = {mixing: float(np.mean([r[0] for r in rows])) for mixing, rows in results.items()}
        mean = {mixing: {key: np.mean([r[1][key] for r in rows], axis=0).tolist() for key in rows[0][1]}
                for mixing, rows in results.items()}
        for mixing in results:
            np.testing.assert_allclose(ce[mixing], state["mean_physical_validation_human_CE"][str(mixing)],
                                       rtol=0, atol=1e-12)
            for key, value in mean[mixing].items():
                np.testing.assert_allclose(value, state["mean_physical_diagnostics"][str(mixing)][key],
                                           rtol=0, atol=1e-12)
        winner = .25 if ce[.25] <= ce[0.] + 1e-12 else 0.
        visual = original["contexts"][0]["visual_inner_diagnostic"]
        assert state["visual_inner_diagnostic"] == visual
        keys = ("choice_jsd", "accuracy_mae")
        beats_zero = all(mean[.25][key] < mean[0.][key] - 1e-12 for key in keys)
        beats_visual = (all(mean[.25][key] < visual[key] - 1e-12 for key in keys)
                        and mean[.25]["argmax_balanced_accuracy"] > .25 and min(mean[.25]["recall"]) > 0
                        and 0 <= max(r[2] for r in results[.25]) <= 1)
        final = dict(selected_mixing=winner, selected_improves_lambda0_choices=beats_zero,
                     candidate_passes_original_visual_inner_guards=beats_visual,
                     source_0_inner_screen_passed=bool(winner == .25 and beats_zero and beats_visual))
    assert all(state[key] == value for key, value in final.items())
    return dict(schema="goal37_k4_convex_dual_independent_review_v1", status="verified", comparison=bind(comparison),
                reviewer=bind(__file__), recorded_at=datetime.now(timezone.utc).isoformat(), **final,
                attempts=records, matched_cells=6, original_outer_holdout_read=False, optimizer_rerun=False,
                scope="Three original inner validation partitions within K4 source_0 ownTRAIN. No native or outer-held outcome.",
                replay_cpu_seconds=time.process_time() - cpu, replay_wall_seconds=time.monotonic() - wall)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Preserve the existing independent report")
    write_json(args.output, review(args.comparison))
