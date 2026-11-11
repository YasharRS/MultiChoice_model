"""Replay the completed K4 warm continuation without fitting or scoring held outcomes."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import time

from tools.review_dual_supervision_bridge import (
    ROOT, bind, ce_and_gradient, checked, counts, metrics, objective, own_rows,
    probabilities, read, signature,
)

import numpy as np


RESTARTS = {(0, 1.0), (1, 1.0), (2, 0.25), (2, 1.0)}
MIXINGS = (0.0, 0.25, 1.0)
SOLVER = {"maxiter": 2000, "maxls": 50, "ftol": 1e-14, "gtol": 1e-7}
GRADIENT_LIMIT = 1e-4


def close(actual, expected, *, atol=1e-12, rtol=0):
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol)


def mean_diagnostics(rows):
    return {key: np.mean([row[key] for row in rows], axis=0).tolist() for key in rows[0]}


def check_diagnostics(computed, recorded):
    assert set(computed) <= set(recorded)
    for key, value in computed.items():
        close(value, recorded[key])


def check_partitions(inspection):
    protocol_path = checked(inspection["protocol"])
    protocol = read(protocol_path)
    context, = inspection["contexts"]
    outer = next(row for row in protocol["tasks"]["4class"]["folds"]["source"] if row["fold"] == 0)
    permitted = set(outer["train_ids"])
    assert context["name"] == "source_0" and not permitted.intersection(outer["validation_ids"])
    own = own_rows(protocol, permitted)
    assert len(own) == 11200 and signature(own) == context["train_signature"] == outer["train_signature"]
    assigned = {}
    for label in range(4):
        members = {row["source_id"] for row in own if row["true_label_vision"] == label}
        members = sorted(members, key=lambda source: hashlib.sha256(
            ("human-spike-bridge|seed0|source|" + source).encode()).hexdigest())
        assigned.update({source: i % 3 for i, source in enumerate(members)})
    samples = inspection["features"]["samples"]
    target_path = checked(context["targets"])
    assert target_path.name == "source_0_TRAIN.npz"
    with np.load(target_path, allow_pickle=False) as archive:
        train = archive["inner_train"].copy()
        valid = archive["inner_valid"].copy()
    for i, partition in enumerate(context["inner_partitions"]):
        for validation, expected, key in (
            (False, train[i], "train_signature"), (True, valid[i], "validation_signature")
        ):
            rows = [row for row in own if (assigned[row["source_id"]] == i) == validation]
            assert signature(rows) == partition[key]
            close(counts(rows, samples), expected, atol=1e-15)
    return train, valid, len(own)


def review(plan_path):
    started_wall, started_cpu = time.monotonic(), time.process_time()
    plan_path = Path(plan_path).resolve(strict=True)
    plan = read(plan_path)
    work = (ROOT.parent / "work").resolve(strict=True)
    folder = Path(plan["output_directory"]).resolve(strict=True)
    assert folder.is_relative_to(work) and folder.is_dir()
    assert (plan["schema"], plan["status"], plan["task"], plan["context"]) == (
        "goal37_K4_dual_warm_continuation_plan_v1", "verified_inputs_no_fit", "4class", "source_0")
    assert checked(plan["source"]) == ROOT / "tools/continue_goal37_dual_supervision.py"
    assert plan["planned_fit_attempts"] == 4 and plan["final_refits_planned"] == plan["native_jobs"] == 0
    assert plan["outer_held_targets_read"] is False
    result_path = folder / "comparison.json"
    result = read(result_path)
    assert result["schema"] == "goal37_K4_dual_warm_continuation_result_v1"
    assert result["status"] == "complete_inner_continuation" and result["plan"] == bind(plan_path)
    assert all(result[key] is False for key in (
        "outer_held_targets_read", "native_promotion", "human_fit_accepted", "goal_complete"))
    assert result["new_native_jobs"] == result["final_refits"] == 0
    assert result["full_TRAIN_final_head_and_multicontext_gate_required"] is True
    assert result["reused_valid_inner_fits"] == 5
    seal = read(checked(plan["original_review_seal"]))
    assert seal["schema"] == "goal37_dual_bridge_review_seal_v1" and seal["held_outcomes_read"] is False
    assert seal["status"] == "verified_source0_no_native_qualification"
    assert result["prior_original_review"] == plan["original_review_seal"]
    assert seal["registration"] == plan["registration"]
    assert seal["producer"] == plan["original_producer"] == result["original_run"]
    assert seal["reusable_review"] == plan["original_independent_review"]
    original = read(checked(seal["producer"]))
    archived_review = read(checked(seal["reusable_review"]))
    registration = read(checked(seal["registration"]))
    inspection = read(checked(registration["input_inspection"]))
    assert registration["input_inspection"] == plan["input_inspection"]
    assert registration["contexts"] == ["source_0"] and registration["task"] == "4class"
    assert registration["lambdas"] == list(MIXINGS) and registration["alpha"] == .01
    assert registration["optimizer_options"] == plan["solver_options"] == SOLVER
    assert registration["acceptance_gradient_inf"] == plan["acceptance_gradient_inf"] == GRADIENT_LIMIT
    assert registration["prior_costs"] == plan["prior_costs"] == original["prior_costs"]
    assert archived_review["status"] == "verified" and archived_review["producer_run"] == seal["producer"]
    assert archived_review["outer_held_targets_opened"] is archived_review["outer_held_outcomes_scored"] is False
    assert original["attempts"] == plan["original_attempts"] and len(original["attempts"]) == 10
    assert inspection["contexts"][0]["targets"] == plan["targets"]
    for name, digest in registration["source_sha256"].items():
        assert bind(ROOT / name)["sha256"] == digest
    checked(registration["prior_costs"])
    train, valid, own_count = check_partitions(inspection)
    feature = inspection["features"]
    phi = np.load(checked(feature["phi"]), mmap_mode="r", allow_pickle=False)
    clean = np.load(checked(feature["clean_phi"]), mmap_mode="r", allow_pickle=False)
    prior = np.load(checked(feature["prior"]), allow_pickle=False)
    assert phi.shape == (720, 30, 256) and clean.shape == (1496, 30, 256) and prior.shape == (256, 4)
    assert all(a.dtype == np.float64 for a in (phi, clean, prior))
    assert feature["classes"] == ["car", "cow", "cup", "pear"]
    assert feature["case_identity"]["checkpoint_sha256"] == (
        "295e4889600b15f6f86ed8dee88c305fce7e50600f6c3e4242073087acf0d54b")
    visual_rows = [row for row in read(checked(inspection["clean_visual_samples"])) if row["noise_level"] == 0.0]
    assert len(visual_rows) == 1496 and all(row["split"] == "train_augmented" for row in visual_rows)
    labels = np.array([row["label"] for row in visual_rows])
    assert np.bincount(labels).tolist() == [374] * 4
    visual = np.eye(4)[labels] / 1496
    lengths = np.array(feature["lengths_s"])
    samples = feature["samples"]
    old_rows = {}
    scored = {}
    weights_by_row = {}
    warm_plan = {(row["inner_fold"], row["mixing"]): row for row in plan["continuations"]}
    assert len(plan["continuations"]) == len(warm_plan) == 4 and set(warm_plan) == RESTARTS

    def score(weights, fold, record):
        ce, _, _ = ce_and_gradient(weights, phi, valid[fold], lengths)
        stats = metrics(valid[fold], probabilities(phi, weights, lengths), samples)
        close(ce, record["validation_human_CE"])
        check_diagnostics(stats, record["diagnostic"])
        return ce, stats

    for key, payload in original["attempts"].items():
        record = read(checked(payload["record"]))
        assert record["context"] == "source_0" and record["held_outcomes_used"] is False
        if record["stage"] == "final":
            checked(payload["model"])
            assert record["status"] == "converged" and record["mixing"] == 0.0
            continue
        row = record["inner_fold"], record["mixing"]
        assert row not in old_rows
        old_rows[row] = record
        with np.load(checked(payload["model"]), allow_pickle=False) as archive:
            weights = archive["weights"]
        assert weights.shape == (256, 4) and weights.dtype == np.float64 and np.isfinite(weights).all()
        if row in RESTARTS:
            assert warm_plan[row]["key"] == key
            assert warm_plan[row]["original_record"] == payload["record"]
            assert warm_plan[row]["warm_weights"] == payload["model"]
            assert record["status"] == "invalid_nonconverged_or_worse"
            assert "validation_human_CE" not in record and "diagnostic" not in record
        else:
            assert record["status"] == "converged"
            scored[row] = score(weights, row[0], record)
            weights_by_row[row] = weights
    assert set(old_rows) == {(i, mixing) for i in range(3) for mixing in MIXINGS}
    assert len(scored) == 5

    reviewed_rows = []
    intents = set()
    expected_keys = {row["key"] for row in warm_plan.values()}
    assert len(result["attempts"]) == 4 and {row["key"] for row in result["attempts"]} == expected_keys
    for attempt in result["attempts"]:
        key = attempt["key"]
        record_path = checked(attempt["record"])
        assert record_path == folder / (key + "_record.json")
        record = read(record_path)
        assert (record["context"], record["stage"]) == ("source_0", "inner")
        assert record["held_outcomes_used"] is record["Wang_simulated"] is False
        assert record["initial_weights"] == "explicit_warm_head" and record["normalized_loss_terms"] is True
        assert record["solver_options"] == SOLVER and record["accepted_gradient_limit"] == GRADIENT_LIMIT
        assert record["alpha"] == .01 and record["status"] == attempt["status"]
        fold, mixing = row = record["inner_fold"], record["mixing"]
        old = old_rows[row]
        start = warm_plan[row]
        assert key == start["key"]
        assert record["exact_warm_weights"] == start["warm_weights"]
        assert record["original_record"] == start["original_record"]
        intent_path = folder / (key + "_intent.json")
        intent = read(intent_path)
        assert intent["plan"] == result["plan"] and all(intent[k] == v for k, v in start.items())
        assert type(intent["pid"]) is int and intent["pid"] > 0
        intents.add(intent["pid"])
        with np.load(checked(start["warm_weights"]), allow_pickle=False) as archive:
            warm = archive["weights"]
        warm_objective = objective(warm, phi, train[fold], clean, visual, prior, mixing, lengths)
        close(warm_objective["loss"], old["loss"])
        close(warm_objective["loss"], record["initial_loss"])
        close(warm_objective["gradient_inf"], old["gradient_inf"], atol=2e-10, rtol=1e-8)
        cpu, wall = record["process_seconds"], record["wall_seconds"]
        assert all(math.isfinite(x) and x >= 0 for x in (cpu, wall))
        detail = dict(key=key, intent=bind(intent_path), record=attempt["record"], model=attempt["model"],
                      status=record["status"], warm_train_objective=warm_objective,
                      charged_cpu_seconds=cpu, wall_seconds=wall)
        if record["status"] == "deadline":
            assert attempt["model"] is None
            eligible = False
        else:
            model_path = checked(attempt["model"])
            assert model_path == folder / (key + "_model.npz")
            with np.load(model_path, allow_pickle=False) as archive:
                weights = archive["weights"]
            assert weights.shape == (256, 4) and weights.dtype == np.float64 and np.isfinite(weights).all()
            terminal = objective(weights, phi, train[fold], clean, visual, prior, mixing, lengths)
            eligible = (record["solver_success"] and terminal["gradient_inf"] <= GRADIENT_LIMIT
                        and terminal["loss"] <= min(record["initial_loss"], old["initial_loss"]) + 1e-12)
            assert record["status"] == ("converged" if eligible else "invalid_nonconverged_or_worse")
            for field in ("loss", "gradient_inf"):
                close(terminal[field], record[field], atol=2e-10, rtol=1e-8)
            detail["terminal_train_objective"] = terminal
            detail["solver_success_recorded"] = record["solver_success"]
        if eligible:
            for field in ("human_CE", "visual_CE", "prior_penalty"):
                close(terminal[field], record[field])
            scored[row] = score(weights, fold, record)
            weights_by_row[row] = weights
            detail["validation_human_CE"], detail["validation_diagnostic"] = scored[row]
        else:
            assert "validation_human_CE" not in record and "diagnostic" not in record
        reviewed_rows.append(detail)
    assert len(intents) == 1

    eligible_ce = {
        mixing: float(np.mean([scored[i, mixing][0] for i in range(3)]))
        for mixing in MIXINGS if all((i, mixing) in scored for i in range(3))
    }
    selected = max(m for m, ce in eligible_ce.items() if ce <= min(eligible_ce.values()) + 1e-12)
    assert selected == result["selected_mixing"]
    check_diagnostics({str(m): ce for m, ce in eligible_ce.items()}, result["eligible_mean_inner_human_CE"])
    assert set(result["eligible_mean_inner_human_CE"]) == {str(m) for m in eligible_ce}
    selected_metrics = mean_diagnostics([scored[i, selected][1] for i in range(3)])
    zero_metrics = mean_diagnostics([scored[i, 0.0][1] for i in range(3)])
    prior_probabilities = probabilities(phi, prior, lengths)
    visual_metrics = mean_diagnostics([metrics(v, prior_probabilities, samples) for v in valid])
    for label, actual in (("selected_inner", selected_metrics), ("lambda0_inner", zero_metrics),
                          ("visual_inner", visual_metrics)):
        check_diagnostics(actual, result[label + "_diagnostic"])
    check_diagnostics(visual_metrics, original["contexts"][0]["visual_inner_diagnostic"])
    better_zero = (selected_metrics["choice_jsd"] < zero_metrics["choice_jsd"] - 1e-12 and
                   selected_metrics["accuracy_mae"] < zero_metrics["accuracy_mae"] - 1e-12)
    maximum = 0.0
    for fold in range(3):
        mask = (train[fold] + valid[fold]).sum(1) > 0
        weights = weights_by_row[fold, selected]
        for x in (phi[mask], clean):
            maximum = max(maximum, float(np.einsum("ntf,fk->ntk", x, weights, optimize=True).max()))
    scale = feature["baseline_scale95"]
    assert scale == plan["frozen_visual_TRAIN_q95"] == result["frozen_visual_TRAIN_q95"]
    maximum = maximum * 40 * feature["native_gain"] / scale * .0001
    close(maximum, result["maximum_ownTRAIN_and_clean_visual_TRAIN_step_probability"])
    better_visual = (selected_metrics["choice_jsd"] < visual_metrics["choice_jsd"] - 1e-12 and
                     selected_metrics["accuracy_mae"] < visual_metrics["accuracy_mae"] - 1e-12 and
                     selected_metrics["argmax_balanced_accuracy"] > 0.25 and
                     min(selected_metrics["recall"]) > 0 and scale > 0 and 0 <= maximum <= 1)
    passed = selected > 0 and better_zero and better_visual
    assert result["selected_improves_lambda0_choices"] is better_zero
    assert result["selected_passes_original_visual_inner_guards"] is better_visual
    assert result["source_0_inner_screen_passed"] is passed
    original_cpu = original["charged_process_seconds"]
    new_cpu = sum(row["charged_cpu_seconds"] for row in reviewed_rows)
    close(original_cpu, result["original_charged_CPU_seconds"])
    close(new_cpu, result["new_attempt_CPU_seconds"])
    controller_cpu = result["controller_process_seconds_including_attempts"]
    assert math.isfinite(controller_cpu) and controller_cpu >= new_cpu
    return dict(schema="goal37_K4_dual_warm_independent_review_v1", status="verified",
                reviewer=bind(__file__), plan=bind(plan_path), result=bind(result_path),
                prior_review=seal["reusable_review"], preserved_original_run=seal["producer"],
                ownTRAIN_observations=own_count, held_targets_opened=False, held_outcomes_scored=False,
                reviewed=reviewed_rows, accepted_continuations=sum(row["status"] == "converged" for row in reviewed_rows),
                retained_accepted_inner_fits=5, selected_mixing=selected, eligible_mean_inner_human_CE=eligible_ce,
                selected_inner_diagnostic=selected_metrics, lambda0_inner_diagnostic=zero_metrics,
                visual_inner_diagnostic=visual_metrics, selected_improves_lambda0_choices=better_zero,
                selected_passes_visual_guard=better_visual, source_0_inner_screen_passed=passed,
                frozen_visual_TRAIN_q95=scale, maximum_ownTRAIN_step_probability=maximum,
                original_CPU_seconds=original_cpu, new_attempt_CPU_seconds=new_cpu,
                new_controller_CPU_seconds_including_attempts=controller_cpu,
                independent_review_CPU_seconds=time.process_time() - started_cpu,
                independent_review_wall_seconds=time.monotonic() - started_wall,
                new_fits=0, new_native_jobs=0, final_refits=0, human_fit_accepted=False,
                recorded_at=datetime.now(timezone.utc).isoformat())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("The independent verification record already exists")
    proof = review(args.plan)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(proof, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({key: proof[key] for key in (
        "status", "accepted_continuations", "selected_mixing", "source_0_inner_screen_passed")}))


if __name__ == "__main__":
    main()
