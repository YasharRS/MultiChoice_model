"""Refit the K4 visual-constrained connector with one fixed half-step per source fold."""

from argparse import ArgumentParser
import json
from pathlib import Path
import shutil
import time

from tools import extend_goal37_k4_constrained_brier as extension
from tools import fit_goal37_k4_constrained_brier as constrained
from tools import fit_goal37_k4_physical_brier as base

import numpy as np
from threadpoolctl import threadpool_limits

from behavioral.research.dual_supervision_bridge import visual_counts
from tools.cpu_fit_slots import reserve
from tools.fit_dual_supervision_bridge import binding, checked, read
from tools.kaggle_parallel_vision import state_lock, write_json
from tools.vision_artifacts import RESERVE_BYTES


TASK = "4class"
SOURCE_NAMES = ["source_0", *extension.CONTEXTS]
SCHEMA = "goal37_k4_constrained_brier_ownTRAIN_refit_plan_v1"
REVIEW = base.WORK / "K4_physical_brier_constrained_source_extension_independent_01.json"
REVIEW_SHA256 = "121a2eb561de451d98d8f073d5c0b4f98d663628a27871c8cced351fb4b92df0"
EXTENSION_SHA256 = "bcbd31170cea845856900598841b8d7fdea2db260f55ae936ad06548e38bd169"
STEP = .5
FORECAST_BYTES = 2**20


def sources():
    return [binding(Path(__file__)), *extension.sources()]


def authority():
    review_ref = binding(REVIEW)
    base.require(review_ref["sha256"] == REVIEW_SHA256, "Exact independent five-source receipt required")
    review = read(REVIEW)
    producer_ref = review["producer"]
    base.require(review["schema"] == "goal37_K4_constrained_brier_source_extension_independent_v1"
                 and review["status"] == "verified" and review["cpu_source_gate_passed"] is True
                 and review["qualified_source_contexts"] == SOURCE_NAMES and review["qualified_source_count"] == 5
                 and review["original_required_source_count"] == 3 and review["original_total_source_contexts"] == 5
                 and review["independently_replayed_new_attempts"] == 12
                 and review["training_context_overlap_verified"] is True
                 and review["held_human_outcomes_read"] is False and review["raw_human_rows_opened"] is False
                 and review["new_fits"] == review["new_native_paths"] == 0 and review["native_qualified"] is False
                 and producer_ref["sha256"] == EXTENSION_SHA256, "Five independent ownTRAIN source gates are required")
    producer = read(checked(producer_ref))
    prior_registration = read(checked(review["registration"]))
    base.require(producer["registration"] == review["registration"] and producer["status"] == "complete"
                 and producer["source_bindings"] == extension.sources() == prior_registration["sources"]
                 and producer["qualified_contexts"] == SOURCE_NAMES and producer["new_attempts"] == 12
                 and producer["final_refits"] == producer["new_native_paths"] == 0
                 and prior_registration["alpha"] == base.ALPHA
                 and prior_registration["frozen_q95"] == review["original_visual_q95"]
                 and prior_registration["frozen_gain"] == review["original_visual_gain"],
                 "Exact verified extension, source or scale changed")
    _, _, _, source0_registration = extension.verified_source0(
        checked(prior_registration["source0_review"]), prior_registration["source0_review"]["sha256"])
    selected = extension.original_inputs(source0_registration)
    original = read(checked(source0_registration["inspection"]))
    contexts = [*original["contexts"], *selected["contexts"]]
    base.require([item["name"] for item in contexts] == SOURCE_NAMES
                 and selected["contexts"] == prior_registration["selected_contexts"]
                 and selected["protocol"] == prior_registration["protocol"]
                 and selected["worker_plan"] == prior_registration["worker_plan"],
                 "The five original verified context identities are required")
    return review_ref, producer_ref, review["registration"], prior_registration, selected, contexts


def load_full_target(context, protocol, feature, parent):
    own, _, _, _ = extension.load_grouped_targets(context, protocol, feature["samples"], parent)
    target_path = checked(context["targets"])
    with np.load(target_path, allow_pickle=False) as archive:
        counts = archive["full"][own]
    base.require(counts.shape == (int(own.sum()), 4) and np.all(counts.sum(1) > 0.)
                 and np.isclose(counts.sum(), 1., rtol=0., atol=1e-12),
                 "Exact complete ownTRAIN target weights are required")
    return own, counts


def preflight(selected, contexts):
    feature = selected["features"]
    protocol = read(checked(selected["protocol"]))["tasks"][TASK]["folds"]["source"]
    parent = checked(selected["worker_plan"]).resolve().parent
    scopes = {}
    for context in contexts:
        own, _ = load_full_target(context, protocol[context["fold"]], feature, parent)
        scopes[context["name"]] = dict(ownTRAIN_images=int(own.sum()), ownTRAIN_observations=context["train_rows"])
    return scopes, protocol, parent


def registration_fields(review, producer, previous_registration, previous, selected, contexts):
    support, _, _ = preflight(selected, contexts)
    feature = selected["features"]
    return dict(
        sources=sources(), task=TASK, prior_costs=review,
        source_extension_review=review, source_extension_result=producer,
        source_extension_registration=previous_registration,
        worker_plan=selected["worker_plan"], protocol=selected["protocol"], contexts=contexts,
        support=support, frozen_features=feature["phi"], clean_visual_features=feature["clean_phi"],
        original_visual_head=feature["prior"], fixed_visual_mapping=feature["fixed_visual_mapping"],
        fixed_visual_basis=feature["fixed_basis_manifest"], fixed_case_identity=feature["case_identity"],
        clean_visual_samples=selected["clean_visual_samples"], clean_visual_images=selected["clean_visual_images"],
        classes=feature["classes"], lengths_s=feature["lengths_s"],
        frozen_q95=feature["baseline_scale95"], frozen_gain=feature["native_gain"],
        attempts=5, alpha=base.ALPHA, fixed_step=STEP, dual=previous["dual"],
        watchdog_wall_seconds_per_context=constrained.WATCHDOG,
        target_access="Only each original outer source fold's archived full ownTRAIN aggregate after checking "
                      "its exact source partition. The three inner partitions serve as bound scope evidence.",
        fit="One regularized constrained Gauss–Newton direction about the exact frozen visual W0 per context, "
            "followed by a single fixed half-step. No line search, alternative step or refit after failure.",
        guards="Active clean visual Brier constraint and KKT; strict exact human-plus-ridge TRAIN decrease; "
               "exact clean visual Brier nonincrease, no new zero paths, all-zero features stay zero, and valid Hz.",
        raw_human_rows_opened=False, held_human_outcomes_read=False, new_native_paths=0,
        forecast_output_bytes=FORECAST_BYTES, save_reserve_bytes=RESERVE_BYTES,
    )


def register(path, output):
    started = time.process_time()
    path, output = base.artifact(path), base.artifact(output)
    fields = registration_fields(*authority())
    base.require(shutil.disk_usage(base.WORK).free >= RESERVE_BYTES + FORECAST_BYTES, "Insufficient save reserve")
    record = dict(schema=SCHEMA, status="registered_before_fixed_ownTRAIN_refits", output=str(output),
                  recorded_at=base.utc(), **fields, registration_process_seconds=time.process_time()-started)
    with state_lock(path):
        base.require(not path.exists(), "Preserve first prospective refit registration")
        write_json(path, record)
    return binding(path)


def fit_one(prior, noisy, clean, targets, visual_targets, visual, lengths, scale, gain, deadline):
    human = base.normal_equations(noisy, prior, lengths, targets)
    delta, solver = constrained.solve_constrained(human, visual, prior, deadline)
    if time.monotonic() >= deadline:
        raise TimeoutError("Fixed refit watchdog expired before exact acceptance")
    baseline, initial_totals = constrained.exact_scores(prior, prior, noisy, clean, targets, visual_targets,
                                                       lengths, scale, gain)
    candidate = prior + STEP*delta
    result, fitted_totals = constrained.exact_scores(candidate, prior, noisy, clean, targets, visual_targets,
                                                     lengths, scale, gain)
    added_zero = [int(np.count_nonzero((old > 0.) & (new == 0.))) for old, new in zip(initial_totals, fitted_totals)]
    guards = dict(
        active_clean_visual_constraint=solver["constraint_active"],
        human_regularized_Brier_decreases=result["human_regularized_Brier"] < baseline["human_regularized_Brier"]-base.TOL,
        visual_Brier_nonworse=result["clean_visual_Brier"] <= baseline["clean_visual_Brier"],
        no_additional_zero_paths=not any(added_zero), exact_zero_probe=result["zero_feature_probe_exact"],
        finite_physical_rates=all(0. <= result[key]["maximum_step_probability"] <= 1.
                                  for key in ("human_physical", "visual_physical")),
    )
    accepted = all(guards.values())
    row = dict(status="accepted_fixed_ownTRAIN_refit" if accepted else "fixed_step_rejected",
               fixed_step=STEP, initial=baseline, fixed_half_step=result,
               additional_zero_paths=added_zero, guards=guards, solver=solver)
    return row, candidate if accepted else None, delta


def run(path, digest):
    started, wall = time.process_time(), time.monotonic()
    plan_ref = binding(path)
    base.require(plan_ref["sha256"] == digest, "Prospective refit registration SHA256 differs")
    plan = read(path)
    evidence = authority()
    fields = registration_fields(*evidence)
    base.require(plan["schema"] == SCHEMA and plan["status"] == "registered_before_fixed_ownTRAIN_refits"
                 and all(plan[key] == value for key, value in fields.items()), "Prospective refit contract changed")
    *_, selected, contexts = evidence
    _, protocol, parent = preflight(selected, contexts)
    output = base.artifact(plan["output"])
    feature = selected["features"]
    phi = np.load(checked(plan["frozen_features"]), mmap_mode="r", allow_pickle=False)
    clean = np.load(checked(plan["clean_visual_features"]), mmap_mode="r", allow_pickle=False)
    prior = np.load(checked(plan["original_visual_head"]), allow_pickle=False)
    with np.load(checked(plan["fixed_visual_mapping"]), allow_pickle=False) as old:
        base.require(np.array_equal(old["weights"], prior), "Exact frozen visual head changed")
    base.require(phi.shape == (720, 30, 256) and clean.shape == (1496, 30, 256) and prior.shape == (256, 4)
                 and all(x.dtype == np.float64 for x in (phi, clean, prior))
                 and np.isfinite(clean).all() and np.isfinite(prior).all(), "Frozen feature geometry differs")
    clean_meta = read(checked(plan["clean_visual_samples"]))
    visual_targets = base.balanced_targets(
        visual_counts(np.asarray([r["label"] for r in clean_meta if r["noise_level"] == 0.]), 4))
    lengths, scale, gain = np.asarray(plan["lengths_s"]), plan["frozen_q95"], plan["frozen_gain"]
    with state_lock(output.with_suffix(".lock")), reserve(base.ROOT.parent / "work" / "cpu_fit_slots", timeout=30), threadpool_limits(limits=1):
        base.require(shutil.disk_usage(base.WORK).free >= RESERVE_BYTES + FORECAST_BYTES, "Insufficient save reserve")
        output.mkdir()
        visual = base.normal_equations(clean, prior, lengths, visual_targets)
        rows = []
        for context in contexts:
            name = context["name"]
            cpu, began = time.process_time(), time.monotonic()
            prefix = output / name
            write_json(prefix.with_suffix(".intent.json"), dict(registration=plan_ref, context=name, recorded_at=base.utc()))
            row = dict(context=name, grouping="source", fold=context["fold"], train_signature=context["train_signature"],
                       training_targets=context["targets"], **plan["support"][name])
            try:
                own, counts = load_full_target(context, protocol[context["fold"]], feature, parent)
                noisy = phi[own]
                base.require(np.isfinite(noisy).all(), "Non-finite ownTRAIN visual features")
                result, weights, delta = fit_one(prior, noisy, clean, base.balanced_targets(counts), visual_targets,
                                                 visual, lengths, scale, gain, began+constrained.WATCHDOG)
                model = prefix.with_suffix(".npz")
                np.savez_compressed(model, direction=delta, **({"weights": weights} if weights is not None else {}))
                row.update(result, saved_arrays=binding(model))
                if weights is not None:
                    row["model"] = row["saved_arrays"]
            except (np.linalg.LinAlgError, ValueError, FloatingPointError, TimeoutError) as error:
                row.update(status="invalid_preserved", error_type=type(error).__name__, error=str(error))
            row.update(attempt_process_seconds=time.process_time()-cpu, attempt_wall_seconds=time.monotonic()-began)
            record = prefix.with_suffix(".json")
            write_json(record, row)
            rows.append(dict(row, record=binding(record)))
            print(json.dumps(dict(context=name, status=row["status"], fixed_step=STEP)), flush=True)
        accepted = [row["context"] for row in rows if row["status"] == "accepted_fixed_ownTRAIN_refit"]
        document = dict(
            schema="goal37_k4_constrained_brier_ownTRAIN_refit_result_v1",
            status="all_five_ownTRAIN_heads_saved" if accepted == SOURCE_NAMES else "incomplete_or_rejected",
            recorded_at=base.utc(), task=TASK, registration=plan_ref, source_bindings=sources(),
            source_extension_review=plan["source_extension_review"], prior_costs=plan["prior_costs"],
            contexts=rows, accepted_contexts=accepted, attempts=len(rows), fixed_step=STEP, alpha=base.ALPHA,
            frozen_features=plan["frozen_features"], frozen_q95=scale, frozen_gain=gain,
            fixed_visual_basis=plan["fixed_visual_basis"], fixed_case_identity=plan["fixed_case_identity"],
            classes=plan["classes"], lengths_s=plan["lengths_s"], protocol=plan["protocol"],
            held_human_outcomes_read=False, raw_human_rows_opened=False, native_qualified=False,
            new_native_paths=0, final_single_identity_refit=False, human_fit_accepted=False, goal_complete=False,
            actual_process_seconds=time.process_time()-started, actual_wall_seconds=time.monotonic()-wall,
        )
        result_path = output / "comparison.json"
        write_json(result_path, document)
        return binding(result_path)


def main():
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    registration = sub.add_parser("register")
    registration.add_argument("--registration", type=Path, required=True)
    registration.add_argument("--output", type=Path, required=True)
    execution = sub.add_parser("run")
    execution.add_argument("--registration", type=Path, required=True)
    execution.add_argument("--registration-sha256", required=True)
    args = parser.parse_args()
    result = (register(args.registration, args.output) if args.action == "register"
              else run(args.registration, args.registration_sha256))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
