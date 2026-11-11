"""Plan or execute the four archived K4 dual-loss inner continuations."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent / "work"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from behavioral.research import dual_supervision_bridge as dual
from behavioral.research.human_spike_bridge import choice_summary, diagnostic_probabilities, evidence, qualify
from behavioral.research.human_spike_likelihood import crossentropy
from tools.cpu_fit_slots import reserve
from tools.fit_dual_supervision_bridge import binding, checked, load_registration, mean_scores, read
from tools.kaggle_parallel_vision import state_lock, write_json
from tools.vision_artifacts import RESERVE_BYTES


MISSING = ((0, 1.0), (1, 1.0), (2, 0.25), (2, 1.0))
PLAN_SCHEMA = "goal37_K4_dual_warm_continuation_plan_v1"
OUTPUT_ALLOWANCE = 2**20


def require(condition, message):
    if not condition:
        raise ValueError(message)


def reviewed_archive(seal_path):
    seal = read(seal_path)
    require(seal["schema"] == "goal37_dual_bridge_review_seal_v1" and
            seal["status"] == "verified_source0_no_native_qualification",
            "Expected the sealed original K4/source_0 screen")
    registration = checked(seal["registration"])
    reg, inspection = load_registration(registration)
    original = read(checked(seal["producer"]))
    review = read(checked(seal["reusable_review"]))
    require(reg["task"] == "4class" and reg["contexts"] == ["source_0"] and
            original["registration"] == review["registration"] == seal["registration"] and
            original["status"] == "CPU_screen_complete" and review["status"] == "verified" and
            review["producer_run"] == seal["producer"] and
            not review["outer_held_targets_opened"] and not review["outer_held_outcomes_scored"],
            "Original independently reviewed scope or artifact changed")
    reviewed = {row["key"]: row for row in review["attempts"]}
    require(len(reviewed) == len(original["attempts"]) == 10,
            "Exact original nine inner rows and one final control required")
    rows, pending = {}, []
    for key, refs in original["attempts"].items():
        record = read(checked(refs["record"]))
        old = reviewed[key]
        require(old["record"] == refs["record"] and old["model"] == refs["model"] and
                old["acceptance_verified"] and old["status"] == record["status"] and
                record["solver_options"] == reg["optimizer_options"] and
                record["accepted_gradient_limit"] == reg["acceptance_gradient_inf"] and
                record["context"] == "source_0" and not record["held_outcomes_used"],
                "Original fit or its independent verification differs")
        checked(refs["model"])
        if record["stage"] != "inner":
            require(record["status"] == "converged" and record["mixing"] == 0.,
                    "Only the preserved lambda-zero final belongs to this archive")
            continue
        identity = record["inner_fold"], record["mixing"]
        require(identity not in rows, "Duplicate original inner row")
        rows[identity] = record
        if identity in MISSING:
            require(record["status"] == "invalid_nonconverged_or_worse" and
                    "validation_human_CE" not in record and "diagnostic" not in record,
                    "A continuation must start at a failed state without a validation score")
            with np.load(refs["model"]["path"], allow_pickle=False) as saved:
                warm = saved["weights"]
                require(warm.shape == (256, 4) and warm.dtype == np.float64 and np.isfinite(warm).all(),
                        "An exact finite failed terminal weight matrix is required")
            pending.append(dict(key=key, inner_fold=identity[0], mixing=identity[1],
                                original_record=refs["record"], warm_weights=refs["model"],
                                original_loss=record["loss"], original_gradient_inf=record["gradient_inf"],
                                original_solver_success=record["solver_success"], original_iterations=record["iterations"],
                                original_message=record["message"], original_CPU_seconds=record["process_seconds"]))
        else:
            require(record["status"] == "converged" and math.isfinite(record["validation_human_CE"]),
                    "Only previously accepted inner rows may be reused")
    require(set(rows) == {(i, m) for i in range(3) for m in dual.LAMBDAS} and
            {(p["inner_fold"], p["mixing"]) for p in pending} == set(MISSING),
            "Continuation scope must match the four archived failures")
    contract = dict(original_review_seal=binding(seal_path), registration=seal["registration"],
                    original_producer=seal["producer"], original_independent_review=seal["reusable_review"],
                    input_inspection=reg["input_inspection"], targets=inspection["contexts"][0]["targets"],
                    original_attempts=original["attempts"], continuations=sorted(pending, key=lambda x: (x["inner_fold"], x["mixing"])),
                    fit_seconds=reg["fit_seconds"], worker_watchdog_seconds=reg["worker_watchdog_seconds"],
                    solver_options=reg["optimizer_options"], acceptance_gradient_inf=reg["acceptance_gradient_inf"],
                    frozen_visual_TRAIN_q95=inspection["features"]["baseline_scale95"],
                    prior_costs=reg["prior_costs"], original_charged_CPU_seconds=original["charged_process_seconds"])
    return contract, reg, inspection, original, rows


def load_targets(inspection):
    context, = inspection["contexts"]
    path = checked(context["targets"])
    require(context["name"] == "source_0" and path.name == "source_0_TRAIN.npz",
            "Only the original source_0 TRAIN target archive is allowed")
    with np.load(path, allow_pickle=False) as target:
        train = target["inner_train"].copy()
        validation = target["inner_valid"].copy()
    require(train.shape == validation.shape == (3, 720, 4) and
            all(np.isfinite(x).all() and np.min(x) >= 0 for x in (train, validation)),
            "Original inner target geometry differs")
    for fold in range(3):
        train_mass = train[fold].sum(1)
        validation_mass = validation[fold].sum(1)
        require(train_mass.sum() > 0 and validation_mass.sum() > 0 and
                not np.any((train_mass > 0) & (validation_mass > 0)),
                "Each original inner split must be disjoint and nonempty")
    return train, validation


def validation_entropy_floor(counts):
    ids = counts.sum(1) > 0
    support = counts[ids]
    q = support / support.sum(1, keepdims=True)
    positive = q > 0
    return float(-np.sum(support[positive] * np.log(q[positive])) / support.sum())


def inspect(seal, output, fit_output):
    started = time.process_time()
    output, fit_output = Path(output).resolve(), Path(fit_output).resolve()
    require(fit_output.is_relative_to(WORK.resolve()), "Use a fresh continuation output under work")
    if output.exists() or fit_output.exists():
        raise FileExistsError("Preserve the existing plan and all continuation attempts")
    contract, _, inspection, _, rows = reviewed_archive(Path(seal).resolve())
    _, validation = load_targets(inspection)
    zero_mean = float(np.mean([rows[i, 0.]["validation_human_CE"] for i in range(3)]))
    needed = 3 * zero_mean - sum(rows[i, .25]["validation_human_CE"] for i in (0, 1))
    free = shutil.disk_usage(fit_output.anchor).free
    proof = dict(schema=PLAN_SCHEMA, status="verified_inputs_no_fit", source=binding(__file__),
                 recorded_at=datetime.now(timezone.utc).isoformat(), **contract,
                 task="4class", context="source_0", output_directory=str(fit_output),
                 approved_scope="One restart per archived failed inner solve, from its exact saved weights",
                 new_fit_attempts=0, planned_fit_attempts=4, valid_inner_rows_reused=5,
                 final_refits_planned=0, native_jobs=0, outer_held_targets_read=False,
                 lambda025_fold2_CE_to_tie_lambda0=needed,
                 ownTRAIN_inner_validation_entropy_floors=[validation_entropy_floor(v) for v in validation],
                 output_forecast_bytes=OUTPUT_ALLOWANCE, save_reserve_bytes=RESERVE_BYTES,
                 free_bytes_at_inspection=free, fits_in_current_space=free >= RESERVE_BYTES + OUTPUT_ALLOWANCE,
                 actual_inspection_process_seconds=time.process_time() - started)
    write_json(output, proof)
    return proof


def validation_score(weights, phi, counts, lengths, labels, noises):
    ids = np.flatnonzero(counts.sum(1) > 0)
    target = counts[ids]
    values = phi[ids]
    probabilities = diagnostic_probabilities(evidence(values, weights), lengths)
    return dict(validation_human_CE=crossentropy(weights, values, target, lengths),
                diagnostic=choice_summary(target, probabilities, labels[ids], noises[ids]))


def execute(plan_path):
    plan = read(plan_path)
    require(plan["schema"] == PLAN_SCHEMA and plan["status"] == "verified_inputs_no_fit" and
            plan["source"] == binding(__file__), "Exact reviewed warm-continuation plan required")
    contract, reg, inspection, original, rows = reviewed_archive(checked(plan["original_review_seal"]))
    require(all(plan[key] == value for key, value in contract.items()) and
            plan["planned_fit_attempts"] == 4 and plan["final_refits_planned"] == 0,
            "The prospective continuation no longer matches its frozen inputs")
    output = Path(plan["output_directory"]).resolve()
    require(output.is_relative_to(WORK.resolve()), "Continuation output escaped work")
    if output.exists():
        raise FileExistsError("Existing attempt records require review before any further fit")
    with state_lock(output.with_suffix(".lock")):
        if shutil.disk_usage(output.anchor).free < RESERVE_BYTES + OUTPUT_ALLOWANCE:
            raise OSError("Require 1 MiB for these four attempts plus the existing 128 MiB reserve")
        output.mkdir(parents=True, exist_ok=False)
        state = dict(schema="goal37_K4_dual_warm_continuation_result_v1", status="running",
                     plan=binding(plan_path), prior_original_review=plan["original_review_seal"],
                     attempts=[], original_run=plan["original_producer"],
                     original_charged_CPU_seconds=plan["original_charged_CPU_seconds"],
                     outer_held_targets_read=False, new_native_jobs=0, final_refits=0,
                     native_promotion=False, human_fit_accepted=False, goal_complete=False)
        state_path = output / "comparison.json"
        write_json(state_path, state)
        cpu, wall = time.process_time(), time.monotonic()
        continued = []
        try:
            features = inspection["features"]
            phi = np.load(features["phi"]["path"], mmap_mode="r", allow_pickle=False)
            clean = np.load(features["clean_phi"]["path"], mmap_mode="r", allow_pickle=False)
            prior = np.load(features["prior"]["path"], allow_pickle=False)
            visual = read(inspection["clean_visual_samples"]["path"])
            clean_labels = np.array([r["label"] for r in visual if r["noise_level"] == 0.], dtype=np.int64)
            labels = np.array([s["label"] for s in features["samples"]])
            noises = np.array([s["noise_level"] for s in features["samples"]])
            lengths = np.asarray(features["lengths_s"])
            train, valid = load_targets(inspection)
            warm_models = {}
            with reserve(WORK / "cpu_fit_slots", timeout=30):
                for item in contract["continuations"]:
                    require(time.monotonic() - wall + reg["fit_seconds"] + 5 <= reg["worker_watchdog_seconds"],
                            "Insufficient worker time for another registered full attempt")
                    key, fold, mixing = item["key"], item["inner_fold"], item["mixing"]
                    write_json(output / (key + "_intent.json"), dict(plan=state["plan"], **item, pid=os.getpid()))
                    print(json.dumps(dict(status="continuing", key=key, elapsed_seconds=time.monotonic() - wall)), flush=True)
                    with np.load(checked(item["warm_weights"]), allow_pickle=False) as saved:
                        warm = saved["weights"].copy()
                    weights = None
                    attempt_cpu, attempt_wall = time.process_time(), time.monotonic()
                    record = dict(status="invalid_execution_error", mixing=mixing)
                    try:
                        record, weights = dual.fit(phi, train[fold], clean, clean_labels, prior, mixing=mixing,
                                                   alpha=reg["alpha"], lengths=lengths, seconds=reg["fit_seconds"],
                                                   warm_start=warm)
                        require(math.isclose(record["initial_loss"], item["original_loss"], rel_tol=0., abs_tol=1e-12),
                                "The exact warm head did not reproduce its original terminal loss")
                        if record["status"] == "converged":
                            require(record["solver_success"] and record["gradient_inf"] <= dual.GRADIENT_LIMIT and
                                    record["loss"] <= rows[fold, mixing]["initial_loss"] + 1e-12,
                                    "The original convergence and loss guards must still pass")
                            record.update(validation_score(weights, phi, valid[fold], lengths, labels, noises))
                            warm_models[fold, mixing] = weights
                    except Exception as exc:
                        record.update(status="invalid_execution_error", error=type(exc).__name__ + ": " + str(exc))
                        raise
                    finally:
                        record.update(context="source_0", stage="inner", inner_fold=fold,
                                      original_record=item["original_record"], exact_warm_weights=item["warm_weights"])
                        record.setdefault("process_seconds", time.process_time() - attempt_cpu)
                        record.setdefault("wall_seconds", time.monotonic() - attempt_wall)
                        if record["status"] != "converged":
                            for field in ("human_CE", "visual_CE", "prior_penalty", "validation_human_CE", "diagnostic"):
                                record.pop(field, None)
                        continued.append(record)
                        model = None
                        if weights is not None:
                            path = output / (key + "_model.npz")
                            with path.open("xb") as stream:
                                np.savez_compressed(stream, weights=weights)
                            model = binding(path)
                        record_path = output / (key + "_record.json")
                        write_json(record_path, record)
                        state["attempts"].append(dict(key=key, status=record["status"], model=model, record=binding(record_path)))
                        write_json(state_path, state)

            merged = dict(rows)
            merged.update({(record["inner_fold"], record["mixing"]): record for record in continued})
            selected, ce = dual.choose_mixing(list(merged.values()))
            selected_rows = [merged[i, selected] for i in range(3)]
            chosen = mean_scores([r["diagnostic"] for r in selected_rows])
            control = mean_scores([merged[i, 0.]["diagnostic"] for i in range(3)])
            visual_baseline = original["contexts"][0]["visual_inner_diagnostic"]
            better_zero = chosen["choice_jsd"] < control["choice_jsd"] - 1e-12 and chosen["accuracy_mae"] < control["accuracy_mae"] - 1e-12
            scale = features["baseline_scale95"]
            peak = 0.
            for fold in range(3):
                weights = warm_models.get((fold, selected))
                if weights is None:
                    record_key = f"source_0_inner{fold}_l{str(selected).replace('.', 'p')}"
                    with np.load(checked(original["attempts"][record_key]["model"]), allow_pickle=False) as model:
                        weights = model["weights"].copy()
                own = (train[fold] + valid[fold]).sum(1) > 0
                peak = max(peak, float(evidence(phi[own], weights).max()), float(evidence(clean, weights).max()))
            step_probability = peak * 40 * features["native_gain"] / scale * .0001
            better_visual = qualify(chosen, visual_baseline, positive_scale=scale,
                                    maximum_step_probability=step_probability, k=4)
            state.update(status="complete_inner_continuation", selected_mixing=selected,
                         eligible_mean_inner_human_CE={str(m): loss for m, loss in ce.items()},
                         selected_inner_diagnostic=chosen, lambda0_inner_diagnostic=control,
                         visual_inner_diagnostic=visual_baseline, selected_improves_lambda0_choices=better_zero,
                         selected_passes_original_visual_inner_guards=better_visual,
                         maximum_ownTRAIN_and_clean_visual_TRAIN_step_probability=step_probability,
                         source_0_inner_screen_passed=bool(selected > 0 and better_zero and better_visual),
                         full_TRAIN_final_head_and_multicontext_gate_required=True,
                         frozen_visual_TRAIN_q95=scale, reused_valid_inner_fits=5)
        except Exception as exc:
            state.update(status="stopped_requires_review", error=type(exc).__name__ + ": " + str(exc))
            raise
        finally:
            state.update(new_attempt_CPU_seconds=sum(r["process_seconds"] for r in continued),
                         controller_process_seconds_including_attempts=time.process_time() - cpu,
                         wall_seconds=time.monotonic() - wall)
            write_json(state_path, state)
    return state


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    plan_command = commands.add_parser("inspect", help="Verify old inputs and write a no-fit plan")
    plan_command.add_argument("--review-seal", type=Path, required=True)
    plan_command.add_argument("--plan-output", type=Path, required=True)
    plan_command.add_argument("--fit-output", type=Path, required=True)
    execute_command = commands.add_parser("execute", help="Run only the four attempts in a reviewed plan")
    execute_command.add_argument("--plan", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "inspect":
        result = inspect(args.review_seal, args.plan_output, args.fit_output)
        print(json.dumps(dict(status=result["status"], plan=binding(args.plan_output),
                              fits_in_current_space=result["fits_in_current_space"])))
    else:
        result = execute(args.plan)
        print(json.dumps(dict(status=result["status"], selected_mixing=result["selected_mixing"],
                              source_0_inner_screen_passed=result["source_0_inner_screen_passed"])))
