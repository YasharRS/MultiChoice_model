"""Propose one bounded Goal 36 Ax batch from verified R1 data, offline."""
from __future__ import annotations

import argparse
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

from behavioral.pilot.common import fingerprint
from behavioral.research.column_joint import order, parameters
from behavioral.research.goal32_native_objective import bind, bound, read
from tools.ingest_goal36_joint_ax import (GUARDS, check_bank, observations, require, reservations,
                                        restore_exact_client, unique_rows)
from tools.kaggle_parallel_vision import safe_message, write_json

SEED = 20261106
ACQUISITION = "qLogNoisyExpectedImprovement"
SCHEMA = "goal36_joint_ax_proposal_v1"


def require_binding(spec, path):
    require(spec == bind(path), "Registered path or SHA256 changed: " + path.name)


def generation_policy(snapshot):
    # Ax stores another copy of the experiment inside the strategy. Its trial
    # status and observation data must change when the verified bank is told.
    return {key: value for key, value in snapshot["generation_strategy"].items() if key != "experiment"}


def load_ingestion(reg):
    execution = bound(reg["joint_execution"])
    work = Path(execution["state"]).resolve().parent
    folder = work / "ax_ingestion_01"
    require(execution["schema"] == "goal36_offline_joint_execution_v1"
            and execution["run_id"] == work.name, "Exact reserved wave execution required")
    require_binding(reg["ingestion_receipt"], folder / "receipt.json")
    receipt = bound(reg["ingestion_receipt"])
    controller = work / "joint_controller.json"
    run = read(controller)
    require(run["schema"] == "finite_goal36_reserved_joint_v1" and run["status"] == "joint_TRAIN_screen_review_ready"
            and run["registration"] == reg["joint_execution"] and run["all_submissions_verified"] is True
            and Path(run["fresh_ax_directory"]).resolve() == folder
            and receipt["schema"] == "goal36_verified_joint_Ax_ingestion_v1"
            and receipt["original_snapshots_modified"] is receipt["held_human_outcomes_read"] is False
            and receipt["new_ax_requests"] == 0
            and receipt["required_Ax_loader"] == "tools.ingest_goal36_joint_ax.restore_exact_client"
            and receipt["J_observed_only_after_registered_choice_gate"] is True
            and set(receipt["tasks"]) == {"3class", "4class"}, "A terminal verified joint ingestion is required")
    require_binding(run["terminal"], work / "terminal_deployment_01.json")
    inputs = receipt["inputs"]
    require_binding(inputs["native_bank"], work / "verified_01/comparison.json")
    require_binding(inputs["choice_screen"], work / "ownTRAIN_choices_01.json")
    require_binding(inputs["observer_review"], work / "ownTRAIN_observers_01/result.json")
    screen, observer = bound(inputs["choice_screen"]), bound(inputs["observer_review"])
    require(screen["status"] == "verified_TRAIN_choice_screen" and screen["context"] == "source_0"
            and observer["status"] == "terminal_TRAIN_calibration_review"
            and screen["held_human_outcomes_read"] is observer["held_human_outcomes_read"] is False
            and screen["native_bank"] == observer["native_bank"] == inputs["native_bank"]
            and observer["choice_screen"] == inputs["choice_screen"] == run["choice_screen"]
            and inputs["observer_review"] == run["observer_review"], "OwnTRAIN score or observer lineage changed")
    original_execution = bound(execution["original_execution"])
    require(screen["registration"] == original_execution["cached_choice_screen"]["registration"],
            "Original TRAIN objective changed")
    scoring = bound(screen["registration"])
    bank, requests = check_bank(screen, scoring)
    require(bank["jobs_manifest"] == execution["jobs_manifest"] and bank["terminal_state"] == run["terminal"],
            "Exact complete reserved run differs from the ingested bank")
    task = reg["task"]
    original, reserve, arms = reservations(task)
    summary = receipt["tasks"][task]
    require(summary["reservation"] == reserve and {key: row for key, (_, row) in requests[task].items()} == arms,
            "Original reserved arm identities changed")
    require_binding(summary["snapshot"], folder / task / "state.json")
    state = bound(summary["snapshot"])
    fold = bound(scoring["protocol"])["tasks"][task]["folds"]["source"][0]
    expected = observations(task, arms, [p for p in bank["candidates"] if p["task"] == task], screen["tasks"][task],
                            observer["tasks"][task], work / "ownTRAIN_observers_01" / task, fold["human_human_margins"])
    require(all(state[name] == original[name] for name in ("schema", "task", "context", "contract", "noise_policy", "sobol_position")),
            "Joint optimizer identity changed")
    rows = unique_rows(state["records"], "evaluation_key")
    require(set(rows) == set(arms) and len(rows) == 6, "Only the six originally reserved terminal rows may seed proposals")
    for key, row in rows.items():
        evidence = expected[key]
        require(all(row[field] == arms[key][field] for field in ("trial_index", "parameters", "method"))
                and row["status"] == evidence["mode"] and row["data"] == evidence["data"]
                and row["measurement"] == (evidence["objective"]["path"] if evidence["objective"] else None)
                and row["measurement_provenance"] == dict(inputs, endpoint=evidence["endpoint"],
                                                            objective=evidence["objective"], reason=evidence["reason"]),
                "Ax ledger row differs from independently verified native measurements")
    before = original["ax_snapshot"]
    after = state["ax_snapshot"]
    require(generation_policy(after) == generation_policy(before)
            and all(after["experiment"][key] == before["experiment"][key]
                    for key in ("search_space", "optimization_config")), "The original constrained qLogNEI policy changed")
    return work, state, summary, dict(controller=bind(controller), snapshot=summary["snapshot"], **inputs)


def readiness(state):
    """Full affine objective support and a strictly feasible observed anchor."""
    names = order(int(state["task"][0]))
    rows = state["records"]
    require(all(r["status"] in {"measured", "choice_only"} for r in rows), "Resolve pending work before acquisition")
    full = [row for row in rows if row["status"] == "measured"]
    x = np.array([[r["parameters"][name] for name in names] for r in full])
    rank = int(np.linalg.matrix_rank(x - x[0])) if len(full) > 1 else 0
    feasible = sum(all(r["data"][name] <= 0 for name in GUARDS) for r in full)
    return dict(complete_objectives=len(full), guard_only=len(rows) - len(full), full_objective_affine_rank=rank,
                strict_constraint_feasible_complete_objectives=feasible, qLogNEI_input_ready=rank == len(names) and feasible > 0)


def acquire(state, count, output):
    import torch

    proof = readiness(state)
    require(proof["qLogNEI_input_ready"], "Insufficient verified objective support for a constrained qLogNEI proposal")
    env = {name: version(name) for name in ("ax-platform", "botorch", "torch", "numpy")}
    require(env["ax-platform"] == "1.3.1" and env["botorch"] == "0.18.1", "Use the verified Ax/BoTorch versions")
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    client = restore_exact_client(state)
    original_indices = {r["trial_index"] for r in state["records"]}
    require(set(client.experiment.trials) == original_indices, "No foreign or pending Ax arms may enter the proposal")
    scope = {"J": proof["complete_objectives"], **dict.fromkeys(GUARDS, len(state["records"]))}
    k = int(state["task"][0])
    pending = []
    for _ in range(count):
        raw, index = client.get_next_trial()
        point, _ = parameters(raw, k)
        key = fingerprint(dict(task=state["task"], context=state["context"], point=point, contract=state["contract"]))
        require(key not in {r["evaluation_key"] for r in state["records"] + pending}, "Duplicate proposal")
        trial = client.experiment.trials[index]
        adapter = client.generation_strategy.adapter
        generator = adapter.generator
        surrogate = generator.surrogate
        acquisition = trial.generator_run.gen_metadata["expected_acquisition_value"]
        if isinstance(acquisition, list) and len(acquisition) == 1:
            acquisition = acquisition[0]
        require(generator.botorch_acqf_class.__name__ == ACQUISITION and trial.status.name == "RUNNING"
                and trial.arm.parameters == point and type(acquisition) in (float, int) and math.isfinite(acquisition),
                "Only finite constrained qLogNEI proposals with no recorded score may be reserved")
        observed = {}
        for data in surrogate.training_data:
            require(data.Yvar is None and bool(torch.isfinite(data.X).all() and torch.isfinite(data.Y).all()),
                    "Non-finite GP data or unsupported fixed observation noise")
            for metric in data.outcome_names:
                require(metric not in observed, "Duplicate GP outcome")
                observed[metric] = len(data.X)
        require(observed == scope and all(bool(torch.isfinite(p).all()) for p in surrogate.model.parameters()),
                "GP support must retain choice-only rows with no synthetic J")
        model_path = output / f"surrogate_{index}.pt"
        torch.save(surrogate.model.state_dict(), model_path)
        pending.append(dict(trial_index=index, parameters=point, evaluation_key=key, status="pending",
                            method="Ax_BoTorch_constrained_qLogNEI", J=None, actual_native_objective=False,
                            expected_log_acquisition=acquisition, surrogate_weights=bind(model_path),
                            GP_training_rows=observed, known_observation_variance=False))
    state["records"].extend(pending)
    state["ax_snapshot"] = client.to_json_snapshot()
    restore_exact_client(state)
    return pending, env


def propose(registration):
    reg = read(registration)
    require(reg["schema"] == SCHEMA and reg["task"] in {"3class", "4class"}
            and type(reg["count"]) is int and 1 <= reg["count"] <= 6,
            "Register one bounded 1–6 point proposal batch for a single task")
    work, state, ingested, proof = load_ingestion(reg)
    gate = readiness(state)
    require(all(gate[k] == ingested[k] for k in gate) and gate["qLogNEI_input_ready"],
            "Full-rank feasible complete R1 support required. No initialization fallback")
    target = Path(reg["output"])
    output = target.resolve()
    require(target.is_absolute() and output.parent == work, "Use a fresh output directory beside the verified ingestion")
    output.mkdir(exist_ok=False)
    cpu = time.process_time()
    receipt = dict(schema="goal36_verified_joint_Ax_proposal_v1", registration=bind(registration), inputs=proof,
                   source=bind(Path(__file__)),
                   task=reg["task"], readiness=gate, seed=SEED, dispatch_authorized=False, new_remote_submissions=0,
                   held_human_outcomes_read=False, R1_SEM="unknown", goal_complete=False)
    try:
        pending, environment = acquire(state, reg["count"], output)
        state_path = output / "state.json"
        write_json(state_path, state)
        receipt.update(status="pending_proposals_only", proposals=pending, snapshot=bind(state_path), environment=environment)
    except Exception as exc:
        receipt.update(status="proposal_failed_no_dispatch", error=safe_message(str(exc)))
    receipt["actual_process_seconds"] = time.process_time() - cpu
    write_json(output / "receipt.json", receipt)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration", type=Path, required=True)
    result = propose(parser.parse_args().registration.resolve())
    print(json.dumps(result))
    raise SystemExit(0 if result["status"] == "pending_proposals_only" else 2)
