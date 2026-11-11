"""Independently recount native choice guards and held behavioral errors."""

from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import mean

from tools.fit_goal38_accumulated_wang import CHOICE_GUARDS, NORM_KEYS, SCHEMA, TOL, registered
from tools.compare_goal38_sensory_reporting import save_new
from tools.validate_goal38_reporting_folds import CONTEXTS, TASKS, checked, inputs, new_path, partition, require
import numpy as np
from scipy.spatial.distance import jensenshannon

from behavioral.research.pooled_observation import make_target
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read


def group_counts(target, rows, outcome):
    groups = {group: i for i, group in enumerate(target.groups)}
    cells = np.array([groups[r["noise_level"], r["label"]] for r in rows])
    cat = np.where(outcome[:, 0] >= 0, outcome[:, 0], target.k + (outcome[:, 1] == 0)).astype(int)
    counts = np.zeros_like(target.matrix)
    np.add.at(counts, (cells, cat), 1)
    return counts / counts.sum(1, keepdims=True)


def recount(target, matrix):
    h = target.matrix
    c = np.arange(len(h))
    labels = np.array([group[1] for group in target.groups])
    signed = (matrix - h).mean(0)
    return dict(choice_jsd=float(np.mean(jensenshannon(h, matrix, base=2, axis=1)**2)),
        accuracy_mae=float(np.mean(np.abs(h[c, labels] - matrix[c, labels]))),
        max_response_bias=float(np.max(np.abs(signed[:target.k]))),
        tie_fraction=float(matrix[:, target.k].mean()), timeout_fraction=float(matrix[:, target.k+1].mean())), signed[:target.k]


def verify(task, plan, lock, released):
    protocol, human, native = inputs(plan, task)
    with np.load(checked(lock["decisions"]), allow_pickle=False) as z:
        bank = z["decisions"]
    require(bank.shape == (9, len(native), 5) and released["held_outcomes_scored"] == lock["held_release"],
            "The exact released TRAIN decision bank is required")
    original = np.array([[r[k] for k in ("choice", "tie", "timeout")] for r in native])
    error = 0.
    results = {}
    for grouping, number in sorted(CONTEXTS):
        key = f"{grouping}_{number}"
        f, train, (use, held) = partition(protocol, human, native, grouping, number)
        target = make_target(train, int(task[0]), norms=f["norms"])
        train_rows = [r for r, keep in zip(native, use, strict=True) if keep]
        old, bias = recount(target, group_counts(target, train_rows, original[use]))
        record = read(checked(lock["folds"][key]))
        require(record["train_signature"] == f["train_signature"] and record["selected"] == lock["selected"][key],
                "Original ownTRAIN provenance differs")
        error = max(error, *(abs(old[k] - record["reference_choice"][k]) for k in CHOICE_GUARDS))
        diagnostics = []
        for i, config in enumerate(lock["configs"]):
            saved = record["policies"][i]
            choice, signed = recount(target, group_counts(target, train_rows, bank[i, use]))
            error = max(error, *(abs(choice[k] - saved["metrics"][k]) for k in CHOICE_GUARDS))
            guards = {k: choice[k] <= old[k] + TOL for k in CHOICE_GUARDS}
            require(guards == saved["guards"] and config["control_pass"] == saved["label_free_eligible"],
                    "Recorded physiological or choice guards do not replay")
            diagnostics.append(dict(setting=i, choice=choice, signed_response_bias=signed.tolist(), guards=guards))
        selected = record["selected"]
        item = dict(reference_signed_response_bias=bias.tolist(), policies=diagnostics,
            passed_choice_guards=sum(r["qualified"] for r in record["policies"]), TRAIN_selected=selected)
        if released["held_outcomes_scored"]:
            ids = set(f["validation_ids"])
            y = [r for r in human if r[grouping + "_id"] in ids]
            target = make_target(y, int(task[0]), norms=f["norms"])
            n = [r for r, keep in zip(native, held, strict=True) if keep]
            case = released["folds"][key]
            for arm, outcomes in (("reference", original), ("candidate", original if selected is None else bank[selected])):
                m, _ = recount(target, group_counts(target, n, outcomes[held]))
                saved = case[arm]
                error = max(error, *(abs(m[k] - saved[k]) for k in CHOICE_GUARDS))
                for field, name in (("DT", "DT_mean_mae_s"), ("RT", "RT_mean_mae_s"), ("C", "C_mean_mae")):
                    values = saved["curves"]
                    require(all(x["model"][field] is not None for x in values), "Missing scored model reports")
                    measured = mean(abs(x["model"][field] - x["human"][field]) for x in values)
                    error = max(error, abs(measured - saved[name]))
            item["held"] = {arm: {k:case[arm][k] for k in NORM_KEYS} for arm in ("reference", "candidate", "noise_only")}
            item["inside_limits"] = case["inside_limits"]
            item["better_than_noise"] = case["better_than_noise"]
        results[key] = item
    require(error < 1e-13, "Independent accumulation arithmetic differed")
    return dict(task=task, real_neural_paths=len(native), choice_results_replayed=90, max_absolute_error=error,
                released=lock["held_release"], qualified_source_folds=lock["qualified_source_folds"], folds=results)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--TRAIN-locks", type=Path, nargs=2, required=True)
    parser.add_argument("--held-results", type=Path, nargs=2, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    _, plan = registered(args.registration, args.sha256)
    tasks = {}
    for task, train, held in zip(TASKS, args.TRAIN_locks, args.held_results, strict=True):
        a, b = read(train), read(held)
        require(a["schema"] == b["schema"] == SCHEMA and a["task"] == b["task"] == task
                and a["registration"] == b["registration"] == bind(args.registration) and b["TRAIN_lock"] == bind(train),
                "The original verified TRAIN and held records differ")
        tasks[task] = dict(verify(task, plan, a, b), TRAIN_lock=bind(train), held_result=bind(held))
    result = save_new(new_path(args.output), dict(status="independently_recounted_accumulated_readout", source=bind(__file__),
        registration=bind(args.registration), tasks=tasks, recorded_at=now(), incumbent_promoted=False, goal_complete=False))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
