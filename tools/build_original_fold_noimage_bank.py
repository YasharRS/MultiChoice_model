"""Freeze the original-fold noise-only behavior controls without held scoring."""

from argparse import ArgumentParser
import csv
import json
import math
import os
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

from behavioral.research.pooled_observation import PooledTarget, make_target
from behavioral.research.pooled_protocol import NOISES, fingerprint, sha, training_signature
from tools.kaggle_parallel_vision import now, state_lock, write_json
from tools.score_goal38_descriptive_native import no_image


ROOT = Path(__file__).resolve().parents[1]
GOAL = ROOT / "research/HUMAN_FIT_GOAL_20261112_v41.json"
WORK = ROOT.parent / "work/pooled_human_fit_20261112_v41"
PROTOCOL_SHA256 = "a66fc488cf004c2e5ac901cb6a610832ca799befbf8ab0bbff03d07472541518"
TASKS = {"3class": (3, 108, 10800), "4class": (4, 144, 14400)}
ENDPOINTS = ("choice_jsd", "accuracy", "DT", "RT", "C")
FIELDS = ("decision_time_s", "reaction_time_s", "confidence_0_100", "noise_level")
MASKS = ("valid_choice", "valid_DT", "valid_RT", "valid_C")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def bind(path):
    path = Path(path).resolve(strict=True)
    return {"path": str(path), "sha256": sha(path)}


def checked(reference):
    path = Path(reference["path"])
    require(bind(path) == reference, f"Bound input differs: {path.name}")
    return path


def read_own_train(path, task, grouping, fold):
    """Filter on group metadata before interpreting outcomes or validity flags."""
    require(grouping in ("source", "subject"), "Unknown original grouping")
    key = grouping + "_id"
    training = set(fold["train_ids"])
    held = set(fold["validation_ids"])
    require(bool(training) and bool(held) and not training & held, "TRAIN and held groups must be disjoint")
    rows = []
    held_count = 0
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        for raw in csv.DictReader(stream):
            if raw["task"] != task:
                continue
            if raw[key] in held:
                held_count += 1
                continue
            require(raw[key] in training, "Encountered a group outside the original partition")
            row = dict(raw)
            for field in FIELDS:
                row[field] = float(row[field]) if row[field] else float("nan")
            for field in ("true_label_vision", "choice_vision"):
                row[field] = int(row[field]) if row[field] else -1
            for field in MASKS:
                require(row[field] in ("True", "False"), "Original explicit endpoint masks required")
                row[field] = row[field] == "True"
            rows.append(row)
    require(held_count == fold["validation_rows"] and len(rows) == fold["train_rows"]
            and {row[key] for row in rows} == training
            and len({row["trial_id"] for row in rows}) == len(rows)
            and training_signature(rows) == fold["train_signature"], "Original ownTRAIN count or signature differs")
    return rows


def build_noise_map(target):
    require(sorted({group[0] for group in target.groups}) == list(NOISES), "Original five noise levels required")
    records = []
    for noise in NOISES:
        idx = [i for i, group in enumerate(target.groups) if group[0] == noise]
        require([target.groups[i][1] for i in idx] == list(range(target.k)), "Incomplete original class-by-noise support")
        response = target.matrix[idx].mean(axis=0)
        means = {name: float(values[idx].mean()) for name, values in target.means.items()}
        counts = {name: sum(values[i] for i in idx) for name, values in target.counts.items()}
        require(np.isfinite(response).all() and np.all(response >= 0) and abs(response.sum() - 1.) <= 1e-12
                and np.all(response[target.k:] == 0), "Invalid no-image response distribution")
        require(all(math.isfinite(value) for value in means.values()) and 0 < means["DT"] <= means["RT"]
                and 0 <= means["C"] <= 100 and all(value > 0 for value in counts.values()), "Invalid behavioral means")
        records.append(dict(noise=noise, response=response.tolist(), means=means, valid_TRAIN_counts=counts))
    return records


def predict_conditions(records, groups):
    """Predict from known noise alone, applying identical predictions to every class."""
    by_noise = {record["noise"]: record for record in records}
    selected = [by_noise[noise] for noise, _ in groups]
    responses = np.array([row["response"] for row in selected])
    means = {name: np.array([row["means"][name] for row in selected]) for name in ("DT", "RT", "C")}
    return responses, means


def verify_legacy_parity(target, records):
    """Compare to the historical helper using synthetic responses, without held data."""
    responses, means = predict_conditions(records, target.groups)
    synthetic = PooledTarget([], target.k, target.groups, responses, means, {}, target.norms)
    legacy = no_image(synthetic, target)
    require(np.array_equal(legacy["response_matrix"], responses)
            and all(error == 0. for error in legacy["metrics"].values()), "Historical no-image helper disagrees")


def build(goal):
    goal_path = Path(goal)
    goal_data = json.loads(goal_path.read_text(encoding="utf-8"))
    reference = goal_data["original_protocol"]
    require(reference["sha256"] == PROTOCOL_SHA256, "Original protocol SHA required")
    protocol = json.loads(checked(reference).read_text(encoding="utf-8"))
    trials = dict(path=protocol["dataset"]["trials_path"], sha256=protocol["dataset"]["trials_sha256"])
    trials_path = checked(trials)
    require(set(protocol["tasks"]) == set(TASKS), "Original two tasks required")
    results = {}
    for task, (k, sources, observations) in TASKS.items():
        specification = protocol["tasks"][task]
        require(specification["human_rows"] == observations and specification["subjects"] == 20
                and specification["sources"] == sources and len(specification["classes"]) == k
                and set(specification["folds"]) == {"source", "subject"}, "Original cohort metadata differs")
        contexts = {}
        for grouping in ("source", "subject"):
            folds = specification["folds"][grouping]
            fold_map = specification["fold_maps"][grouping]
            require([fold["fold"] for fold in folds] == list(range(5)), "Original five folds required")
            require(sum(fold["validation_rows"] for fold in folds) == observations, "Held fold metadata does not cover the cohort")
            for fold in folds:
                number = fold["fold"]
                held = {name for name, group in fold_map.items() if group == number}
                require(held == set(fold["validation_ids"]) and set(fold_map) - held == set(fold["train_ids"])
                        and fold["train_rows"] + fold["validation_rows"] == observations, "Original fold metadata differs")
                margins = fold["human_human_margins"]
                require(set(margins) == set(ENDPOINTS)
                        and all(math.isfinite(value) and value > 0 for value in margins.values())
                        and fold["bootstrap"]["iterations"] == 200
                        and fold["bootstrap"]["sampling_pool"] == "TRAIN outcomes only", "Original human–human margins required")
                rows = read_own_train(trials_path, task, grouping, fold)
                target = make_target(rows, k, norms=fold["norms"])
                records = build_noise_map(target)
                verify_legacy_parity(target, records)
                counts = {name: sum(values) for name, values in target.counts.items()}
                require(len(target.rows) == len(rows) and all(value == len(rows) for value in counts.values()),
                        "Original all-endpoint validity differs")
                contexts[f"{grouping}_{number}"] = dict(
                    grouping=grouping, fold=number, ownTRAIN_signature=fold["train_signature"],
                    partition_membership_sha256=fingerprint([fold["train_ids"], fold["validation_ids"]]),
                    train_rows=len(rows), held_rows_count_from_metadata=fold["validation_rows"],
                    valid_TRAIN_counts=counts, human_human_margins=margins, original_norms=fold["norms"],
                    original_accuracy_margin=fold["accuracy_margin"], noise_map=records,
                    noise_map_sha256=fingerprint(records), historical_helper_parity=True,
                )
        results[task] = dict(observations=observations, stimuli=sources * len(NOISES),
                             response_order=[*specification["classes"], "tie", "timeout"], contexts=contexts)
    require(bind(trials_path) == trials, "Trial source changed while the comparator bank was being built")
    return dict(
        schema="original_fold_ownTRAIN_noise_only_behavior_control_v1", status="TRAIN_controls_frozen",
        recorded_at=now(), source=bind(Path(__file__)), goal=bind(goal_path), protocol=reference, trials=trials,
        policy="Balanced ownTRAIN class-by-noise means and response distributions, averaged equally across classes at each known noise level.",
        training_weighting="Original make_target with separate observed endpoint masks and balanced subject/source weights.",
        held_outcomes_parsed_within_context=False, held_behavior_scored=False, native_paths=0, parameter_fits=0,
        context_count=sum(len(task["contexts"]) for task in results.values()),
        total_observations=sum(task["observations"] for task in results.values()), tasks=results,
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    require(output.is_relative_to(WORK.resolve()) and output.name == "bank.json", "Use a fresh Goal41 work folder and bank.json")
    with state_lock(output):
        require(not output.exists(), "Comparator bank already exists; preserve the frozen output")
        result = build(GOAL)
        write_json(output, result)
        saved = json.loads(output.read_text(encoding="utf-8"))
        require(saved == result, "Serialized comparator bank differs")
        print(json.dumps(dict(output=bind(output), contexts=saved["context_count"], observations=saved["total_observations"])))


if __name__ == "__main__":
    main()
