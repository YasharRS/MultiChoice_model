"""Score the registered fixed-clock recurrence attribution on the original held folds."""

from argparse import ArgumentParser
from collections import defaultdict
import csv
from functools import lru_cache
import json
from pathlib import Path
from types import SimpleNamespace

from tools.validate_goal38_reporting_folds import CONTEXTS, TASKS, checked, load_registration, require
import numpy as np

from behavioral.pilot.observation import balanced_weights, choice_matrix
from behavioral.research.pooled_observation import endpoint_valid, truth
from behavioral.research.pooled_protocol import training_signature
from tools.compare_goal38_sensory_reporting import DT_MS, WINDOW_MS, sensory_features
from tools.kaggle_parallel_vision import now, state_lock, write_json
from tools.protected_kinetic_api import bind, read, sha
from tools.replay_goal38_fixed_reporting_repeats import rows
from tools.score_goal38_descriptive_native import choice_only


REGISTRATION_SCHEMA = "goal38_paired_recurrence_behavioral_review_registration_v1"
VERIFIED_BANK_SCHEMA = "verified_goal38_paired_recurrence_R3_v1"
LOCK_SCHEMA = "goal38_paired_recurrence_choice_TRAIN_lock_v1"
ARMS = ("ON", "OFF", "direct_sensory_dose", "protected_reference_R3")
METRICS = ("choice_jsd", "accuracy_mae", "max_response_bias", "tie_fraction", "timeout_fraction")
REPEATS = (0, 1, 2)


def artifact(output, payload):
    output = Path(output).resolve()
    require(output.parent.is_dir(), "Output directory must already exist")
    with state_lock(output):
        require(not output.exists(), "Preserve the previous immutable score or lock")
        write_json(output, payload)
    return bind(output)


def inputs(registration_path, registration_sha, bank_path, bank_sha):
    registration_path, bank_path = Path(registration_path).resolve(), Path(bank_path).resolve()
    require(sha(registration_path) == registration_sha and sha(bank_path) == bank_sha,
            "Exact behavioral review registration and verified bank digests required")
    reg, bank = read(registration_path), read(bank_path)
    require(reg["schema"] == REGISTRATION_SCHEMA
            and reg["status"] == "registered_after_nominal_controls_before_new_native_results_and_held_scoring"
            and reg["human_outcomes_opened"] is False and reg["new_native_outputs_opened"] is False
            and reg["fitting_performed"] is False and reg["training_new_human_connector"] is False,
            "The pre-outcome behavioral review registration is required")
    require(bank["schema"] == VERIFIED_BANK_SCHEMA and bank["status"] == "verified"
            and bank["preparation"] == reg["preparation"] and bank["source"] == reg["code"]["native_verifier"]
            and bank["human_outcomes_used"] is False and bank["behavioral_fits_run"] == 0
            and bank["final_R10"] is False and bank["native_paths"] == 3180
            and len(bank["jobs"]) == 6 and all(row["version"] == 1 for row in bank["jobs"])
            and {row["ref"] for row in bank["jobs"]} == {row["ref"] for row in read(checked(reg["server_submission"]))["jobs"]},
            "All six verified original exact-version shards are required")
    expected = reg["original_fold_registration"]
    original = load_registration(checked(expected), expected["sha256"])
    require(original["trials"] == reg["original_trial_file_identity"] and original["protocol"] == reg["protocol"],
            "Original human cohort and fold identity changed")
    return reg, bank, original


def validated_response(value, k):
    c, t, o = value["choice"], value["tie"], value["timeout"]
    require(type(c) is int and -1 <= c < k and type(t) is bool and type(o) is bool
            and (not t and not o if c >= 0 else t != o),
            "A scored path requires a unique winner, positive tie, or timeout")
    return dict(choice=c, tie=t, timeout=o)


def paired_views(task, bank_task, original):
    k, n = int(task[0]), TASKS[task]
    pairs = rows(bank_task["pairs"])
    reference = sorted((row for row in rows(original["tasks"][task]["endpoints"]) if row["repeat"] in REPEATS),
                       key=lambda row: (row["repeat"], row["index"]))
    require(len(pairs) == len(reference) == bank_task["native_pairs"] == n * len(REPEATS)
            and sum(row["cached_OFF"] for row in pairs) == bank_task["cached_OFF"] == (600 if k == 4 else 0),
            "Incomplete paired stimulus or cached-OFF coverage")
    edges_ms = np.rint(np.linspace(50., 50. + WINDOW_MS, 31) / DT_MS) * DT_MS - 50.

    @lru_cache(maxsize=None)
    def dose_responses(path, digest):
        with np.load(checked({"path": path, "sha256": digest}), allow_pickle=False) as z:
            rates = z["input_evidence"] * float(z["gain_hz"])
        require(rates.shape == (20, 30, k) and np.max(rates) * DT_MS / 1000. <= 1,
                "Unexpected physical Hz program in the paired bank")
        _, c, t, o = sensory_features(rates, edges_ms, np.full(20, WINDOW_MS))
        return tuple(dict(choice=int(a), tie=bool(b), timeout=bool(d)) for a,b,d in zip(c,t,o,strict=True))

    views = []
    for i, (item, base) in enumerate(zip(pairs, reference, strict=True)):
        on, off = item["original_ON"], item["OFF_physical"]
        require((item["repeat"], item["index"]) == divmod(i, n)
                and all(item[key] == base[key] for key in ("index", "repeat", "label", "noise_level", "source_id"))
                and base["physical_native_path"] == on
                and off["version"] == on["version"] == 1
                and off["slot"] == on["slot"] and off["seed"] == on["seed"]
                and base["setting"]["window_ms"] == WINDOW_MS,
                "Source, labels, physical slots or repeat alignment changed")
        binding = item["original_ON_activity"]
        direct = dose_responses(binding["path"], binding["sha256"])[on["slot"]]
        outcomes = dict(ON=item["ON_response"], OFF=item["OFF_response"],
                        direct_sensory_dose=direct, protected_reference_R3=base)
        views.append(dict(index=item["index"], repeat=item["repeat"], source_id=item["source_id"],
                          label=item["label"], noise_level=item["noise_level"],
                          outcomes={name:validated_response(response, k) for name,response in outcomes.items()}))
    return views


def human_subset(path, task, grouping, allowed):
    """Project only the selected fold membership into parsed outcome records."""
    group_key = grouping + "_id"
    selected = []
    with Path(path).open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["task"] != task or row[group_key] not in allowed:
                continue
            for name in ("decision_time_s", "reaction_time_s", "confidence_0_100", "noise_level"):
                row[name] = float(row[name]) if row[name] != "" else float("nan")
            for name in ("true_label_vision", "choice_vision"):
                row[name] = int(row[name]) if row[name] != "" else -1
            for name in ("valid_choice", "valid_DT", "valid_RT", "valid_C"):
                require(row[name] in ("True", "False"), "Explicit original outcome validity flag required")
                row[name] = truth(row[name])
            selected.append(row)
    return selected


def human_choices(selected, k):
    eligible = [row for row in selected if endpoint_valid(row, "choice")]
    all_groups = sorted({(float(row["noise_level"]), int(row["true_label_vision"])) for row in selected})
    require(eligible and all(0 <= row["choice_vision"] < k and 0 <= row["true_label_vision"] < k for row in eligible),
            "Original choice categories outside this task")
    groups, matrix = choice_matrix(eligible, k, True, balanced_weights(eligible, True))
    require(groups == all_groups and np.isfinite(matrix).all(), "An original class/noise choice cell is missing")
    return SimpleNamespace(k=k, groups=groups, matrix=matrix, valid=len(eligible))


def noise_only_model(target):
    return {str(level): np.mean(target.matrix[[j for j,g in enumerate(target.groups) if g[0] == level]], axis=0).tolist()
            for level in sorted({g[0] for g in target.groups})}


def native_choices(views, target, arm):
    selected = [dict(r, **r["outcomes"][arm]) for r in views]
    groups, matrix = choice_matrix(selected, target.k, False, balanced_weights(selected, False))
    require(groups == target.groups and np.isfinite(matrix).all(), "Native and human condition support differs")
    return matrix


def report(views, target, noise_only, margins):
    matrices = {arm: native_choices(views, target, arm) for arm in ARMS}
    matrices["ownTRAIN_noise_only"] = np.asarray([noise_only[str(level)] for level,_ in target.groups])
    result = {}
    for name, matrix in matrices.items():
        require(matrix.shape == target.matrix.shape and np.isfinite(matrix).all() and np.all(matrix >= 0)
                and np.allclose(matrix.sum(1), 1., atol=1e-12, rtol=0), "Invalid balanced response matrix")
        metrics = choice_only(target, matrix)
        accuracy = matrix[np.arange(len(target.groups)), [g[1] for g in target.groups]]
        result[name] = dict(metrics=metrics, response_matrix=matrix.tolist(), accuracy_by_cell=accuracy.tolist(),
                            signed_response_bias_by_choice=(matrix-target.matrix).mean(axis=0).tolist(),
                            unique_decision_fraction=float(matrix[:, :target.k].sum(axis=1).mean()),
                            original_margins_pass=dict(choice_jsd=metrics["choice_jsd"] <= margins["choice_jsd"],
                                                       accuracy_mae=metrics["accuracy_mae"] <= margins["accuracy"]))
    contrasts = {}
    for left,right in (("OFF", "ON"), ("ON", "direct_sensory_dose"), ("OFF", "direct_sensory_dose"),
                       ("ON", "protected_reference_R3"), ("OFF", "protected_reference_R3"),
                       ("ON", "ownTRAIN_noise_only"), ("OFF", "ownTRAIN_noise_only")):
        contrasts[f"{left}_minus_{right}"] = {m:result[left]["metrics"][m]-result[right]["metrics"][m] for m in METRICS}
    return dict(cells=[list(g) for g in target.groups], human_response_matrix=target.matrix.tolist(),
                valid_human_choices=target.valid, original_margins=margins, arms=result, error_contrasts=contrasts,
                changed_paired_paths=sum(r["outcomes"]["ON"] != r["outcomes"]["OFF"] for r in views))


def select_native(views, grouping, ids):
    return [r for r in views if grouping == "subject" or r["source_id"] in ids]


def prepare(registration, registration_sha, bank_path, bank_sha, output):
    _, bank, original = inputs(registration, registration_sha, bank_path, bank_sha)
    protocol = read(checked(original["protocol"]))["tasks"]
    trials = checked(original["trials"])
    tasks = {}
    for task, k in ((task, int(task[0])) for task in TASKS):
        views = paired_views(task, bank["tasks"][task], original)
        folds = {}
        for grouping, number in sorted(CONTEXTS):
            spec = protocol[task]["folds"][grouping][number]
            train_ids, held_ids = set(spec["train_ids"]), set(spec["validation_ids"])
            require(not train_ids & held_ids, "Original TRAIN and held identifiers overlap")
            train = human_subset(trials, task, grouping, train_ids)
            require(len(train) == spec["train_rows"] and training_signature(train) == spec["train_signature"],
                    "Original ownTRAIN rows changed")
            target = human_choices(train, k)
            noise_only = noise_only_model(target)
            margins = dict(choice_jsd=spec["norms"]["choice_jsd"], accuracy=spec["accuracy_margin"])
            native = select_native(views, grouping, train_ids)
            folds[f"{grouping}_{number}"] = dict(train_signature=spec["train_signature"], train_rows=len(train),
                                               ownTRAIN_noise_only=noise_only, margins=margins,
                                               train_native_paths=len(native), TRAIN=report(native, target, noise_only, margins))
        tasks[task] = dict(folds=folds, native_paths=len(views), views=views)
    return artifact(output, dict(schema=LOCK_SCHEMA, status="locked_ownTRAIN_before_held_choice_scoring", recorded_at=now(),
                                source=bind(__file__), registration=bind(registration), bank=bind(bank_path), tasks=tasks,
                                choice_parameters_fitted=0, held_outcomes_used=False, neural_repeats=list(REPEATS)))


def evaluate(lock_path, lock_sha, output):
    lock_path = Path(lock_path).resolve()
    lock = read(lock_path)
    require(sha(lock_path) == lock_sha and lock["schema"] == LOCK_SCHEMA
            and lock["status"] == "locked_ownTRAIN_before_held_choice_scoring" and lock["source"] == bind(__file__)
            and lock["held_outcomes_used"] is False and lock["choice_parameters_fitted"] == 0,
            "Exact sealed original ownTRAIN choice lock required before held scoring")
    registration, bank = lock["registration"], lock["bank"]
    _, verified, original = inputs(checked(registration), registration["sha256"], checked(bank), bank["sha256"])
    protocol = read(checked(original["protocol"]))["tasks"]
    trials = checked(original["trials"])
    tasks = {}
    for task, k in ((task, int(task[0])) for task in TASKS):
        spec = lock["tasks"][task]
        require(spec["native_paths"] == len(spec["views"]) == verified["tasks"][task]["native_pairs"]
                and set(spec["folds"]) == {f"{g}_{i}" for g,i in CONTEXTS}, "Immutable TRAIN coverage differs")
        folds = {}
        for grouping, number in sorted(CONTEXTS):
            fold = protocol[task]["folds"][grouping][number]
            context = f"{grouping}_{number}"
            stored = spec["folds"][context]
            require(stored["train_signature"] == fold["train_signature"]
                    and stored["margins"] == dict(choice_jsd=fold["norms"]["choice_jsd"], accuracy=fold["accuracy_margin"]),
                    "Frozen TRAIN identity or original margins differ")
            held_ids = set(fold["validation_ids"])
            held = human_subset(trials, task, grouping, held_ids)
            require(len(held) == fold["validation_rows"], "Original held row count changed")
            native = select_native(spec["views"], grouping, held_ids)
            target = human_choices(held, k)
            folds[context] = dict(held_observations=len(held), paired_native_paths=len(native),
                                  **report(native, target, stored["ownTRAIN_noise_only"], stored["margins"]))
        summaries = {}
        for grouping in ("source", "subject"):
            subset = [folds[f"{grouping}_{i}"] for i in range(5)]
            summaries[grouping] = {
                arm:dict(mean_metrics={m:float(np.mean([r["arms"][arm]["metrics"][m] for r in subset])) for m in METRICS},
                         folds_both_choice_margins=int(sum(all(r["arms"][arm]["original_margins_pass"].values()) for r in subset)))
                for arm in (*ARMS, "ownTRAIN_noise_only")
            }
        tasks[task] = dict(folds=folds, summaries=summaries, native_paths=spec["native_paths"])
    return artifact(output, dict(schema="goal38_paired_recurrence_fixed_clock_choice_result_v1",
                                status="paired_held_choice_comparison", recorded_at=now(), source=bind(__file__),
                                TRAIN_lock=bind(lock_path), tasks=tasks, held_used_for_fitting=False,
                                choice_parameters_fitted=0, continuous_outcomes_scored=False,
                                adaptive_same_cohort_internal_validation=True, final_R10=False, goal_complete=False))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    train = commands.add_parser("prepare")
    train.add_argument("--registration", type=Path, required=True)
    train.add_argument("--registration-sha256", required=True)
    train.add_argument("--bank", type=Path, required=True)
    train.add_argument("--bank-sha256", required=True)
    score = commands.add_parser("score")
    score.add_argument("--TRAIN-lock", type=Path, required=True)
    score.add_argument("--TRAIN-lock-sha256", required=True)
    for cmd in (train, score):
        cmd.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = (prepare(args.registration,args.registration_sha256,args.bank,args.bank_sha256,args.output)
              if args.stage == "prepare" else evaluate(args.TRAIN_lock,args.TRAIN_lock_sha256,args.output))
    print(json.dumps(result))

