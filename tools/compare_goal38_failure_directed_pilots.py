"""Compare independently verified Goal 38 pilot trajectories on original source_0 TRAIN."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import time

for thread_option in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                      "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[thread_option] = "1"

import numpy as np
from threadpoolctl import threadpool_limits

from behavioral.pilot.observation import make_native
from behavioral.research.pooled_observation import endpoint_valid, make_target
from behavioral.research.pooled_protocol import training_signature
from tools.audit_goal38_paired_recurrence_train_variability import disagreement
from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.fit_goal38_accumulated_wang import endpoints, fit_observer
from tools.fit_goal38_paired_recurrence_observers import (
    DWELL_MS, EXPOSURE_MS, STEP_MS, WINDOW_MS, causal_bank, registered_boundaries, score_one,
)
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.score_goal38_descriptive_native import NORM_KEYS, choice_only, joint, no_image
from tools.score_goal38_paired_recurrence_choice import human_subset
from tools.validate_goal38_reporting_folds import WORK, checked, require


ROOT = Path(__file__).resolve().parents[1]
GOAL = WORK / "pooled_human_fit_20261111_v38"
CURRENT = ROOT / "research" / "GOAL38_DESCRIPTIVE_READOUT_RESUMPTION_20261111.json"
LOCK_SCHEMA = "goal38_failure_directed_paired_ownTRAIN_registration_v1"
BANKS = {
    "3class": ("verified_goal38_K3_t11_pool_common_R3_v1", 450, 3000),
    "4class": ("goal38_K4_dominance_verified_native_R3_v1", 1680, 11200),
}
ARMS = ("reference", "candidate")
CHOICE_GUARDS = ("choice_jsd", "accuracy_mae", "max_response_bias", "tie_fraction", "timeout_fraction")
NOISES = {.68, .74, .80, .86, .92}


def new_path(path):
    path = path.resolve()
    require(path.is_relative_to(GOAL.resolve()) and not path.exists(), "Use a fresh scoped Goal 38 path")
    return path


def register(output):
    project = read(CURRENT)["failure_directed_native_pilots"]
    original = read(GOAL / "reporting_original_folds_registration_01.json")
    require(original["status"] == "locked_original_folds", "Expected sealed original protocol")
    checked(original["trials"])
    protocol = read(checked(original["protocol"]))["tasks"]
    preparations = {task: project[key]["pilot"]["preparation"]
                    for task, key in (("3class", "k3"), ("4class", "k4"))}
    k3 = read(checked(project["k3"]["inputs"]))
    local = read(checked(k3["local_bindings"]))["paths"]
    require(len(local) == 450 and {row["source_id"] for row in local} <=
            set(protocol["3class"]["folds"]["source"][0]["train_ids"]), "K3 pairing scope differs")
    require(all(read(checked(ref))["held_outcomes_read"] is False
                for task, ref in preparations.items() if task == "4class"),
            "K4 preparation cannot depend on held outcomes")
    recurrence = ROOT / "research" / "GOAL38_PAIRED_RECURRENCE_BEHAVIORAL_REVIEW_20261111.json"
    bounds = registered_boundaries(read(recurrence), "4class")
    return save_new(new_path(output), dict(
        schema=LOCK_SCHEMA, status="locked_before_new_native_outcome_scoring", source=bind(__file__),
        trials=original["trials"], protocol=original["protocol"], preparations=preparations,
        k3_input=project["k3"]["inputs"], k4_choice_gate=project["k4"]["cpu_registration"],
        k4_causal_control_registration=bind(recurrence),
        k4_shared_boundary=bounds["ON"], k4_exposure_ms=EXPOSURE_MS, k4_dwell_ms=DWELL_MS,
        k4_step_ms=STEP_MS, k4_cutoff_ms=WINDOW_MS,
        observer=dict(family="existing shared empirical time and numeric confidence",
                      both_arms_same_freedom=True, confidence="parametric",
                      independent_per_arm=True, max_nfev_per_stage=2000, watchdog_seconds_per_stage=30),
        scope="Paired ownTRAIN diagnostics, no outer held scoring or new candidate selection",
        no_image="Matched ownTRAIN noise-only control, averaged equally across classes within noise",
        reference="Actual archived t11 or W0 ON trajectories with matched original seed and slot",
        timing="K3 uses its original locked policy. K4 uses the same existing ON control "
               "boundary for both causal trajectories. The K4 fixed-clock gate remains separate.",
        endpoints=list(NORM_KEYS), human_outcomes_opened=False, recorded_at=now()))


def read_bank(path, digest, task, lock):
    bank_ref = bind(path)
    require(bank_ref["sha256"] == digest, "An exact native-bank digest is required")
    bank = read(path)
    schema, expected, _ = BANKS[task]
    require(bank["schema"] == schema and bank["status"] == "verified"
            and bank["human_outcomes_used"] is False, "Independent native verification required")
    if task == "3class":
        require(bank["preparation"] == lock["preparations"][task]
                and bank["complete_original_pairs"] == expected and bank["actual_technical_anchor_data_paths"] == 0,
                "K3 native proof differs from registered pilot")
        with checked(bank["pairs"]).open(encoding="utf-8") as stream:
            pairs = [json.loads(line) for line in stream]
    else:
        verified = read(checked(bank["registration"]))
        require(verified["preparation"] == lock["preparations"][task]
                and bank["native_paths"] == expected and bank["technical_anchors_used_as_data"] == 0,
                "K4 native proof differs from registered pilot")
        pairs = bank["pairs"]
    require(len(pairs) == expected and len({(row["index"], row["repeat"]) for row in pairs}) == expected,
            "Exact unique paths required for all three paired repeats")
    return pairs, bank_ref


def native_arms(pairs, task, lock):
    fields = ("index", "repeat", "source_id", "noise_level", "label")
    base = [{field: pair[field] for field in fields} for pair in pairs]
    if task == "3class":
        return {arm: [dict(row, **pair[arm]) for row, pair in zip(base, pairs, strict=True)]
                for arm in ARMS}
    boundary = registered_boundaries(read(checked(lock["k4_causal_control_registration"])), task)["ON"]
    require(boundary == lock["k4_shared_boundary"] and
            (EXPOSURE_MS, DWELL_MS, STEP_MS, WINDOW_MS) == tuple(
                lock[f"k4_{field}_ms"] for field in ("exposure", "dwell", "step", "cutoff")),
            "Registered common K4 causal readout differs")
    activity = [dict(original_ON_activity=row["baseline_activity"], original_ON=row["baseline"],
                     OFF_activity=row["measured_candidate"]["activity"], OFF_physical=row["measured_candidate"]["path"])
                for row in pairs]
    decoded = causal_bank(activity, task, {"ON": boundary, "OFF": boundary})
    return {arm: endpoints(base, measured) for arm, measured in zip(ARMS, decoded, strict=True)}


def image_key(row, human=False):
    return row["source_id"], row["noise_level"], row["true_label_vision" if human else "label"]


def original_target(lock, task, pairs):
    k = int(task[0])
    expected = BANKS[task][2]
    fold = read(checked(lock["protocol"]))["tasks"][task]["folds"]["source"][0]
    images = defaultdict(set)
    for row in pairs:
        images[image_key(row)].add(row["repeat"])
    sources = {key[0] for key in images}
    require(sources <= set(fold["train_ids"]) and not sources.intersection(fold["validation_ids"])
            and len(images) * 20 == expected and all(r == {0, 1, 2} for r in images.values())
            and all({key[1] for key in images if key[0] == source} == NOISES for source in sources),
            "Scope differs from the exact registered ownTRAIN image groups")
    human = human_subset(checked(lock["trials"]), task, "source", sources)
    counts = Counter(image_key(row, True) for row in human)
    require(len(human) == expected and set(counts) == set(images) and set(counts.values()) == {20}
            and len({(image_key(row, True), row["subject_id"]) for row in human}) == expected
            and len({row["subject_id"] for row in human}) == 20, "Original trial cohort or image coverage differs")
    sig = training_signature(human)
    if task == "4class":
        require(sources == set(fold["train_ids"]) and expected == fold["train_rows"]
                and sig == fold["train_signature"], "K4 full original ownTRAIN signature changed")
    norms = dict(fold["norms"], accuracy=fold["accuracy_margin"])
    target = make_target(human, k, norms=norms)
    require(len(target.rows) == expected and len(target.groups) == k * len(NOISES)
            and np.isfinite(target.matrix).all(), "A required original class/noise target is missing")
    return target, sig, norms


def variability(target, model):
    counts = {arm: defaultdict(Counter) for arm in ("human", *ARMS)}
    for row in target.rows:
        if endpoint_valid(row, "choice"):
            counts["human"][image_key(row, True)][row["choice_vision"]] += 1
    for arm in ARMS:
        for row in model[arm]:
            response = row["choice"] if row["choice"] >= 0 else target.k + int(not row["tie"])
            counts[arm][image_key(row)][response] += 1
    require(all(counts[arm].keys() == counts["human"].keys() for arm in ARMS), "Response identities differ")
    return {arm: float(np.mean([disagreement(np.array(list(value.values()))) for value in values.values()]))
            for arm, values in counts.items()}


def score_pilot(registration, digest, bank_path, bank_digest, task, output):
    lock_ref = bind(registration)
    lock = read(registration)
    require(lock_ref["sha256"] == digest and lock["schema"] == LOCK_SCHEMA and lock["source"] == bind(__file__)
            and lock["status"] == "locked_before_new_native_outcome_scoring"
            and lock["human_outcomes_opened"] is False, "An exact prospective observer lock is required")
    output = new_path(output)
    pairs, bank_ref = read_bank(bank_path, bank_digest, task, lock)
    model = native_arms(pairs, task, lock)
    target, sig, norms = original_target(lock, task, pairs)
    output.mkdir(parents=True)
    scores = {}
    for arm in ARMS:
        raw = make_native(model[arm], target.k)
        with reserve(WORK / "cpu_fit_slots", timeout=30), threadpool_limits(limits=1):
            start = time.thread_time()
            try:
                fit = fit_observer(target, raw)
            except (RuntimeError, FloatingPointError) as exc:
                fit = dict(status="invalid", error=str(exc), exception=type(exc).__name__)
            elapsed = time.thread_time() - start
        metrics = score_one(target, model[arm], fit, norms)
        scores[arm] = dict(fit=fit, metrics=metrics, charged_cpu_seconds=elapsed)
        save_new(output / (arm + ".json"), scores[arm])
        print(f"{task} {arm} {fit['status']}", flush=True)
    null = no_image(target, target)
    null["metrics"]["joint"] = joint(null["metrics"], norms)
    reference, candidate = (scores[arm]["metrics"] for arm in ARMS)
    guards = {key: candidate[key] <= reference[key] + 1e-12 for key in CHOICE_GUARDS}
    improvements = {
        key: (None if candidate[key] is None or reference[key] is None else candidate[key] - reference[key])
        for key in NORM_KEYS
    }
    per_repeat = {
        str(repeat): {arm: choice_only(target, make_native(
            [row for row in model[arm] if row["repeat"] == repeat], target.k).matrix) for arm in ARMS}
        for repeat in range(3)
    }
    return save_new(output / "comparison.json", dict(
        schema="goal38_failure_directed_paired_ownTRAIN_comparison_v1", status="paired_ownTRAIN_diagnostic",
        registration=lock_ref, native_bank=bank_ref, source=bind(__file__), task=task, norms=norms,
        original_human_rows=len(target.rows), human_train_signature=sig, actual_paired_paths=len(pairs),
        arms=scores, no_image=null, candidate_minus_reference=improvements, choice_guards=guards,
        per_repeat_choices=per_repeat, within_image_pair_disagreement=variability(target, model),
        uncertainty_scope="Human values compare distinct people. Native values compare three actual matched slots.",
        held_outcomes_used=False, human_fit_accepted=False, final_R10=False, recorded_at=now()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    reg = actions.add_parser("register")
    reg.add_argument("--output", type=Path, required=True)
    score = actions.add_parser("score")
    score.add_argument("--registration", type=Path, required=True)
    score.add_argument("--sha256", required=True)
    score.add_argument("--bank", type=Path, required=True)
    score.add_argument("--bank-sha256", required=True)
    score.add_argument("--task", choices=BANKS, required=True)
    score.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "register":
        print(register(args.output))
    else:
        print(score_pilot(args.registration, args.sha256, args.bank, args.bank_sha256, args.task, args.output))
