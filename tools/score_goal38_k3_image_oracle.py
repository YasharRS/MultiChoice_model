"""Score the verified K3 image-specific input diagnostic with a frozen observer."""

from argparse import ArgumentParser
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from tools.score_goal38_descriptive_native import (
    GOAL_WORK, SCHEMA as FULL_SCORE_SCHEMA, checked, choice_only, endpoints, joint,
    make_native, make_target, new_path, read_rows, require, fixed_score,
)
from tools.kaggle_parallel_vision import state_lock, write_json
from tools.protected_kinetic_api import bind, read, sha


TASK = "3class"
SCOPE = "same_cohort_target_informed_K3_R0_diagnostic_only"
REGISTRATION = "goal38_K3_image_oracle_score_registration_v1"
BANK = "verified_goal38_K3_image_oracle_R0_v1"


def identity(row):
    return row["source_id"], row["noise_level"], row["label"]


def arm(target, rows, fit, norms):
    native = make_native(list(rows.values()), target.k)
    scores = fixed_score(target, native, fit)
    metrics = choice_only(target, native.matrix)
    for key in ("DT_mean_mae_s", "RT_mean_mae_s", "C_mean_mae"):
        metrics[key] = scores[key]
    return dict(metrics=metrics, margin_scaled_joint=joint(metrics, norms),
                curves=scores["curves"], condition_groups=scores["condition_groups"],
                response_matrix=scores["native_response_matrix"],
                human_response_matrix=scores["human_response_matrix"],
                unique_native_responses=scores["unique_native_responses"],
                endpoint_errors=scores["endpoint_errors"])


def inputs(prep_ref, full_ref):
    prep_path = checked(prep_ref)
    prep = read(prep_path)
    proof_path = prep_path.with_name("package_validation_01.json")
    proof = read(proof_path)
    require(prep["schema"] == "goal38_K3_image_oracle_notebook_preparation_v1"
            and proof["status"] == "verified_prepared_not_submitted"
            and proof["preparation"] == prep_ref, "Independently verified oracle package required")
    runtime = read(checked(prep["preflight"]))
    oracle = read(checked(runtime["preparation"]))
    full = read(checked(full_ref))
    require(full["schema"] == FULL_SCORE_SCHEMA and full["goal"] == prep["goal"]
            and full["protocol"] == oracle["original_protocol"] and full["trials"] == oracle["original_trials"],
            "Match the original cohort, protocol and observation calibration")
    spec = full["tasks"][TASK]
    require(spec["reference"] == oracle["original_endpoint"], "The protected R0 archive differs")
    plan_ref = runtime["required_portable_members"]["oracle_input/plan.json"]
    plan = read(checked({key: plan_ref[key] for key in ("path", "sha256")}))
    items = [item for batch in plan["batches"] for item in batch["items"] if item is not None]
    old = endpoints(spec["reference"], TASK, set(range(540)))
    selected = {item["index"]: old[item["index"]] for item in items}
    require(len(items) == len(selected) == 60 and all(
        identity(item) == identity(selected[item["index"]])
        and item["parent_path"] == selected[item["index"]]["physical_native_path"] for item in items
    ), "Oracle items must match the exact protected R0 paths")
    keys = {identity(row) for row in selected.values()}
    original = read_rows(checked(full["trials"]))
    subset = [row for row in original if row["task"] == TASK and
              (row["source_id"], row["noise_level"], row["true_label_vision"]) in keys]
    trial_counts = Counter((row["source_id"], row["noise_level"], row["true_label_vision"]) for row in subset)
    require(len(original) == 25200 and len(subset) == 1200 and len(trial_counts) == 60
            and set(trial_counts.values()) == {20} and len({row["subject_id"] for row in subset}) == 20
            and set(Counter((n, c) for _, n, c in trial_counts).values()) == {4},
            "Original 20 people and balanced 60-stimulus support required")
    calibration = read(checked(spec["reference_fit"]))
    require(calibration["fit"]["status"] == "converged" and calibration["original_stimuli"] == 540,
            "Use the original full-corpus frozen K3 observer")
    target = make_target(subset, 3, norms=spec["norms"])
    receipt = dict(preparation=prep_ref, package_review=bind(proof_path), full_score_registration=full_ref,
                   source=bind(__file__), archived_endpoint=spec["reference"], frozen_observer=spec["reference_fit"],
                   original_observations=len(subset), original_stimuli=len(selected), margins=spec["norms"],
                   protected_R0=arm(target, selected, calibration["fit"], spec["norms"]))
    return receipt, target, selected, calibration["fit"]


def publish(output, record):
    output = new_path(output)
    with state_lock(output):
        require(not output.exists(), "Preserve the first exact diagnostic receipt")
        write_json(output, record)
    return bind(output)


def register(prep, full, output):
    start = time.process_time()
    receipt, _, _, _ = inputs(prep, full)
    return publish(output, dict(schema=REGISTRATION, scope=SCOPE, **receipt,
        recorded_at=datetime.now(timezone.utc).isoformat(), actual_process_seconds=time.process_time()-start,
        candidate_outcomes_read=False, new_observer_fits=0, candidate_eligible_as_final_model=False))


def score(registration, digest, bank_path, bank_digest, output):
    start = time.process_time()
    require(sha(registration) == digest and sha(bank_path) == bank_digest, "Exact locked score and verified bank required")
    lock, bank = read(registration), read(bank_path)
    expected, target, reference, fit = inputs(lock["preparation"], lock["full_score_registration"])
    require(lock["schema"] == REGISTRATION and lock["scope"] == SCOPE and lock["candidate_outcomes_read"] is False
            and all(lock[key] == value for key, value in expected.items()), "The registered diagnostic changed")
    require(bank["schema"] == BANK and bank["status"] == "verified" and bank["preparation"] == lock["preparation"]
            and bank["native_data_paths"] == 60, "Independently verified oracle and neutral replay bank required")
    protected = endpoints(bank["protected_endpoint"], TASK, set(reference))
    candidates = endpoints(bank["candidate_endpoint"], TASK, set(reference))
    require(protected == reference and all(
        identity(candidates[index]) == identity(old)
        and candidates[index]["paired_baseline_native_path"] == old["physical_native_path"]
        and all(candidates[index][key] == old[key] for key in ("slot", "native_seed", "repeat"))
        for index, old in reference.items()), "Native oracle pairing differs")
    candidate = arm(target, candidates, fit, lock["margins"])
    prior = lock["protected_R0"]
    change = {key: candidate["metrics"][key]-value if value is not None and candidate["metrics"][key] is not None else None
              for key, value in prior["metrics"].items()}
    fields = ("choice", "tie", "timeout")
    changed = sum(any(candidates[index][key] != old[key] for key in fields) for index, old in reference.items())
    return publish(output, dict(schema="goal38_K3_image_oracle_descriptive_score_v1", scope=SCOPE,
        status="scored_diagnostic", bank=bind(bank_path), registration=bind(registration),
        original_stimuli=60, original_observations=1200, native_repeats_per_image=1,
        changed_choice_states=changed, protected_R0=prior, candidate=candidate,
        candidate_minus_reference=change, new_observer_fits=0, candidate_eligible_as_final_model=False,
        held_generalization_established=False, goal_complete=False, actual_process_seconds=time.process_time()-start))


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name, inputs_required in (("register", ("preparation", "full-score")), ("score", ("registration", "bank"))):
        command = commands.add_parser(name)
        command.add_argument("--output", type=Path, required=True)
        for key in inputs_required:
            command.add_argument("--"+key, type=Path, required=True)
            command.add_argument("--"+key+"-sha256", required=True)
    args = parser.parse_args()
    if args.action == "register":
        result = register(dict(path=str(args.preparation.resolve()), sha256=args.preparation_sha256),
                          dict(path=str(args.full_score.resolve()), sha256=args.full_score_sha256), args.output)
    else:
        result = score(args.registration, args.registration_sha256, args.bank, args.bank_sha256, args.output)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
