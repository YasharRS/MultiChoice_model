"""Compare the verified K4 image-specific input diagnostic with its frozen observer."""

from argparse import ArgumentParser
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from tools.protected_kinetic_api import bind, read, sha
from tools.score_goal38_descriptive_native import ROOT, SCHEMA as FULL_SCORE, checked, endpoints, make_target, read_rows, require
from tools.score_goal38_k3_image_oracle import arm, identity, publish


TASK = "4class"
COUNT = 80
SCOPE = "same_cohort_target_informed_K4_R0_diagnostic_only"
REGISTRATION = "goal38_K4_image_oracle_score_registration_v1"
BANK = "verified_goal38_K4_image_oracle_R0_v1"


def inputs(preparation, full_registration):
    path = checked(preparation)
    prep = read(path)
    validation_path = path.with_name("package_validation_01.json")
    validation = read(validation_path)
    require(prep["schema"] == "goal38_K4_image_oracle_notebook_preparation_v1"
            and prep["expected_version"] == 1 and prep["native_paths_planned"] == COUNT
            and validation["status"] == "verified_offline_not_submitted"
            and validation["preparation"] == preparation and validation["raw_human_data_included"] is False,
            "Require the exact independently verified portable K4 package")
    original = read(checked(prep["input_preparation"]))
    full = read(checked(full_registration))
    require(full["schema"] == FULL_SCORE and full["goal"] == bind(ROOT/"research/HUMAN_FIT_GOAL_20261111_v38.json")
            and full["trials"] == original["original_trials"] and full["protocol"] == original["original_protocol"],
            "Match original cohort and protocol without using later fits")
    spec = full["tasks"][TASK]
    require(spec["reference"] == original["original_endpoint"], "The original R10 repeat-zero archive differs")
    portable_plan, = (item for item in original["portable_files"] if Path(item["path"]).name == "plan.json")
    plan = read(checked(portable_plan))
    require(plan["schema"] == "goal38_K4_image_oracle_packed_plan_v1" and len(plan["batches"]) == 8,
            "Require the preregistered packed K4 stimuli")
    items = [item for batch in plan["batches"] for item in batch["items"] if item is not None]
    protected = endpoints(spec["reference"], TASK, set(range(720)))
    selected = {item["index"]: protected[item["index"]] for item in items}
    require(len(items) == len(selected) == COUNT and all(
        identity(item) == identity(selected[item["index"]])
        and item["parent_path"] == selected[item["index"]]["physical_native_path"] for item in items
    ), "Require all 80 exact protected R0 pairs")
    stimulus_keys = {identity(row) for row in selected.values()}
    all_trials = read_rows(checked(full["trials"]))
    trials = [row for row in all_trials if row["task"] == TASK
              and (row["source_id"], row["noise_level"], row["true_label_vision"]) in stimulus_keys]
    repetitions = Counter((row["source_id"], row["noise_level"], row["true_label_vision"]) for row in trials)
    require(len(all_trials) == 25200 and len(trials) == COUNT*20 and len(repetitions) == COUNT
            and set(repetitions.values()) == {20} and len({row["subject_id"] for row in trials}) == 20
            and set(Counter((n, c) for _, n, c in repetitions).values()) == {4},
            "Require original balanced 20-person support for the 80 stimuli")
    observer = read(checked(spec["reference_fit"]))
    require(observer["fit"]["status"] == "converged" and observer["original_stimuli"] == 720,
            "Use the originally registered full-corpus K4 observer")
    target = make_target(trials, 4, norms=spec["norms"])
    record = dict(preparation=preparation, package_validation=bind(validation_path), full_score_registration=full_registration,
        source=bind(__file__), archived_endpoint=spec["reference"], frozen_observer=spec["reference_fit"],
        original_observations=len(trials), original_stimuli=len(selected), margins=spec["norms"],
        protected_R0=arm(target, selected, observer["fit"], spec["norms"]))
    return record, target, selected, observer["fit"]


def register(preparation, full, output):
    record, _, _, _ = inputs(preparation, full)
    return publish(output, dict(schema=REGISTRATION, scope=SCOPE, **record,
        recorded_at=datetime.now(timezone.utc).isoformat(), candidate_outcomes_read=False,
        new_observer_fits=0, candidate_eligible_as_final_model=False))


def score(registration, registration_sha, bank_path, bank_sha, output):
    started = time.process_time()
    require(sha(registration) == registration_sha and sha(bank_path) == bank_sha, "Use exact locked scoring inputs")
    lock, bank = read(registration), read(bank_path)
    expected, target, reference, fit = inputs(lock["preparation"], lock["full_score_registration"])
    require(lock["schema"] == REGISTRATION and lock["scope"] == SCOPE and lock["candidate_outcomes_read"] is False
            and all(lock[key] == value for key, value in expected.items()), "The prospectively sealed score changed")
    require(bank["schema"] == BANK and bank["status"] == "verified" and bank["preparation"] == lock["preparation"]
            and bank["native_data_paths"] == COUNT, "Require the independently verified packed neutral and candidate bank")
    previous = endpoints(bank["protected_endpoint"], TASK, set(reference))
    candidate = endpoints(bank["candidate_endpoint"], TASK, set(reference))
    require(previous == reference and all(
        identity(candidate[index]) == identity(old)
        and candidate[index]["paired_baseline_native_path"] == old["physical_native_path"]
        and all(candidate[index][key] == old[key] for key in ("slot", "native_seed", "repeat"))
        for index, old in reference.items()), "Paired K4 oracle paths differ")
    updated = arm(target, candidate, fit, lock["margins"])
    prior = lock["protected_R0"]
    delta = {key: updated["metrics"][key] - value if value is not None and updated["metrics"][key] is not None else None
             for key, value in prior["metrics"].items()}
    changed = sum(any(candidate[index][key] != old[key] for key in ("choice", "tie", "timeout"))
                  for index, old in reference.items())
    return publish(output, dict(schema="goal38_K4_image_oracle_descriptive_score_v1", scope=SCOPE, status="scored_diagnostic",
        bank=bind(bank_path), registration=bind(registration), original_stimuli=COUNT, original_observations=20*COUNT,
        native_repeats_per_image=1, changed_choice_states=changed, protected_R0=prior, candidate=updated,
        candidate_minus_reference=delta, new_observer_fits=0, candidate_eligible_as_final_model=False,
        held_generalization_established=False, goal_complete=False, actual_process_seconds=time.process_time()-started))


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action, files in (("register", ("preparation", "full-score")), ("score", ("registration", "bank"))):
        command = commands.add_parser(action)
        command.add_argument("--output", type=Path, required=True)
        for name in files:
            command.add_argument("--"+name, type=Path, required=True)
            command.add_argument("--"+name+"-sha256", required=True)
    args = parser.parse_args()
    if args.action == "register":
        result = register(dict(path=str(args.preparation.resolve()), sha256=args.preparation_sha256),
                          dict(path=str(args.full_score.resolve()), sha256=args.full_score_sha256), args.output)
    else:
        result = score(args.registration, args.registration_sha256, args.bank, args.bank_sha256, args.output)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
