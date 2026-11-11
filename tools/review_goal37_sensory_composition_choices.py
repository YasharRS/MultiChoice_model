"""Independently recount the registered K4 pilot from paired choices and ownTRAIN."""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import json
from math import fsum, isclose, log2
from pathlib import Path
import time

from tools.kaggle_parallel_vision import state_lock, write_json
from tools.protected_kinetic_api import bind, read, sha


ROOT = Path(__file__).resolve().parents[1]
GUARDS = ("choice_jsd", "accuracy_mae", "max_response_bias", "tie_fraction", "timeout_fraction")
ARMS = ("paired_a1p5_R0", "protected_R0")
TOL = 1e-12


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checked(binding):
    path = Path(binding["path"]).resolve(strict=True)
    require(bind(path) == binding, "Binding changed: " + path.name)
    return path


def endpoints(path, indices):
    matched = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            index = row["index"]
            if index not in indices or row["repeat"] != 0:
                continue
            require(index not in matched and row["task"] == "4class" and row["split"] == "test_noisy",
                    "Duplicate or foreign endpoint")
            matched[index] = row
    require(set(matched) == indices, "Incomplete endpoint support")
    return matched


def human_counts(path, allowed, pilot):
    full = defaultdict(Counter)
    subset = defaultdict(Counter)
    trial_keys = set()
    people = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            source = row["source_id"]
            if row["task"] != "4class" or source not in allowed:
                continue
            subject = row["subject_id"]
            cell = (float(row["noise_level"]), int(row["true_label_vision"]))
            choice = int(row["choice_vision"])
            key = (subject, source, cell[0])
            require(key not in trial_keys and row["valid_choice"] == "True" and 0 <= choice < 4,
                    "Invalid or repeated original TRAIN choice")
            trial_keys.add(key)
            people.add(subject)
            full[cell][choice] += 1
            if source in pilot:
                subset[cell][choice] += 1
    require(len(people) == 20 and len(trial_keys) == 11200 and len(full) == len(subset) == 20
            and all(sum(counts.values()) == 560 for counts in full.values())
            and all(sum(counts.values()) == 200 for counts in subset.values()),
            "OwnTRAIN is not the original balanced cohort and pilot")
    return full, subset


def native_counts(rows):
    counts = defaultdict(Counter)
    for row in rows.values():
        choice, tie, timeout = row["choice"], row["tie"], row["timeout"]
        require(type(choice) is int and type(tie) is bool and type(timeout) is bool
                and ((0 <= choice < 4 and not tie and not timeout) or (choice == -1 and tie != timeout)),
                "Native endpoint has an invalid decision state")
        cell = (float(row["noise_level"]), row["label"])
        counts[cell][choice if choice >= 0 else 4 if tie else 5] += 1
    require(len(counts) == 20 and all(sum(row.values()) == 10 for row in counts.values()),
            "Native arm is not balanced over the original 20 cells")
    return counts


def fractions(counts, total, groups):
    require(set(counts) == set(groups), "Condition support changed")
    return [[counts[cell][i] / total for i in range(6)] for cell in groups]


def metrics(human, model, groups, margins):
    jsd_cells = []
    for expected, observed in zip(human, model, strict=True):
        terms = []
        for h, m in zip(expected, observed, strict=True):
            if h:
                terms.append(.5 * h * log2(2 * h / (h + m)))
            if m:
                terms.append(.5 * m * log2(2 * m / (h + m)))
        jsd_cells.append(fsum(terms))
    differences = [[m - h for h, m in zip(expected, observed, strict=True)]
                   for expected, observed in zip(human, model, strict=True)]
    size = len(groups)
    jsd = fsum(jsd_cells) / size
    accuracy = fsum(abs(row[label]) for (_, label), row in zip(groups, differences, strict=True)) / size
    return dict(choice_jsd=jsd, accuracy_mae=accuracy,
                max_response_bias=max(abs(fsum(row[i] for row in differences)) / size for i in range(4)),
                tie_fraction=fsum(row[4] for row in model) / size,
                timeout_fraction=fsum(row[5] for row in model) / size,
                choice_loss=.5 * (jsd / margins["choice_jsd"] + accuracy / margins["accuracy"]))


def review(score_path):
    scored = read(score_path)
    require(scored["schema"] == "goal37_k4_sensory_composition_choice_result_v1"
            and scored["held_outcomes_scored"] is False, "Original prospective choice score required")
    registration = read(checked(scored["registration"]))
    checked(registration["source"])
    require(registration["schema"] == "goal37_k4_sensory_composition_choice_registration_v1"
            and registration["scope"] == "source_0_ownTRAIN_R0" and not registration["held_outcomes_allowed"],
            "Choice registration scope changed")
    bank = read(checked(scored["bank"]))
    require(bank["schema"] == "verified_goal37_k4_sensory_composition_native_R0_v1" and bank["status"] == "verified"
            and len(bank["candidates"]) == 2, "Independent collected native bank required")
    manifest = read(checked(bank["jobs_manifest"]))
    require(manifest["registration_sha256"] == bind(checked(registration["native_registration"]))["sha256"]
            and manifest["native_measurement_design"] == bank["design"], "Native identity changed")
    if not all(entry["readout_eligible"] for entry in bank["candidates"]):
        require(scored["status"] == "native_control_infeasible" and not scored["choice_scored"]
                and not scored["choice_qualified"] and bank["scoreable_native_paths"] == 0,
                "An ineligible native arm cannot be scored")
        return dict(status="verified_native_control_infeasible", choice_qualified=False,
                    pilot_observations=0, native_paths_reviewed=0)

    protocol = read(checked(registration["protocol"]))
    fold = protocol["tasks"]["4class"]["folds"]["source"][0]
    allowed = set(fold["train_ids"])
    pilot, candidate = set(), {}
    for job in manifest["jobs"]:
        plan = job["native_plan"]
        sources = set(plan["selected_source_ids"])
        indices = set(plan["coverage"]["image_indices"])
        entry, = (item for item in bank["candidates"] if item["job"] == job["job"])
        require(sources <= allowed and sources.isdisjoint(pilot) and len(sources) == 20
                and indices.isdisjoint(candidate) and len(indices) == entry["native_paths"] == 100,
                "Disjoint original TRAIN shards required")
        rows = endpoints(checked(entry["endpoint"]), indices)
        require({row["source_id"] for row in rows.values()} == sources
                and all(row["physical_native_path"]["ref"] == job["kernel_slug"]
                        and row["physical_native_path"]["version"] == 1 for row in rows.values()),
                "New endpoint source or exact version differs")
        candidate.update(rows)
        pilot.update(sources)
    indices = set(candidate)
    paired = endpoints(checked(registration["paired_a1p5_R0"]), indices)
    protected = endpoints(checked(registration["protected_R10_endpoints"]), indices)
    for index in sorted(indices):
        keys = ("source_id", "label", "noise_level", "slot", "native_seed")
        first, second, third = candidate[index], paired[index], protected[index]
        require(all(first[key] == second[key] == third[key] for key in keys)
                and first["paired_baseline_native_path"] == second["physical_native_path"],
                "A physically paired choice differs")
    require(len(pilot) == 40 and len(indices) == bank["scoreable_native_paths"] == 200,
            "Complete paired pilot required")
    dataset = protocol["dataset"]
    path = Path(dataset["trials_path"]).resolve(strict=True)
    require(sha(path) == dataset["trials_sha256"], "Original trial bytes changed")
    full, subset = human_counts(path, allowed, pilot)
    groups = sorted(subset)
    human = fractions(subset, 200, groups)
    no_image = [[sum(full[(noise, k)][i] for k in range(4)) / 2240 for i in range(6)]
                for noise, _ in groups]
    matrices = {"noise_only": no_image}
    for key, rows in (("composition", candidate), ("paired_a1p5_R0", paired), ("protected_R0", protected)):
        matrices[key] = fractions(native_counts(rows), 10, groups)
    margins = fold["human_human_margins"]
    require(margins == scored["margins"] and [list(g) for g in groups] == scored["groups"],
            "Original TRAIN comparison scale or strata differ")
    scores = {arm: metrics(human, matrix, groups, margins) for arm, matrix in matrices.items()}
    for arm, values in scores.items():
        actual = scored["scores"][arm]
        require(all(isclose(actual[k], value, rel_tol=0, abs_tol=TOL) for k, value in values.items())
                and len(actual["response_matrix"]) == len(groups)
                and all(isclose(a, b, rel_tol=0, abs_tol=TOL)
                        for r, s in zip(actual["response_matrix"], matrices[arm], strict=True)
                        for a, b in zip(r, s, strict=True)), "Independent score differs: " + arm)
    new = scores["composition"]
    guards = {arm: {key: new[key] <= scores[arm][key] + TOL for key in GUARDS} for arm in ARMS}
    better = {arm: new["choice_loss"] < scores[arm]["choice_loss"] - TOL for arm in ARMS}
    changed = sum(any(candidate[i][key] != paired[i][key] for key in ("choice", "tie", "timeout"))
                  for i in indices)
    qualifies = all(all(guard.values()) for guard in guards.values()) and all(better.values())
    require(scored["status"] == "verified_native_pilot_choice_screen" and scored["choice_scored"]
            and scored["guards"] == guards and scored["better_choice_loss"] == better
            and scored["choice_qualified"] == qualifies and scored["changed_choice_states"] == changed
            and scored["original_ownTRAIN_observations"] == 4000 and scored["paired_native_paths_per_arm"] == 200,
            "Primary guard decision or changed-response accounting differs")
    return dict(status="verified_independent_choice_recount", pilot_observations=4000,
                native_paths_reviewed=200, source_count=40, class_noise_cells=20, scores=scores,
                guards=guards, better_choice_loss=better, changed_choice_states=changed, choice_qualified=qualifies)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--score", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    output = args.output.resolve()
    require(output.is_relative_to(ROOT.parent / "work") and output.parent.is_dir(), "Use a new output under work")
    with state_lock(output):
        require(not output.exists(), "Preserve every review")
        start = time.process_time()
        result = review(args.score)
        result.update(schema="goal37_k4_sensory_composition_independent_choice_v1", producer=bind(args.score),
                      source=bind(__file__), recorded_at=datetime.now(timezone.utc).isoformat(),
                      actual_process_seconds=time.process_time()-start, held_outcomes_scored=False,
                      human_fit_accepted=False, goal_complete=False)
        write_json(output, result)
    print(json.dumps({key: result[key] for key in ("status", "choice_qualified", "native_paths_reviewed")}))


if __name__ == "__main__":
    main()
