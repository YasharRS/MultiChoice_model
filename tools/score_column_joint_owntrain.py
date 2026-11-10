"""Compare native R1 choices on the original source_0 TRAIN pilot supports."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from behavioral.pilot.observation import make_native
from behavioral.research.case_locked_readout import require_row_policy
from behavioral.research.goal32_native_objective import bind, bound, choice_gate, own_rows, read, sha
from behavioral.research.pooled_observation import make_target
from behavioral.research.population_gain_fit import GUARDS, metrics
from tools.kaggle_parallel_vision import write_json

BANK_SCHEMA = "verified_precontrast_column_joint_ownTRAIN_R1_v1"
REG_SCHEMA = "goal36_column_joint_ownTRAIN_screen_v1"
REFERENCE_ROLES = {"3class": "K3 neutral center", "4class": "K4 unchanged visual reference"}
BOUNDARY_ROLE = "K4 fixed connector contrast boundary"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def stream_rows(spec, task, samples, policy, *, subset):
    path = Path(spec["path"]).resolve()
    require(bind(path) == spec, "Registered native endpoints changed")
    rows, streams, physical_paths = [], {}, set()
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            row = json.loads(line)
            index = row["index"]
            if index not in samples or row["repeat"] != 0:
                require(subset, "New candidate has a foreign image or repetition")
                continue
            image = samples[index]
            physical = row["physical_native_path"]
            identity = tuple(physical[key] for key in ("ref", "version", "batch", "slot", "seed"))
            require(index not in streams and identity not in physical_paths
                    and row["task"] == task and row["split"] == "test_noisy"
                    and physical["version"] == 1 and row["native_seed"] == physical["seed"] == 2026110201
                    and physical["slot"] == row["expected_slot"] == row["slot"]
                    and 0 <= row["slot"] < 20 and physical["batch"] == row["batch"]
                    and all(row[key] == image[key] for key in ("source_id", "label", "noise_level")),
                    "Wrong or duplicate physical stimulus path")
            k = int(task[0])
            require(type(row["choice"]) is int and -1 <= row["choice"] < k
                    and type(row["tie"]) is bool and type(row["timeout"]) is bool
                    and (row["tie"] != row["timeout"] if row["choice"] == -1
                         else not row["tie"] and not row["timeout"]),
                    "Original unique, tie and omission flags are required")
            require_row_policy(row, policy)
            streams[index] = (row["source_id"], row["label"], row["noise_level"],
                              row["slot"], row["native_seed"])
            physical_paths.add(identity)
            rows.append(row)
    require(set(streams) == set(samples), "Exact repeat-zero pilot coverage is required")
    return rows, streams


def candidate_records(bank_path, expected_selections):
    if bank_path is None:
        return []
    bank = read(bank_path)
    require(bank["schema"] == BANK_SCHEMA and bank["status"] == "verified"
            and bank.get("held_human_outcomes_read") is False,
            "Independent ownTRAIN R1 native bank required")
    manifest = bound(bank["jobs_manifest"])
    jobs = {job["job"]: job for job in manifest["jobs"]}
    expected = {}
    for job in jobs.values():
        task, = job["tasks"]
        require(job["column_joint_spec"]["pilot_selection"] == expected_selections[task],
                "New candidate changed the original matched pilot support")
        for request in job["column_joint_requests"]:
            key = request["evaluation_key"]
            require(key not in expected, "Candidate belongs to more than one job")
            expected[key] = (job["job"], task, request["parameters"])
    found = set()
    for row in bank["candidates"]:
        key = row["evaluation_key"]
        require(key not in found and expected.get(key) ==
                (row["job"], row["task"], row["parameters"])
                and Path(row["endpoint_path"]).resolve().is_relative_to(bank_path.parent.resolve())
                and type(row["readout_eligible"]) is bool,
                "Candidate cannot borrow another request or endpoint")
        found.add(key)
    require(found == set(expected), "Every registered native candidate needs a separate result")
    return bank["candidates"]


def matrix_result(train, rows, k, fold):
    target = make_target(train, k, norms=fold["norms"])
    native = make_native(rows, k)
    require(tuple(target.groups) == tuple(native.groups), "Human and native class/noise groups differ")
    choice = metrics(target.matrix, native.matrix, k)
    margin = fold["human_human_margins"]
    component = .5 * (choice["choice_jsd"] / margin["choice_jsd"]
                      + choice["accuracy_mae"] / margin["accuracy"])
    return target, native, choice, component


def archived_eligibility(control):
    bank = bound(control["archived_bank"])
    endpoint = control["archived_endpoint"]
    rows = bank.get("candidates", bank["jobs"])
    matches = [row for row in rows if row.get("endpoint_path") == endpoint["path"]
               and row.get("endpoint_sha256") == endpoint["sha256"]]
    require(bank["status"] == "verified" and len(matches) == 1
            and type(matches[0]["readout_eligible"]) is bool,
            "The old bank must certify its own readout controls")
    return matches[0]["readout_eligible"]


def screen(registration, output, bank_path=None):
    registration, output = registration.resolve(), output.resolve()
    reg = read(registration)
    require(reg["schema"] == REG_SCHEMA and reg["context"] == "source_0"
            and reg["choice_guards"] == list(GUARDS), "Fixed source_0 and original guards required")
    for relative, digest in reg["source_sha256"].items():
        require(sha(ROOT / relative) == digest, "Registered choice code changed: " + relative)
    protocol = bound(reg["protocol"])
    parity = bound(reg["parity_proof"])
    require(parity["human_data_files_read"] is False and parity["new_native_paths"] == 0,
            "Original outcome-free cache parity proof required")
    plan = bound(parity["joint_jobs_manifest"])
    selections = {}
    for job in plan["jobs"]:
        task, = job["tasks"]
        selection = job["column_joint_spec"]["pilot_selection"]
        require(selections.setdefault(task, selection) == selection, "Pilot selection differs within task")
    new = candidate_records(bank_path, selections)
    trial_path = protocol["dataset"]["trials_path"]
    require(sha(trial_path) == protocol["dataset"]["trials_sha256"], "Original human data changed")
    result = dict(schema="goal36_native_choice_screen_result_v1", registration=bind(registration),
                  native_bank=bind(bank_path) if bank_path else None, context="source_0",
                  status="verified_TRAIN_choice_screen", held_human_outcomes_read=False,
                  observer_fits=0, human_fit_accepted=False, goal_complete=False, tasks={})
    for task, role in REFERENCE_ROLES.items():
        k = int(task[0])
        fold = protocol["tasks"][task]["folds"]["source"][0]
        selection = selections[task]
        sources = set(selection["selected_source_ids"])
        samples = {row["index"]: row for row in selection["rows"]}
        require(sources.issubset(fold["train_ids"]) and len(samples) == 50 * k
                and selection["TRAIN_signature"] == fold["train_signature"],
                "Original balanced ownTRAIN pilot membership changed")
        labels = {(row["source_id"], float(row["noise_level"])): row["label"]
                  for row in samples.values()}
        train = [row for row in own_rows(trial_path, task, fold) if row["source_id"] in sources]
        require(len(train) == 20 * len(samples)
                and all(labels.get((row["source_id"], row["noise_level"])) == row["true_label_vision"]
                        for row in train), "All 20 original participants and class identities required")
        controls = {row["role"]: row for row in parity["controls"] if row["task"] == task}
        baseline = controls[role]
        require(archived_eligibility(baseline), "The paired reference failed its original controls")
        policy = baseline["locked_readout"]
        reference_rows, streams = stream_rows(baseline["archived_endpoint"], task, samples, policy, subset=True)
        target, reference, reference_choice, reference_component = matrix_result(train, reference_rows, k, fold)
        summary = dict(images=len(samples), human_TRAIN_rows=len(train),
                       native_repeats=1, groups=[list(group) for group in target.groups],
                       human_response_matrix=target.matrix.tolist(),
                       reference=dict(metrics=reference_choice, component=reference_component,
                                      response_matrix=reference.matrix.tolist()), candidates=[])
        comparisons = [row for row in new if row["task"] == task]
        if task == "4class":
            cached = controls[BOUNDARY_ROLE]
            comparisons.insert(0, dict(candidate=BOUNDARY_ROLE, evaluation_key=None,
                                       parameters=cached["input_parameters"],
                                       readout_eligible=archived_eligibility(cached),
                                       endpoint_path=cached["archived_endpoint"]["path"],
                                       endpoint_sha256=cached["archived_endpoint"]["sha256"]))
        for point in comparisons:
            spec = dict(path=point["endpoint_path"], sha256=point["endpoint_sha256"])
            cached = point["evaluation_key"] is None
            rows, observed = stream_rows(spec, task, samples, policy, subset=cached)
            require(observed == streams, "Reference and candidate must pair all native streams")
            _, native, choice, component = matrix_result(train, rows, k, fold)
            gate = choice_gate(choice, reference_choice, point["readout_eligible"])
            reduction = reference_component - component
            summary["candidates"].append(dict(
                candidate=point["candidate"], evaluation_key=point["evaluation_key"],
                parameters=point["parameters"], endpoint=spec, reused_cache=cached,
                metrics=choice, original_choice_gate=gate,
                constraint_deltas={name: choice[name] - reference_choice[name] for name in GUARDS},
                choice_component=component, choice_component_reduction=reduction,
                eligible_for_matched_observer_fit=gate["eligible"] and reduction > 1e-12,
                response_matrix=native.matrix.tolist()))
        result["tasks"][task] = summary
    result["created_at"] = datetime.now(timezone.utc).isoformat()
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bank", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("Preserve previous TRAIN results")
    score = screen(args.registration, args.output, args.bank)
    print(json.dumps({task: {"images": result["images"],
                            "reference_metrics": result["reference"]["metrics"],
                            "candidates": len(result["candidates"])}
                      for task, result in score["tasks"].items()}))
