"""Replay historical Wang settings with a choice-only objective and the current reference."""

from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter, process_time

from behavioral.pilot.observation import make_native
from behavioral.research.case_locked_readout import require_row_policy
from behavioral.research.goal32_native_objective import INPUTS, POLICIES, bind, bound, choice_gate, own_rows, read
from behavioral.research.joint_intrinsic_image_plan import HEADS
from behavioral.research.pooled_observation import make_target
from behavioral.research.population_gain_fit import GUARDS, metrics, objective
from tools.kaggle_parallel_vision import now


WORK = Path(__file__).resolve().parents[2] / "work"
SOURCES = {
    "measurements": ("pooled_human_fit_20261105_v33/partial_native_feedback_04/native_data.json",
                     "12c42dc4ffe34d540574ac388bbd9982b158d47b433503c58aa3369f1e4eb8d3"),
    "reference": ("pooled_human_fit_20261111_v38/full_corpus_choice_reporting_registration_03.json",
                  "ff1a4e1405fbae4e15f704724769cc0a33764fdedcb53805470cff5bd8f02fcb"),
    "protocol": ("pooled_human_fit_20261101/protocol_01.json",
                 "a66fc488cf004c2e5ac901cb6a610832ca799befbf8ab0bbff03d07472541518"),
}
ANCHORS = {"3class": "joint-2ea97de7c3e9", "4class": "case-baseline"}
PAIR_FIELDS = ("source_id", "noise_level", "label", "slot", "native_seed")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def endpoints(reference, task, fold):
    path = Path(reference["path"])
    require(bind(path) == reference, "Endpoint digest mismatch")
    rows, paths = {}, set()
    sources = set(fold["train_ids"])
    with path.open(encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            if row["repeat"] != 0 or row["source_id"] not in sources:
                continue
            setting = row["setting"]
            require(row["task"] == task and row["split"] == "test_noisy"
                    and setting["mapping_sha256"] == HEADS[task]
                    and all(setting[field] == value for field, value in INPUTS[task].items()),
                    "Incompatible connector or sensory setting")
            require_row_policy(row, POLICIES[task])
            index = row["index"]
            ref = row["physical_native_path"]
            physical = tuple(ref[field] for field in ("ref", "version", "batch", "slot", "seed"))
            require(index not in rows and physical not in paths and ref["version"] == 1
                    and ref["slot"] == row["slot"] == row["expected_slot"] and ref["seed"] == row["native_seed"],
                    "Duplicate or mismatched physical identity")
            choice, k = row["choice"], int(task[0])
            require((0 <= choice < k and not (row["tie"] or row["timeout"]))
                    or (choice == -1 and row["tie"] != row["timeout"]), "Invalid recorded outcome")
            rows[index] = row
            paths.add(physical)
    require(len(rows) * 20 == fold["train_rows"] and {row["source_id"] for row in rows.values()} == sources,
            "Incomplete original source_0 support")
    return rows


def analyze(task, protocol, reference, ledger):
    fold = protocol["tasks"][task]["folds"]["source"][0]
    cohort = protocol["dataset"]
    trial_ref = dict(path=cohort["trials_path"], sha256=cohort["trials_sha256"])
    require(bind(trial_ref["path"]) == trial_ref, "Human trials changed")
    human = own_rows(trial_ref["path"], task, fold)
    k = int(task[0])
    target = make_target(human, k, norms=fold["norms"])
    margins = fold["human_human_margins"]
    base = endpoints(reference, task, fold)
    require({row["setting"]["id"] for row in base.values()} == {ANCHORS[task]}, "Incorrect current reference")
    base_matrix = make_native(list(base.values()), k).matrix
    base_metrics = metrics(target.matrix, base_matrix, k)
    base_loss = objective(target.matrix, base_matrix, k, margins)
    records = []
    for row in ledger:
        proof = bound(row["actual_score"])
        bank = bound(row["bank"])
        match, = [entry for entry in bank["candidates"] if entry["parameter_key"] == row["parameter_key"]]
        require(bank["status"] == "verified" and match["task"] == proof["task"] == task
                and match["context"] == proof["context"] == "source_0" and proof["native_bank"] == row["bank"]
                and match["native_repeats_per_image"] == 1 and match["readout_eligible"] == row["control_eligible"]
                and proof["original_TRAIN_signature"] == fold["train_signature"] and not proof["held_human_outcomes_read"],
                "Incompatible historical measurement")
        endpoint = dict(path=match["endpoint_path"], sha256=match["endpoint_sha256"])
        require(endpoint == proof["candidate_endpoint"], "Endpoint ownership mismatch")
        measured = endpoints(endpoint, task, fold)
        require(base.keys() == measured.keys() and all(
            measured[i]["setting"] == match["candidate"]
            and all(base[i][field] == measured[i][field] for field in PAIR_FIELDS) for i in base),
            "Stimulus, model, slot or seed pairing changed")
        matrix = make_native(list(measured.values()), k).matrix
        values = metrics(target.matrix, matrix, k)
        require(all(abs(values[name] - proof["choice_metrics"]["candidate"][name]) <= 1e-12 for name in GUARDS),
                "Direct choice metrics did not reproduce the original measured result")
        gates = choice_gate(values, base_metrics, row["control_eligible"])
        records.append(dict(job=match["job"], parameters=match["candidate"]["circuit"], measurement=row["actual_score"],
                            metrics=values, choice_loss=objective(target.matrix, matrix, k, margins),
                            gates=gates, changed_choices=sum(
                                any(measured[i][key] != base[i][key] for key in ("choice", "tie", "timeout"))
                                for i in base)))
    records.sort(key=lambda row: (row["choice_loss"], row["job"]))
    passing = [row for row in records if row["gates"]["eligible"] and row["choice_loss"] < base_loss - 1e-12]
    require(len(records) == len({row["job"] for row in records}) == 15, "Historical search coverage differs")
    return dict(train_images=len(base), train_observations=len(human), reference=reference,
                reference_metrics=base_metrics, reference_choice_loss=base_loss,
                original_human_margins={key: margins[key] for key in ("choice_jsd", "accuracy")},
                controls_eligible=sum(row["gates"]["controls_eligible"] for row in records),
                lower_loss_and_all_gates=[row["job"] for row in passing], points=records)


def run(output):
    start, cpu = perf_counter(), process_time()
    refs = {key: dict(path=str(WORK / path), sha256=sha) for key, (path, sha) in SOURCES.items()}
    reports = {key: bound(ref) for key, ref in refs.items()}
    ledger = reports["measurements"]
    require(ledger["status"] == "verified" and ledger["actual_native_points"] == len(ledger["records"]) == 30
            and ledger["surrogate_predictions_or_imputed_J"] == 0, "Verified 30-setting bank required")
    results = {task: analyze(task, reports["protocol"], spec["endpoints"],
                             [row for row in ledger["records"] if row["task"] == task])
               for task, spec in reports["reference"]["tasks"].items()}
    output = output.resolve()
    require(output.is_relative_to(WORK.resolve()), "Use a fresh output under work")
    payload = dict(status="verified_archive_choice_objective_replay", source=bind(__file__), inputs=refs,
        context="source_0", native_repeats_per_image=1, original_points=len(ledger["records"]),
        held_outcomes_used=False, new_native_runs=0, new_parameter_proposals=0,
        optimizer_objective="0.5*(choice JSD/original JSD margin + accuracy MAE/original accuracy margin)",
        choice_outcome="Measured circuit category, including ties and timeouts. No calibrated response probabilities.",
        guard_scope="Original five choice metrics versus current reference plus archived nominal controls. "
                    "No new easy-condition or held-out assessment.", tasks=results,
        actual_process_seconds=process_time()-cpu, wall_seconds=perf_counter()-start, recorded_at=now())
    with output.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")
    for task, row in results.items():
        print(task, row["reference_choice_loss"], row["lower_loss_and_all_gates"], flush=True)
    print(bind(output))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args().output)
