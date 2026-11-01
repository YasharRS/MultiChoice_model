"""One explicitly budgeted pooled-mean observation fit; never launch GPU jobs.

TRAIN-only human/source folds, scales, histogram CDFs and seven-parameter report
model are bound to immutable protocol/native digests. Native choices are fixed.
"""
from __future__ import annotations

import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import argparse
import csv
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from behavioral.pilot.common import fingerprint, read, sha, write
from behavioral.pilot.observation import make_native
from behavioral.research.pooled_observation import fit_staged, make_target, score, truth
from behavioral.research.pooled_protocol import read_rows, training_signature


def read_native(path):
    """Accept native endpoint JSONL or explicit-column CSV without fake outcomes."""
    path = Path(path)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream)) if path.suffix.lower() == ".csv" else [json.loads(line) for line in stream if line.strip()]
    result = []
    for source in rows:
        row = dict(source)
        for name in ("noise_level", "L_s", "gap_hz", "threshold_hz", "readout_gate_fraction"):
            if name in row and row[name] not in (None, ""):
                row[name] = float(row[name])
        for name in ("choice", "label", "repeat", "batch", "slot"):
            if name in row:
                row[name] = int(row[name])
        for name in ("tie", "timeout"):
            if name in row:
                row[name] = truth(row[name])
        result.append(row)
    return result


def checked_protocol(path):
    protocol = read(path)
    if protocol.get("schema") != "pooled_human_fit_protocol_v1":
        raise ValueError("Registered pooled-mean protocol required")
    dataset = protocol["dataset"]
    for name in ("trials", "cohort", "preprocessing_manifest"):
        if sha(dataset[name + "_path"]) != dataset[name + "_sha256"]:
            raise ValueError(f"Registered {name} source changed")
    return protocol


def checked_allowance(path, protocol_path, task, output, seconds):
    allowance = read(path)
    if (allowance.get("schema") != "pooled_fit_allowance_v1" or allowance.get("task") != task
            or allowance.get("protocol_sha256") != sha(protocol_path)):
        raise ValueError("Root-registered fitting allowance must bind this task/protocol")
    allowed = float(allowance["seconds_allowed"])
    retained = float(allowance["retained_remaining_seconds"])
    if not 0 < seconds <= min(allowed, retained):
        raise ValueError("Requested seconds exceed the retained task allowance")
    if Path(allowance["output"]).resolve() != output.resolve():
        raise ValueError("Allowance is for a different immutable attempt")
    if allowance.get("prior_charge_proof_path"):
        if sha(allowance["prior_charge_proof_path"]) != allowance["prior_charge_proof_sha256"]:
            raise ValueError("Retained prior-charge proof changed")
    return allowance


def checked_bank(proof_path, native_path, task, cohort_sha):
    proof = read(proof_path)
    if proof.get("status") != "verified" or proof.get("cohort_sha256") != cohort_sha:
        raise ValueError("Verified native bank for this cohort required")
    entry = next(row for row in proof["jobs"] if row["task"] == task)
    if (entry["status"] != "verified" or entry["endpoint_sha256"] != sha(native_path)
            or Path(entry["endpoint_path"]).resolve() != Path(native_path).resolve()):
        raise ValueError("Native endpoint path/digest differs from its independent bank proof")
    return proof, entry


def run(args):
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError("Never overwrite or reuse an observation attempt")
    protocol = checked_protocol(args.protocol)
    allowance = checked_allowance(args.allowance, args.protocol, args.task, output, args.seconds)
    task = protocol["tasks"][args.task]
    fold = next(row for row in task["folds"][args.grouping] if int(row["fold"]) == args.fold)
    k = len(task["classes"])
    if k != int(args.task[0]) or args.confidence not in task.get("confidence_families", ("parametric", "histogram")):
        raise ValueError("Task size/confidence family is outside registered protocol")
    output.mkdir(parents=True)
    started = time.monotonic()
    deadline = started + args.seconds
    binding = dict(protocol_path=str(args.protocol.resolve()), protocol_sha256=sha(args.protocol),
        allowance_path=str(args.allowance.resolve()), allowance_sha256=sha(args.allowance),
        dataset=protocol["dataset"], native_path=str(args.native.resolve()), native_sha256=sha(args.native),
        native_proof_path=str(args.bank_proof.resolve()), native_proof_sha256=sha(args.bank_proof),
        implementation_sha256=sha(ROOT / "behavioral/research/pooled_observation.py"),
        protocol_implementation_sha256=sha(ROOT / "behavioral/research/pooled_protocol.py"),
        pipeline_sha256=sha(__file__), legacy_observation_sha256=sha(ROOT / "behavioral/pilot/observation.py"),
        task=args.task, grouping=args.grouping, fold=args.fold, confidence=args.confidence,
        train_signature=fold["train_signature"], norms=fold["norms"],
        former_holdouts_reused=True, independent_final_test=False,
        native_choices_and_readout_frozen=True, raw_human_values_unchanged=True)
    write(output / "binding.json", binding)

    def progress(detail):
        detail = dict(detail)
        if "elapsed_seconds" in detail:
            detail["solver_elapsed_seconds"] = detail.pop("elapsed_seconds")
        payload = dict(status="running", task=args.task, grouping=args.grouping, fold=args.fold,
            confidence=args.confidence, elapsed_seconds=time.monotonic()-started,
            remaining_seconds=max(0., deadline-time.monotonic()), **detail)
        write(output / "progress.json", payload)
        print("POOLED_FIT " + json.dumps(payload, separators=(",", ":")), flush=True)

    try:
        progress(dict(stage="verify_fixed_native_inputs"))
        proof, entry = checked_bank(args.bank_proof, args.native, args.task, protocol["dataset"]["cohort_sha256"])
        human = [row for row in read_rows(protocol["dataset"]["trials_path"])
                 if row["task"] == args.task and float(row["noise_level"]) > 0]
        native = [row for row in read_native(args.native) if row["noise_level"] > 0]
        if any(row.get("task", args.task) != args.task for row in native):
            raise ValueError("Native task mismatch")
        expected_setting = entry.get("locked_candidate")
        expected_readout = entry.get("decision_readout", {})
        if expected_setting is not None and any(row.get("setting") != expected_setting for row in native):
            raise ValueError("Native model settings changed within bank")
        for field, value in (("threshold_hz", expected_readout.get("threshold_hz")),
                             ("readout_gate_fraction", expected_readout.get("gate_fraction"))):
            if value is not None and any(row.get(field) != value for row in native):
                raise ValueError("Native readout differs from the historical bank")
        field = "source_id" if args.grouping == "source" else "subject_id"
        train_ids, validation_ids = set(fold["train_ids"]), set(fold["validation_ids"])
        if train_ids & validation_ids or train_ids | validation_ids != {row[field] for row in human}:
            raise ValueError("Fold identities overlap or fail full-cohort coverage")
        train = [row for row in human if row[field] in train_ids]
        validation = [row for row in human if row[field] in validation_ids]
        if training_signature(train) != fold["train_signature"]:
            raise ValueError("Actual TRAIN rows differ from the registered fold signature")
        nf = [row for row in native if row["source_id"] in train_ids] if args.grouping == "source" else native
        nv = [row for row in native if row["source_id"] in validation_ids] if args.grouping == "source" else native
        if {row["source_id"] for row in nf} != {row["source_id"] for row in train}:
            raise ValueError("TRAIN native source coverage differs from human sources")
        if {row["source_id"] for row in nv} != {row["source_id"] for row in validation}:
            raise ValueError("Validation native source coverage differs from human sources")
        target = make_target(train, k, norms=fold["norms"])
        held = make_target(validation, k, norms=fold["norms"])
        progress(dict(stage="fit_train_observation", training_rows=len(train), validation_rows=len(validation)))
        calibration = fit_staged(target, make_native(nf, k), args.confidence,
                                 deadline=deadline, max_nfev=args.max_nfev, progress=progress)
        write(output / "calibration.json", calibration)
        result = dict(schema="pooled_mean_observation_fold_v1", binding=binding,
            status=calibration["status"], calibration=calibration,
            training_rows=len(train), validation_rows=len(validation),
            native_model_setting=expected_setting, native_readout=expected_readout,
            native_coverage=entry.get("full_repeated_coverage"),
            human_human_margins=fold.get("human_human_margins"),
            goal_complete=False, independent_final_test=False)
        if calibration["status"] == "converged":
            result["validation"] = score(held, make_native(nv, k), calibration)
        result["charged_wall_seconds"] = time.monotonic() - started
        result["retained_remaining_seconds_after_attempt"] = max(0., float(allowance["retained_remaining_seconds"])-result["charged_wall_seconds"])
        write(output / "result.json", result)
        progress(dict(stage="complete", fit_status=result["status"]))
        return result
    except BaseException as exc:
        elapsed = time.monotonic()-started
        failed = dict(schema="pooled_mean_observation_fold_v1", status="failed", error=repr(exc),
                      binding=binding, charged_wall_seconds=elapsed,
                      retained_remaining_seconds_after_attempt=max(0., float(allowance["retained_remaining_seconds"])-elapsed),
                      goal_complete=False)
        write(output / "result.json", failed)
        write(output / "progress.json", failed)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "allowance", "native", "bank-proof", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--task", choices=("3class", "4class"), required=True)
    parser.add_argument("--grouping", choices=("source", "subject"), required=True)
    parser.add_argument("--fold", type=int, choices=range(5), required=True)
    parser.add_argument("--confidence", choices=("parametric", "histogram"), required=True)
    parser.add_argument("--seconds", type=float, required=True)
    parser.add_argument("--max-nfev", type=int, default=600)
    args = parser.parse_args()
    from tools.cpu_fit_slots import reserve
    with reserve(ROOT.parent / "work/cpu_fit_slots", timeout=min(args.seconds, 60)):
        result = run(args)
    print(json.dumps(dict(status=result["status"], charged_wall_seconds=result["charged_wall_seconds"])))
    return 0 if result["status"] == "converged" else 2


if __name__ == "__main__":
    raise SystemExit(main())
