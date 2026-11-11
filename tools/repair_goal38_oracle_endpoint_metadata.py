"""Add the verified task tag missing from Goal38 oracle candidate endpoints."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import time

from tools.kaggle_parallel_vision import now, state_lock, write_json
from tools.protected_kinetic_api import bind


TASKS = {"3class": (60, 540), "4class": (80, 720)}
PAIR_FIELDS = ("source_id", "label", "noise_level", "split", "slot", "native_seed", "repeat")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_exact(path, digest):
    data = path.read_bytes()
    require(sha256(data).hexdigest() == digest, "Oracle input SHA256 differs")
    return data


def read_endpoints(path, reference, count, available):
    require(Path(reference["path"]).resolve(strict=True) == path,
            "Endpoint is outside its exact collected bank")
    data = read_exact(path, reference["sha256"])
    rows = {}
    for line in data.decode("utf-8").splitlines():
        row = json.loads(line)
        index = row["index"]
        require(type(index) is int and 0 <= index < available and index not in rows
                and row["split"] == "test_noisy" and row["repeat"] == 0,
                "Unexpected or duplicated oracle R0 endpoint")
        rows[index] = row
    require(len(rows) == count, "Incomplete oracle R0 support")
    return rows


def repair(bank_path, bank_sha256, output):
    started = time.process_time()
    bank_path = Path(bank_path).resolve(strict=True)
    output = Path(output).resolve()
    require(bank_path.name == "comparison.json" and bank_path.parent.name == "verified_01"
            and output.parent == bank_path.parent.parent,
            "Use the original collected bank and a fresh sibling repair directory")
    bank = json.loads(read_exact(bank_path, bank_sha256))
    task = bank.get("task")
    require(task in TASKS, "Unknown oracle task")
    count, available = TASKS[task]
    require(bank.get("schema") == f"verified_goal38_K{task[0]}_image_oracle_R0_v1"
            and bank.get("status") == "verified" and bank.get("terminal_status") == "COMPLETE"
            and bank.get("native_data_paths") == bank.get("paired_protected_paths") == count
            and bank.get("target_informed_same_cohort_diagnostic") is True
            and bank.get("eligible_as_final_model") is False
            and bank.get("new_human_fits") == 0,
            "Require the exact verified COMPLETE diagnostic bank")

    candidate_ref = bank["candidate_endpoint"]
    protected_ref = bank["protected_endpoint"]
    candidate = read_endpoints(bank_path.with_name("candidate_endpoints.jsonl"), candidate_ref, count, available)
    protected = read_endpoints(bank_path.with_name("protected_R0_endpoints.jsonl"), protected_ref, count, available)
    require(candidate.keys() == protected.keys(), "Paired oracle indices differ")
    for index, row in candidate.items():
        old = protected[index]
        require("task" not in row and old.get("task") == task
                and row.get("image_specific_oracle_input") is True
                and row.get("comparison_descriptive_only") is True
                and row.get("eligible_as_final_model") is False,
                "Require the demonstrated missing task tag on each oracle candidate")
        require(all(field in row and field in old and row[field] == old[field] for field in PAIR_FIELDS)
                and isinstance(old.get("physical_native_path"), dict)
                and row.get("paired_baseline_native_path") == old["physical_native_path"],
                "Paired oracle identity differs")

    with state_lock(output):
        output.mkdir(exist_ok=False)
        candidate_path = output / "candidate_endpoints.jsonl"
        with candidate_path.open("x", encoding="utf-8", newline="\n") as stream:
            for index in sorted(candidate):
                row = {**candidate[index], "task": task}
                stream.write(json.dumps(row, allow_nan=False, sort_keys=True) + "\n")
        repaired_candidate = bind(candidate_path)
        original_bank = {"path": str(bank_path), "sha256": bank_sha256}
        provenance = dict(schema="goal38_oracle_endpoint_metadata_repair_v1", task=task,
                          original_bank=original_bank, original_candidate_endpoint=candidate_ref,
                          protected_endpoint=protected_ref, repaired_candidate_endpoint=repaired_candidate,
                          rows_repaired=count, fields_added=["task"], source=bind(__file__),
                          new_remote_runs=0, new_native_paths=0, new_human_fits=0)
        derivative = output / "comparison.json"
        write_json(derivative, {**bank, "candidate_endpoint": repaired_candidate,
                               "candidate_endpoint_metadata_repair": provenance})
        repaired_bank = bind(derivative)
        receipt = output / "repair.json"
        write_json(receipt, {**provenance, "status": "repaired_metadata_only", "repaired_bank": repaired_bank,
                             "actual_process_seconds": time.process_time() - started, "recorded_at": now()})
    return dict(bank=repaired_bank, receipt=bind(receipt))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--bank-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(repair(args.bank, args.bank_sha256, args.output)))


if __name__ == "__main__":
    main()
