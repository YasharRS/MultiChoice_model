"""Admit the exact legacy Goal35 inventory token after digest verification."""

from argparse import ArgumentParser
import json
from pathlib import Path
import time

from tools import audit_goal38_k3_t11_archived_repeat_disagreement as primary


original_init = primary.Inventory.__init__
ORIGINAL = "420de87282cd90239c190d36bd947557ea897a3d8470ca34c1fa25373294dee6"
SOURCE = "f0bde6b767491441a4b3da75e728ab469bc004394d73e62653c00e9176e3e297"
SCHEMA = "goal38_K3_t11_archived_repeat_inventory_schema_repair_v1"


def inventory_init(inventory, proof):
    original_init(inventory, proof)
    if inventory.info["job"] in {f"wang-g35cc-3c-r{r}" for r in range(3)}:
        inventory.files = {row["name"]:row for row in inventory.info["files"]
                           if row["backup_status"] in ("verified", "downloaded")}
    # Inventory.get still checks every local file's SHA256, size and folder containment.


def lock(original, output):
    cpu, wall = time.process_time(), time.perf_counter()
    binding = primary.bound.archive.bind(original)
    source = primary.bound.archive.bind(primary.__file__)
    primary.previous.need(binding["sha256"] == ORIGINAL and source["sha256"] == SOURCE,
                          "Exact preserved original source and registration required")
    return primary.bound.publish(output, dict(schema=SCHEMA, status="locked_legacy_inventory_adapter",
        original=binding, original_source=source, source=primary.bound.archive.bind(__file__),
        failed_attempt=dict(exit_code=1, wall_seconds=1.8508687, process_seconds=None,
                            failure="KeyError: human_outputs/report.json", no_native_data_or_pooled_targets_read=True),
        cause="Original Goal35 terminal inventories label hash-verified available files downloaded, while newer Goal33 uses verified.",
        repair="Accept downloaded only in three exact Goal35 inventories. Every required file still receives fresh SHA256, size and directory validation.",
        unchanged_scientific_policy=True, registration_process_seconds=time.process_time()-cpu,
        registration_wall_seconds=time.perf_counter()-wall))


def replay(registration, digest, output, proof):
    cpu, wall = time.process_time(), time.perf_counter()
    repair = primary.bound.archive.bind(registration)
    plan = primary.read_proof(repair)
    primary.previous.need(repair["sha256"] == digest and plan["schema"] == SCHEMA and plan["source"] == primary.bound.archive.bind(__file__)
                          and plan["original"]["sha256"] == ORIGINAL and plan["original_source"]["sha256"] == SOURCE
                          and not output.exists() and not proof.exists(), "Require one exact technical repair")
    primary.Inventory.__init__ = inventory_init
    outcome = primary.run(primary.previous.checked(plan["original"]), ORIGINAL, output)
    return primary.bound.publish(proof, dict(schema=SCHEMA, status="repair_execution_preserved", registration=repair, result=outcome,
        unchanged_scientific_policy=True, process_seconds=time.process_time()-cpu, wall_seconds=time.perf_counter()-wall))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    register = stages.add_parser("register")
    register.add_argument("--original", required=True, type=Path)
    register.add_argument("--output", required=True, type=Path)
    run = stages.add_parser("evaluate")
    run.add_argument("--registration", required=True, type=Path)
    run.add_argument("--sha256", required=True)
    run.add_argument("--output", required=True, type=Path)
    run.add_argument("--proof", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(lock(args.original,args.output) if args.stage == "register" else
                     replay(args.registration,args.sha256,args.output,args.proof)))
