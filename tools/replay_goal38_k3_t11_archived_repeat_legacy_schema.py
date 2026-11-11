"""Read two exact legacy provenance fields without changing the scientific audit."""

from argparse import ArgumentParser
import json
from pathlib import Path
import time

from tools import replay_goal38_k3_t11_archived_repeat_inventory as inventory


primary = inventory.primary
original_read = primary.read_proof
FIRST_REPAIR = "eea59edd9330f8c11d3603d56167adb23e02be1e0216dc7170a81559d2a126b7"
FIRST_ADAPTER = "857fee4e638471a7a4f331d6c7192ae8f33ce9bd5e15018691f9592ccba032eb"
SCHEMA = "goal38_K3_t11_archived_repeat_legacy_schema_repair_v2"


def compatible_read(proof):
    record = original_read(proof)
    if proof["sha256"] == primary.bound.PRIOR_BOUND_SHA:
        primary.previous.need(record["plan"]["sha256"] == primary.bound.PRIOR_REGISTRATION_SHA and "registration" not in record,
                              "Archived owner proof has a different legacy binding")
        return dict(record, registration=record["plan"])
    return record


def lock(first, output):
    cpu, wall = time.process_time(), time.perf_counter()
    first_repair = primary.bound.archive.bind(first)
    first_source = primary.bound.archive.bind(inventory.__file__)
    primary.previous.need(first_repair["sha256"] == FIRST_REPAIR and first_source["sha256"] == FIRST_ADAPTER,
                          "Require both original immutable earlier attempts")
    return primary.bound.publish(output, dict(schema=SCHEMA, status="legacy_field_names_reconciled", first_repair=first_repair,
        first_adapter=first_source, source=primary.bound.archive.bind(__file__),
        failed_attempt=dict(exit_code=1, wall_seconds=1.8158248, process_seconds=None,
                            failure="KeyError: registration", native_count_arrays_or_pooled_targets_read=False),
        cause="Exact Goal37 t11 owned-path report binds its registration in plan instead of registration.",
        repair="Alias plan only for the immutable original Goal37 owned-path SHA and verify its exact registration hash.",
        unchanged_scientific_policy=True, registration_process_seconds=time.process_time()-cpu,
        registration_wall_seconds=time.perf_counter()-wall))


def evaluate(registration, digest, output, proof):
    cpu, wall = time.process_time(), time.perf_counter()
    repaired = primary.bound.archive.bind(registration)
    record = primary.read_proof(repaired)
    primary.previous.need(repaired["sha256"] == digest and record["schema"] == SCHEMA
                          and record["source"] == primary.bound.archive.bind(__file__)
                          and primary.bound.archive.bind(inventory.__file__) == record["first_adapter"]
                          and not output.exists() and not proof.exists(), "Require the exact sealed legacy adapter")
    primary.read_proof = compatible_read
    prior = inventory.replay(primary.previous.checked(record["first_repair"]), FIRST_REPAIR,
                             output, proof.with_stem(proof.stem+"_inner"))
    return primary.bound.publish(proof, dict(schema=SCHEMA, status="technical_repair_execution_preserved", registration=repaired,
        previous_repair_execution=prior, result=primary.bound.archive.bind(output), unchanged_scientific_policy=True,
        process_seconds=time.process_time()-cpu, wall_seconds=time.perf_counter()-wall))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    register = stages.add_parser("register")
    register.add_argument("--first-repair", required=True, type=Path)
    register.add_argument("--output", required=True, type=Path)
    run = stages.add_parser("evaluate")
    run.add_argument("--registration", required=True, type=Path)
    run.add_argument("--sha256", required=True)
    run.add_argument("--output", required=True, type=Path)
    run.add_argument("--proof", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(lock(args.first_repair,args.output) if args.stage == "register" else
                     evaluate(args.registration,args.sha256,args.output,args.proof)))
