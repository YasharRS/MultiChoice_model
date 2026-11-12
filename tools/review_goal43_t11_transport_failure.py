"""Verify the actual first K3 terminal error before applying the sealed repair."""

from argparse import ArgumentParser
from pathlib import Path

from tools import repair_goal43_t11_recurrence_transport as repair
from tools import run_goal43_t11_recurrence as launcher
from tools.protected_kinetic_api import bind, read
from tools.verify_private_gpu_submission import verify_pinned_worker
from tools.windows_artifact_inventory import WindowsArtifactInventory


RUN = repair.WORK/repair.FIRST_RUN
POOL = repair.builder.OUT
FAILURE = "Cannot retrieve the values of state variables in standalone code before the simulation has been run."


def review(output):
    output = output.resolve()
    repair.builder.require(output.parent == POOL.resolve() and not output.exists(),"Use a fresh Goal43 failure receipt")
    prep = read(RUN/"preparation.json")
    jobs = repair.builder.checked(prep["jobs_manifest"])
    job,fingerprint,_,_ = launcher.context(jobs)
    terminal = bind(RUN/"terminal_deployment_01.json")
    saved = read(terminal["path"])["jobs"][job["job"]]
    official = bind(RUN/"server_submission_validation_01.json")
    proof = read(official["path"])
    server, = proof["jobs"]
    repair.builder.require(saved["status"] == "ERROR" and saved["version_number"] == server["version"] == 1
        and saved["ref"] == server["ref"] == job["kernel_slug"]
        and saved["source_fingerprint"] == server["source_fingerprint"] == fingerprint
        and proof["jobs_manifest_sha256"] == prep["jobs_manifest"]["sha256"]
        and server["is_private"] is True and server["enable_gpu"] is True,"Exact failed official private v1 required")
    inv = WindowsArtifactInventory(RUN/"artifact_inventory"/(job["job"]+".json"),job,saved,RUN)
    repair.builder.require(inv.value["backup_complete"] and inv.value["session_status"] == "ERROR"
                           and not inv.value["listing_stale"] and not inv.unavailable,
                           "Preserve every available exact-version file first")
    runtime = verify_pinned_worker(job,server,inv)
    failure_logs = []
    for device in (0,1):
        name = f"human_outputs/gpu{device}/switch_fixture.log"
        if name not in inv.verified:
            continue
        text = inv.get(name).read_text(encoding="utf-8",errors="replace")
        if (FAILURE in text and "in run_arm_args" in text and "decision/goal43_recurrence.py" in text
                and "arguments[getattr(group, name)]" in text and "in __eq__" in text):
            failure_logs.append(bind(inv.get(name)))
    result = inv.json("human_outputs/result.json")
    image_files = [name for name in inv.verified if name.startswith("human_outputs/batches/batch_")]
    repair.builder.require(failure_logs and result["trial_count"] == 0
                           and result["status"] == "failed" and not image_files,
                           "No proof of the repaired transport failure, or scope differs")
    return repair.local_fixture.save_new(output,dict(
        schema="goal43_t11_verified_first_transport_failure_v1",
        status="verified_exact_remote_transport_failure_preserved",
        official=official, terminal=terminal, inventory=bind(inv.path), runtime=runtime,
        failure_logs=failure_logs, reported_result=bind(inv.get("human_outputs/result.json")),
        verified_published_files=len(inv.verified), native_image_paths=0, human_outcomes_opened=False,
        failure_mechanism="Duplicate Brian2 VariableView dictionary keys triggered elementwise equality before runtime values existed.",
        only_authorizes_known_technical_repair=True))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True,type=Path)
    print(review(parser.parse_args().output))
