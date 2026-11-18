"""Read official exact-run metadata and write the confirmation observer plan."""
from argparse import ArgumentParser
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from tools import deploy_wang_accuracy_dt as deploy
from tools.deploy_sized_wang_hosted_resume import exact_kernel


def pin(path):
    data = path.read_bytes()
    return dict(path=str(path.resolve()), sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))


def write_new(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


parser = ArgumentParser()
parser.add_argument("--deployment", type=Path, required=True)
mode = parser.add_mutually_exclusive_group(required=True)
mode.add_argument("--plan", type=Path)
mode.add_argument("--backup-only", action="store_true")
args = parser.parse_args()
doc = deploy.checked(deploy.bind(args.deployment))
job = doc["job"]
deployment_pin = pin(args.deployment)
preparation = deploy.checked(deploy.bind(args.deployment.with_name("local_preparation.json")))
assert doc["status"] == "exact_private_v1" and deploy.exact_version(doc) == 1
if args.backup_only:
    assert doc["request"]["schema"] == "shared_K3_connector_native_request_v1"
    assert preparation["schema"] == "shared_K3_connector_local_preparation_v1"
with deploy.kaggle.account_client(job, timeout=(10, 30)) as client:
    proof = deploy.check_exact_source(client, doc, 1)
    metadata, fingerprint = exact_kernel(client, job["kernel_slug"], 1)
    existing = deploy.kaggle.get_existing(client, job)
    assert existing.metadata.current_version_number == 1
    assert fingerprint == proof["source_fingerprint"] == doc["source_fingerprint"]
    assert metadata.is_private is True and metadata.enable_gpu is True and metadata.enable_tpu is False
    assert metadata.machine_shape == "NvidiaTeslaT4"
    status = deploy.kaggle.status_request(client, job, 1)
stamp = datetime.now(timezone.utc).isoformat()
assert pin(args.deployment) == deployment_pin
attestation = dict(proof, checked_at=stamp, enable_gpu=True, enable_tpu=False,
    kernel_id=doc["submission"]["kernel_id"], latest_exact_version_verified=True,
    actual_GPU_use_not_yet_attested=True, runtime_CUDA_verified=False)
attestation_path = args.deployment.with_name("official_start_attestation.json")
review_path = args.deployment.with_name("server_submission_validation_01.json")
# The two records serve both later cache admission and the local exact observer.
assert not any(path.exists() for path in (args.plan, attestation_path, review_path) if path is not None)
write_new(attestation_path, attestation)
write_new(review_path, dict(schema="official_private_GPU_exact_submission_review_v1",
    status="verified", checked_at=stamp, actual_deployment=deployment_pin, jobs=[attestation],
    server_session_status=status["status"], runtime_access_and_utilization_need_worker_evidence=True,
    human_fit_accepted=False, goal_complete=False, remote_mutations=0))
if args.plan is not None:
    exploratory = doc["task"] == "3class"
    lock = "working_reference" if exploratory else "bridge_lock"
    schema = "exploratory_intrinsic_wang_monitor_plan_v1" if exploratory else "intrinsic_filtered_wang_monitor_plan_v1"
    write_new(args.plan, dict(schema=schema, prepared=preparation["prepared_run"],
        jobs=[dict(deployment=deployment_pin, expected_request=preparation["next_request"],
                   prior_history=preparation["history"], **{lock: preparation[lock]})]))
print(json.dumps(dict(ref=proof["ref"], version=1, status=status["status"], checked_at=stamp,
    plan=pin(args.plan) if args.plan is not None else None, attestation=pin(attestation_path))))
