"""Record the six exact submitted jobs and the single finite local controller.

This seals launch provenance only. It does not assert CUDA access, progress,
behavioral acceptance, or completion of the project Goal.
"""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools.kaggle_parallel_vision import write_json


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def bind(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def seal():
    run = "goal30-native-images-20261104t111745z"
    work = ROOT.parent / "work/kaggle_parallel_vision" / run
    jobs = ROOT / "dist/kaggle_parallel_vision" / run / "jobs_manifest.json"
    state = work / "deployment.json"
    audit_path = work / "server_submission_validation_01.json"
    controller_path = work / "v30_image_controller.json"
    registration = ROOT / "research/NATIVE_IMAGE_STAGE_EXECUTION_20261104_v30_r02.json"
    manifest, deployment, audit, controller = map(read, (jobs, state, audit_path, controller_path))
    expected = {job["kernel_slug"] for job in manifest["jobs"]}
    if len(expected) != 6 or audit["status"] != "verified" or audit["jobs_manifest_sha256"] != bind(jobs)["sha256"]:
        raise ValueError("The registered six-job exact-version submission audit is required")
    reviewed = {item["ref"] for item in audit["jobs"]}
    if reviewed != expected or any(not item["is_private"] or not item["enable_gpu"] or item["version"] != 1 for item in audit["jobs"]):
        raise ValueError("Private GPU v1 source audit is incomplete")
    if controller["status"] != "running" or controller["registration"] != str(registration):
        raise ValueError("Revalidate the unique registered running controller")
    if controller["jobs_manifest_sha256"] != bind(jobs)["sha256"]:
        raise ValueError("The controller follows another manifest")
    current_jobs = []
    for job in manifest["jobs"]:
        item = deployment["jobs"][job["job"]]
        if item["ref"] != job["kernel_slug"] or item["version_number"] != 1:
            raise ValueError("Exact submitted job identity changed")
        current_jobs.append(dict(job=job["job"], ref=item["ref"], version=1,
                                 account=job["account"], profile=job["profile"],
                                 status_at_seal=item["status"]))
    output = ROOT / "research/NATIVE_IMAGE_LAUNCH_REVIEW_20261104_v30.json"
    if output.exists():
        raise FileExistsError("Preserve the prior launch seal")
    receipt = dict(schema="six_account_native_launch_seal_v30", status="exact_private_submissions_verified",
                   recorded_at=datetime.now(timezone.utc).isoformat(), jobs_manifest=bind(jobs),
                   server_submission_audit=bind(audit_path), execution_registration=bind(registration),
                   launch_controller_snapshot=controller, controller_session=9403, jobs=current_jobs,
                   planned_actual_image_paths=3150, planned_canonical_batches=234,
                   new_human_fits=0, live_GPU_utilization_established_by_launch=False,
                   current_best_changed=False, human_fit_accepted=False, goal_complete=False)
    write_json(output, receipt)
    runtime_path = ROOT / "research/GOAL_EXECUTION_20261104_v30.json"
    runtime = read(runtime_path)
    runtime.update(updated_at=receipt["recorded_at"], stage="six_account_native_images_running",
                   current_new_GPU_jobs=current_jobs, current_fitting_processes=[],
                   current_finite_controllers=[dict(pid=controller["pid"], session=9403, record=str(controller_path),
                                                    bound_source="tools/monitor_v30_native_images.py")],
                   new_GPU_submissions=10, planned_native_image_paths=3150,
                   server_submission_review=bind(audit_path), native_image_launch_review=bind(output),
                   current_state=str(state), source_bundle_reused_without_model_changes=False,
                   next_actions=[
                       "Preserve and independently collect all six exact native image banks with the unique controller.",
                       "Prepare matched source0-ownTRAIN choice and equal-freedom time/confidence comparison without held outcomes.",
                       "Use only measured native scores in separate task/context/support GP histories; no surrogate score or automatic negative-result retry.",
                       "Preserve the protected incumbents and original acceptance, folds, and final-identity actual R10 requirements."])
    write_json(runtime_path, runtime)
    return receipt


if __name__ == "__main__":
    value = seal()
    print(json.dumps(dict(status=value["status"], jobs=len(value["jobs"]), human_fit_accepted=False)))
