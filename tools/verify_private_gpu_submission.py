"""Verify exact submitted source, version, privacy and requested GPU on server.

No claim about worker CUDA availability, utilization or scientific eligibility.
Never submit, retry, modify access or switch account credential files here.
"""
from pathlib import Path
from datetime import datetime,timezone
import argparse
import json
import re
import sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.kaggle_parallel_vision import (account_client,get_existing,prepare_job,
    notebook_fingerprint,normalize_kernel_ref,write_json)
from tools.vision_artifacts import sha256_file


def pinned_runtime(job):
    image = job.get("required_docker_image")
    compiler = job.get("required_nvcc_version")
    if image is None and compiler is None:
        return {}
    if (not isinstance(image, str)
            or not re.fullmatch(r"gcr\.io/kaggle-private-byod/python@sha256:[0-9a-f]{64}", image)
            or not isinstance(compiler, str) or not re.fullmatch(r"\d+\.\d+\.\d+", compiler)):
        raise ValueError("An immutable Kaggle image and exact NVCC version must be registered together")
    return dict(requested_docker_image=image, docker_image_pinning_type="original",
                required_nvcc_version=compiler)


def verify_pinned_worker(job, submission, inventory):
    """Check the official image and independently preserved runtime compiler output."""
    expected = pinned_runtime(job)
    if not expected:
        return None
    if any(submission.get(key) != value for key, value in expected.items()):
        raise ValueError("The official pinned CUDA submission proof differs")
    name = "pinned_cuda_environment.json"
    receipt = inventory.json(name)
    version = expected["required_nvcc_version"]
    release = version.rsplit(".", 1)[0]
    nvcc = receipt.get("nvcc_output")
    if (receipt.get("schema") != "goal36_pinned_cuda_environment_v1"
            or receipt.get("ref") != job["kernel_slug"] or type(receipt.get("version_number")) is not int
            or receipt["version_number"] != submission["version"] or receipt.get("passed") is not True
            or receipt.get("required_docker_image") != expected["requested_docker_image"]
            or receipt.get("required_nvcc_version") != version or receipt.get("observed_nvcc_version") != version
            or not isinstance(nvcc, str)
            or re.findall(r"\brelease (\d+\.\d+), V(\d+\.\d+\.\d+)\b", nvcc) != [(release, version)]):
        raise ValueError("The worker did not prove the exact registered CUDA compiler")
    return dict(**expected, observed_nvcc_version=version, receipt_sha256=sha256_file(inventory.get(name)))


def verify(jobs,state,output):
    jobs,state,output=(Path(p).resolve() for p in (jobs,state,output))
    if output.exists():raise FileExistsError('Preserve every independent submission audit')
    manifest=json.loads(jobs.read_text());deployment=json.loads(state.read_text());checks=[]
    if deployment['run_id']!=manifest['run_id']:raise ValueError('Exact run identity required')
    for job in manifest['jobs']:
        saved=deployment['jobs'][job['job']];metadata,_,fingerprint=prepare_job(job)
        expected=int(job.get('expected_version_number',1))
        if (saved['version_number']!=expected or saved['ref']!=job['kernel_slug']
                or not saved.get('preflight',{}).get('ok') or metadata['enable_gpu'] is not True):
            raise ValueError('Exact submitted/preflighted GPU version required')
        with account_client(job) as client:existing=get_existing(client,job)
        if existing is None:raise ValueError('Reconcile missing/ambiguous submission; do not duplicate')
        m=existing.metadata;actual=notebook_fingerprint(existing.blob.source)
        if (not m.is_private or not m.enable_gpu or m.machine_shape!=metadata['machine_shape']
                or m.current_version_number!=expected
                or normalize_kernel_ref(m.ref,job['kernel_slug'])!=job['kernel_slug']
                or actual!=fingerprint or saved['source_fingerprint']!=fingerprint):
            raise ValueError('Official privacy/source/version/GPU request mismatch')
        runtime = pinned_runtime(job)
        if runtime and (metadata.get("docker_image") != runtime["requested_docker_image"]
                        or metadata.get("docker_image_pinning_type") != runtime["docker_image_pinning_type"]
                        or m.docker_image != runtime["requested_docker_image"]):
            raise ValueError("Official immutable Docker image differs from the pinned submission")
        checks.append(dict(ref=job['kernel_slug'],version=expected,is_private=True,enable_gpu=True,
            requested_machine=m.machine_shape,source_fingerprint=actual,runtime_CUDA_verified=False,**runtime))
    result=dict(schema='official_private_GPU_exact_submission_review_v1',status='verified',
        checked_at=datetime.now(timezone.utc).isoformat(),jobs_manifest_sha256=sha256_file(jobs),
        deployment_sha256=sha256_file(state),jobs=checks,review_source_sha256=sha256_file(__file__),
        runtime_access_and_utilization_need_worker_evidence=True,human_fit_accepted=False,goal_complete=False)
    write_json(output,result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('jobs','state','output'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();result=verify(a.jobs,a.state,a.output)
    print(json.dumps(dict(status=result['status'],jobs=result['jobs'])))
