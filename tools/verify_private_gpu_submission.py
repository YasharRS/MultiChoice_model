"""Verify exact submitted source, version, privacy and requested GPU on server.

No claim about worker CUDA availability, utilization or scientific eligibility.
Never submit, retry, modify access or switch account credential files here.
"""
from pathlib import Path
from datetime import datetime,timezone
import argparse
import json
import sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.kaggle_parallel_vision import (account_client,get_existing,prepare_job,
    notebook_fingerprint,normalize_kernel_ref,write_json)
from tools.vision_artifacts import sha256_file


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
        checks.append(dict(ref=job['kernel_slug'],version=expected,is_private=True,enable_gpu=True,
            requested_machine=m.machine_shape,source_fingerprint=actual,runtime_CUDA_verified=False))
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
