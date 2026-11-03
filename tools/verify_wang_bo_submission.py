"""Read exact submitted privacy, GPU request, v1 and notebook fingerprint."""
from pathlib import Path
import argparse,json,sys
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.kaggle_parallel_vision import account_client,get_existing,prepare_job,notebook_fingerprint,normalize_kernel_ref,write_json
from tools.vision_artifacts import sha256_file


def verify(jobs,state,output):
    jobs,state,output=map(lambda p:Path(p).resolve(),(jobs,state,output))
    if output.exists():raise FileExistsError('Preserve every server audit')
    manifest=json.loads(jobs.read_text());deployment=json.loads(state.read_text());results=[]
    flags=('current_Wang_BO_initial_v29','current_Wang_BO_adaptive_v29')
    if (len(manifest['jobs'])!=6 or not any(all(j.get(flag) for j in manifest['jobs']) for flag in flags)
            or any(sum(bool(j.get(flag)) for flag in flags)!=1 for j in manifest['jobs'])):
        raise ValueError('Six homogeneous registered initial or adaptive TRAIN shards required')
    for job in manifest['jobs']:
        saved=deployment['jobs'][job['job']];_,_,fingerprint=prepare_job(job)
        if saved['version_number']!=1 or saved['ref']!=job['kernel_slug']:raise ValueError('Exact v1 submission state required')
        with account_client(job) as client:existing=get_existing(client,job)
        if existing is None:raise ValueError('Submitted notebook is not visible; reconcile rather than duplicate')
        m=existing.metadata;actual=notebook_fingerprint(existing.blob.source)
        if (not m.is_private or not m.enable_gpu or m.machine_shape!='NvidiaTeslaT4'
                or m.current_version_number!=1 or normalize_kernel_ref(m.ref,job['kernel_slug'])!=job['kernel_slug']
                or actual!=fingerprint or saved['source_fingerprint']!=fingerprint):
            raise ValueError('Server source/version/privacy/GPU request differs')
        results.append(dict(ref=job['kernel_slug'],version=1,is_private=m.is_private,enable_gpu=m.enable_gpu,
            machine_shape=m.machine_shape,source_fingerprint=actual,runtime_GPU_access_verified=False))
    result=dict(status='verified',checked_at=datetime.now(timezone.utc).isoformat(),jobs_manifest_sha256=sha256_file(jobs),
        deployment_sha256=sha256_file(state),jobs=results,server_audit_source_sha256=sha256_file(__file__),
        actual_CUDA_still_requires_worker_gates=True,human_fit_accepted=False,goal_complete=False)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('jobs','state','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();r=verify(a.jobs,a.state,a.output)
    print(json.dumps(dict(status=r['status'],jobs=[dict(ref=j['ref'],version=1,is_private=True,GPU_requested=True) for j in r['jobs']])))

