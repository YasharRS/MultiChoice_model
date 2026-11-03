"""Verify exact privatev1 source, GPU request and registered four-arm ownership."""
from pathlib import Path
from datetime import datetime,timezone
import argparse
import json
import sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.kaggle_parallel_vision import account_client,get_existing,prepare_job,notebook_fingerprint,normalize_kernel_ref,write_json
from tools.nmda_train_confirmation_api import read,bind,DESIGN


def verify(jobs,state,output):
    jobs,state,output=map(lambda p:Path(p).resolve(),(jobs,state,output))
    if output.exists():raise FileExistsError('Preserve each exact-version server audit')
    manifest=read(jobs);deployment=read(state);design=read(DESIGN)
    if manifest['run_id']!=deployment['run_id'] or len(manifest['jobs'])!=3:raise ValueError('Exact registered image run required')
    checked=[]
    for job in manifest['jobs']:
        if (not job.get('current_NMDA_train_confirmation_v29') or job['nmda_confirmation_design']!=design['jobs'][job['job']]
                or job['required_GPU_workers']!=2 or job['snn_training'] or job['human_data_uploaded']):raise ValueError('Unregistered native scope')
        saved=deployment['jobs'][job['job']];_,_,fingerprint=prepare_job(job)
        if saved['version_number']!=1 or saved['ref']!=job['kernel_slug']:raise ValueError('Exact submitted ref/v1 required')
        with account_client(job) as client:existing=get_existing(client,job)
        if existing is None:raise ValueError('Reconcile ambiguous or invisible submission; never duplicate')
        m=existing.metadata;actual=notebook_fingerprint(existing.blob.source)
        if (not m.is_private or not m.enable_gpu or m.machine_shape!='NvidiaTeslaT4'
                or m.current_version_number!=1 or normalize_kernel_ref(m.ref,job['kernel_slug'])!=job['kernel_slug']
                or actual!=fingerprint or saved['source_fingerprint']!=fingerprint):raise ValueError('Official source/privacy/version/GPU request differs')
        checked.append(dict(ref=job['kernel_slug'],version=1,is_private=True,enable_gpu=True,machine_shape=m.machine_shape,source_fingerprint=actual,runtime_GPU_access_verified=False))
    result=dict(status='verified',checked_at=datetime.now(timezone.utc).isoformat(),jobs_manifest=bind(jobs),deployment=bind(state),jobs=checked,
        actual_CUDA_requires_worker_gates=True,actual_utilization_requires_fresh_worker_telemetry=True,human_fit_accepted=False,goal_complete=False)
    write_json(output,result);return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('jobs','state','output'):parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args();result=verify(args.jobs,args.state,args.output)
    print(json.dumps(dict(status=result['status'],jobs=len(result['jobs']))))
