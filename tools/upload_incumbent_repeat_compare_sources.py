"""One journaled private transfer for the two frozen K4 additional-repeat arms."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse
import json
import os
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.upload_private_wang_bundles import upload,validate
from tools.kaggle_parallel_vision import write_json,state_lock
from tools.nmda_charge_image_api import read,bind


def validate_repeat_owners(jobs):
    expected={(1,'yasharrshahir','personal'),(2,'yshahir','yshahir')}
    actual=set()
    for job in jobs:
        if (job.get('incumbent_repeat_compare_v34') is not True or job.get('tasks')!=['4class']
                or job.get('snn_training') is not False or job.get('human_data_uploaded') is not False
                or job.get('connector_weights_changed') is not False
                or job.get('coupling_fitting') is not False or job.get('recurrent_fitting') is not False):
            raise ValueError('Only frozen K4 additional native repetition jobs may upload')
        repeat=job.get('incumbent_repeat_compare_design',{}).get('static_design',{}).get('repeat')
        if type(repeat) is not int:raise ValueError('Explicit original additional repeat1/2 required')
        if (job.get('incumbent_repeat_v34') is not False or job['native_plan'].get('frozen_precision_conditions')!=[1.,1.5] or job['native_plan']['coverage']['native_data_paths']!=1440 or len(job['native_plan']['batches'])!=80):
            raise ValueError('Only the two locked precision cases and complete paired paths may upload')
        actual.add((repeat,job.get('account'),job.get('profile')))
    if len(jobs)!=2 or actual!=expected:
        raise ValueError('Exactly repeat1 on personal/yasharrshahir and repeat2 on yshahir required')


def run(jobs,state,proof):
    tick,cpu=time.monotonic(),time.process_time()
    jobs,state,proof=map(lambda p:Path(p).resolve(),(jobs,state,proof))
    manifest=read(jobs);pre=read(proof);work=state.parent
    if pre['status']!='verified_not_submitted' or pre['jobs_manifest']!=bind(jobs):
        raise ValueError('Independent complete actual-input preflight required')
    record=work/'source_upload_controller.json'
    if record.exists():raise FileExistsError('Reconcile an existing upload controller; never duplicate')
    validate_repeat_owners(manifest['jobs'])
    for job in manifest['jobs']:validate(job)
    folder=work/'private_sources';folder.mkdir()
    value=dict(status='running',pid=os.getpid(),jobs_manifest=bind(jobs),preflight=bind(proof),results=[],notebook_submissions=0)
    def save(**fields):
        value.update(fields,wall_seconds=time.monotonic()-tick,actual_process_seconds=time.process_time()-cpu);write_json(record,value)
    def one(job):
        journal=folder/(job['job']+'.json')
        try:
            upload(job,journal)
            result=read(journal)
            return dict(account=job['account'],ref=result['ref'],status=result['status'],journal=str(journal))
        except Exception as exc:
            return dict(account=job['account'],status='needs_cause_review',error=type(exc).__name__,journal=str(journal))
    with state_lock(record):
        save()
        with ThreadPoolExecutor(max_workers=2) as pool:
            for result in pool.map(one,manifest['jobs']):
                value['results'].append(result);save();print(json.dumps(result),flush=True)
        save(status='ready' if all(r['status']=='ready_private_v1' for r in value['results']) else 'needs_cause_review')
    return value


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('jobs','state','proof'):parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args();result=run(args.jobs,args.state,args.proof)
    raise SystemExit(0 if result['status']=='ready' else 2)
