"""One journaled own-account private capsule transfer per registered image arm."""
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
from tools.nmda_train_confirmation_api import read,bind,DESIGN


def run(jobs,state,proof):
    tick,cpu=time.monotonic(),time.process_time()
    jobs,state,proof=map(lambda p:Path(p).resolve(),(jobs,state,proof))
    manifest=read(jobs);pre=read(proof);work=state.parent
    if pre['status']!='verified_not_submitted' or pre['jobs_manifest']!=bind(jobs):
        raise ValueError('Independent complete actual-input preflight required')
    record=work/'source_upload_controller.json'
    if record.exists():raise FileExistsError('Reconcile an existing upload controller; never duplicate')
    if len(manifest['jobs'])!=3 or len({j['account'] for j in manifest['jobs']})!=3:
        raise ValueError('Three unique registered confirmation accounts required')
    design=read(DESIGN)
    for job in manifest['jobs']:
        if job.get('current_NMDA_train_confirmation_v29') is not True or job['nmda_confirmation_design']!=design['jobs'][job['job']]:raise ValueError('Unregistered confirmation source')
        validate(job)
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
        with ThreadPoolExecutor(max_workers=3) as pool:
            for result in pool.map(one,manifest['jobs']):
                value['results'].append(result);save();print(json.dumps(result),flush=True)
        save(status='ready' if all(r['status']=='ready_private_v1' for r in value['results']) else 'needs_cause_review')
    return value


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('jobs','state','proof'):parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args();result=run(args.jobs,args.state,args.proof)
    raise SystemExit(0 if result['status']=='ready' else 2)
