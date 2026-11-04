"""Journaled independent private source transfers; never submit a notebook."""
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
from tools.nmda_charge_image_api import read,bind
from tools.kaggle_parallel_vision import write_json,state_lock


def run(jobs,state,proof):
    jobs,state,proof=map(lambda p:Path(p).resolve(),(jobs,state,proof))
    manifest=read(jobs);pre=read(proof);root=state.parent;record=root/'source_upload_controller.json'
    if record.exists():raise FileExistsError('Inspect/reconcile the actual prior upload process; never duplicate')
    if pre['status']!='verified_not_submitted' or pre['jobs_manifest']!=bind(jobs) or len(manifest['jobs'])!=3:
        raise ValueError('Independent complete six-account input preflight required')
    for job in manifest['jobs']:validate(job)
    folder=root/'source_uploads';folder.mkdir();start=time.monotonic()
    result=dict(status='running',pid=os.getpid(),jobs_manifest=bind(jobs),preflight=bind(proof),results=[],notebook_submissions=0)
    def save(**fields):result.update(fields,wall_seconds=time.monotonic()-start);write_json(record,result)
    def one(job):
        journal=folder/(job['job']+'.json')
        try:
            upload(job,journal);value=read(journal)
            return dict(account=job['account'],status=value['status'],ref=value['ref'],journal=str(journal))
        except Exception as exc:return dict(account=job['account'],status='needs_cause_review',error=type(exc).__name__,journal=str(journal))
    with state_lock(record):
        save()
        with ThreadPoolExecutor(max_workers=3) as pool:
            for value in pool.map(one,manifest['jobs']):result['results'].append(value);save();print(json.dumps(value),flush=True)
        save(status='ready' if all(r['status']=='ready_private_v1' for r in result['results']) else 'needs_cause_review')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('jobs','state','proof'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();r=run(a.jobs,a.state,a.proof);raise SystemExit(0 if r['status']=='ready' else 2)
