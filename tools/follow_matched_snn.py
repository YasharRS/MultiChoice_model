"""Monitor submitted exact versions and preserve outputs; never submit/retry.

This controller ends when all published files are backed up, leaving scientific
checkpoint and human-fit review pending. A status file is not proof of liveness:
the operating-system process/session handle must also be checked by its owner.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write
from tools import kaggle_parallel_vision as launcher
from tools import vision_artifacts


def ready(state,manifest,folder):
    for job in manifest['jobs']:
        saved=state.get('jobs',{}).get(job['job'],{})
        if saved.get('version_number')!=1 or saved.get('ref')!=job['kernel_slug'] or saved.get('status') not in launcher.TERMINAL:
            return False
        path=folder/'artifact_inventory'/(job['job']+'.json')
        if not path.is_file():return False
        value=read(path)
        if value.get('ref')!=job['kernel_slug'] or value.get('version_number')!=1 or not value.get('backup_complete'):
            return False
    return True


def run(jobs,state,weights,seconds=7200,interval=45):
    jobs,state,weights=map(Path,(jobs,state,weights));manifest=read(jobs)
    if manifest.get('stage') not in ('research_matched_snn', 'research_plasticity_competition', 'research_homeostatic_snn', 'research_multiwinner_snn'):
        raise ValueError('Only submitted matched SNN or registered competition jobs')
    initial=read(state)
    if any(initial.get('jobs',{}).get(j['job'],{}).get('version_number')!=1 for j in manifest['jobs']):
        raise ValueError('All jobs must already have exact version1; controller cannot submit')
    started=time.monotonic();progress=state.parent/'preservation_controller.json'
    record=dict(schema='matched_snn_preservation_controller_v1',status='monitoring',process_id=os.getpid(),
        jobs=str(jobs.resolve()),state=str(state.resolve()),remote_submissions_allowed=False,human_fit_accepted=False)
    while time.monotonic()-started<seconds:
        record.update(measured_at=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-started)
        try:
            launcher.main(['--jobs',str(jobs),'--state',str(state),'--action','status'])
            code=vision_artifacts.main(['--jobs',str(jobs),'--state',str(state),'--download','--retain-live-logs','--input-weights-root',str(weights)])
            current=read(state)
            record.update(jobs_status={k:v.get('status') for k,v in current['jobs'].items()},last_backup_exit_code=code)
            if ready(current,manifest,state.parent):
                record.update(status='all_terminal_and_preserved_scientific_review_pending',finished_at=datetime.now(timezone.utc).isoformat())
                write(progress,record)
                print(json.dumps(record),flush=True)
                return record
            record.pop('last_error',None)
        except Exception as exc:
            record['last_error']=launcher.error_info(exc)
        write(progress,record)
        time.sleep(min(interval,max(0,seconds-(time.monotonic()-started))))
    record.update(status='monitor_window_ended_check_exact_jobs_and_incomplete_backups',finished_at=datetime.now(timezone.utc).isoformat())
    write(progress,record)
    return record


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('jobs','state','weights'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--seconds',type=float,default=7200)
    p.add_argument('--interval',type=float,default=45)
    a=p.parse_args()
    run(a.jobs,a.state,a.weights,a.seconds,a.interval)
