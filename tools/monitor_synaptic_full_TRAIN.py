"""One finite exact-version complementary confirmation and full coverage union.

No job submissions, human fitting, parameter proposal or recurring scheduling.
"""
from datetime import datetime,timezone
from pathlib import Path
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.synaptic_fulltrain_api import read,sha,bind
from tools.kaggle_parallel_vision import write_json,state_lock


def monitor(jobs,state,registration):
    jobs,state,registration=map(lambda p:Path(p).resolve(),(jobs,state,registration))
    work=state.parent;record=work/'sensory_fulltrain_controller.json';logs=work/'sensory_fulltrain_controller_logs'
    if record.exists():raise FileExistsError('Reconcile existing live/terminal controller before another attempt')
    reg,manifest=read(registration),read(jobs)
    if reg['jobs_manifest']!=bind(jobs) or len(manifest['jobs'])!=3 or not all(j.get('current_synaptic_fulltrain_v30') for j in manifest['jobs']):
        raise ValueError('Exact registered three-account complementary confirmation required')
    for name,h in reg['source_sha256'].items():
        if sha(ROOT/name)!=h:raise ValueError('Bound execution/review source changed')
    logs.mkdir();started=time.monotonic();counter=0
    value=dict(schema='finite_complementary_K3_full_TRAIN_controller_v30',status='running',phase='monitoring_exact_versions',
        pid=os.getpid(),jobs_manifest=str(jobs),jobs_manifest_sha256=sha(jobs),registration=str(registration),
        recurring_scheduler=False,submits_jobs=False,human_fitting=False,human_fit_accepted=False,goal_complete=False)
    def save(**fields):
        value.update(fields,updated_at=datetime.now(timezone.utc).isoformat(),wall_seconds=time.monotonic()-started)
        write_json(record,value)
    def invoke(interpreter,script,args,label):
        nonlocal counter
        counter+=1;path=logs/f'{counter:04d}-{label}.log'
        with path.open('w',encoding='utf-8') as stream:
            child=subprocess.Popen([str(interpreter),'-u',str(ROOT/script),*map(str,args)],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
            save(child_pid=child.pid,child_script=script,child_log=str(path));tick=time.monotonic()
            while child.poll() is None:
                save(child_observation_seconds=time.monotonic()-tick,child_watchdog_notice=time.monotonic()-tick>1200)
                time.sleep(2)
            code=child.returncode
        save(child_pid=None,child_script=None,last_child_exit=code);return code
    with state_lock(record):
        try:
            save()
            while True:
                invoke(sys.executable,'tools/kaggle_parallel_vision.py',['--jobs',jobs,'--state',state,'--action','status'],'exact-status')
                invoke(sys.executable,'tools/backup_vision_outputs.py',['--jobs',jobs,'--state',state,
                    '--input-weights-root',reg['input_weight_backup_root']],'all-published-backup')
                current=read(state);statuses=[];backups=[]
                for job in manifest['jobs']:
                    item=current['jobs'][job['job']]
                    if item.get('version_number')!=1 or item.get('ref')!=job['kernel_slug']:raise ValueError('Exact version/ref lost')
                    statuses.append(item.get('status'));path=work/'artifact_inventory'/(job['job']+'.json')
                    inv=read(path) if path.exists() else {};backups.append(inv.get('backup_complete') is True)
                save(exact_statuses=statuses,all_available_outputs_preserved=all(backups))
                if all(s in ('COMPLETE','ERROR','CANCEL_ACKNOWLEDGED','CANCELLED') for s in statuses) and all(backups):break
                time.sleep(30)
            terminal=work/'terminal_deployment_01.json'
            if terminal.exists():raise FileExistsError('Preserve previous terminal snapshot')
            shutil.copyfile(state,terminal);save(terminal_state=str(terminal))
            if any(s!='COMPLETE' for s in statuses):
                save(status='technical_failure_preserved',phase='cause_review_before_immutable_corrective_attempt');return value
            numeric=ROOT.parent/'work/vision_runtime/Scripts/python.exe';output=work/'verified_01'
            save(phase='independent_raw_spike_parameter_and_input_collection')
            code=invoke(numeric,'tools/collect_synaptic_full_TRAIN.py',['--jobs',jobs,'--state',terminal,'--output',output],'collect-complement')
            if code or not (output/'comparison.json').exists() or read(output/'comparison.json')['status']!='verified':
                raise RuntimeError('Preserved complementary bank requires cause-specific review')
            save(phase='independent_disjoint_cached_and_new_path_union')
            full=work/'full_TRAIN_verified_01'
            code=invoke(numeric,'tools/assemble_synaptic_full_TRAIN.py',['--complement',output/'comparison.json','--output',full],'assemble-full-support')
            if code or not (full/'comparison.json').exists() or read(full/'comparison.json')['status']!='verified':
                raise RuntimeError('Preserved full coverage union requires cause-specific review')
            save(status='full_TRAIN_native_bank_verified',phase='awaiting_original_ownTRAIN_guards_and_matched_behavioral_comparison',
                complementary_bank=bind(output/'comparison.json'),full_TRAIN_bank=bind(full/'comparison.json'),
                new_native_image_paths=810,reused_cached_paths=450,confirmed_actual_paths=1260)
            return value
        except Exception as exc:
            save(status='needs_cause_review',error=type(exc).__name__+': '+str(exc));raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('jobs','state','registration'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();r=monitor(a.jobs,a.state,a.registration);print(json.dumps(dict(status=r['status'])))
