"""One finite exact-version controller for all six registered native pilots.

Backup every published output, then independently collect each model family.
No submission, parameter proposal, human fit or recurring scheduler is started.
"""
from pathlib import Path
from datetime import datetime,timezone
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.kaggle_parallel_vision import write_json,state_lock
from tools.vision_artifacts import sha256_file


def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def bind(p):return dict(path=str(Path(p).resolve()),sha256=sha256_file(p))


def monitor(jobs,state,registration):
    jobs,state,registration=map(lambda p:Path(p).resolve(),(jobs,state,registration))
    work=state.parent;record=work/'log_gain_confirmation_controller.json';logs=work/'log_gain_confirmation_controller_logs'
    if record.exists():raise FileExistsError('Reconcile live/missing/terminal controller before any new process')
    reg,manifest=read(registration),read(jobs)
    if reg['jobs_manifest']!=bind(jobs) or len(manifest['jobs'])!=3:raise ValueError('Exact registered six-job stage required')
    for name,h in reg['source_sha256'].items():
        if sha256_file(ROOT/name)!=h:raise ValueError('Bound controller/collector source changed')
    logs.mkdir();started=time.monotonic();counter=0
    value=dict(schema='finite_six_account_native_image_controller_v30',status='running',phase='monitoring_exact_versions',
        pid=os.getpid(),jobs_manifest=str(jobs),jobs_manifest_sha256=sha256_file(jobs),registration=str(registration),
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
            if terminal.exists():raise FileExistsError('Preserve prior terminal snapshot')
            shutil.copyfile(state,terminal);save(terminal_state=str(terminal))
            if any(s!='COMPLETE' for s in statuses):
                save(status='technical_failure_preserved',phase='cause_review_before_immutable_corrective_attempt');return value
            banks={}
            for family,script in [('population','tools/collect_log_gain_confirmation.py')]:
                subset=reg['subset_manifests'][family]
                if bind(subset['path'])!=subset:raise ValueError('Registered family subset changed')
                output=work/('verified_'+family+'_01')
                save(phase='independent_raw_'+family+'_collection')
                code=invoke(ROOT.parent/'work/vision_runtime/Scripts/python.exe',script,
                    ['--jobs',subset['path'],'--state',terminal,'--output',output],'collect-'+family)
                path=output/'comparison.json'
                if code or not path.exists() or read(path)['status']!='verified':
                    raise RuntimeError('Preserved '+family+' bank requires cause-specific independent review')
                banks[family]=bind(path)
            save(status='log_gain_confirmation_native_bank_verified',phase='awaiting_locked_weight_fullTRAIN_and_equal_path_confirmation',
                verified_banks=banks,new_native_image_paths=sum(read(v['path'])['native_data_paths'] for v in banks.values()))
            return value
        except Exception as exc:
            save(status='needs_cause_review',error=type(exc).__name__+': '+str(exc));raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('jobs','state','registration'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();r=monitor(a.jobs,a.state,a.registration);print(json.dumps(dict(status=r['status'])))
