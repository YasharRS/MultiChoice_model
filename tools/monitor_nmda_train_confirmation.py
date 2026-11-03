"""Single finite exact-version monitor, full backup and independent collection.

No submission, training or behavioral fitting is performed. A child observation
timeout never restarts a live child; the same process is awaited to termination.
"""
from pathlib import Path
from datetime import datetime, timezone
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


def monitor(jobs,state,registration):
    jobs,state,registration=map(lambda p:Path(p).resolve(),(jobs,state,registration))
    work=state.parent;record=work/'confirmation_controller.json';logs=work/'confirmation_controller_logs'
    if record.exists():raise FileExistsError('Revalidate/reconcile the existing finite controller; never duplicate')
    reg=json.loads(registration.read_text());manifest=json.loads(jobs.read_text())
    if reg['jobs_manifest']!=dict(path=str(jobs),sha256=sha256_file(jobs)):
        raise ValueError('Registered exact scientific manifest required')
    for name,digest in reg['source_sha256'].items():
        if sha256_file(ROOT/name)!=digest:raise ValueError('Bound controller/collector source changed')
    logs.mkdir();started=time.monotonic();counter=0
    value=dict(schema='finite_NMDA_full_TRAIN_confirmation_controller_v29',status='running',phase='monitoring_exact_versions',
        pid=os.getpid(),jobs_manifest=str(jobs),jobs_manifest_sha256=sha256_file(jobs),
        registration=str(registration),recurring_scheduler=False,submits_jobs=False,human_fitting=False,
        human_fit_accepted=False,goal_complete=False)
    def save(**fields):
        value.update(fields,updated_at=datetime.now(timezone.utc).isoformat(),wall_seconds=time.monotonic()-started)
        write_json(record,value)
    def invoke(interpreter,script,args,label):
        nonlocal counter
        counter+=1;path=logs/f'{counter:04d}-{label}.log'
        with path.open('w',encoding='utf-8') as stream:
            child=subprocess.Popen([str(interpreter),'-u',str(ROOT/script),*map(str,args)],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
            save(child_pid=child.pid,child_script=script,child_log=str(path))
            began=time.monotonic()
            while child.poll() is None:
                save(child_observation_seconds=time.monotonic()-began,
                     child_watchdog_notice=time.monotonic()-began>1200)
                time.sleep(2)
            code=child.returncode
        save(child_pid=None,child_script=None,last_child_exit=code)
        return code
    with state_lock(record):
        try:
            save()
            while True:
                invoke(sys.executable,'tools/kaggle_parallel_vision.py',
                    ['--jobs',jobs,'--state',state,'--action','status'],'exact-status')
                invoke(sys.executable,'tools/backup_vision_outputs.py',
                    ['--jobs',jobs,'--state',state,'--input-weights-root',reg['input_weights_root']],'all-published-backup')
                current=json.loads(state.read_text());statuses=[];preserved=[]
                for job in manifest['jobs']:
                    entry=current['jobs'][job['job']]
                    if entry.get('version_number')!=1 or entry.get('ref')!=job['kernel_slug']:
                        raise ValueError('Exact submitted version/ref lost')
                    statuses.append(entry.get('status'))
                    inventory=work/'artifact_inventory'/(job['job']+'.json')
                    data=json.loads(inventory.read_text()) if inventory.exists() else {}
                    preserved.append(data.get('backup_complete') is True)
                save(exact_statuses=statuses,all_available_outputs_preserved=all(preserved))
                terminal=all(s in ('COMPLETE','ERROR','CANCELLED','CANCEL_ACKNOWLEDGED') for s in statuses)
                if terminal and all(preserved):break
                time.sleep(30)
            terminal=work/'terminal_deployment_01.json'
            if terminal.exists():raise FileExistsError('Preserve the prior terminal snapshot')
            shutil.copyfile(state,terminal);save(terminal_state=str(terminal))
            if any(s!='COMPLETE' for s in statuses):
                save(status='technical_failure_preserved',phase='cause_review_required_no_duplicate_retry')
                return value
            save(phase='independent_raw_native_collection')
            output=work/'verified_01/comparison.json'
            code=invoke(ROOT.parent/'work/vision_runtime/Scripts/python.exe','tools/collect_nmda_train_confirmation.py',
                ['--jobs',jobs,'--state',terminal,'--output',output.parent],'independent-native-collection')
            if code or not output.exists():raise RuntimeError('Preserved native outputs require cause-specific collector review')
            result=json.loads(output.read_text())
            if result['status']!='verified':raise ValueError('No complete independently verified native image bank')
            save(phase='independent_cached_and_complementary_union',verified_complement_bank=str(output))
            union=work/'full_TRAIN_verified_01/comparison.json'
            code=invoke(ROOT.parent/'work/vision_runtime/Scripts/python.exe','tools/assemble_nmda_full_TRAIN_confirmation.py',
                ['--bank',output,'--output',union.parent],'independent-full-TRAIN-union')
            if code or not union.exists():raise RuntimeError('Preserved native complement requires independent union review')
            combined=json.loads(union.read_text())
            if combined['status']!='verified' or combined['native_data_paths']!=2520:raise ValueError('Incomplete full-TRAIN paired R3 union')
            save(status='full_TRAIN_bank_verified',phase='awaiting_full_ownTRAIN_choice_and_matched_reporting',
                verified_bank=str(union),new_native_image_paths=result['native_data_paths'],
                reused_native_paths=810,total_native_paths=2520,
                eligible_cases=sum(c['readout_eligible'] for c in combined['candidates']))
            return value
        except Exception as exc:
            save(status='needs_cause_review',error=type(exc).__name__+': '+str(exc))
            raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for n in ('jobs','state','registration'):parser.add_argument('--'+n,type=Path,required=True)
    args=parser.parse_args();result=monitor(args.jobs,args.state,args.registration)
    print(json.dumps(dict(status=result['status'])))
