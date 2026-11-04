"""One finite exact-version monitor: preserve all files, independently review, stop."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,os,shutil,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.kaggle_parallel_vision import write_json,state_lock


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def bind(p):return dict(path=str(Path(p).resolve()),sha256=sha(p))
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def monitor(jobs,state,registration):
    jobs,state,registration=map(lambda p:Path(p).resolve(),(jobs,state,registration))
    work=state.parent;record=work/'protected_kinetic_controller.json';logs=work/'controller_logs'
    if record.exists():raise FileExistsError('Reconcile actual live/terminal controller before any new process')
    reg,manifest=read(registration),read(jobs)
    if reg['jobs_manifest']!=bind(jobs) or len(manifest['jobs'])!=2:raise ValueError('Exact registered two-task stage required')
    for n,h in reg['source_sha256'].items():
        if sha(ROOT/n)!=h:raise ValueError('Bound controller/collector source changed')
    logs.mkdir();started=time.monotonic();counter=0
    value=dict(schema='finite_protected_kinetic_nominal_controller_v30',status='running',phase='monitoring_exact_versions',
               pid=os.getpid(),jobs_manifest=str(jobs),registration=str(registration),recurring_scheduler=False,
               submits_jobs=False,human_fitting=False,human_fit_accepted=False,goal_complete=False)
    def save(**fields):
        value.update(fields,updated_at=datetime.now(timezone.utc).isoformat(),wall_seconds=time.monotonic()-started);write_json(record,value)
    def invoke(interpreter,script,args,label):
        nonlocal counter
        counter+=1;path=logs/f'{counter:04d}-{label}.log'
        with path.open('w',encoding='utf-8') as stream:
            child=subprocess.Popen([str(interpreter),'-u',str(ROOT/script),*map(str,args)],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
            save(child_pid=child.pid,child_script=script,child_log=str(path));tick=time.monotonic()
            while child.poll() is None:
                save(child_observation_seconds=time.monotonic()-tick,child_watchdog_notice=time.monotonic()-tick>1200);time.sleep(2)
        save(child_pid=None,child_script=None,last_child_exit=child.returncode);return child.returncode
    with state_lock(record):
        try:
            save()
            while True:
                code=invoke(sys.executable,'tools/kaggle_parallel_vision.py',['--jobs',jobs,'--state',state,'--action','status'],'exact-status')
                if code:save(last_poll_failed=True)
                invoke(sys.executable,'tools/backup_vision_outputs.py',['--jobs',jobs,'--state',state,'--input-weights-root',reg['input_weight_backup_root']],'all-published-backup')
                current=read(state);statuses=[];backups=[]
                for job in manifest['jobs']:
                    item=current['jobs'][job['job']]
                    if item.get('version_number')!=1 or item.get('ref')!=job['kernel_slug']:raise ValueError('Exact ref/version lost')
                    statuses.append(item.get('status'));p=work/'artifact_inventory'/(job['job']+'.json')
                    backups.append(p.exists() and read(p).get('backup_complete') is True)
                save(exact_statuses=statuses,all_available_outputs_preserved=all(backups))
                if all(s in ('COMPLETE','ERROR','CANCEL_ACKNOWLEDGED','CANCELLED') for s in statuses) and all(backups):break
                time.sleep(30)
            terminal=work/'terminal_deployment_01.json'
            if terminal.exists():raise FileExistsError('Preserve prior terminal snapshot')
            shutil.copyfile(state,terminal);save(terminal_state=str(terminal))
            if any(s!='COMPLETE' for s in statuses):
                save(status='technical_failure_preserved',phase='cause_review_before_immutable_corrective_attempt');return value
            output=work/'verified_nominal_01.json';save(phase='independent_raw_nominal_collection')
            code=invoke(ROOT.parent/'work/vision_runtime/Scripts/python.exe','tools/collect_protected_kinetic_nominal.py',
                        ['--jobs',jobs,'--state',terminal,'--output',output],'independent-collection')
            if code or not output.exists() or read(output)['status']!='verified':raise RuntimeError('Preserved nominal bank requires cause-specific review')
            eligible=[dict(task=j['task'],parameters=c['parameters']) for j in read(output)['jobs'] for c in j['cases'] if c['nominal_control_eligible']]
            save(status='native_nominal_bank_verified',phase='only_eligible_points_ready_for_exact_head_image_pilot',
                 verified_bank=bind(output),eligible_points=eligible,new_native_image_paths=0)
            return value
        except Exception as exc:
            save(status='needs_cause_review',error=type(exc).__name__+': '+str(exc));raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('jobs','state','registration'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();r=monitor(a.jobs,a.state,a.registration);print(json.dumps(dict(status=r['status'])))
