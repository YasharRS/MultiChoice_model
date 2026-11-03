"""One finite local continuation; never polls Kaggle or submits a notebook."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,json,os,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.kaggle_parallel_vision import write_json,state_lock
from tools.vision_artifacts import sha256_file


def read(path):return json.loads(Path(path).read_text(encoding='utf8'))


def parent_process(pid):
    command=f"Get-CimInstance Win32_Process -Filter 'ProcessId = {int(pid)}' | Select-Object ProcessId,CommandLine,CreationDate | ConvertTo-Json -Compress"
    result=subprocess.run(['powershell','-NoProfile','-Command',command],capture_output=True,text=True,timeout=15)
    if result.returncode:raise RuntimeError('Parent liveness could not be established; no fitter started')
    return json.loads(result.stdout) if result.stdout.strip() else None


def ready(stage,native,parent):
    """Saved completion does not override an actually live parent handle."""
    if parent is not None:return False
    if stage.get('status')!='native_bank_verified' or native.get('status')!='native_bank_verified':
        raise ValueError('Native parent stopped without full verified bank; no behavioral fit')
    return True


def run(state,registration,output,review_output,science,parent_pid):
    state,registration,output,review_output,science=map(lambda p:Path(p).resolve(),(state,registration,output,review_output,science))
    root=state.parent;record=root/'behavioral_stage_controller.json'
    if record.exists() or output.exists() or review_output.exists():raise FileExistsError('Inspect existing continuation/fit/review; never duplicate it')
    reg=read(registration);policy=read(reg['policy']['path']);bank=Path(policy['prospective_native_bank'])
    if bank!=root/'verified_01/comparison.json':raise ValueError('Exact registered future native bank required')
    stage=read(root/'stage_controller.json')
    if stage['pid']!=parent_pid:raise ValueError('Registered native parent PID differs')
    initial=parent_process(parent_pid)
    if initial is not None and ('run_native_residual_stage.py' not in initial['CommandLine'] or root.name not in initial['CommandLine']):
        raise ValueError('Parent PID belongs to another command')
    names=('tools/run_native_residual_post_native.py',*reg['source_sha256'])
    hashes={n:sha256_file(ROOT/n) for n in names}
    if any(hashes[n]!=d for n,d in reg['source_sha256'].items()):raise ValueError('Prospective fitter/reviewer source changed')
    hashes[str(registration)]=sha256_file(registration)
    tick=time.monotonic();steps=[];logs=root/'behavioral_controller_logs';logs.mkdir()
    value=dict(schema='finite_rank1_native_residual_behavioral_continuation_v29',status='running',phase='waiting_existing_native_parent',
        pid=os.getpid(),parent_pid=parent_pid,parent_identity=initial,registration=str(registration),output=str(output),
        review_output=str(review_output),source_sha256=hashes,steps=steps,recurring_scheduler=False,
        remote_API_polling=False,new_submissions=0,held_evaluation_performed=False,human_fit_accepted=False,goal_complete=False)
    def save(**fields):
        value.update(fields,updated_at=datetime.now(timezone.utc).isoformat(),wall_seconds=time.monotonic()-tick);write_json(record,value)
    def execute(label,script,args,watchdog):
        if any(sha256_file(ROOT/n)!=d for n,d in hashes.items()):raise ValueError('Bound behavioral source changed')
        log=logs/(f'{len(steps):02d}-'+label+'.log');start=time.monotonic();save(phase=label)
        with log.open('x',encoding='utf8') as stream:
            child=subprocess.Popen([str(science),'-X','utf8','-u',str(ROOT/script),*map(str,args)],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
            save(child_pid=child.pid,child_script=script,child_log=str(log))
            try:code=child.wait(timeout=watchdog)
            except subprocess.TimeoutExpired:
                save(status='needs_review',phase='child_liveness_unresolved')
                raise RuntimeError('Local observation watchdog; child untouched. Revalidate same handle, never duplicate.')
        steps.append(dict(step=label,returncode=code,wall_seconds=time.monotonic()-start,log=str(log),log_sha256=sha256_file(log)))
        save(child_pid=None,child_script=None);print(json.dumps(dict(step=label,returncode=code)),flush=True)
        if code:raise RuntimeError(label+' failed; preserve outputs and demonstrated cause before any retry')
    with state_lock(record):
        save();print(json.dumps(dict(post_native_pid=os.getpid(),record=str(record))),flush=True)
        try:
            while True:
                stage=read(root/'stage_controller.json');native=read(root/'native_controller.json');current=parent_process(parent_pid)
                if current is not None and ('run_native_residual_stage.py' not in current['CommandLine'] or root.name not in current['CommandLine']):
                    raise ValueError('Native parent PID now belongs to another command')
                if current is not None and initial is not None and current['CreationDate']!=initial['CreationDate']:
                    raise ValueError('Native parent PID was reused')
                if ready(stage,native,current):break
                if time.monotonic()-tick>45120:raise TimeoutError('Local waiting watchdog; native parent and remote jobs untouched')
                save(phase='waiting_existing_native_parent');time.sleep(10)
            proof=read(bank)
            if proof.get('schema')!='rank1_native_residual_ownTRAIN_R3_bank_v29' or proof['status']!='verified' or proof['native_data_paths']!=5040:
                raise ValueError('Full independently verified actual native bank required')
            execute('ownTRAIN_choice_first_reporting','tools/fit_native_residual_observers.py',
                ['--registration',registration,'--bank',bank,'--output',output],4000)
            execute('independent_TRAIN_review','tools/review_native_residual_observers.py',
                ['--fits',output,'--output',review_output],1800)
            verified=read(review_output/'TRAIN_verification.json')
            if verified['status'] not in ('verified','verified_available_invalid_preserved'):
                raise ValueError('Independent reporting review missing')
            save(status='TRAIN_behavioral_review_complete',phase='awaiting_failure_directed_scientific_review',
                TRAIN_review=str(review_output/'TRAIN_verification.json'),checked=len(verified['checked']),invalid=len(verified['invalid']))
        except Exception as exc:save(status='needs_review',phase='child_liveness_unresolved' if value.get('child_pid') else 'controller_stopped',error=type(exc).__name__+': '+str(exc))
    return value


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('state','registration','output','review-output','science-python'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--parent-pid',type=int,required=True);a=p.parse_args()
    value=run(a.state,a.registration,a.output,a.review_output,a.science_python,a.parent_pid)
    sys.exit(0 if value['status']=='TRAIN_behavioral_review_complete' else 2)
