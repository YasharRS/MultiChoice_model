"""Finite single-controller private-submit/preserve/verify pipeline, no fitting."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,json,os,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.kaggle_parallel_vision import write_json,state_lock
from tools.vision_artifacts import sha256_file

def process(pid):
    code=f"Get-CimInstance Win32_Process -Filter 'ProcessId = {int(pid)}' | Select-Object ProcessId,CommandLine,CreationDate | ConvertTo-Json -Compress"
    r=subprocess.run(['powershell','-NoProfile','-Command',code],capture_output=True,text=True,timeout=15)
    if r.returncode:raise RuntimeError('Unable to establish uploader liveness')
    return json.loads(r.stdout) if r.stdout.strip() else None

def run(jobs,state,api,science,uploader_pid):
    jobs,state,api,science=map(lambda p:Path(p).resolve(),(jobs,state,api,science));root=state.parent
    manifest=json.loads(jobs.read_text());record=root/'stage_controller.json'
    if record.exists():raise FileExistsError('Revalidate existing finite controller before another')
    if len(manifest['jobs'])!=6 or not all(j.get('current_background_variance_v29') for j in manifest['jobs']):raise ValueError('Exact six-job paired R3 residual-transfer design required')
    proof=root/'independent_input_preflight_01.json';p=json.loads(proof.read_text())
    if p['status']!='verified_not_submitted' or p.get('all_canonical_input_programs_executed') is not True or p.get('native_data_paths')!=2520 or p['jobs_manifest']!={'path':str(jobs),'sha256':sha256_file(jobs)}:raise ValueError('Independent preflight of every actual repaired input program required')
    source=process(uploader_pid)
    if source and ('upload_wang_bo_sources.py' not in source['CommandLine'] or str(root).lower() not in source['CommandLine'].lower().replace('..\\work',str(ROOT.parent/'work').lower())):
        # Resolve the separately journaled PID and exact script as authority;
        # a relative command line need not contain the resolved workspace.
        u=json.loads((root/'source_upload_controller.json').read_text())
        if u['pid']!=uploader_pid or 'upload_wang_bo_sources.py' not in source['CommandLine']:raise ValueError('Uploader PID belongs to a different command')
    names=('tools/run_background_variance_stage.py','tools/monitor_background_variance.py','tools/collect_background_variance.py',
        'tools/verify_background_variance_submission.py','tools/background_variance_inventory.py','tools/background_variance_source.py',
        'behavioral/research/background_variance_validation.py','behavioral/research/background_variance_plan.py',
        'behavioral/research/background_variance_gpu.py','bridge/background_variance_capsule.py','tools/native_source_storage.py',
        'tools/drive_time_native_inventory.py','tools/background_variance_payload.py','decision/background_variance.py','decision/background_variance_validation.py')
    hashes={n:sha256_file(ROOT/n) for n in names};steps=[];logs=root/'stage_controller_logs';logs.mkdir();tick=time.monotonic()
    value=dict(schema='finite_mean_preserving_background_variance_stage_controller_v29',status='running',phase='waiting_existing_source_uploader',pid=os.getpid(),jobs_manifest=str(jobs),jobs_manifest_sha256=sha256_file(jobs),uploader_pid=uploader_pid,source_identity=source,source_sha256=hashes,steps=steps,recurring_scheduler=False,human_fit_accepted=False,goal_complete=False)
    def save(**fields):value.update(fields,updated_at=datetime.now(timezone.utc).isoformat(),wall_seconds=time.monotonic()-tick);write_json(record,value)
    def execute(label,python,script,args,watchdog):
        if any(sha256_file(ROOT/n)!=d for n,d in hashes.items()):raise ValueError('Bound scientific/controller source changed')
        log=logs/(f'{len(steps):02d}-'+label+'.log');start=time.monotonic();save(phase=label)
        with log.open('x',encoding='utf-8') as stream:
            child=subprocess.Popen([str(python),'-X','utf8','-u',str(ROOT/script),*map(str,args)],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
            save(child_pid=child.pid,child_script=script)
            try:code=child.wait(timeout=watchdog)
            except subprocess.TimeoutExpired:
                save(status='needs_review',phase='child_watchdog_elapsed_status_unresolved',child_pid=child.pid)
                raise RuntimeError('Observe the same unresolved child; never duplicate or presume it stopped')
        steps.append(dict(step=label,returncode=code,wall_seconds=time.monotonic()-start,log=str(log),log_sha256=sha256_file(log)));save(child_pid=None)
        print(json.dumps(dict(step=label,returncode=code)),flush=True)
        if code:raise RuntimeError(label+' failed; preserve/reconcile before any technical retry')
    with state_lock(record):
        save();print(json.dumps(dict(stage_controller_pid=os.getpid(),record=str(record))),flush=True)
        try:
            while source:
                if time.monotonic()-tick>7200:raise TimeoutError('Source observation watchdog; existing process untouched')
                time.sleep(5);current=process(uploader_pid)
                if current and current['CreationDate']!=source['CreationDate']:raise ValueError('Uploader PID reused')
                source=current
            upload=json.loads((root/'source_upload_controller.json').read_text())
            if upload['status']!='ready':raise ValueError('Private sources incomplete; no notebook submission')
            items=json.loads((root/'source_inputs.json').read_text())['jobs']
            for artifact in items:
                journal=json.loads((root/'private_sources'/(artifact['job']+'.json')).read_text())
                if journal['status']!='ready_private_v1' or journal['ref']!=artifact['bundle_input']['ref'] or journal['bundle_sha256']!=artifact['bundle_sha256']:raise ValueError('Owned private source identity changed')
            if state.exists() and any(v.get('version_number') or v.get('submission_requested_at') for v in json.loads(state.read_text())['jobs'].values()):raise ValueError('Existing/ambiguous submission must be reconciled, not dispatched again')
            execute('official_preflight',api,'tools/kaggle_parallel_vision.py',['--jobs',jobs,'--state',state,'--action','preflight'],300)
            execute('submit_once',api,'tools/kaggle_parallel_vision.py',['--jobs',jobs,'--state',state,'--action','submit'],600)
            execute('server_exact_v1_audit',api,'tools/verify_background_variance_submission.py',['--jobs',jobs,'--state',state,'--output',root/'server_submission_validation_01.json'],300)
            write_json(root/'submitted_deployment_snapshot_01.json',json.loads(state.read_text()))
            execute('monitor_preserve_collect',api,'tools/monitor_background_variance.py',['--jobs',jobs,'--state',state,'--api-python',api,'--science-python',science],45120)
            native=json.loads((root/'native_controller.json').read_text())
            if native['status']!='native_bank_verified':raise ValueError('All physical paths/source/controls require independent verification')
            save(status='native_bank_verified',phase='awaiting_registered_ownTRAIN_native_step_behavioral_comparison',verified_bank=str(root/'verified_01/comparison.json'))
        except Exception as exc:save(status='needs_review',error=type(exc).__name__+': '+str(exc))
    return value

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('jobs','state','api-python','science-python'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--uploader-pid',type=int,required=True);a=p.parse_args()
    r=run(a.jobs,a.state,a.api_python,a.science_python,a.uploader_pid)
    raise SystemExit(0 if r['status']=='native_bank_verified' else 2)

