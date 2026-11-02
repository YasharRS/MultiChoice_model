"""Finish this one registered stage; no recurring scheduler or adaptive search.

Attach to the existing source uploader, never start another. Then preflight and
submit exactly the immutable six notebooks, audit, preserve/collect and execute
the preregistered TRAIN review once. Any failure stops with its record retained.
"""
from __future__ import annotations
from pathlib import Path
from datetime import datetime,timezone
import argparse,json,os,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,sha
from tools.kaggle_parallel_vision import state_lock,write_json


def process(pid):
    if type(pid) is not int or pid<=0:raise ValueError('Positive existing uploader PID required')
    command=f'Get-CimInstance Win32_Process -Filter "ProcessId={pid}" | Select-Object ProcessId,Name,CreationDate,CommandLine | ConvertTo-Json -Compress'
    result=subprocess.run(['powershell.exe','-NoProfile','-Command',command],capture_output=True,text=True,timeout=20,check=True)
    return json.loads(result.stdout) if result.stdout.strip() else None


def run(pointer,api,science,uploader_pid):
    pointer,api,science=map(lambda p:Path(p).resolve(),(pointer,api,science));prepared=read(pointer)
    jobs,state=Path(prepared['jobs']),Path(prepared['state']);manifest=read(jobs);root=state.parent
    proof=read(root/'independent_input_preflight_01.json')
    if (len(manifest['jobs'])!=6 or not all(j.get('current_native_precision_R3') for j in manifest['jobs'])
        or proof['status']!='verified_not_submitted' or proof['jobs_manifest']['sha256']!=sha(jobs)):
        raise ValueError('Exact six-job immutable scientific input preflight required')
    record=root/'precision_stage_controller.json'
    if record.exists():raise FileExistsError('Inspect existing finite-stage controller; never duplicate')
    upload=root/'private_source_upload_manifest.json';uploads=read(upload)['jobs'];source=process(uploader_pid)
    if source and (source['Name'].lower()!='python.exe' or 'upload_private_wang_bundles.py' not in source['CommandLine']
        or manifest['run_id'] not in source['CommandLine']):raise ValueError('Uploader PID/command is not this exact stage')
    names=['tools/run_native_precision_stage.py','tools/monitor_native_precision.py','tools/collect_native_precision.py',
        'behavioral/research/native_precision_validation.py','tools/native_precision_inventory.py','tools/native_precision_source.py',
        'tools/drive_matched_patch_artifact.py','tools/drive_time_native_inventory.py','tools/native_source_storage.py',
        'behavioral/research/native_precision_plan.py','tools/kaggle_parallel_vision.py','tools/verify_native_precision_submission.py',
        'tools/review_native_precision_choices.py','behavioral/research/native_precision_choice.py',
        'behavioral/research/drive_time_native_choice.py','tools/review_drive_time_native_choices.py',
        'tools/fit_pooled_observation.py','behavioral/research/case_locked_readout.py',
        'research/NATIVE_PRECISION_CHOICE_REVIEW_20261103.json','research/NATIVE_PRECISION_R3_DESIGN_20261103.json']
    hashes={name:sha(ROOT/name) for name in names};steps=[];logs=root/'stage_controller_logs';logs.mkdir()
    value=dict(schema='finite_registered_native_precision_controller_v1',pid=os.getpid(),status='running',phase='waiting_existing_private_uploader',
        jobs_manifest=str(jobs),jobs_manifest_sha256=sha(jobs),existing_uploader=source,source_sha256=hashes,steps=steps,
        recurring_scheduler=False,recurring_scheduler_status='PAUSED',new_parameter_search=False,human_fit_accepted=False,goal_complete=False)
    tick=time.monotonic()
    def save(**extra):
        value.update(extra,updated_at=datetime.now(timezone.utc).isoformat(),wall_seconds=time.monotonic()-tick);write_json(record,value)
    def execute(label,python,script,args,timeout):
        if any(sha(ROOT/n)!=d for n,d in hashes.items()):raise ValueError('Bound scientific/controller source changed')
        log=logs/(f'{len(steps):02d}-'+label+'.log');start=time.monotonic();save(phase=label)
        with log.open('x',encoding='utf-8') as stream:
            child=subprocess.Popen([str(python),'-X','utf8','-u',str(ROOT/script),*map(str,args)],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
            save(child_pid=child.pid,child_script=script)
            try:code=child.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                # Preserve identity; a timeout does not establish process exit.
                save(status='needs_review',phase='child_watchdog_elapsed_process_status_unresolved',child_pid=child.pid)
                raise RuntimeError('Child watchdog elapsed; inspect same child and exact remote versions before any further action')
        steps.append(dict(step=label,returncode=code,wall_seconds=time.monotonic()-start,log=str(log),log_sha256=sha(log)))
        save(child_pid=None);print(json.dumps(dict(step=label,returncode=code)),flush=True)
        if code:raise RuntimeError(label+' failed; do not duplicate ambiguous work')
    with state_lock(record):
        save();print(json.dumps(dict(stage_controller_pid=os.getpid(),record=str(record))),flush=True)
        try:
            while source:
                if time.monotonic()-tick>7200:raise TimeoutError('Source observation watchdog; existing uploader untouched')
                time.sleep(5);current=process(uploader_pid)
                if current and current['CreationDate']!=source['CreationDate']:raise ValueError('Uploader PID was reused')
                source=current
            for artifact in uploads:
                journal=read(root/'private_sources'/(artifact['job']+'.json'))
                if (journal['status']!='ready_private_v1' or journal['ref']!=artifact['bundle_input']['ref']
                    or journal['bundle_sha256']!=artifact['bundle_sha256']):raise ValueError('Private source did not finish; no notebook submitted')
            if state.exists() and any(v.get('version_number') or v.get('submission_requested_at') for v in read(state)['jobs'].values()):
                raise ValueError('Existing/ambiguous submission requires reconciliation, never a second dispatch')
            execute('official_preflight',api,'tools/kaggle_parallel_vision.py',['--jobs',jobs,'--state',state,'--action','preflight'],180)
            execute('submit_once',api,'tools/kaggle_parallel_vision.py',['--jobs',jobs,'--state',state,'--action','submit'],240)
            execute('server_exact_version_audit',api,'tools/verify_native_precision_submission.py',
                ['--jobs',jobs,'--state',state,'--output',root/'server_submission_validation_01.json'],240)
            write_json(root/'submitted_deployment_snapshot_01.json',read(state))
            execute('monitor_preserve_independently_collect',api,'tools/monitor_native_precision.py',
                ['--jobs',jobs,'--state',state,'--api-python',api,'--science-python',science],45120)
            native=read(root/'native_controller.json')
            if native['status']!='native_bank_verified':raise ValueError('Full verified native bank required before TRAIN review')
            execute('registered_ownTRAIN_R3_review',science,'tools/review_native_precision_choices.py',
                ['--registration',ROOT/'research/NATIVE_PRECISION_CHOICE_REVIEW_20261103.json',
                 '--bank',root/'verified_01/comparison.json','--preflight-proof',ROOT.parent/'work/pooled_human_fit_20261101/native_precision_choice_preflight_01.json',
                 '--output',ROOT.parent/'work/pooled_human_fit_20261101/native_precision_R3_TRAIN_review_01.json'],300)
            save(status='R3_review_ready_requires_independent_metric_audit',phase='stage_finished_not_human_fit',child_pid=None)
        except Exception as exc:
            save(status='needs_review',error=type(exc).__name__+': '+str(exc))
            print(json.dumps(dict(status='needs_review',error=type(exc).__name__+': '+str(exc))),flush=True)
    return value


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('pointer','api-python','science-python'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--uploader-pid',type=int,required=True);a=p.parse_args()
    r=run(a.pointer,a.api_python,a.science_python,a.uploader_pid)
    raise SystemExit(0 if r['status']=='R3_review_ready_requires_independent_metric_audit' else 2)
