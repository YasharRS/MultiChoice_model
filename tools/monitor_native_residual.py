"""Single read-only exact-version monitor, preservation and native collection.

Never submits/cancels, changes credentials or fits human observations. Finished
native paths require a separate ownTRAIN-calibrated behavioral comparison.
"""
import argparse,json,os,subprocess,sys,time
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.kaggle_parallel_vision import write_json,state_lock
from tools.vision_artifacts import sha256_file
from tools.finalize_input_reliability import inventories_ready,TERMINAL


def monitor(jobs,state,api,science):
    jobs,state,api,science=map(lambda p:Path(p).resolve(),(jobs,state,api,science))
    manifest=json.loads(jobs.read_text());root=state.parent;record=root/'native_controller.json'
    if record.exists():raise FileExistsError('Revalidate previous controller before creating another')
    if len(manifest['jobs'])!=6 or not all(j.get('current_rank1_native_residual_v29') for j in manifest['jobs']):raise ValueError('Exact registered transfer required')
    tick=time.monotonic();last_backup=0.;steps=[];logs=root/'controller_logs';logs.mkdir()
    source_names=('tools/monitor_native_residual.py','tools/collect_native_residual.py',
        'behavioral/research/native_residual_validation.py','tools/native_residual_inventory.py','tools/native_source_storage.py','tools/drive_time_native_inventory.py','tools/native_residual_source.py','behavioral/research/native_residual_gpu.py','behavioral/research/native_residual_plan.py','bridge/native_residual_capsule.py')
    hashes={n:sha256_file(ROOT/n) for n in source_names}
    value=dict(status='running',phase='exact_version_monitor',pid=os.getpid(),jobs=str(jobs),state=str(state),
        jobs_manifest_sha256=sha256_file(jobs),code_sha256=hashes,steps=steps,human_fit_accepted=False,goal_complete=False,
        software_submits_or_cancels=False,human_fitting_performed=False)
    def save(**extra):
        value.update(extra,updated_at=datetime.now(timezone.utc).isoformat(),wall_seconds=time.monotonic()-tick);write_json(record,value)
    def execute(label,python,script,args,timeout):
        if any(sha256_file(ROOT/n)!=d for n,d in hashes.items()):raise ValueError('Bound collector changed during monitoring')
        log=logs/(f'{len(steps):04d}-'+label+'.log');start=time.monotonic()
        with log.open('w',encoding='utf-8') as stream:
            child=subprocess.Popen([str(python),'-X','utf8','-u',str(ROOT/script),*map(str,args)],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
            save(child_pid=child.pid,child_script=script,child_log=str(log))
            try:r=child.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                save(status='needs_review',phase='child_liveness_unresolved',child_pid=child.pid,child_script=script)
                raise RuntimeError('Observation watchdog expired; child untouched and liveness unresolved. Revalidate same handle before further action.')
            save(child_pid=None,child_script=None)
        steps.append(dict(step=label,returncode=r,wall_seconds=time.monotonic()-start,log=str(log),log_sha256=sha256_file(log)))
        save();print(json.dumps(dict(step=label,returncode=r)),flush=True);return r
    with state_lock(record):
        save();print(json.dumps(dict(controller_pid=os.getpid(),record=str(record))),flush=True)
        try:
            while time.monotonic()-tick<45000:
                if execute('status',api,'tools/kaggle_parallel_vision.py',['--jobs',jobs,'--state',state,'--action','status'],90):
                    save(phase='status_unavailable');time.sleep(30);continue
                deployment=json.loads(state.read_text());statuses={}
                for job in manifest['jobs']:
                    s=deployment['jobs'][job['job']]
                    if s.get('ref')!=job['kernel_slug'] or s.get('version_number')!=1:raise ValueError('Exact submitted version changed')
                    statuses[job['job']]=s.get('status')
                terminal=all(s in TERMINAL for s in statuses.values());save(phase='preserving' if terminal else 'native_running',native_status=statuses)
                if terminal or time.monotonic()-last_backup>180:
                    execute('backup_all',api,'tools/backup_vision_outputs.py',['--jobs',jobs,'--state',state,
                        '--input-weights-root',ROOT.parent/'work/kaggle_parallel_vision/20261031t201300z-current-r10-20261101t213001z/input_weights'],1800)
                    last_backup=time.monotonic()
                if terminal and inventories_ready(manifest['jobs'],root):
                    if any(s!='COMPLETE' for s in statuses.values()):raise ValueError('Terminal native failure preserved; inspect cause before technical retry')
                    target=root/'terminal_deployment_01.json';write_json(target,deployment)
                    code=execute('independent_native_review',science,'tools/collect_native_residual.py',
                        ['--jobs',jobs,'--state',target,'--output',root/'verified_01'],1800)
                    if code:raise ValueError('Native collector did not verify; preserve failure and investigate')
                    save(status='native_bank_verified',phase='awaiting_prospective_ownTRAIN_native_choice_review',
                        native_bank=str(root/'verified_01/comparison.json'));return value
                time.sleep(30)
            raise TimeoutError('Local monitor watchdog; remote workers untouched')
        except Exception as exc:save(status='needs_review',phase='child_liveness_unresolved' if value.get('child_pid') else 'controller_stopped',error=type(exc).__name__+': '+str(exc))
    return value


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('jobs','state','api-python','science-python'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();r=monitor(a.jobs,a.state,a.api_python,a.science_python)
    raise SystemExit(0 if r['status']=='native_bank_verified' else 2)
