"""One exact-version three-shard monitor, complete backup and independent review."""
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
    if record.exists():raise FileExistsError('Revalidate the previous controller; never duplicate')
    if len(manifest['jobs'])!=3 or not all(j.get('current_human_head_contrast_R1') for j in manifest['jobs']):raise ValueError('Exact three K3 contrast shards required')
    tick=time.monotonic();last_backup=0.;steps=[];logs=root/'controller_logs';logs.mkdir()
    names=('tools/monitor_human_head_contrast.py','tools/collect_human_head_contrast.py','behavioral/research/human_head_contrast_validation.py',
        'tools/review_human_head_contrast_evidence.py','behavioral/research/human_head_contrast_plan.py','bridge/human_head_contrast_capsule.py','bridge/human_bridge_capsule.py','bridge/input_compression_capsule.py','tools/review_human_native_evidence.py')
    hashes={n:sha256_file(ROOT/n) for n in names}
    value=dict(status='running',phase='exact_version_monitor',pid=os.getpid(),jobs=str(jobs),state=str(state),jobs_manifest_sha256=sha256_file(jobs),
        code_sha256=hashes,steps=steps,human_fit_accepted=False,goal_complete=False,software_submits_or_cancels=False,human_fitting_performed=False)
    def save(**extra):
        value.update(extra,updated_at=datetime.now(timezone.utc).isoformat(),wall_seconds=time.monotonic()-tick);write_json(record,value)
    def execute(label,python,script,args,timeout):
        if any(sha256_file(ROOT/n)!=digest for n,digest in hashes.items()):raise ValueError('Bound review sources changed during monitoring')
        log=logs/(f'{len(steps):04d}-'+label+'.log');start=time.monotonic()
        with log.open('w',encoding='utf-8') as stream:
            try:code=subprocess.run([str(python),'-X','utf8','-u',str(ROOT/script),*map(str,args)],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,timeout=timeout).returncode
            except subprocess.TimeoutExpired:code=-1
        steps.append(dict(step=label,returncode=code,wall_seconds=time.monotonic()-start,log=str(log),log_sha256=sha256_file(log)))
        save();print(json.dumps(dict(step=label,returncode=code)),flush=True);return code
    with state_lock(record):
        save();print(json.dumps(dict(controller_pid=os.getpid(),record=str(record))),flush=True)
        try:
            while time.monotonic()-tick<45000:
                if execute('status',api,'tools/kaggle_parallel_vision.py',['--jobs',jobs,'--state',state,'--action','status'],120):
                    save(phase='status_unavailable');time.sleep(30);continue
                deployment=json.loads(state.read_text());statuses={}
                for job in manifest['jobs']:
                    saved=deployment['jobs'][job['job']]
                    if saved.get('ref')!=job['kernel_slug'] or saved.get('version_number')!=1:raise ValueError('Exact submitted version changed')
                    statuses[job['job']]=saved.get('status')
                terminal=all(s in TERMINAL for s in statuses.values());save(phase='preserving' if terminal else 'native_running',native_status=statuses)
                if terminal or time.monotonic()-last_backup>180:
                    execute('backup_all',api,'tools/backup_vision_outputs.py',['--jobs',jobs,'--state',state,'--input-weights-root',
                        ROOT.parent/'work/kaggle_parallel_vision/20261031t201300z-current-r10-20261101t213001z/input_weights'],2400)
                    last_backup=time.monotonic()
                if terminal and inventories_ready(manifest['jobs'],root):
                    if any(s!='COMPLETE' for s in statuses.values()):raise ValueError('Terminal native failure preserved; diagnose before retry')
                    target=root/'terminal_deployment_01.json';write_json(target,deployment)
                    code=execute('independent_native_review',science,'tools/collect_human_head_contrast.py',['--jobs',jobs,'--state',target,'--output',root/'verified_01'],2400)
                    if code:raise ValueError('Native collector did not verify; preserve and inspect')
                    save(status='native_bank_verified',phase='awaiting_ownTRAIN_behavioral_comparison',native_bank=str(root/'verified_01/comparison.json'));return value
                time.sleep(30)
            raise TimeoutError('Local monitor operational watchdog; remote workers unchanged')
        except Exception as exc:save(status='needs_review',phase='controller_stopped',error=type(exc).__name__+': '+str(exc))
    return value


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('jobs','state','api-python','science-python'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();r=monitor(a.jobs,a.state,a.api_python,a.science_python)
    raise SystemExit(0 if r['status']=='native_bank_verified' else 2)
