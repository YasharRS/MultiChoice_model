"""Finite technical retry: two verified CUDA canaries, then four exact shards.

No extra trial, parameter point or fit is introduced by the canary order. A
failed scientific control stops this stage with all outputs preserved. An
ambiguous process/submission is never dispatched again by this controller.
"""
from pathlib import Path
from datetime import datetime,timezone
import argparse,json,os,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.kaggle_parallel_vision import write_json,state_lock
from tools.vision_artifacts import sha256_file
from tools.run_background_variance_stage import process
from tools.finalize_input_reliability import inventories_ready,TERMINAL


def run(jobs,state,api,science,uploader_pid):
    jobs,state,api,science=map(lambda p:Path(p).resolve(),(jobs,state,api,science));root=state.parent
    manifest=json.loads(jobs.read_text());record=root/'stage_controller.json'
    if record.exists():raise FileExistsError('Revalidate existing unique repair controller')
    if len(manifest['jobs'])!=6 or not all(j.get('technical_repair') and j.get('current_background_variance_v29') for j in manifest['jobs']):raise ValueError('Exact reviewed six-shard repair required')
    proof=json.loads((root/'independent_input_preflight_01.json').read_text())
    if proof['status']!='verified_not_submitted' or proof['jobs_manifest']!={'path':str(jobs),'sha256':sha256_file(jobs)} or proof['native_data_paths']!=2520:raise ValueError('Independent repaired input preflight required')
    source=process(uploader_pid);u=json.loads((root/'source_upload_controller.json').read_text())
    if u['pid']!=uploader_pid or source and 'upload_wang_bo_sources.py' not in source['CommandLine']:raise ValueError('Uploader identity changed')
    names=('tools/run_background_variance_construction_stage.py','tools/monitor_background_variance_construction.py',
        'tools/collect_background_variance_construction.py','tools/review_background_variance_construction_canaries.py',
        'tools/verify_background_variance_construction_submission.py','tools/background_variance_construction_inventory.py',
        'tools/background_variance_inventory.py','tools/background_variance_source.py',
        'behavioral/research/background_variance_validation.py','behavioral/research/background_variance_plan.py',
        'behavioral/research/background_variance_gpu.py','bridge/background_variance_capsule.py',
        'tools/native_source_storage.py','tools/drive_time_native_inventory.py','tools/background_variance_construction_payload.py',
        'decision/background_variance.py','decision/background_variance_validation.py','decision/variable_background_graph.py','tools/background_variance_construction_source.py')
    hashes={n:sha256_file(ROOT/n) for n in names};steps=[];logs=root/'stage_controller_logs';logs.mkdir();tick=time.monotonic()
    value=dict(schema='finite_lifetime_repaired_variance_stage_v29',status='running',phase='waiting_private_sources',
        pid=os.getpid(),jobs_manifest=str(jobs),jobs_manifest_sha256=sha256_file(jobs),uploader_pid=uploader_pid,
        source_identity=source,source_sha256=hashes,steps=steps,recurring_scheduler=False,human_fit_accepted=False,goal_complete=False)
    def save(**extra):value.update(extra,updated_at=datetime.now(timezone.utc).isoformat(),wall_seconds=time.monotonic()-tick);write_json(record,value)
    def execute(label,python,script,args,watchdog):
        if any(sha256_file(ROOT/n)!=d for n,d in hashes.items()):raise ValueError('Bound repair/controller interpretation changed')
        log=logs/(f'{len(steps):03d}-'+label+'.log');start=time.monotonic();save(phase=label)
        with log.open('x',encoding='utf-8') as stream:
            child=subprocess.Popen([str(python),'-X','utf8','-u',str(ROOT/script),*map(str,args)],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
            save(child_pid=child.pid,child_script=script)
            try:code=child.wait(timeout=watchdog)
            except subprocess.TimeoutExpired:
                save(status='needs_review',phase='child_watchdog_status_unresolved',child_pid=child.pid)
                raise RuntimeError('Observe the same unresolved process; no duplicate submission or fitter')
        steps.append(dict(step=label,returncode=code,wall_seconds=time.monotonic()-start,log=str(log),sha256=sha256_file(log)));save(child_pid=None)
        print(json.dumps(dict(step=label,returncode=code)),flush=True)
        if code:raise RuntimeError(label+' failed; preserve and identify cause before any retry')
    with state_lock(record):
        save();print(json.dumps(dict(stage_controller_pid=os.getpid(),record=str(record))),flush=True)
        try:
            while source:
                if time.monotonic()-tick>7200:raise TimeoutError('Source observation watchdog; existing process untouched')
                time.sleep(5);current=process(uploader_pid)
                if current and current['CreationDate']!=source['CreationDate']:raise ValueError('Uploader PID reused')
                source=current
            upload=json.loads((root/'source_upload_controller.json').read_text())
            if upload['status']!='ready':raise ValueError('Owned private sources are not ready')
            if state.exists() and any(v.get('version_number') or v.get('submission_requested_at') for v in json.loads(state.read_text())['jobs'].values()):raise ValueError('Reconcile existing or ambiguous submitted versions; never dispatch again')
            canary=dict(manifest,jobs=[j for j in manifest['jobs'] if j['native_plan']['coverage']['shard_index']==0],submission_scope='two_task_lifetime_repair_canaries')
            rest=dict(manifest,jobs=[j for j in manifest['jobs'] if j['native_plan']['coverage']['shard_index']!=0],submission_scope='remaining_four_original_source_shards')
            canarypath=root/'canary_jobs_manifest.json';restpath=root/'remaining_jobs_manifest.json';write_json(canarypath,canary);write_json(restpath,rest)
            execute('official_preflight_all6',api,'tools/kaggle_parallel_vision.py',['--jobs',jobs,'--state',state,'--action','preflight'],300)
            execute('submit_canaries_once',api,'tools/kaggle_parallel_vision.py',['--jobs',canarypath,'--state',state,'--action','submit'],600)
            execute('audit_canary_v1',api,'tools/verify_background_variance_construction_submission.py',['--jobs',canarypath,'--state',state,'--output',root/'server_canary_submission_validation_01.json'],300)
            canary_start=time.monotonic();last_backup=0.
            while time.monotonic()-canary_start<45120:
                execute('canary_status',api,'tools/kaggle_parallel_vision.py',['--jobs',canarypath,'--state',state,'--action','status'],300)
                deployment=json.loads(state.read_text());statuses={j['job']:deployment['jobs'][j['job']].get('status') for j in canary['jobs']}
                for j in canary['jobs']:
                    s=deployment['jobs'][j['job']]
                    if s.get('ref')!=j['kernel_slug'] or s.get('version_number')!=1:raise ValueError('Canary exact-v1 identity changed')
                terminal=all(s in TERMINAL for s in statuses.values());save(phase='canary_preserving' if terminal else 'canaries_running',canary_status=statuses)
                if terminal or time.monotonic()-last_backup>180:
                    execute('backup_canaries',api,'tools/backup_vision_outputs.py',['--jobs',canarypath,'--state',state,'--input-weights-root',ROOT.parent/'work/kaggle_parallel_vision/20261031t201300z-current-r10-20261101t213001z/input_weights'],1800)
                    last_backup=time.monotonic()
                if terminal and inventories_ready(canary['jobs'],root):
                    if any(s!='COMPLETE' for s in statuses.values()):raise ValueError('Canary failure fully preserved; remaining four not submitted')
                    snapshot=root/'terminal_canary_deployment_01.json';write_json(snapshot,deployment)
                    execute('independent_canary_review',science,'tools/review_background_variance_construction_canaries.py',['--jobs',canarypath,'--state',snapshot,'--output',root/'canary_verified_01'],1800)
                    review=json.loads((root/'canary_verified_01/review.json').read_text())
                    if not review['remaining_four_shards_allowed']:
                        save(status='scientific_controls_ineligible_preserved',phase='remaining_four_not_submitted',canary_review=str(root/'canary_verified_01/review.json'));return value
                    break
                time.sleep(30)
            else:raise TimeoutError('Canary observation watchdog; remote workers untouched')
            execute('submit_remaining_four_once',api,'tools/kaggle_parallel_vision.py',['--jobs',restpath,'--state',state,'--action','submit'],600)
            execute('audit_all6_v1',api,'tools/verify_background_variance_construction_submission.py',['--jobs',jobs,'--state',state,'--output',root/'server_submission_validation_01.json'],300)
            execute('monitor_preserve_collect_all6',api,'tools/monitor_background_variance_construction.py',['--jobs',jobs,'--state',state,'--api-python',api,'--science-python',science],45120)
            native=json.loads((root/'native_controller.json').read_text())
            if native['status']!='native_bank_verified':raise ValueError('All native paths/controls require independent verification')
            save(status='native_bank_verified',phase='awaiting_ownTRAIN_behavioral_comparison',verified_bank=str(root/'verified_01/comparison.json'))
        except Exception as exc:save(status='needs_review',error=type(exc).__name__+': '+str(exc))
    return value


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('jobs','state','api-python','science-python'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--uploader-pid',type=int,required=True);a=p.parse_args()
    r=run(a.jobs,a.state,a.api_python,a.science_python,a.uploader_pid)
    raise SystemExit(0 if r['status'] in ('native_bank_verified','scientific_controls_ineligible_preserved') else 2)
