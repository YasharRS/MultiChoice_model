"""Finish one submitted adaptive wave: preserve, verify, fit and review.

This one-shot controller has no notebook submission/cancellation operation.
Scientific fitting executes once, only after the independent full-native bank
is verified. Interrupted downloads can resume; failed fitting is never retried.
"""
from __future__ import annotations
import argparse,ast,json,os,subprocess,sys,time
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.kaggle_parallel_vision import write_json,state_lock
from tools.vision_artifacts import sha256_file

TERMINAL={'COMPLETE','ERROR','CANCEL_ACKNOWLEDGED','CANCELLED'}


def inventories_ready(jobs,root):
    for job in jobs:
        path=Path(root)/'artifact_inventory'/(job['job']+'.json')
        try:value=json.loads(path.read_text())
        except (OSError,ValueError):return False
        if (value.get('schema')!='vision_artifact_inventory_v1' or value.get('ref')!=job['kernel_slug']
                or type(value.get('version_number')) is not int or value.get('version_number')!=1 or value.get('backup_complete') is not True
                or value.get('session_status') not in TERMINAL
                or not value.get('files') or value.get('listing_stale') is True
                or value.get('input_weights',{}).get('backup_complete') is not True):return False
    return True



def register_local_fit(bank_path, destination):
    """Bind verified native data, preserved allowance and code before fitting."""
    bank_path=Path(bank_path).resolve();destination=Path(destination).resolve()
    if destination.exists():raise FileExistsError('Inspect prior local registration; no implicit numerical retry')
    bank=json.loads(bank_path.read_text())
    if (bank.get('status')!='verified' or len(bank.get('jobs',[]))!=4
            or bank.get('schema')!='input_reliability_noisy_R1_bank_v1'
            or bank['collector_sha256']!=sha256_file(ROOT/'tools/collect_input_reliability.py')
            or bank['parallel_verifier_sha256']!=sha256_file(ROOT/'behavioral/research/input_reliability_validation.py')):
        raise ValueError('Independent complete four-job full-neuron verification required')
    parent_path=ROOT/'research/INPUT_RELIABILITY_20261102.json';parent=json.loads(parent_path.read_text())
    budget=Path(parent['local_fit']['budget_source']);ledger=json.loads(budget.read_text())
    if (ledger['status']!='complete' or sha256_file(budget)!=parent['local_fit']['budget_source_sha256']
            or ledger['retained_local_fit_seconds']!=parent['local_fit']['retained_before']
            or any(v<60 for v in ledger['retained_local_fit_seconds'].values())):
        raise ValueError('Preserve carried25sworker+35sfinalreserve; never reset fitting allowance')
    tree=ast.parse((ROOT/'tools/fit_input_reliability.py').read_text())
    assignment=next(n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='FIT_SOURCE_FILES' for t in n.targets))
    files=ast.literal_eval(assignment.value)
    write_json(destination,dict(schema='registered_input_reliability_local_fit_v1',registered_at=datetime.now(timezone.utc).isoformat(),
        native_bank=dict(path=str(bank_path),sha256=sha256_file(bank_path)),parent_registration=dict(path=str(parent_path),sha256=sha256_file(parent_path)),
        budget_source=dict(path=str(budget),sha256=sha256_file(budget)),retained_before=ledger['retained_local_fit_seconds'],
        source_files={n:sha256_file(ROOT/n) for n in files},maximum_processes=2,threads_per_process=1,worker_seconds=25.,
        final_reserve_seconds_per_task=35.,new_observers_per_context_at_most=1,reference_observers_reused_byte_exactly=True,
        TRAIN_nomination='Preregistered5sourceblocks; choiceJSD5%gain in3/5; pooledchoice andaccuracyguards; sameTRAINobserver; reference wins joint ties.',
        failed_or_worse_fits_never_selected=True,raw_human_uploaded=False,automatic_retry=False,goal_complete=False))

def finish(jobs_path,state_path,api_python,science_python,*,maximum_seconds=7200,poll_seconds=30):
    jobs_path,state_path,api_python,science_python=map(lambda p:Path(p).resolve(),(jobs_path,state_path,api_python,science_python))
    root=state_path.parent;manifest=json.loads(jobs_path.read_text());jobs=manifest['jobs']
    if len(jobs)!=4 or manifest.get('stage')!='research_input_reliability_R1':raise ValueError('One exact registered sensory-reliability four-job wave required')
    if not 10<=poll_seconds<=60 or maximum_seconds<60:raise ValueError('Bounded responsive polling required')
    local=ROOT.parent/'work/pooled_human_fit_20261101';fits=local/'input_reliability_fit_01';comparison=local/'input_reliability_comparison_01'
    control_path=root/'parameter_controller.json'
    if control_path.exists() or (root/'verified_01').exists() or fits.exists() or comparison.exists():
        raise FileExistsError('An actual finalization/fitting attempt already exists; inspect it rather than retry')
    source_names=('tools/finalize_input_reliability.py','tools/collect_input_reliability.py',
        'tools/fit_input_reliability.py','tools/review_input_reliability.py')
    hashes={n:sha256_file(ROOT/n) for n in source_names};tick=time.monotonic();deadline=tick+maximum_seconds
    logs=root/'finalization_logs';logs.mkdir();steps=[]
    controller=dict(schema='own_TRAIN_input_reliability_finalization_controller_v1',round_id=manifest['round_id'],
        run_id=manifest['run_id'],pid=os.getpid(),status='running',phase='waiting_for_native_jobs',
        jobs_manifest=str(jobs_path),jobs_manifest_sha256=sha256_file(jobs_path),code_sha256=hashes,steps=steps,
        fitting_started=False,held_evaluation_started=False,human_fit_accepted=False,goal_complete=False,
        software_cancels_notebooks=False,software_submits_notebooks=False)
    def save(phase=None,**fields):
        if phase is not None:controller['phase']=phase
        controller.update(fields,updated_at=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-tick)
        write_json(control_path,controller)
    def execute(label,python,script,args,timeout,*,required=True):
        for name,digest in hashes.items():
            if sha256_file(ROOT/name)!=digest:raise ValueError('Bound finalization code changed: '+name)
        if deadline-time.monotonic()<1:raise TimeoutError('Local finalization deadline; remote notebooks are unchanged')
        log=logs/(f'{len(steps):04d}-'+label+'.log');start=time.monotonic();record=dict(step=label,log=str(log),status='running')
        steps.append(record);save(label)
        command=[str(python),'-X','utf8','-u',str(ROOT/script),*map(str,args)]
        with log.open('w',encoding='utf-8') as stream:
            try:code=subprocess.run(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,
                timeout=max(1,min(timeout,deadline-time.monotonic())),check=False).returncode
            except subprocess.TimeoutExpired:code=-1
        record.update(returncode=code,status='finished' if code==0 else 'failed',wall_seconds=time.monotonic()-start,log_sha256=sha256_file(log));save()
        print(json.dumps(dict(step=label,returncode=code,wall_seconds=record['wall_seconds'])),flush=True)
        if required and code!=0:raise RuntimeError('Step failed; no numerical retry: '+label)
        return code
    with state_lock(control_path):
        save();print(json.dumps(dict(controller_pid=os.getpid(),controller=str(control_path))),flush=True)
        try:
            previous_terminal=None;last_backup=0.;incomplete_passes=0
            while time.monotonic()<deadline:
                # A transient observation failure is not a terminal worker.
                observed=execute('exact_version_status',api_python,'tools/kaggle_parallel_vision.py',
                    ['--jobs',jobs_path,'--state',state_path,'--action','status'],90,required=False)
                if observed:
                    save('observation_retry_pending');time.sleep(poll_seconds);continue
                deployment=json.loads(state_path.read_text())
                if deployment['run_id']!=manifest['run_id']:raise ValueError('Deployment identity changed')
                states={j['job']:deployment['jobs'][j['job']] for j in jobs}
                if any(s.get('ref')!=j['kernel_slug'] or type(s.get('version_number')) is not int or s.get('version_number')!=1 for j,s in ((j,states[j['job']]) for j in jobs)):
                    raise ValueError('Exact submitted version/reference changed')
                terminal=tuple(sorted(n for n,s in states.items() if s.get('status') in TERMINAL))
                save('waiting_for_native_jobs',native_statuses={n:s.get('status') for n,s in states.items()})
                if terminal!=previous_terminal or time.monotonic()-last_backup>=180:
                    execute('preserve_all_published_outputs',api_python,'tools/backup_vision_outputs.py',
                        ['--jobs',jobs_path,'--state',state_path,'--input-weights-root',
                         ROOT.parent/'work/kaggle_parallel_vision/20261031t201300z-current-r10-20261101t213001z/input_weights'],1800,required=False)
                    previous_terminal=terminal;last_backup=time.monotonic()
                if len(terminal)==4:
                    if inventories_ready(jobs,root):
                        if any(s['status']!='COMPLETE' for s in states.values()):raise ValueError('Terminal failed native version; outputs preserved, no notebook retry')
                        break
                    incomplete_passes+=1
                    if incomplete_passes>=4:raise ValueError('Published file backup remains incomplete; inspect inventories before proceeding')
                    previous_terminal=None  # Only file downloads resume; never a notebook or fitting retry.
                time.sleep(poll_seconds)
            else:raise TimeoutError('Local monitoring deadline; no remote run was stopped')
            terminal_path=root/'terminal_deployment_01.json'
            if terminal_path.exists():raise FileExistsError('Preserve the exact terminal snapshot')
            write_json(terminal_path,deployment)
            execute('independent_native_verification',science_python,'tools/collect_input_reliability.py',
                ['--jobs',jobs_path,'--state',terminal_path,'--output',root/'verified_01'],1800)
            bank_path=root/'verified_01/comparison.json';bank=json.loads(bank_path.read_text())
            if bank.get('status')!='verified' or len(bank.get('jobs',[]))!=4:raise ValueError('The full actual native bank was not independently verified')
            register_local_fit(bank_path, ROOT/'research/INPUT_RELIABILITY_LOCAL_FIT_20261102.json')
            save('own_TRAIN_observer_fits',fitting_started=True,native_bank_sha256=sha256_file(bank_path))
            execute('own_TRAIN_observer_fits',science_python,'tools/fit_input_reliability.py',['--bank',bank_path,'--budget-source',local/'native_probability_control_fit_01/outer_ledger.json','--output',fits],180)
            save('held_human_comparison',held_evaluation_started=True)
            execute('held_human_comparison',science_python,'tools/review_input_reliability.py',['--fits',fits,'--output',comparison],1200)
            result=json.loads((comparison/'comparison.json').read_text())
            save('awaiting_agent_scientific_review',status='report_ready',report_path=str(comparison/'comparison.json'),
                report_sha256=sha256_file(comparison/'comparison.json'),report_status=result['status'])
        except Exception as exc:
            save('needs_agent_review',status='stopped_with_issue',error=type(exc).__name__+': '+str(exc))
        return controller


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('jobs','state','api-python','science-python'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--maximum-seconds',type=float,default=7200);p.add_argument('--poll-seconds',type=float,default=30)
    a=p.parse_args();r=finish(a.jobs,a.state,a.api_python,a.science_python,maximum_seconds=a.maximum_seconds,poll_seconds=a.poll_seconds)
    print(json.dumps(dict(status=r['status'],phase=r['phase'],human_fit_accepted=False)))
    raise SystemExit(0 if r['status']=='report_ready' else 2)
