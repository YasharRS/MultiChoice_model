"""Preserve two submitted native jobs, verify once and select one coefficient.

No notebook create/cancel/retry operation exists. Only incomplete file downloads
may resume. One8s/task selection attempt and one independent held replay follow
complete exact-version native proof; existing report mappings are never refit.
"""
import argparse,ast,json,os,subprocess,sys,time
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.kaggle_parallel_vision import write_json,state_lock
from tools.vision_artifacts import sha256_file
from tools.finalize_input_reliability import inventories_ready,TERMINAL


def register_local_selection(bank_path,destination):
    bank_path,destination=Path(bank_path).resolve(),Path(destination).resolve()
    if destination.exists():raise FileExistsError('A local selection was already registered; no implicit numerical retry')
    bank=json.loads(bank_path.read_text())
    if (bank.get('schema')!='background_drive_noisy_R1_bank_v1' or bank.get('status')!='verified'
            or len(bank.get('jobs',[]))!=2 or any(j['status']!='verified' for j in bank['jobs'])
            or bank['collector_sha256']!=sha256_file(ROOT/'tools/collect_background_drive.py')
            or bank['parallel_verifier_sha256']!=sha256_file(ROOT/'behavioral/research/background_drive_validation.py')):
        raise ValueError('Both complete independently verified full-neuron native jobs required')
    parent=ROOT/'research/BACKGROUND_DRIVE_CONTROL_20261102.json';registration=json.loads(parent.read_text())
    budget=Path(registration['human_selection']['local_budget_source']['path']);ledger=json.loads(budget.read_text())
    if (sha256_file(budget)!=registration['human_selection']['local_budget_source']['sha256'] or ledger['status']!='complete'
            or ledger['retained_local_fit_seconds']!=registration['human_selection']['retained_seconds']
            or any(v<43. for v in ledger['retained_local_fit_seconds'].values())):
        raise ValueError('Preserve original8sselection+35sfinal reserve; no CPU allowance reset')
    tree=ast.parse((ROOT/'tools/fit_background_drive.py').read_text())
    node=next(n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(v,ast.Name) and v.id=='SOURCE_FILES' for v in n.targets))
    names=ast.literal_eval(node.value)
    cache=ROOT.parent/'work/pooled_human_fit_20261101/background_drive_TRAIN_cache_01/manifest.json'
    write_json(destination,dict(schema='registered_background_native_selection_v1',registered_at=datetime.now(timezone.utc).isoformat(),
        native_bank=dict(path=str(bank_path),sha256=sha256_file(bank_path)),parent_registration=dict(path=str(parent),sha256=sha256_file(parent)),
        target_cache=dict(path=str(cache),sha256=sha256_file(cache)),budget_source=dict(path=str(budget),sha256=sha256_file(budget)),
        retained_before=ledger['retained_local_fit_seconds'],source_files={n:sha256_file(ROOT/n) for n in names},
        maximum_processes=2,threads_per_process=1,worker_seconds=8.,final_reserve_seconds_per_task=35.,
        new_observation_fits=0,reference_mappings_reused_byte_exactly=40,
        selection='OwnTRAIN original5block choice stability; parametric primary joint score, fixed reference mappings, reference then lower coefficient wins ties. Histogram arm uses the same native setting.',
        automatic_retry=False,human_data_uploaded=False,goal_complete=False))


def finish(jobs_path,state_path,api_python,science_python,*,maximum_seconds=7200,poll_seconds=30):
    jobs_path,state_path,api_python,science_python=map(lambda p:Path(p).resolve(),(jobs_path,state_path,api_python,science_python))
    manifest=json.loads(jobs_path.read_text());jobs=manifest['jobs'];root=state_path.parent
    if len(jobs)!=2 or manifest.get('stage')!='research_background_drive_R1':raise ValueError('One exact two-job native factor block required')
    if not 10<=poll_seconds<=60 or maximum_seconds<60:raise ValueError('Responsive bounded local monitoring required')
    local=ROOT.parent/'work/pooled_human_fit_20261101';fits=local/'background_drive_fit_01';comparison=local/'background_drive_comparison_01'
    controller_path=root/'parameter_controller.json'
    if controller_path.exists() or (root/'verified_01').exists() or fits.exists() or comparison.exists():
        raise FileExistsError('Inspect an existing process/result; do not duplicate finalization or numerical selection')
    source_names=('tools/finalize_background_drive.py','tools/collect_background_drive.py','tools/fit_background_drive.py','tools/review_background_drive.py')
    hashes={n:sha256_file(ROOT/n) for n in source_names};tick=time.monotonic();deadline=tick+maximum_seconds;steps=[]
    logs=root/'finalization_logs';logs.mkdir()
    controller=dict(schema='native_background_drive_finalization_controller_v1',round_id=manifest['round_id'],run_id=manifest['run_id'],
        pid=os.getpid(),status='running',phase='waiting_for_native_jobs',jobs_manifest=str(jobs_path),jobs_manifest_sha256=sha256_file(jobs_path),
        code_sha256=hashes,steps=steps,parameter_selection_started=False,held_evaluation_started=False,
        human_fit_accepted=False,goal_complete=False,software_cancels_notebooks=False,software_submits_notebooks=False)
    def save(phase=None,**fields):
        if phase is not None:controller['phase']=phase
        controller.update(fields,updated_at=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-tick)
        write_json(controller_path,controller)
    def execute(label,python,script,args,timeout,*,required=True):
        for name,digest in hashes.items():
            if sha256_file(ROOT/name)!=digest:raise ValueError('Bound finalization source changed: '+name)
        if deadline-time.monotonic()<1:raise TimeoutError('Local finalization deadline; remote jobs unchanged')
        log=logs/(f'{len(steps):04d}-'+label+'.log');start=time.monotonic();step=dict(step=label,log=str(log),status='running');steps.append(step);save(label)
        with log.open('w',encoding='utf-8') as stream:
            try:
                done=subprocess.run([str(python),'-X','utf8','-u',str(ROOT/script),*map(str,args)],cwd=ROOT,
                    stdout=stream,stderr=subprocess.STDOUT,timeout=max(1,min(timeout,deadline-time.monotonic())),check=False)
                code=done.returncode
            except subprocess.TimeoutExpired:code=-1
        step.update(returncode=code,status='finished' if code==0 else 'failed',wall_seconds=time.monotonic()-start,log_sha256=sha256_file(log));save()
        print(json.dumps(dict(step=label,returncode=code,wall_seconds=step['wall_seconds'])),flush=True)
        if required and code:raise RuntimeError('Step failed; no numerical retry: '+label)
        return code
    with state_lock(controller_path):
        save();print(json.dumps(dict(controller_pid=os.getpid(),controller=str(controller_path))),flush=True)
        try:
            previous_terminal=None;last_backup=0.;incomplete=0
            while time.monotonic()<deadline:
                observed=execute('exact_version_status',api_python,'tools/kaggle_parallel_vision.py',['--jobs',jobs_path,'--state',state_path,'--action','status'],90,required=False)
                if observed:
                    save('observation_retry_pending');time.sleep(poll_seconds);continue
                deployment=json.loads(state_path.read_text());states={j['job']:deployment['jobs'][j['job']] for j in jobs}
                if deployment['run_id']!=manifest['run_id'] or any(s.get('ref')!=j['kernel_slug'] or type(s.get('version_number')) is not int or s['version_number']!=1 for j,s in ((j,states[j['job']]) for j in jobs)):
                    raise ValueError('Exact submitted reference/version changed')
                terminal=tuple(sorted(n for n,s in states.items() if s.get('status') in TERMINAL));save('waiting_for_native_jobs',native_statuses={n:s['status'] for n,s in states.items()})
                if terminal!=previous_terminal or time.monotonic()-last_backup>=180:
                    execute('preserve_all_published_outputs',api_python,'tools/backup_vision_outputs.py',
                        ['--jobs',jobs_path,'--state',state_path,'--input-weights-root',ROOT.parent/'work/kaggle_parallel_vision/20261031t201300z-current-r10-20261101t213001z/input_weights'],1800,required=False)
                    previous_terminal=terminal;last_backup=time.monotonic()
                if len(terminal)==2:
                    if inventories_ready(jobs,root):
                        if any(s['status']!='COMPLETE' for s in states.values()):raise ValueError('Native job failed; outputs preserved, no notebook retry')
                        break
                    incomplete+=1
                    if incomplete>=4:raise ValueError('Published backups incomplete; inspect before any numerical work')
                    previous_terminal=None
                time.sleep(poll_seconds)
            else:raise TimeoutError('Local monitoring deadline; no remote run stopped')
            terminal_path=root/'terminal_deployment_01.json'
            if terminal_path.exists():raise FileExistsError('Keep exact terminal snapshots')
            write_json(terminal_path,deployment)
            execute('independent_native_verification',science_python,'tools/collect_background_drive.py',
                ['--jobs',jobs_path,'--state',terminal_path,'--output',root/'verified_01'],1800)
            bank_path=root/'verified_01/comparison.json';bank=json.loads(bank_path.read_text())
            if bank.get('status')!='verified' or len(bank['jobs'])!=2:raise ValueError('Full native coefficient bank not independently verified')
            registration=ROOT/'research/BACKGROUND_DRIVE_LOCAL_SELECTION_20261102.json';register_local_selection(bank_path,registration)
            save('ownTRAIN_native_parameter_selection',parameter_selection_started=True,native_bank_sha256=sha256_file(bank_path))
            execute('ownTRAIN_native_parameter_selection',science_python,'tools/fit_background_drive.py',
                ['--bank',bank_path,'--output',fits,'--registration',registration],120)
            save('held_human_comparison',held_evaluation_started=True)
            execute('held_human_comparison',science_python,'tools/review_background_drive.py',['--fits',fits,'--output',comparison],1200)
            result=json.loads((comparison/'comparison.json').read_text())
            save('awaiting_agent_scientific_review',status='report_ready',report_path=str(comparison/'comparison.json'),
                report_sha256=sha256_file(comparison/'comparison.json'),report_status=result['status'])
        except Exception as exc:save('needs_agent_review',status='stopped_with_issue',error=type(exc).__name__+': '+str(exc))
    return controller


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('jobs','state','api-python','science-python'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--maximum-seconds',type=float,default=7200);p.add_argument('--poll-seconds',type=float,default=30);a=p.parse_args()
    r=finish(a.jobs,a.state,a.api_python,a.science_python,maximum_seconds=a.maximum_seconds,poll_seconds=a.poll_seconds)
    print(json.dumps(dict(status=r['status'],phase=r['phase'],human_fit_accepted=False)));raise SystemExit(0 if r['status']=='report_ready' else 2)
