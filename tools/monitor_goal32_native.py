"""One finite Goal32 controller: exact status, full backup, review, ownTRAIN score.

It cannot submit another notebook or count surrogate proposals as observations.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import threading
import time

for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_name]='1'

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
from tools.kaggle_parallel_vision import write_json, state_lock


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def bind(path):
    return dict(path=str(Path(path).resolve()),sha256=sha(path))


def source_guard(reg):
    for name,digest in reg['source_sha256'].items():
        if sha(ROOT/name)!=digest:
            raise ValueError('Controller-bound implementation changed: '+name)


def monitor(jobs,state,registration):
    jobs,state,registration=map(lambda p:Path(p).resolve(),(jobs,state,registration))
    manifest,reg=read(jobs),read(registration)
    if (reg['schema']!='registered_goal32_six_actual_native_execution_v1'
            or reg['status']!='ready_for_single_exact_submission'
            or reg['jobs_manifest']!=bind(jobs) or reg['native_design']!=manifest['native_measurement_design']
            or bind(reg['native_design']['path'])!=reg['native_design']):
        raise ValueError('Exact immutable dispatch identity required')
    work=state.parent
    initial_state=read(state)
    if (str(state)!=reg['state_path'] or state!=(ROOT.parent/'work/kaggle_parallel_vision'/manifest['run_id']/'deployment.json').resolve()
            or initial_state['run_id']!=manifest['run_id']
            or set(initial_state['jobs'])!={j['job'] for j in manifest['jobs']}
            or any(initial_state['jobs'][j['job']].get('ref')!=j['kernel_slug']
                   or initial_state['jobs'][j['job']].get('version_number')!=1 for j in manifest['jobs'])):
        raise ValueError('Exact registered submitted state required before API calls')
    server=read(work/'server_submission_validation_01.json')
    if server['status']!='verified' or server['jobs_manifest']!=bind(jobs):
        raise ValueError('Official exact-version source/privacy/GPU audit required')
    record=work/'goal32_native_controller.json'
    if record.exists():
        raise FileExistsError('Reconcile actual live/terminal controller before another process')
    source_guard(reg)
    watchdogs=reg['child_idle_watchdogs_seconds']
    if (set(watchdogs)!={'status','backup','collection','scoring','quota'}
            or any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v)
                   or not 0<v<86400 for v in watchdogs.values())):
        raise ValueError('Explicit finite per-operation idle watchdogs required before spawning')
    if bind(reg['objective_registration']['path'])!=reg['objective_registration']:
        raise ValueError('Registered actual-native objective changed')
    logs=work/'controller_logs';logs.mkdir(exist_ok=False)
    api=Path(reg['API_interpreter'])
    numerical=ROOT.parent/'work/vision_runtime/Scripts/python.exe'
    if Path(sys.executable).resolve()!=numerical.resolve() or not api.is_file():
        raise ValueError('Run numerical controller with separately registered isolated API interpreter')
    started=time.monotonic();process_started=time.process_time();lock=threading.RLock();counter=0
    value=dict(schema='finite_goal32_actual_native_controller_v1',status='running',
        phase='monitoring_exact_versions',pid=os.getpid(),command=sys.argv,
        jobs_manifest=str(jobs),registration=str(registration),
        objective_registration=reg['objective_registration'],new_scientific_submissions=False,
        recurring_scheduler=False,max_local_fitters=2,children={},
        held_human_outcomes_read=False,human_fit_accepted=False,goal_complete=False)

    def save(**fields):
        with lock:
            value.update(fields,updated_at=datetime.now(timezone.utc).isoformat(),
                         wall_seconds=time.monotonic()-started)
            write_json(record,value)

    def invoke(interpreter,script,args,label):
        nonlocal counter
        source_guard(reg)
        group=('status' if label=='exact-status' else 'backup' if label=='all-published-backup'
               else 'collection' if label=='independent-native-collection'
               else 'scoring' if label.startswith('score-') else 'quota')
        watchdog=float(watchdogs[group])
        with lock:
            counter+=1;path=logs/f'{counter:04d}-{label}.log'
        with path.open('x',encoding='utf-8') as stream:
            child=subprocess.Popen([str(interpreter),'-u',str(ROOT/script),*map(str,args)],
                cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,
                env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',BLIS_NUM_THREADS='1'))
            with lock:
                value['children'][label]=dict(pid=child.pid,script=script,log=str(path),status='running')
                save()
            tick=time.monotonic();last_progress=tick;last_size=0
            while child.poll() is None:
                size=path.stat().st_size
                if size!=last_size:
                    last_size=size;last_progress=time.monotonic()
                idle=time.monotonic()-last_progress
                if idle>watchdog:
                    # Only our still-live child tree is terminated, never a
                    # Kaggle job, watcher, or another fitter. Keep its partials.
                    if os.name=='nt':
                        subprocess.run(['taskkill','/PID',str(child.pid),'/T','/F'],capture_output=True,timeout=30)
                    else:
                        child.terminate()
                    child.wait(timeout=30)
                    with lock:
                        value['children'][label].update(status='terminal_idle_watchdog',exit_code=child.returncode,
                            idle_seconds=idle,all_partial_outputs_preserved=True)
                        save()
                    raise TimeoutError('Owned local child exceeded registered idle watchdog: '+label)
                with lock:
                    value['children'][label].update(observed_alive=True,observation_seconds=time.monotonic()-tick,
                        idle_seconds=idle,operational_idle_watchdog_seconds=watchdog)
                    save()
                time.sleep(2)
            with lock:
                value['children'][label].update(status='terminal',exit_code=child.returncode,
                    wall_seconds=time.monotonic()-tick)
                save()
        return child.returncode

    def score_task(task,bank):
        from behavioral.research.goal32_gp_search import resolve_record,propose,fingerprint
        entries={j['job']:j for j in manifest['jobs'] if j['tasks']==[task]}
        history=read(reg['reserved_histories'][task]['path'])
        if bind(reg['reserved_histories'][task]['path'])!=reg['reserved_histories'][task]:
            raise ValueError('The pending GP reservations changed')
        directory=work/'ownTRAIN_objectives'/task
        directory.mkdir(parents=True,exist_ok=False)
        reference_cache=None;scored=[]
        for number,(name,job) in enumerate(entries.items()):
            pending=next(r for r in history['records'] if r['id']==job['GP_pending_record_id'])
            if number==0 and pending['unit_point']!=[.5]*6:
                raise ValueError('Fresh matched center must be scored first')
            output=directory/name
            args=['--registration',reg['objective_registration']['path'],'--bank',bank,'--reference-bank',bank,
                  '--task',task,'--parameter-key',pending['parameter_key'],'--output',output]
            if reference_cache is not None:
                args+=['--reference-cache',reference_cache]
            invoke(numerical,'tools/score_goal32_native_point.py',args,'score-'+name)
            result_path=output/'result.json'
            if not result_path.exists():
                raise RuntimeError('A terminal scorer has no preserved result; inspect its log')
            result=read(result_path)
            terminal=dict(pending,measurement_sha256=sha(result_path),
                measurement=bind(result_path),held_outcomes_used=False)
            if result['status']=='valid':
                candidate=result['choice_metrics']['candidate'];reference=result['choice_metrics']['reference']
                terminal.update(status='valid',objective=result['objective'],noise_variance=None,
                    noise_status='unresolved_R1',native_measurement_verified=True,
                    constraints={n:candidate[n]-reference[n] for n in candidate})
                if number==0:
                    reference_cache=output
            elif result['status']=='infeasible':
                terminal.update(status='infeasible',objective=None,native_measurement_verified=True,
                    reason=result['reason'],choice_guards=result['choice_guards'])
            else:
                # Undefined observer calibration is not a negative native choice or
                # a technical GPU failure, and must not be blindly retried.
                if 'choice_metrics' not in result:
                    raise RuntimeError('Native/objective binding failed before verified scoring; preserve result for cause review')
                terminal.update(status='invalid_objective',objective=None,native_measurement_verified=True,
                    reason=result.get('error','Undefined complete behavioral objective'))
            history=resolve_record(history,pending['id'],terminal)
            snapshot=directory/f'GP_resolved_{number:02d}.json'
            write_json(snapshot,history)
            scored.append(bind(result_path))
            with lock:
                value.setdefault('task_progress',{})[task]=dict(scored=len(scored),total=len(entries),
                    last_status=result['status'],latest_history=bind(snapshot))
                save()
        proposal=propose(history,task,'source_0',seed=0)
        write_json(directory/'next_proposal_not_submitted.json',proposal)
        result=dict(task=task,actual_measurements=len(scored),score_results=scored,
            terminal_history=bind(snapshot),history_fingerprint=fingerprint(history),
            next_proposal=bind(directory/'next_proposal_not_submitted.json'),new_submissions=0,
            human_fit_accepted=False,goal_complete=False)
        write_json(directory/'summary.json',result)
        return result

    with state_lock(record):
        try:
            save()
            while True:
                code=invoke(api,'tools/kaggle_parallel_vision.py',
                    ['--jobs',jobs,'--state',state,'--action','status'],'exact-status')
                if code:
                    save(last_status_observation_failed=True)
                invoke(api,'tools/backup_vision_outputs.py',
                    ['--jobs',jobs,'--state',state,'--input-weights-root',reg['input_weight_backup_root']],
                    'all-published-backup')
                deployment=read(state);statuses={};backups={}
                for job in manifest['jobs']:
                    saved=deployment['jobs'][job['job']]
                    if saved.get('version_number')!=1 or saved.get('ref')!=job['kernel_slug']:
                        raise ValueError('Exact submitted ref/version lost; reconcile before more work')
                    statuses[job['job']]=saved.get('status')
                    inv=work/'artifact_inventory'/(job['job']+'.json')
                    backups[job['job']]=inv.exists() and read(inv).get('backup_complete') is True
                save(exact_statuses=statuses,full_artifact_backups=backups)
                terminal=('COMPLETE','ERROR','CANCEL_ACKNOWLEDGED','CANCELLED')
                if all(s in terminal for s in statuses.values()) and all(backups.values()):
                    break
                time.sleep(30)
            terminal_state=work/'terminal_deployment_01.json'
            if terminal_state.exists():
                raise FileExistsError('Preserve earlier terminal audit')
            shutil.copyfile(state,terminal_state)
            save(terminal_state=bind(terminal_state),all_available_outputs_preserved=True)
            if any(s!='COMPLETE' for s in statuses.values()):
                save(status='technical_failure_preserved',phase='cause_review_before_corrective_run')
                return value
            verified=work/'verified_native_01'
            save(phase='native_bank_collection')
            code=invoke(numerical,'tools/collect_joint_intrinsic_images.py',
                ['--jobs',jobs,'--state',terminal_state,'--design',reg['native_design']['path'],'--output',verified],
                'independent-native-collection')
            bank=verified/'comparison.json'
            if code or not bank.exists() or read(bank)['status']!='verified':
                raise RuntimeError('Native bank failed independent review; retain all outputs before cause repair')
            save(phase='ownTRAIN_native_objective',verified_bank=bind(bank),
                 actual_native_image_paths=read(bank)['native_data_paths'])
            with ThreadPoolExecutor(max_workers=2) as pool:
                results=list(pool.map(lambda task:score_task(task,bank),('3class','4class')))
            quota_after=work/'quota_after_initial_01.json'
            invoke(api,'tools/goal32_native_api.py',
                ['quota','--jobs',jobs,'--output',quota_after],'post-stage-quota')
            costs=dict(schema='goal32_append_only_native_block_costs_v1',
                prior_GPU_costs=reg['prior_GPU_costs'],prior_local_costs=reg['prior_local_costs'],
                joint_CPU_fixture_review=reg['joint_CPU_fixture_review'],
                task_scores={r['task']:r['score_results'] for r in results},
                new_scorer_process_seconds=sum(read(s['path'])['actual_process_seconds']
                    for r in results for s in r['score_results']),
                controller_process_seconds_this_block=time.process_time()-process_started,
                collector_process_seconds_this_block=read(bank)['actual_process_seconds'],
                native_verified_bank=bind(bank),original_quota=reg['quota'],
                terminal_quota=bind(quota_after) if quota_after.exists() else None,
                all_prior_charges_retained=True,new_charge_is_this_block_only=True,
                quota_is_not_direct_measurement_of_this_job_runtime=True)
            write_json(work/'account_and_local_costs_after_initial_01.json',costs)
            save(status='initial_native_results_scored',phase='review_actual_results_before_adaptive_dispatch',
                 task_summaries=results,costs=bind(work/'account_and_local_costs_after_initial_01.json'),scientific_selection_complete=False)
            return value
        except Exception as exc:
            import traceback
            (work/'controller_failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
            save(status='needs_cause_review',error=type(exc).__name__+': '+str(exc))
            raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('jobs','state','registration'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    result=monitor(args.jobs,args.state,args.registration)
    print(json.dumps(dict(status=result['status'])))
