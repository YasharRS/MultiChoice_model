"""Await one native precision bank, then score its four ownTRAIN arms once.

This finite downstream controller never polls Kaggle, downloads, submits,
cancels, asks Ax, or reads held human outcomes. Stage1 retains sole ownership
of native status/preservation/collection. Two serial task chains own at most
two single-thread scorer processes after Stage1 is actually terminal.
"""
from __future__ import annotations
import os
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_name]='1'
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import argparse
import ctypes
import json
import math
import subprocess
import sys
import threading
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.monitor_incumbent_precision import read,bind,bound
from tools.kaggle_parallel_vision import write_json,state_lock
from tools.run_goal33_ax_loop import python_processes,matching_processes
from tools.score_incumbent_precision import REQUIRED_SOURCES as SCORER_SOURCES,RESULT_SCHEMA
from behavioral.research.incumbent_precision_contract import BANK_SCHEMA,SOURCE_CONTRACT

SCHEMA='registered_goal34_precision_ownTRAIN_finalization_v1'
GUARDS=('choice_jsd','accuracy_mae','max_response_bias','tie_fraction','timeout_fraction')
REQUIRED_SOURCES=tuple(dict.fromkeys((*SCORER_SOURCES,
    'tools/finalize_incumbent_precision_ownTRAIN.py','tools/monitor_incumbent_precision.py',
    'tools/run_goal33_ax_loop.py','tools/kaggle_parallel_vision.py')))


def require(value,message):
    if not value:raise ValueError(message)


def positive(value):
    return not isinstance(value,bool) and isinstance(value,(int,float)) and math.isfinite(value) and value>=0


def process_active(pid):
    """Query a process handle without Windows' unsafe os.kill(pid,0) behavior."""
    require(type(pid) is int and pid>0,'Explicit positive original controller PID required')
    if os.name!='nt':raise OSError('This registered downstream stage uses Windows process proofs')
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.OpenProcess.argtypes=(ctypes.c_ulong,ctypes.c_int,ctypes.c_ulong)
    kernel.OpenProcess.restype=ctypes.c_void_p
    kernel.GetExitCodeProcess.argtypes=(ctypes.c_void_p,ctypes.POINTER(ctypes.c_ulong))
    kernel.GetExitCodeProcess.restype=ctypes.c_int
    kernel.CloseHandle.argtypes=(ctypes.c_void_p,)
    handle=kernel.OpenProcess(0x1000,False,pid)
    if not handle:
        code=ctypes.get_last_error()
        if code==87:return False
        raise OSError(code,'Cannot independently determine Stage1 process state')
    try:
        result=ctypes.c_ulong()
        if not kernel.GetExitCodeProcess(handle,ctypes.byref(result)):raise ctypes.WinError(ctypes.get_last_error())
        return result.value==259
    finally:kernel.CloseHandle(handle)


def stage1_terminal(record,reg,*,rows=None,active=None):
    """Require terminal receipt plus actual command/handle termination proof."""
    require(record.get('schema')=='finite_goal34_incumbent_precision_native_controller_v34'
        and record.get('pid')==reg['stage1_pid']
        and record.get('registration')==reg['stage1_registration']
        and record.get('jobs_manifest')==reg['jobs_manifest'],'Foreign Stage1 controller record')
    if record.get('status')!='native_bank_verified':
        if record.get('status') not in ('running',None):
            raise RuntimeError('Stage1 stopped without a verified native bank; preserve and review its cause')
        return False,dict(status='waiting_for_stage1_native_verification')
    require(record.get('phase')=='awaiting_registered_ownTRAIN_behavioral_review'
        and record.get('all_available_outputs_preserved') is True
        and all(c.get('status')=='terminal' for c in record.get('children',[])),
        'Complete terminal Stage1 children and preservation receipt required')
    rows=python_processes() if rows is None else rows
    matches=matching_processes(rows,'tools/monitor_incumbent_precision.py',reg['jobs_manifest']['path'])
    require(all(r['ProcessId']==reg['stage1_pid'] for r in matches),'Another matching Stage1 process is live')
    same=[r for r in rows if r.get('ProcessId')==reg['stage1_pid']]
    active=process_active(reg['stage1_pid']) if active is None else active
    if matches:
        # A completed record can precede the Python process' actual exit.
        return not active,dict(status='stage1_exiting' if active else 'stage1_terminal_handle',
            original_pid=reg['stage1_pid'],actual_command_verified=True,handle_active=active)
    if same:
        # The old PID was recycled; no unrelated process is signalled/stopped.
        require(not active or all(isinstance(r.get('CommandLine'),str) and r['CommandLine'].strip() for r in same),
            'Cannot verify the live PID command; do not infer original Stage1 termination')
        return True,dict(status='stage1_terminal_PID_reused' if active else 'stage1_terminal_handle_after_CIM_snapshot',original_pid=reg['stage1_pid'],
            actual_command_verified_different=True,unrelated_process_untouched=True)
    require(not active,'Stage1 process command unavailable while its handle remains live')
    return True,dict(status='stage1_terminal_missing_process',original_pid=reg['stage1_pid'],
        CIM_process_missing=True,handle_active=False)


def policy(registration):
    reg=read(registration)
    require(Path(sys.executable).resolve()==(ROOT.parent/'work/vision_runtime/Scripts/python.exe').resolve(),
        'Use the registered numerical interpreter for the finite downstream controller')
    require(reg.get('schema')==SCHEMA and reg.get('status')=='registered_before_downstream_launch'
        and reg.get('max_fit_processes')==2 and reg.get('threads_per_process')==1
        and reg.get('held_human_outcomes_read') is False,'Exact finite ownTRAIN-only registration required')
    require(type(reg.get('stage1_pid')) is int and reg['stage1_pid']>0,'Bind the actual existing Stage1 controller PID')
    manifest=bound(reg['jobs_manifest']);stage1=bound(reg['stage1_registration'])
    objective=bound(reg['objective_registration']);shared=bound(objective['prior_objective'])
    require(stage1['jobs_manifest']==reg['jobs_manifest']
        and stage1['native_design']==objective['native_design']==manifest['native_measurement_design']
        and len(manifest['jobs'])==4 and len({j['account'] for j in manifest['jobs']})==4
        and all(j.get('incumbent_precision_v34') is True for j in manifest['jobs']),
        'Exact current four-arm native wave required')
    work=Path(stage1['state_path']).resolve().parent
    require(work==(ROOT.parent/'work/kaggle_parallel_vision'/manifest['run_id']).resolve(),
        'Current run escaped work directory')
    expected={'stage1_controller_path':work/'incumbent_precision_native_controller.json',
        'native_bank_expected_path':work/'verified_native_01/comparison.json',
        'native_costs_expected_path':work/'account_and_local_costs_after_native_01.json',
        'output_path':work/'ownTRAIN_objectives_01'}
    require(all(Path(reg[n]).resolve()==p for n,p in expected.items())
        and Path(objective['native_costs_to_bind_at_fit']).resolve()==expected['native_costs_expected_path'],
        'Expected native/cost/output paths must be bound before downstream launch')
    require(reg['reference_bank']==shared['reference_bank'],'Unchanged cached reference bank required')
    bound(reg['reference_bank']);bound(reg['goal'])
    require(set(reg['reference_observer_caches'])=={'3class','4class'},'Both exact original reference caches required')
    for task,cache in reg['reference_observer_caches'].items():
        require(cache==bound(shared['families'][task]['parent_measurement'])['reference_observer_cache'],
            'Use the original center observer certificate, not a new refit')
        bound(cache)
    require(set(REQUIRED_SOURCES).issubset(reg['source_sha256'])
        and all(reg['source_sha256'][n]==h for n,h in objective['source_sha256'].items()),
        'All stable scorer and downstream sources must be prospectively bound')
    require(positive(reg.get('child_idle_watchdog_seconds'))
        and 1200<=reg['child_idle_watchdog_seconds']<86400
        and positive(reg.get('controller_watchdog_seconds'))
        and 1200<=reg['controller_watchdog_seconds']<=172800,'Finite operational watchdogs required')
    require(reg['prior_costs'],'Preserve nonempty complete prior cost chain')
    for spec in reg['prior_costs']:bound(spec)
    return reg,manifest,work


def inspect_bank(reg,manifest,record):
    require(Path(record['verified_bank']['path']).resolve()==Path(reg['native_bank_expected_path']).resolve()
        and Path(record['costs']['path']).resolve()==Path(reg['native_costs_expected_path']).resolve(),
        'Stage1 produced a foreign bank or cost path')
    bank=bound(record['verified_bank']);costs=bound(record['costs']);terminal=bound(bank['terminal_state'])
    names={j['job'] for j in manifest['jobs']}
    expected=sum(j['native_plan']['coverage']['native_data_paths'] for j in manifest['jobs'])
    require(bank.get('status')=='verified' and bank.get('schema')==BANK_SCHEMA
        and bank['jobs_manifest']==reg['jobs_manifest']
        and bank['native_data_paths']==expected==2520
        and len(bank['jobs'])==4 and {j['job'] for j in bank['jobs']}==names
        and all(j['status']=='verified' for j in bank['jobs'])
        and len(bank['candidates'])==4 and {j['job'] for j in bank['candidates']}==names,
        'Independently verified complete four-arm native bank required')
    require(costs.get('schema')=='goal34_native_precision_append_only_costs_v1'
        and costs.get('status')=='native_bank_verified'
        and costs['jobs_manifest']==reg['jobs_manifest'] and costs['verified_bank']==record['verified_bank']
        and costs['terminal_state']==bank['terminal_state']
        and costs.get('all_prior_charges_retained') is True
        and costs.get('new_charge_is_this_block_only') is True and costs['prior_costs'],
        'Full native preservation/cost ledger must precede all scorer launches')
    objective=bound(reg['objective_registration'])
    stage1_reg=bound(reg['stage1_registration'])
    require(costs['prior_costs']==stage1_reg['prior_costs']
        and bank['terminal_state']==record['terminal_state']
        and bank['design']==objective['native_design'],
        'Preserve the exact original native charge chain and terminal design')
    require(bank['collector_source_sha256']=={n:objective['source_sha256'][n] for n in SOURCE_CONTRACT},
        'Actual independent collector interpretation changed')
    for job in manifest['jobs']:
        saved=terminal['jobs'][job['job']]
        require(saved['ref']==job['kernel_slug'] and saved['version_number']==1 and saved['status']=='COMPLETE',
            'All actual exact versions must be COMPLETE')
    return bank,costs


def measurement(job,result,result_binding,reg,bank_binding,native_costs):
    point=job['native_plan']['point'];task=job['tasks'][0]
    require(result.get('schema')==RESULT_SCHEMA and result.get('task')==task
        and result.get('context')=='source_0' and result.get('parameter_key')==point['parameter_key']
        and result.get('registration')==reg['objective_registration'] and result.get('native_bank')==bank_binding
        and result.get('reference_bank')==reg['reference_bank']
        and result.get('actual_native_objective') is True
        and result.get('score_is_surrogate_prediction') is False
        and result.get('held_human_outcomes_read') is False,
        'Only the exact current actual-native scorer receipt may enter the handoff')
    item=dict(job=job['job'],task=task,context='source_0',parameter_key=point['parameter_key'],
        parameters=point['parameters'],result=result_binding,status=result['status'],
        actual_native_measurement=True,surrogate_prediction=False,held_outcomes_used=False,
        human_fit_accepted=False,best_promoted=False,final_R10_confirmation=False)
    if result['status'] in ('valid','measured_infeasible'):
        objective=bound(reg['objective_registration']);shared=bound(objective['prior_objective'])
        physical=bound(objective['precision_registration'])
        constraints=result.get('choice_guard_deltas')
        require(positive(result.get('objective')) and set(constraints or {})==set(GUARDS)
            and all(not isinstance(v,bool) and isinstance(v,(int,float)) and math.isfinite(v) for v in constraints.values())
            and result.get('parameters')==point['parameters'] and result.get('native_costs')==native_costs
            and result.get('independent_observer_replay_passed') is True
            and result.get('all_required_mean_groups_predicted') is True
            and result.get('native_controls_eligible') is True
            and result.get('reference_observer_reused') is True
            and result.get('reference_observer_cache')==reg['reference_observer_caches'][task]
            and result.get('source_sha256')==objective['source_sha256']
            and result.get('original_TRAIN_signature')==shared['families'][task]['TRAIN_signature']
            and result.get('parent_measurement')==physical['tasks'][task]['parent_measurement']
            and result.get('primary_confidence')==objective['confidence_families'][task]
            and result.get('full_presented_native_images')==180*int(task[0])
            and result.get('human_TRAIN_rows')==2800*int(task[0])
            and result.get('ownTRAIN_native_paths')==140*int(task[0]),
            'Finite J requires complete same-scope means, five actual guards and reused matched reference')
        feasible=all(v<=0 for v in constraints.values())
        require(result.get('choice_feasible')==feasible and (result['status']=='valid')==feasible,
            'Choice feasibility must agree with all five independent measured constraints')
        item.update(action='independent_scientific_review_required',objective=result['objective'],constraints=constraints,
            choice_feasible=feasible,relative_J_improvement_vs_parent=result['relative_J_improvement_vs_parent'],
            objective_noise_variance=result.get('noise_variance'),noise_variance_status=result.get('noise_variance_status'))
    else:
        require(result['status'] in ('invalid','native_control_infeasible') and result.get('objective') is None,
            'A failed evaluation cannot supply a valid objective')
        item.update(action='preserve_failure_no_valid_J',objective=None,constraints=None,
            scientific_not_a_technical_retry=result['status']=='native_control_infeasible',
            failure_reason=result.get('error',result.get('reason')))
    require(positive(result.get('actual_process_seconds')) and positive(result.get('wall_seconds')),
        'Every terminal scorer attempt must preserve actual additive cost')
    return item


def finalize(registration):
    registration=Path(registration).resolve();reg,manifest,work=policy(registration)
    record=work/'ownTRAIN_finalization_controller.json';output=Path(reg['output_path']).resolve()
    if record.exists() or output.exists():raise FileExistsError('Preserve/reconcile existing downstream intent/results; no duplicate or restart')
    logs=work/'ownTRAIN_finalization_logs';logs.mkdir(exist_ok=False)
    lock=threading.RLock();cpu,tick=time.process_time(),time.monotonic()
    value=dict(schema='finite_goal34_precision_ownTRAIN_finalization_v1',status='running',
        phase='waiting_for_existing_native_controller',pid=os.getpid(),command=sys.argv,
        registration=bind(registration),jobs_manifest=reg['jobs_manifest'],children=[],max_fit_processes=2,
        threads_per_process=1,held_human_outcomes_read=False,behavioral_fitting_started=False,
        no_remote_status_or_backup=True,new_scientific_submissions=False,Ax_ask_performed=False,
        human_fit_accepted=False,best_promoted=False,goal_complete=False)
    def guard():
        for n,h in reg['source_sha256'].items():require(bind(ROOT/n)['sha256']==h,'Bound downstream/scorer source changed: '+n)
        bound(reg['stage1_registration']);bound(reg['objective_registration']);bound(reg['jobs_manifest'])
    def save(**fields):
        with lock:
            value.update(fields,updated_at=datetime.now(timezone.utc).isoformat(),wall_seconds=time.monotonic()-tick)
            write_json(record,value)
    def invoke(job,bank_binding,native_costs):
        guard();task=job['tasks'][0];destination=output/task/job['job']
        require(not destination.exists(),'An actual scoring attempt already exists')
        log=logs/(job['job']+'.log')
        args=[sys.executable,'-X','utf8','-u',str(ROOT/'tools/score_incumbent_precision.py'),
            '--registration',reg['objective_registration']['path'],'--bank',bank_binding['path'],
            '--reference-bank',reg['reference_bank']['path'],'--task',task,
            '--parameter-key',job['native_plan']['point']['parameter_key'],'--output',str(destination),
            '--reference-cache',str(Path(reg['reference_observer_caches'][task]['path']).parent)]
        with log.open('x',encoding='utf-8') as stream:
            started=time.monotonic()
            child=subprocess.Popen(args,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
            entry=dict(job=job['job'],task=task,pid=child.pid,status='running',log=str(log),output=str(destination),
                started_at=datetime.now(timezone.utc).isoformat())
            with lock:value['children'].append(entry);save()
            last,size=time.monotonic(),0
            while child.poll() is None:
                length=log.stat().st_size
                if length!=size:last,size=time.monotonic(),length
                if time.monotonic()-last>reg['child_idle_watchdog_seconds']:
                    subprocess.run(['taskkill','/PID',str(child.pid),'/T','/F'],capture_output=True,timeout=30)
                    child.wait(timeout=30)
                    with lock:entry.update(status='terminal_idle_watchdog',exit_code=child.returncode,log_binding=bind(log),wall_seconds=time.monotonic()-started);save()
                    raise TimeoutError('Owned scorer idle watchdog; partial outputs preserved: '+job['job'])
                time.sleep(1)
            with lock:entry.update(status='terminal',exit_code=child.returncode,log_binding=bind(log),wall_seconds=time.monotonic()-started);save()
        result_path=destination/'result.json'
        require(result_path.is_file(),'Terminal scorer has no preserved result receipt')
        result=read(result_path);item=measurement(job,result,bind(result_path),reg,bank_binding,native_costs)
        require(child.returncode==int(result['status']=='invalid'),'Scorer exit/status mismatch')
        return item
    with state_lock(record):
        try:
            guard();save()
            while time.monotonic()-tick<reg['controller_watchdog_seconds']:
                stage1=read(reg['stage1_controller_path']);ready,probe=stage1_terminal(stage1,reg)
                save(stage1_process_proof=probe)
                if ready:break
                time.sleep(5)
            else:raise TimeoutError('Finite downstream waiting watchdog; Stage1 and remote notebooks untouched')
            bank,costs=inspect_bank(reg,manifest,stage1)
            value['native_bank']=stage1['verified_bank'];value['native_costs']=stage1['costs']
            output.mkdir(exist_ok=False)
            save(phase='actual_ownTRAIN_observer_fitting',behavioral_fitting_started=True)
            def chain(task):
                values=[]
                for job in (j for j in manifest['jobs'] if j['tasks']==[task]):values.append(invoke(job,stage1['verified_bank'],stage1['costs']))
                return values
            with ThreadPoolExecutor(max_workers=2) as pool:
                grouped=list(pool.map(chain,('3class','4class')))
            items=[r for group in grouped for r in group]
            require(len(items)==4,'All four terminal attempts required')
            handoff=dict(schema='goal34_precision_actual_ownTRAIN_handoff_v1',status='ready_for_independent_review',
                registration=bind(registration),objective_registration=reg['objective_registration'],
                jobs_manifest=reg['jobs_manifest'],native_bank=stage1['verified_bank'],native_costs=stage1['costs'],
                reference_bank=reg['reference_bank'],measurements=items,held_outcomes_used=False,
                Ax_ask_performed=False,best_promoted=False,human_fit_accepted=False,goal_complete=False)
            handoff_path=output/'handoff.json';write_json(handoff_path,handoff)
            cost_record=dict(schema='goal34_precision_ownTRAIN_append_only_costs_v1',status='all_scorer_attempts_terminal',
                prior_costs=reg['prior_costs'],native_costs=stage1['costs'],all_prior_charges_retained=True,
                new_charge_is_this_block_only=True,scorer_receipts=[r['result'] for r in items],
                scorer_process_seconds=sum(read(r['result']['path'])['actual_process_seconds'] for r in items),
                scorer_wall_seconds_by_attempt=[read(r['result']['path'])['wall_seconds'] for r in items],
                controller_process_seconds=time.process_time()-cpu,controller_wall_seconds=time.monotonic()-tick)
            cost_path=output/'costs.json';write_json(cost_path,cost_record)
            save(status='ownTRAIN_results_ready_for_independent_review',phase='awaiting_independent_scientific_review',
                handoff=bind(handoff_path),costs=bind(cost_path),actual_measurements=len(items))
            return value
        except Exception as exc:
            failure=work/'ownTRAIN_finalization_failure.txt'
            with failure.open('x',encoding='utf-8') as stream:stream.write(traceback.format_exc())
            known=[];unknown=[]
            for child in value['children']:
                path=Path(child['output'])/'result.json'
                try:
                    receipt=read(path)
                    require(positive(receipt.get('actual_process_seconds')),'No valid additive CPU receipt')
                    known.append(dict(result=bind(path),actual_process_seconds=receipt['actual_process_seconds']))
                except (OSError,ValueError,KeyError):unknown.append(child['job'])
            partial_costs=work/'ownTRAIN_finalization_partial_costs.json'
            write_json(partial_costs,dict(schema='goal34_precision_ownTRAIN_partial_costs_v1',
                prior_costs=reg['prior_costs'],native_costs=value.get('native_costs'),
                all_prior_charges_retained=True,new_charge_is_this_block_only=True,
                known_scorer_receipts=known,unknown_scorer_CPU_not_charged_as_zero=unknown,
                controller_process_seconds=time.process_time()-cpu,controller_wall_seconds=time.monotonic()-tick))
            save(status='needs_cause_review',phase='downstream_stopped',error=type(exc).__name__+': '+str(exc),
                failure=bind(failure),controller_process_seconds=time.process_time()-cpu,
                prior_costs=reg['prior_costs'],partial_costs=bind(partial_costs),all_partial_scorer_outputs_preserved=True)
            raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--registration',type=Path,required=True)
    args=p.parse_args();result=finalize(args.registration)
    print(json.dumps(dict(status=result['status'])),flush=True)
