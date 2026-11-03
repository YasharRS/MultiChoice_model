"""Choice-first ownTRAIN reporters for two native step amplitudes, no held score."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
from pathlib import Path
from datetime import datetime,timezone
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import argparse,json,math,shutil,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,sha
from behavioral.research.pooled_protocol import read_rows
from behavioral.research.wang_bo_observation import calibrate
from tools.native_step_behavior_inputs import bind,bound,check_sources,checked_inputs,context_inputs
from tools.kaggle_parallel_vision import write_json

REG=ROOT/'research/NATIVE_STEP_RANK1_OBSERVERS_20261103_v29.json'
POLICY=ROOT/'research/NATIVE_STEP_RANK1_BEHAVIORAL_POLICY_20261103_v29.json'
BASE=ROOT.parent/'work/pooled_human_fit_20261103_v29'


def register():
    if REG.exists():raise FileExistsError('Preserve prospective behavioral registration')
    policy=read(POLICY)
    names=('tools/fit_native_step_observers.py','tools/native_step_behavior_inputs.py','tools/review_native_step_observers.py',
        'tools/observer_replay_roundoff.py','behavioral/research/wang_bo_observation.py',
        'behavioral/research/pooled_observation.py','behavioral/research/pooled_confidence_support.py',
        'behavioral/pilot/observation.py','behavioral/research/pooled_protocol.py','tools/fit_wang_bo_observers.py',
        'behavioral/research/human_spike_bridge.py','tools/check_native_precision_metrics.py',
        'tools/check_drive_matched_native_metrics.py','tools/review_native_residual_rank1.py',
        'tools/review_native_residual_observers.py','tools/charge_native_step_accounts.py',
        'tools/preflight_native_step_observers.py')
    native=('tools/collect_native_step.py','tools/native_step_inventory.py','behavioral/research/native_step_validation.py',
        'behavioral/research/native_step_plan.py','behavioral/research/native_step_gpu.py','bridge/native_step_capsule.py')
    result=dict(schema='prospective_native_step_ownTRAIN_observers_v29',registered_at=datetime.now(timezone.utc).isoformat(),
        policy=bind(POLICY),source_sha256={n:sha(ROOT/n) for n in names},native_source_sha256={n:sha(ROOT/n) for n in native},
        reference_reuse='All10original source reference model records byte-exact; no new baseline fit.',
        gamma_values=[.25,.5],maximum_new_report_maps=20,choice_first=True,adapter_penalty_eta=1.,
        confidence_max_nfev=policy['per_attempt_watchdogs']['max_nfev'],
        per_fit_watchdog_seconds=dict(histogram=policy['per_attempt_watchdogs']['histogram_seconds'],parametric=policy['per_attempt_watchdogs']['parametric_seconds']),
        maximum_processes=2,threads_per_process=1,operational_worker_watchdog_seconds=3600,local_numerical_total_cap_seconds=None,
        save_reserve_bytes=512*1024**2,forecast_local_bytes=50*1024**2,
        prior_local_ledger=bind(BASE/'native_step_preparation_closure_01.json'),
        prior_GPU_ledger=bind(BASE/'account_costs_after_rank1_native_01.json'),
        current_GPU_ledger_target=str(BASE/'account_costs_after_native_step_01.json'),
        independent_TRAIN_review_required=True,held_evaluation_performed=False,human_fit_accepted=False,goal_complete=False)
    write_json(REG,result);return result


def fit_variant(info,fold,folder,reg,update,calibrator=None):
    if not info['native_eligible'] or not info['choice_gate_passed']:
        return dict(status='ineligible_native_controls' if not info['native_eligible'] else 'choice_guard_failed',
            v29_objective=None,adapter_penalized_J=None,calibration_performed=False,
            native_endpoint=info['native_endpoint'],candidate=info['candidate'])
    function=calibrate if calibrator is None else calibrator
    fitted=function(info['train'],info['native'],info['task_choices'],fold,folder,
        limits=reg['per_fit_watchdog_seconds'],max_nfev=reg['confidence_max_nfev'],progress=update)
    objective=fitted.get('v29_objective') if fitted['status']=='TRAIN_calibration_locked' else None
    score=objective.get('total') if objective else None
    if fitted['status']=='TRAIN_calibration_locked' and (score is None or not math.isfinite(score) or score<0):
        raise ValueError('A converged reporter requires a finite nonnegative original objective')
    if not math.isfinite(info['head_complexity_penalty']) or info['head_complexity_penalty']<0:
        raise ValueError('A finite nonnegative registered model penalty is required')
    return dict(status=fitted['status'],TRAIN_result=bind(folder/'TRAIN_result.json'),v29_objective=objective,
        adapter_penalized_J=None if score is None else float(score+info['head_complexity_penalty']),
        calibration_performed=True,native_endpoint=info['native_endpoint'],candidate=info['candidate'])


def worker(plan_path,task):
    from tools.cpu_fit_slots import reserve
    plan=read(plan_path);reg=bound(plan['registration']);check_sources(reg)
    folder=Path(plan['output'])/task;folder.mkdir();tick,cpu=time.monotonic(),time.process_time()
    result=dict(schema='native_step_ownTRAIN_observer_task_v29',task=task,status='running',contexts=[],held_evaluation_performed=False)
    def progress(fields):
        value=dict(fields,task=task,wall_seconds=time.monotonic()-tick)
        write_json(folder/'progress.json',value);print('NATIVE_STEP_BEHAVIOR '+json.dumps(value),flush=True)
    try:
        if bind(plan['candidate_bank']['path'])!=plan['candidate_bank']:raise ValueError('Verified native bank changed')
        protocol,pilot,samples,reference,oldtask,bank,CPU,capsule=checked_inputs(reg,task,plan['candidate_bank']['path'])
        human=[r for r in read_rows(protocol['dataset']['trials_path']) if r['task']==task]
        if len(human)!={'3class':10800,'4class':14400}[task] or len({r['subject_id'] for r in human})!=20:
            raise ValueError('All original cohort rows must remain available')
        with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=60):
            for fold in protocol['tasks'][task]['folds']['source']:
                entry=None
                for gamma in reg['gamma_values']:
                    info=context_inputs(task,fold,human,pilot,samples,reference,oldtask,bank,CPU,capsule,gamma)
                    info['task_choices']=int(task[0]);name=info['name'];arm='native-step-'+info['gamma_id']
                    if entry is None:
                        entry=dict(name=name,fold=fold['fold'],grouping='source',TRAIN_proof=info['TRAIN_proof'],
                            models={'reference':deepcopy(info['old']['models']['reference'])},reference_reused_exactly=True,variants={})
                    elif entry['TRAIN_proof']!=info['TRAIN_proof']:raise ValueError('Amplitudes have different ownTRAIN support')
                    entry['variants'][arm]={n:info[n] for n in ('gamma','gamma_id','native_eligible','choice_gate_passed',
                        'choice_guard_differences','choice_scores','head_complexity_penalty','source_head')}
                    entry['variants'][arm]['valid_native_choice_metrics']=info['native_eligible']
                    def update(fields):progress(dict(fields,context=name,arm=arm,contexts_done=len(result['contexts'])))
                    update(dict(phase='matched_reporting_calibration' if info['choice_gate_passed'] else 'choice_guard_terminal_no_report_fit'))
                    entry['models'][arm]=fit_variant(info,fold,folder/name/arm,reg,update)
                    write_json(folder/(name+'_partial.json'),entry)
                result['contexts'].append(entry);write_json(folder/'TRAIN_task.json',result)
        result['status']='TRAIN_attempts_terminal' if len(result['contexts'])==5 else 'incomplete'
    except Exception as exc:result.update(status='failed_or_incomplete',error=type(exc).__name__+': '+str(exc))
    result.update(actual_process_seconds=time.process_time()-cpu,worker_wall_seconds=time.monotonic()-tick)
    write_json(folder/'TRAIN_task.json',result);return result


def run(registration,bank,output):
    registration,bank,output=map(lambda p:Path(p).resolve(),(registration,bank,output));reg=read(registration)
    if output.exists():raise FileExistsError('Inspect existing active/terminal attempt; never duplicate it')
    check_sources(reg)
    if reg['gamma_values']!=[.25,.5] or reg['adapter_penalty_eta']!=1.:raise ValueError('Registered search/penalty changed')
    for task in ('3class','4class'):checked_inputs(reg,task,bank)
    gpu_path=Path(reg['current_GPU_ledger_target'])
    gpu=read(gpu_path)
    if (gpu['new_native_bank']!=bind(bank) or gpu['prior_snapshot']!=reg['prior_GPU_ledger']
            or len(gpu['additional_deduplicated_terminal_attempts'])!=6 or not gpu['all_prior_charges_retained']):
        raise ValueError('The exact completed native cost chain must be retained before fitting')
    if shutil.disk_usage(ROOT.anchor).free<reg['save_reserve_bytes']+reg['forecast_local_bytes']:
        raise OSError('Output plus save reserve unavailable')
    output.mkdir();plan=dict(schema='native_step_ownTRAIN_observer_plan_v29',registration=bind(registration),
        candidate_bank=bind(bank),current_GPU_ledger=bind(gpu_path),output=str(output),maximum_processes=2,threads_per_process=1,held_evaluation_performed=False)
    write_json(output/'plan.json',plan)
    def one(task):
        tick=time.monotonic();log=output/(task+'.log')
        with log.open('x',encoding='utf8') as stream:
            child=subprocess.Popen([sys.executable,'-X','utf8','-u',__file__,'--worker-plan',str(output/'plan.json'),'--task',task],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
            write_json(output/(task+'_process.json'),dict(pid=child.pid,status='running',task=task,script=__file__))
            try:code=child.wait(timeout=reg['operational_worker_watchdog_seconds'])
            except subprocess.TimeoutExpired:code=None
        path=output/task/'TRAIN_task.json'
        value=dict(task=task,pid=child.pid,returncode=code,status='terminal' if code is not None else 'child_liveness_unresolved',
            worker_wall_seconds=time.monotonic()-tick,result=bind(path) if path.exists() and code is not None else None,
            log=bind(log) if code is not None else dict(path=str(log)))
        write_json(output/(task+'_process.json'),value);return value
    with ThreadPoolExecutor(max_workers=2) as pool:attempts=list(pool.map(one,('3class','4class')))
    value=dict(schema='native_step_ownTRAIN_observer_ledger_v29',status='TRAIN_attempts_terminal' if all(a['returncode'] is not None for a in attempts) else 'child_liveness_unresolved',
        plan=bind(output/'plan.json'),registration=bind(registration),attempts=attempts,
        prior_local_ledger=reg['prior_local_ledger'],prior_GPU_ledger=plan['current_GPU_ledger'],
        carried_prior_GPU_ledger=reg['prior_GPU_ledger'],all_prior_costs_retained=True,
        independent_TRAIN_review_pending=True,held_evaluation_performed=False,human_fit_accepted=False,goal_complete=False)
    write_json(output/'outer_ledger.json',value);return value


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--register',action='store_true');p.add_argument('--registration',type=Path,default=REG)
    p.add_argument('--bank',type=Path);p.add_argument('--output',type=Path);p.add_argument('--worker-plan',type=Path);p.add_argument('--task',choices=('3class','4class'));a=p.parse_args()
    r=register() if a.register else worker(a.worker_plan,a.task) if a.worker_plan else run(a.registration,a.bank,a.output)
    print(json.dumps({n:r[n] for n in ('schema','status','task','error') if n in r}))
    raise SystemExit(1 if r.get('status')=='failed_or_incomplete' else 0)
