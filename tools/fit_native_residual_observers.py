"""Choice-first ownTRAIN reporting; reuse the exact reference maps once."""
import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[n]='1'
from pathlib import Path
from datetime import datetime,timezone
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import argparse,json,shutil,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,sha
from behavioral.research.pooled_protocol import read_rows
from behavioral.research.wang_bo_observation import calibrate
from tools.native_residual_behavior_inputs import bind,bound,check_sources,checked_inputs,context_inputs
from tools.kaggle_parallel_vision import write_json

REG=ROOT/'research/NATIVE_RESIDUAL_RANK1_OBSERVERS_20261103_v29.json'


def register():
    if REG.exists():raise FileExistsError('Preserve the prospective observer registration')
    policy=ROOT/'research/NATIVE_RESIDUAL_RANK1_BEHAVIORAL_POLICY_20261103_v29.json';p=read(policy)
    names=('tools/fit_native_residual_observers.py','tools/native_residual_behavior_inputs.py',
        'tools/review_native_residual_observers.py','tools/observer_replay_roundoff.py',
        'behavioral/research/wang_bo_observation.py','behavioral/research/pooled_observation.py',
        'behavioral/research/pooled_confidence_support.py','behavioral/pilot/observation.py',
        'behavioral/research/pooled_protocol.py','tools/fit_wang_bo_observers.py',
        'behavioral/research/human_spike_bridge.py','tools/check_native_precision_metrics.py',
        'tools/check_drive_matched_native_metrics.py','tools/review_native_residual_rank1.py')
    native=('tools/collect_native_residual.py','tools/native_residual_inventory.py',
        'behavioral/research/native_residual_validation.py','behavioral/research/native_residual_plan.py',
        'behavioral/research/native_residual_gpu.py','bridge/native_residual_capsule.py')
    value=dict(schema='prospective_rank1_native_residual_observers_v29',registered_at=datetime.now(timezone.utc).isoformat(),
        policy=bind(policy),source_sha256={n:sha(ROOT/n) for n in names},native_source_sha256={n:sha(ROOT/n) for n in native},
        observer='Same original7parameter empirical family; ownTRAIN only, matching baseline source/native support. No human time equation is a native Wang state equation.',
        reference_reuse='Exact existing reference model records in all10source views; never recalibrate an unchanged baseline.',
        maximum_new_report_maps=10,confidence_max_nfev=p['per_attempt_watchdogs']['max_nfev'],
        per_fit_watchdog_seconds=dict(histogram=p['per_attempt_watchdogs']['histogram_seconds'],parametric=p['per_attempt_watchdogs']['parametric_seconds']),
        choice_first=True,adapter_penalty_eta=1.,maximum_processes=2,threads_per_process=1,
        operational_worker_watchdog_seconds=3600,local_numerical_total_cap_seconds=None,
        save_reserve_bytes=512*1024**2,forecast_local_bytes=50*1024**2,
        prior_local_ledger=bind(ROOT.parent/'work/pooled_human_fit_20261103_v29/native_residual_rank1_stage_closure_01.json'),
        prior_GPU_ledger=bind(ROOT.parent/'work/pooled_human_fit_20261103_v29/account_costs_after_Wang_BO_adaptive_01.json'),
        independent_TRAIN_review_before_any_comparison=True,held_evaluation_performed=False,
        human_fit_accepted=False,goal_complete=False)
    write_json(REG,value);return value


def worker(plan_path,task):
    from tools.cpu_fit_slots import reserve
    plan=read(plan_path);reg=bound(plan['registration']);check_sources(reg)
    out=Path(plan['output'])/task;out.mkdir();tick,cpu=time.monotonic(),time.process_time()
    result=dict(schema='rank1_native_residual_ownTRAIN_observer_task_v29',task=task,status='running',contexts=[],held_evaluation_performed=False)
    def progress(d):
        value=dict(d,task=task,wall_seconds=time.monotonic()-tick)
        write_json(out/'progress.json',value);print('RANK1_BEHAVIOR '+json.dumps(value),flush=True)
    try:
        if bind(plan['candidate_bank']['path'])!=plan['candidate_bank']:raise ValueError('Verified bank changed after plan lock')
        protocol,pilot_ids,samples,ref,oldtask,bank,CPU_input,capsule=checked_inputs(reg,task,plan['candidate_bank']['path'])
        humans=[r for r in read_rows(protocol['dataset']['trials_path']) if r['task']==task]
        if len(humans)!={'3class':10800,'4class':14400}[task] or len({r['subject_id'] for r in humans})!=20:
            raise ValueError('All original cohort observations required')
        with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=60):
            for fold in protocol['tasks'][task]['folds']['source']:
                info=context_inputs(task,fold,humans,pilot_ids,samples,ref,oldtask,bank,CPU_input,capsule)
                name=info['name'];entry=dict(name=name,fold=fold['fold'],grouping='source',TRAIN_proof=info['TRAIN_proof'],
                    models={'reference':deepcopy(info['old']['models']['reference'])},reference_reused_exactly=True,
                    native_eligible=info['native_eligible'],valid_native_choice_metrics=info['native_eligible'],
                    choice_gate_passed=info['choice_gate_passed'],choice_guard_differences=info['choice_guard_differences'],
                    choice_scores=info['choice_scores'],head_complexity_penalty=info['head_complexity_penalty'],source_head=info['source_head'])
                arm='rank1-native-residual'
                if not info['choice_gate_passed']:
                    entry['models'][arm]=dict(status='ineligible_native_controls' if not info['native_eligible'] else 'choice_guard_failed',
                        v29_objective=None,adapter_penalized_J=None,calibration_performed=False,
                        native_endpoint=info['native_endpoint'],candidate=info['candidate'])
                    progress(dict(context=name,phase='choice_guard_terminal_no_report_fit',contexts_done=len(result['contexts'])))
                else:
                    def update(d):progress(dict(d,context=name,arm=arm,contexts_done=len(result['contexts'])))
                    update(dict(phase='matched_reporting_calibration'))
                    folder=out/name/arm
                    fitted=calibrate(info['train'],info['native'],int(task[0]),fold,folder,
                        limits=reg['per_fit_watchdog_seconds'],max_nfev=reg['confidence_max_nfev'],progress=update)
                    objective=fitted.get('v29_objective');score=objective.get('total') if objective else None
                    entry['models'][arm]=dict(status=fitted['status'],TRAIN_result=bind(folder/'TRAIN_result.json'),
                        v29_objective=objective,adapter_penalized_J=None if score is None else float(score+info['head_complexity_penalty']),
                        calibration_performed=True,native_endpoint=info['native_endpoint'],candidate=info['candidate'])
                result['contexts'].append(entry);write_json(out/'TRAIN_task.json',result)
        result['status']='TRAIN_attempts_terminal' if len(result['contexts'])==5 else 'incomplete'
    except Exception as exc:result.update(status='failed_or_incomplete',error=type(exc).__name__+': '+str(exc))
    result.update(actual_process_seconds=time.process_time()-cpu,worker_wall_seconds=time.monotonic()-tick)
    write_json(out/'TRAIN_task.json',result);return result


def run(registration,bank,output):
    registration,bank,output=map(lambda p:Path(p).resolve(),(registration,bank,output));reg=read(registration)
    if output.exists():raise FileExistsError('Inspect same active/terminal fit; never duplicate it')
    check_sources(reg)
    for task in ('3class','4class'):checked_inputs(reg,task,bank)
    if shutil.disk_usage(ROOT.anchor).free<reg['save_reserve_bytes']+reg['forecast_local_bytes']:
        raise OSError('Preserved output plus save reserve unavailable')
    output.mkdir();plan=dict(schema='rank1_native_residual_observer_plan_v29',registration=bind(registration),
        candidate_bank=bind(bank),output=str(output),maximum_processes=2,threads_per_process=1,held_evaluation_performed=False)
    write_json(output/'plan.json',plan)
    def one(task):
        reuse=reg.get('reuse_terminal_tasks',{}).get(task)
        if reuse is not None:
            old=bound(reuse['ledger']);prior=next(a for a in old['attempts'] if a['task']==task)
            saved=bound(prior['result'])
            if (prior['returncode']!=0 or prior['result']!=reuse['result']
                    or saved['status']!='TRAIN_attempts_terminal' or len(saved['contexts'])!=5
                    or any(c['models']['rank1-native-residual']['status']!='choice_guard_failed'
                           or c['models']['rank1-native-residual']['calibration_performed'] for c in saved['contexts'])):
                raise ValueError('Only an exact terminal negative choice task may be reused')
            destination=output/task/'TRAIN_task.json';destination.parent.mkdir()
            shutil.copyfile(prior['result']['path'],destination)
            return dict(task=task,returncode=0,status='terminal_reused_exactly',result=bind(destination),
                terminal_task_reused_exactly=True,source_ledger=reuse['ledger'],source_result=reuse['result'],
                new_fitting_processes=0,new_worker_process_seconds=0.)
        tick=time.monotonic();log=output/(task+'.log')
        with log.open('x',encoding='utf8') as stream:
            child=subprocess.Popen([sys.executable,'-X','utf8','-u',__file__,'--worker-plan',str(output/'plan.json'),'--task',task],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
            write_json(output/(task+'_process.json'),dict(pid=child.pid,status='running',task=task,script=__file__))
            try:code=child.wait(timeout=reg['operational_worker_watchdog_seconds'])
            except subprocess.TimeoutExpired:code=None
        path=output/task/'TRAIN_task.json'
        result=dict(task=task,pid=child.pid,returncode=code,status='terminal' if code is not None else 'child_liveness_unresolved',
            worker_wall_seconds=time.monotonic()-tick,result=bind(path) if path.exists() and code is not None else None,
            log=bind(log) if code is not None else dict(path=str(log)))
        write_json(output/(task+'_process.json'),result);return result
    with ThreadPoolExecutor(max_workers=2) as pool:attempts=list(pool.map(one,('3class','4class')))
    value=dict(schema='rank1_native_residual_observer_ledger_v29',status='TRAIN_attempts_terminal' if all(a['returncode'] is not None for a in attempts) else 'child_liveness_unresolved',
        plan=bind(output/'plan.json'),registration=bind(registration),attempts=attempts,
        prior_local_ledger=reg['prior_local_ledger'],prior_GPU_ledger=reg['prior_GPU_ledger'],all_prior_costs_retained=True,
        independent_TRAIN_review_pending=True,held_evaluation_performed=False,human_fit_accepted=False,goal_complete=False)
    write_json(output/'outer_ledger.json',value);return value


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--register',action='store_true');p.add_argument('--registration',type=Path,default=REG)
    p.add_argument('--bank',type=Path);p.add_argument('--output',type=Path);p.add_argument('--worker-plan',type=Path);p.add_argument('--task',choices=('3class','4class'));a=p.parse_args()
    value=register() if a.register else worker(a.worker_plan,a.task) if a.worker_plan else run(a.registration,a.bank,a.output)
    print(json.dumps({k:value[k] for k in ('schema','status','task','error') if k in value}))
    sys.exit(1 if value.get('status')=='failed_or_incomplete' else 0)
