"""Choice-first matched ownTRAIN observers for two measured noise amplitudes.

No candidate reporting fit may run before a complete independently verified
native bank, original reference support, and unchanged five choice guards.
"""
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
from tools.background_variance_behavior_inputs import bind,bound,checked_inputs,context_inputs,ARMS
from tools.fit_native_step_observers import fit_variant
from tools.kaggle_parallel_vision import write_json

REG=ROOT/'research/WANG_BACKGROUND_VARIANCE_OBSERVERS_20261103_v29.json'


def check_sources(reg):
    for name,digest in reg['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Prospective ownTRAIN source changed')


def register(policy,registration=REG):
    policy,registration=Path(policy).resolve(),Path(registration).resolve();p=read(policy)
    if registration.exists():raise FileExistsError('Preserve prospective observer registration')
    if p['candidate_ids']!=list(ARMS) or p['head_complexity_penalty']!=0.:
        raise ValueError('Exactly two native variance controls; no new head learning')
    names=('tools/fit_background_variance_observers.py','tools/background_variance_behavior_inputs.py',
        'tools/review_background_variance_observers.py','tools/fit_native_step_observers.py',
        'tools/native_step_behavior_inputs.py','tools/observer_replay_roundoff.py',
        'behavioral/research/wang_bo_observation.py','behavioral/research/pooled_observation.py',
        'behavioral/research/pooled_confidence_support.py','behavioral/pilot/observation.py',
        'behavioral/research/pooled_protocol.py','tools/fit_wang_bo_observers.py',
        'behavioral/research/human_spike_bridge.py','tools/check_native_precision_metrics.py',
        'tools/check_drive_matched_native_metrics.py','tools/review_native_residual_observers.py',
        'tools/charge_background_variance_accounts.py')
    reg=dict(schema='prospective_native_variance_ownTRAIN_observers_v29',registered_at=datetime.now(timezone.utc).isoformat(),
        policy=bind(policy),source_sha256={n:sha(ROOT/n) for n in names},candidate_ids=list(ARMS),
        per_fit_watchdog_seconds=dict(histogram=10.,parametric=120.),confidence_max_nfev=2000,
        choice_first=True,primary_confidence='parametric',histogram_is_secondary_control=True,
        report_family='Original7parameter empirical observer; ownTRAIN-moment dispersions, bounded L1 mean-time coefficients, three bounded Powell confidence starts; no class/noise-specific parameters.',
        reference_reuse='All20originalcontext maps byte-exact; no baseline refitting.',maximum_new_report_maps=40,
        maximum_processes=2,threads_per_process=1,operational_worker_watchdog_seconds=7200,
        local_numerical_total_cap_seconds=None,save_reserve_bytes=512*1024**2,forecast_local_bytes=100*1024**2,
        prior_local_ledger=p['prior_local_ledger'],current_GPU_ledger_target=p['current_GPU_ledger_target'],
        held_evaluation_performed=False,human_fit_accepted=False,Wang_added_value_established=False,goal_complete=False)
    write_json(registration,reg);return reg


def worker(plan_path,task):
    from tools.cpu_fit_slots import reserve
    plan=read(plan_path);reg=bound(plan['registration']);check_sources(reg);policy=bound(reg['policy'])
    out=Path(plan['output'])/task;out.mkdir();tick,cpu=time.monotonic(),time.process_time()
    result=dict(schema='native_background_variance_ownTRAIN_task_v29',task=task,status='running',contexts=[],held_evaluation_performed=False)
    def progress(fields):
        value=dict(fields,task=task,wall_seconds=time.monotonic()-tick)
        write_json(out/'progress.json',value);print('VARIANCE_OBSERVER '+json.dumps(value),flush=True)
    try:
        if bind(plan['candidate_bank']['path'])!=plan['candidate_bank']:raise ValueError('Verified native bank changed')
        protocol,pilot,samples,reference,old,points,bank=checked_inputs(policy,task,plan['candidate_bank']['path'])
        humans=[r for r in read_rows(protocol['dataset']['trials_path']) if r['task']==task]
        if len(humans)!={'3class':10800,'4class':14400}[task] or len({r['subject_id'] for r in humans})!=20:
            raise ValueError('All original cohort observations must remain available')
        with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=60):
            for grouping in ('source','subject'):
                for fold in protocol['tasks'][task]['folds'][grouping]:
                    entry=None
                    for arm in ARMS:
                        info=context_inputs(task,grouping,fold,humans,pilot,samples,reference,old,points,arm)
                        name=info['name']
                        if entry is None:
                            entry=dict(name=name,fold=fold['fold'],grouping=grouping,TRAIN_proof=info['TRAIN_proof'],
                                models={'reference':deepcopy(info['old']['models']['reference'])},reference_reused_exactly=True,variants={})
                        elif entry['TRAIN_proof']!=info['TRAIN_proof']:raise ValueError('Noise amplitudes have different ownTRAIN support')
                        entry['variants'][arm]={n:info[n] for n in ('native_eligible','choice_gate_passed','choice_guard_differences','choice_scores')}
                        entry['variants'][arm].update(valid_native_choice_metrics=info['native_eligible'],
                            eta=info['candidate']['background_variance']['eta'],head_complexity_penalty=0.)
                        def update(fields):progress(dict(fields,context=name,arm=arm,contexts_done=len(result['contexts'])))
                        update(dict(phase='matched_report_fit' if info['choice_gate_passed'] else 'choice_guard_terminal_no_report_fit'))
                        entry['models'][arm]=fit_variant(info,fold,out/name/arm,reg,update)
                        write_json(out/(name+'_partial.json'),entry)
                    result['contexts'].append(entry);write_json(out/'TRAIN_task.json',result)
        result['status']='TRAIN_attempts_terminal' if len(result['contexts'])==10 else 'incomplete'
    except Exception as exc:result.update(status='failed_or_incomplete',error=type(exc).__name__+': '+str(exc))
    result.update(actual_process_seconds=time.process_time()-cpu,worker_wall_seconds=time.monotonic()-tick)
    write_json(out/'TRAIN_task.json',result);return result


def run(registration,bank,output):
    registration,bank,output=map(lambda p:Path(p).resolve(),(registration,bank,output));reg=read(registration)
    if output.exists():raise FileExistsError('Revalidate existing live/terminal fitting attempt; never duplicate')
    check_sources(reg);policy=bound(reg['policy'])
    for task in ('3class','4class'):checked_inputs(policy,task,bank)
    gp=Path(reg['current_GPU_ledger_target']);cost=read(gp)
    if cost['new_native_bank']!=bind(bank) or len(cost['additional_deduplicated_terminal_attempts'])!=6 or not cost['all_prior_charges_retained']:
        raise ValueError('All actual terminal GPU costs must be retained before fitting')
    if shutil.disk_usage(ROOT.anchor).free<reg['save_reserve_bytes']+reg['forecast_local_bytes']:raise OSError('Output/save reserve unavailable')
    output.mkdir();plan=dict(schema='native_variance_observer_plan_v29',registration=bind(registration),candidate_bank=bind(bank),current_GPU_ledger=bind(gp),output=str(output),maximum_processes=2,threads_per_process=1,held_evaluation_performed=False)
    write_json(output/'plan.json',plan)
    def one(task):
        start=time.monotonic();log=output/(task+'.log')
        with log.open('x',encoding='utf-8') as stream:
            child=subprocess.Popen([sys.executable,'-X','utf8','-u',__file__,'--worker-plan',str(output/'plan.json'),'--task',task],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
            write_json(output/(task+'_process.json'),dict(pid=child.pid,status='running',script=__file__))
            try:code=child.wait(timeout=reg['operational_worker_watchdog_seconds'])
            except subprocess.TimeoutExpired:code=None
        path=output/task/'TRAIN_task.json'
        rec=dict(task=task,pid=child.pid,returncode=code,status='terminal' if code is not None else 'child_liveness_unresolved',worker_wall_seconds=time.monotonic()-start,result=bind(path) if path.exists() and code is not None else None,log=bind(log) if code is not None else dict(path=str(log)))
        write_json(output/(task+'_process.json'),rec);return rec
    with ThreadPoolExecutor(max_workers=2) as pool:attempts=list(pool.map(one,('3class','4class')))
    ledger=dict(schema='native_variance_observer_ledger_v29',status='TRAIN_attempts_terminal' if all(a['returncode'] is not None for a in attempts) else 'child_liveness_unresolved',plan=bind(output/'plan.json'),registration=bind(registration),attempts=attempts,prior_local_ledger=reg['prior_local_ledger'],prior_GPU_ledger=plan['current_GPU_ledger'],all_prior_costs_retained=True,independent_TRAIN_review_pending=True,held_evaluation_performed=False,human_fit_accepted=False,goal_complete=False)
    write_json(output/'outer_ledger.json',ledger);return ledger


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--register-policy',type=Path);p.add_argument('--registration',type=Path,default=REG)
    p.add_argument('--bank',type=Path);p.add_argument('--output',type=Path);p.add_argument('--worker-plan',type=Path);p.add_argument('--task',choices=('3class','4class'));a=p.parse_args()
    r=register(a.register_policy,a.registration) if a.register_policy else worker(a.worker_plan,a.task) if a.worker_plan else run(a.registration,a.bank,a.output)
    print(json.dumps({k:r[k] for k in ('schema','status','task','error') if k in r}))
