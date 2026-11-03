"""Same ownTRAIN behavioral reporter for a distinct non-Wang control."""
import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[n]='1'
from pathlib import Path
from datetime import datetime,timezone
from concurrent.futures import ThreadPoolExecutor
import argparse,json,shutil,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.simple_race_observer_inputs import bind,bound,checked_inputs
from behavioral.pilot.common import read,sha
from behavioral.research.wang_bo_observation import own_pilot_rows,calibrate
from behavioral.research.pooled_protocol import read_rows
from tools.kaggle_parallel_vision import write_json
REG=ROOT/'research/SIMPLE_TEMPORAL_RACE_OBSERVERS_20261103_v29.json'
BASE=ROOT.parent/'work/pooled_human_fit_20261103_v29'

def register():
    if REG.exists():raise FileExistsError('Preserve prospective counter observer registration')
    parent=ROOT/'research/WANG_BO_OBSERVER_SCORE_20261103_v29.json';obs=read(parent)
    names=('tools/fit_simple_race_observers.py','tools/simple_race_observer_inputs.py',
        'tools/review_simple_race_observers.py','tools/review_wang_bo_observers.py',
        'behavioral/research/wang_bo_observation.py','behavioral/research/pooled_observation.py',
        'behavioral/research/pooled_confidence_support.py','behavioral/pilot/observation.py')
    reg=dict(schema='prospective_counter_ownTRAIN_same_reporter_v29',registered_at=datetime.now(timezone.utc).isoformat(),
        goal=bind(ROOT/'research/HUMAN_FIT_GOAL_20261103_v29.json'),observation_registration=bind(parent),
        counter_bank=bind(BASE/'simple_temporal_race_initial_01/manifest.json'),counter_bank_review=bind(BASE/'simple_temporal_race_initial_review_03.json'),
        source_sha256={n:sha(ROOT/n) for n in names},protocol=obs['protocol'],objective=obs['objective'],
        primary_confidence='parametric',secondary_confidence='histogram',same_seven_parameter_observer=True,
        per_fit_watchdog_seconds=obs['per_fit_watchdog_seconds'],confidence_max_nfev=obs['confidence_max_nfev'],
        max_processes=2,threads_per_process=1,local_numerical_total_cap_seconds=None,
        counter_readout='Positive K-independent Bernoulli counts, first bound crossing. This is not neural firing, Wang, or physiological DT. Counter gap uses its explicit causal50msrate and the same empirical report mapping.',
        fairness='Same visual evidence/pilot identities/folds/original TRAIN margins/report freedom. Initial counter settings require subsequent owncontext tuning and locked held comparison before Wang added-value claims. Counter noise is not bit-identical to CUDA.',
        missing_support='No fake response/time/confidence; missing observed groups or failed calibration have no valid objective.',
        candidate_scope='All8outcome-independent counter points in each original ownTRAIN context; no held target may affect calibration/selection.',
        prior_local_ledgers=[bind(BASE/'simple_temporal_race_initial_review_03.json'),bind(BASE/'Wang_BO_initial_observers_01/outer_ledger.json'),bind(BASE/'Wang_BO_factored_ownTRAIN_GP_proposals_01/proposals.json')],
        forecast_local_bytes=100*1024**2,save_reserve_bytes=512*1024**2,
        full_native_Wang=False,new_Wang_paths=0,raw_human_uploaded=False,held_evaluation_performed=False,Wang_added_value_established=False,human_fit_accepted=False,goal_complete=False)
    for task in ('3class','4class'):checked_inputs(reg,task)
    write_json(REG,reg);return reg

def worker(plan_path,task):
    from tools.cpu_fit_slots import reserve
    plan=read(plan_path);reg=bound(plan['registration']);out=Path(plan['output'])/task;out.mkdir();tick,cpu=time.monotonic(),time.process_time()
    result=dict(status='running',task=task,contexts=[],model_family='independent_Bernoulli_race_control',full_native_Wang=False,new_Wang_paths=0,held_evaluation_performed=False)
    def progress(d):write_json(out/'progress.json',dict(d,task=task,model_family=result['model_family'],wall_seconds=time.monotonic()-tick))
    try:
        for n,d in reg['source_sha256'].items():
            if sha(ROOT/n)!=d:raise ValueError('Prospectively registered reporter source changed')
        protocol,ids,samples,arms=checked_inputs(reg,task);human=[r for r in read_rows(protocol['dataset']['trials_path']) if r['task']==task]
        if len(human)!={'3class':10800,'4class':14400}[task] or len({r['subject_id'] for r in human})!=20:raise ValueError('All original human rows required')
        sources={samples[i]['source_id'] for i in ids};k=int(task[0])
        with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=60):
            for grouping in ('source','subject'):
                for fold in protocol['tasks'][task]['folds'][grouping]:
                    name=grouping+'_'+str(fold['fold']);train,proof=own_pilot_rows(human,fold,grouping,sources)
                    entry=dict(name=name,grouping=grouping,fold=fold['fold'],TRAIN_proof=proof,models={},held_evaluation_performed=False)
                    for arm,info in arms.items():
                        if not info['eligible']:
                            entry['models'][arm]=dict(status='invalid_counter_domain',v29_objective=None);continue
                        values=[r for r in info['rows'] if r['source_id'] in set(proof['source_ids'])];folder=out/name/arm
                        def update(d):progress(dict(d,context=name,arm=arm,contexts_done=len(result['contexts'])))
                        update(dict(phase='starting_counter_report_calibration'))
                        fit=calibrate(train,values,k,fold,folder,limits=reg['per_fit_watchdog_seconds'],max_nfev=reg['confidence_max_nfev'],progress=update)
                        entry['models'][arm]=dict(status=fit['status'],TRAIN_result=bind(folder/'TRAIN_result.json'),v29_objective=fit.get('v29_objective'),counter_endpoint=info['endpoint'],setting=info['setting'])
                    result['contexts'].append(entry);write_json(out/'TRAIN_task.json',result)
        result['status']='TRAIN_attempts_terminal' if len(result['contexts'])==10 else 'incomplete'
    except Exception as exc:result.update(status='failed_or_incomplete',error=type(exc).__name__+': '+str(exc))
    result.update(actual_process_seconds=time.process_time()-cpu,worker_wall_seconds=time.monotonic()-tick,human_fit_accepted=False,goal_complete=False)
    write_json(out/'TRAIN_task.json',result);return result

def run(registration,output):
    registration,output=Path(registration).resolve(),Path(output).resolve();reg=read(registration)
    if output.exists():raise FileExistsError('Observe same existing attempt; never duplicate/reset')
    for n,d in reg['source_sha256'].items():
        if sha(ROOT/n)!=d:raise ValueError('Prospective fitting source changed')
    if shutil.disk_usage(ROOT.anchor).free<reg['forecast_local_bytes']+reg['save_reserve_bytes']:raise OSError('Save reserve insufficient')
    output.mkdir();write_json(output/'plan.json',dict(schema='counter_ownTRAIN_reporter_plan_v29',registration=bind(registration),output=str(output),maximum_processes=2,held_evaluation_performed=False))
    def one(task):
        tick=time.monotonic();log=output/(task+'.log')
        with log.open('x',encoding='utf-8') as f:
            child=subprocess.Popen([sys.executable,'-X','utf8','-u',__file__,'--worker-plan',str(output/'plan.json'),'--task',task],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
            write_json(output/(task+'_process.json'),dict(pid=child.pid,status='running',script=__file__,task=task))
            try:code=child.wait(timeout=86400)
            except subprocess.TimeoutExpired:code=None
        path=output/task/'TRAIN_task.json';rec=dict(task=task,pid=child.pid,returncode=code,status='terminal' if code is not None else 'watchdog_liveness_unresolved',worker_wall_seconds=time.monotonic()-tick,result=bind(path) if path.exists() else None,log=bind(log));write_json(output/(task+'_process.json'),rec);return rec
    with ThreadPoolExecutor(max_workers=2) as pool:attempts=list(pool.map(one,('3class','4class')))
    result=dict(schema='counter_ownTRAIN_reporting_ledger_v29',status='TRAIN_attempts_terminal' if all(a['returncode'] is not None for a in attempts) else 'unresolved_live_worker',registration=bind(registration),plan=bind(output/'plan.json'),attempts=attempts,prior_local_ledgers=reg['prior_local_ledgers'],all_prior_costs_retained=True,independent_TRAIN_review_pending=True,new_Wang_paths=0,full_native_Wang=False,held_evaluation_performed=False,human_fit_accepted=False,goal_complete=False)
    write_json(output/'outer_ledger.json',result);return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--register',action='store_true');p.add_argument('--registration',type=Path,default=REG);p.add_argument('--output',type=Path);p.add_argument('--worker-plan',type=Path);p.add_argument('--task',choices=('3class','4class'));a=p.parse_args()
    r=register() if a.register else worker(a.worker_plan,a.task) if a.worker_plan else run(a.registration,a.output)
    print(json.dumps({k:r[k] for k in ('schema','status','task','error') if k in r}))
