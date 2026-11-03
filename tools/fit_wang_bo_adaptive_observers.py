"""Fit one owned new native point/context, reusing every initial map exactly."""
import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[n]='1'
from pathlib import Path
from datetime import datetime,timezone
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import argparse,json,shutil,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.wang_bo_adaptive_observer_inputs import bind,bound,checked_inputs,context_arms
from behavioral.pilot.common import read,sha
from behavioral.research.wang_bo_observation import own_pilot_rows,calibrate
from behavioral.research.pooled_protocol import read_rows
from tools.kaggle_parallel_vision import write_json
REG=ROOT/'research/WANG_BO_ADAPTIVE_OBSERVERS_20261103_v29.json'

def register():
    if REG.exists():raise FileExistsError('Retain prospective owned-adaptive registration')
    policy_path=ROOT/'research/WANG_BO_ADAPTIVE_OBSERVER_POLICY_20261103_v29.json';p=read(policy_path);obs=bound(p['observer_geometry'])
    native=('tools/collect_wang_bo_adaptive.py','behavioral/research/wang_bo_adaptive_validation.py','behavioral/research/wang_bo_adaptive_plan.py','behavioral/research/wang_bo_adaptive_gpu.py')
    shared=('behavioral/research/wang_bo_observation.py','behavioral/research/pooled_observation.py','behavioral/research/pooled_confidence_support.py','behavioral/pilot/observation.py','behavioral/research/pooled_protocol.py')
    names=('tools/fit_wang_bo_adaptive_observers.py','tools/wang_bo_adaptive_observer_inputs.py','tools/review_wang_bo_adaptive_observers.py','tools/observer_replay_roundoff.py',*shared)
    value=dict(schema='prospective_owned_adaptive_Wang_observers_v29',registered_at=datetime.now(timezone.utc).isoformat(),policy=bind(policy_path),
        source_sha256={n:sha(ROOT/n) for n in names},native_source_sha256={n:sha(ROOT/n) for n in native},collector_sha256=sha(ROOT/'tools/collect_wang_bo_adaptive.py'),
        per_fit_watchdog_seconds=obs['per_fit_watchdog_seconds'],confidence_max_nfev=obs['confidence_max_nfev'],
        report_family='Same7parameter empirical observer as initial/reference; primaryparametric/secondaryhistogram; originalfullownTRAINmargins and pilot signatures.',
        review_reduction='Independently replay every start with unchanged1e-9 arithmetic tolerance, separately enforce exact producer tie-break and independent near-minimum. This is the demonstrated machine-reduction issue, not relaxed optimizer acceptance.',
        maximum_processes=2,threads_per_process=1,local_numerical_total_cap_seconds=None,new_calibrations_maximum=20,
        initial_reuse='Byte-exact all9commonreference/initial model records/context. Original independent TRAIN seal remains binding. Never optimize an unchanged initial model again.',
        ownership='Only the independently proposed matching logical view enters each context; identical physical paths stayR3, notR6/moredata. New outcome-dependent points never become common initial history.',
        forecast_local_bytes=80*1024**2,save_reserve_bytes=512*1024**2,held_evaluation_performed=False,human_fit_accepted=False,goal_complete=False)
    write_json(REG,value);return value

def worker(plan_path,task):
    from tools.cpu_fit_slots import reserve
    plan=read(plan_path);reg=bound(plan['registration']);policy=bound(reg['policy']);out=Path(plan['output'])/task;out.mkdir();tick,cpu=time.monotonic(),time.process_time()
    result=dict(status='running',task=task,contexts=[],held_evaluation_performed=False,goal_complete=False)
    def progress(d):write_json(out/'progress.json',dict(d,task=task,wall_seconds=time.monotonic()-tick))
    try:
        for n,d in reg['source_sha256'].items():
            if sha(ROOT/n)!=d:raise ValueError('Prospective adaptive report source changed')
        if sha(plan['candidate_bank']['path'])!=plan['candidate_bank']['sha256']:raise ValueError('Independently verified bank changed after lock')
        protocol,ids,samples,initial,adaptive,bank=checked_inputs(reg,task,plan['candidate_bank']['path'])
        previous=bound(policy['initial_observer_ledger']);old=bound(next(a['result'] for a in previous['attempts'] if a['task']==task));human=[r for r in read_rows(protocol['dataset']['trials_path']) if r['task']==task]
        if len(human)!={'3class':10800,'4class':14400}[task] or len({r['subject_id'] for r in human})!=20:raise ValueError('All original cohort rows required')
        sources={samples[i]['source_id'] for i in ids};k=int(task[0])
        with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=60):
            for oldctx in old['contexts']:
                fold=next(f for f in protocol['tasks'][task]['folds'][oldctx['grouping']] if f['fold']==oldctx['fold']);train,proof=own_pilot_rows(human,fold,oldctx['grouping'],sources)
                if proof!=oldctx['TRAIN_proof'] or set(oldctx['models'])!=set(initial):raise ValueError('Original context/support/history differs')
                _,arm,view=context_arms(bank,adaptive,task,oldctx['name'],proof,initial);info=adaptive[view['physical_group_id']]
                entry=deepcopy(oldctx);entry['reused_common_models']=sorted(entry['models']);entry['owned_native_view']=view
                if not info['eligible']:entry['models'][arm]=dict(status='ineligible_native_controls',v29_objective=None,owned_native_view=view)
                else:
                    values=[r for r in info['rows'] if r['source_id'] in set(proof['source_ids'])];folder=out/oldctx['name']/arm
                    def update(d):progress(dict(d,context=oldctx['name'],arm=arm,contexts_done=len(result['contexts'])))
                    update(dict(phase='new_owned_point_calibration'))
                    fitted=calibrate(train,values,k,fold,folder,limits=reg['per_fit_watchdog_seconds'],max_nfev=reg['confidence_max_nfev'],progress=update)
                    entry['models'][arm]=dict(status=fitted['status'],TRAIN_result=bind(folder/'TRAIN_result.json'),v29_objective=fitted.get('v29_objective'),native_endpoint=info['endpoint'],candidate=info['candidate'],owned_native_view=view)
                result['contexts'].append(entry);write_json(out/'TRAIN_task.json',result)
        result['status']='TRAIN_attempts_terminal' if len(result['contexts'])==10 else 'incomplete'
    except Exception as exc:result.update(status='failed_or_incomplete',error=type(exc).__name__+': '+str(exc))
    result.update(actual_process_seconds=time.process_time()-cpu,worker_wall_seconds=time.monotonic()-tick);write_json(out/'TRAIN_task.json',result);return result

def run(registration,bank,output):
    registration,bank,output=map(lambda p:Path(p).resolve(),(registration,bank,output));reg=read(registration)
    if output.exists():raise FileExistsError('Inspect same existing fitting attempt; never duplicate/reset')
    for n,d in reg['source_sha256'].items():
        if sha(ROOT/n)!=d:raise ValueError('Prospective report source changed')
    for task in ('3class','4class'):checked_inputs(reg,task,bank)
    if shutil.disk_usage(ROOT.anchor).free<reg['forecast_local_bytes']+reg['save_reserve_bytes']:raise OSError('Save reserve insufficient')
    output.mkdir();write_json(output/'plan.json',dict(schema='owned_adaptive_Wang_observer_plan_v29',registration=bind(registration),candidate_bank=bind(bank),output=str(output),maximum_processes=2,held_evaluation_performed=False))
    def one(task):
        tick=time.monotonic();log=output/(task+'.log')
        with log.open('x',encoding='utf-8') as f:
            child=subprocess.Popen([sys.executable,'-X','utf8','-u',__file__,'--worker-plan',str(output/'plan.json'),'--task',task],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
            write_json(output/(task+'_process.json'),dict(pid=child.pid,status='running',task=task,script=__file__))
            try:code=child.wait(timeout=86400)
            except subprocess.TimeoutExpired:code=None
        p=output/task/'TRAIN_task.json';record=dict(task=task,pid=child.pid,returncode=code,status='terminal' if code is not None else 'watchdog_liveness_unresolved',worker_wall_seconds=time.monotonic()-tick,result=bind(p) if p.exists() else None,log=bind(log));write_json(output/(task+'_process.json'),record);return record
    with ThreadPoolExecutor(max_workers=2) as pool:attempts=list(pool.map(one,('3class','4class')))
    policy=bound(reg['policy']);result=dict(schema='owned_adaptive_Wang_observer_ledger_v29',status='TRAIN_attempts_terminal' if all(a['returncode'] is not None for a in attempts) else 'unresolved_live_worker',registration=bind(registration),plan=bind(output/'plan.json'),attempts=attempts,prior_local_ledger=policy['initial_observer_ledger'],all_prior_costs_retained=True,independent_TRAIN_review_pending=True,held_evaluation_performed=False,human_fit_accepted=False,goal_complete=False)
    write_json(output/'outer_ledger.json',result);return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--register',action='store_true');p.add_argument('--registration',type=Path,default=REG);p.add_argument('--bank',type=Path);p.add_argument('--output',type=Path);p.add_argument('--worker-plan',type=Path);p.add_argument('--task',choices=('3class','4class'));a=p.parse_args()
    r=register() if a.register else worker(a.worker_plan,a.task) if a.worker_plan else run(a.registration,a.bank,a.output);print(json.dumps({k:r[k] for k in ('schema','status','task','error') if k in r}))
