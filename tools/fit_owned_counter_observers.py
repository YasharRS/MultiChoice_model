"""Same seven-parameter human reports for one owned new counter/context."""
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
from behavioral.research.wang_bo_observation import own_pilot_rows,calibrate
from behavioral.research.pooled_protocol import read_rows
from tools.owned_counter_observer_inputs import bind,bound,checked_inputs,owned
from tools.kaggle_parallel_vision import write_json
REG=ROOT/'research/OWNED_COUNTER_OBSERVERS_20261103_v29.json'
BASE=ROOT.parent/'work/pooled_human_fit_20261103_v29'

def register():
    if REG.exists():raise FileExistsError('Preserve prospective owned counter reporting design')
    old=ROOT/'research/SIMPLE_TEMPORAL_RACE_OBSERVERS_20261103_v29.json';r=deepcopy(read(old));raw=BASE/'simple_counter_adaptive_measurements_01/manifest.json';proof=BASE/'simple_counter_adaptive_measurements_review_01.json';p=read(proof)
    if p['status']!='verified' or p['bank']!=bind(raw):raise ValueError('Verified actual owned counter paths required')
    names=('tools/fit_owned_counter_observers.py','tools/review_owned_counter_observers.py','tools/owned_counter_observer_inputs.py',
        'tools/observer_replay_roundoff.py','behavioral/research/wang_bo_observation.py','behavioral/research/pooled_observation.py','behavioral/research/pooled_confidence_support.py','behavioral/pilot/observation.py')
    r.update(schema='prospective_owned_counter_ownTRAIN_reporting_v29',registered_at=datetime.now(timezone.utc).isoformat(),original_observer_registration=bind(old),
        source_sha256={n:sha(ROOT/n) for n in names},initial_observer_ledger=bind(BASE/'simple_temporal_race_observers_01/outer_ledger.json'),
        initial_observer_TRAIN_review=bind(BASE/'simple_temporal_race_observers_TRAIN_review_02/TRAIN_verification.json'),adaptive_counter_bank=bind(raw),adaptive_counter_review=bind(proof),actual_counter_paths=p['physical_counter_paths_replayed'],
        candidate_scope='Only matching owncontext newlogicalcounter plus byteexact8commoninitial maps; no ownTRAIN leakage from another context; no rawhuman/held data in counter generation.',
        maximum_new_report_models=20,prior_local_ledgers=[bind(BASE/'simple_temporal_race_observers_closure_01.json'),bind(BASE/'simple_counter_context_GP_01/proposals.json'),bind(proof)],
        full_native_Wang=False,new_Wang_paths=0,held_evaluation_performed=False,human_fit_accepted=False,Wang_added_value_established=False,goal_complete=False)
    for task in ('3class','4class'):checked_inputs(r,task)
    write_json(REG,r);return r

def worker(plan_path,task):
    from tools.cpu_fit_slots import reserve
    plan=read(plan_path);reg=bound(plan['registration']);out=Path(plan['output'])/task;out.mkdir();tick,cpu=time.monotonic(),time.process_time();result=dict(status='running',task=task,contexts=[],full_native_Wang=False,new_Wang_paths=0,held_evaluation_performed=False)
    def progress(d):write_json(out/'progress.json',dict(d,task=task,model_family='independent_Bernoulli_race_control',wall_seconds=time.monotonic()-tick))
    try:
        for n,d in reg['source_sha256'].items():
            if sha(ROOT/n)!=d:raise ValueError('Registered owned counter reporting source changed')
        protocol,ids,samples,initial,physical=checked_inputs(reg,task);old=bound(next(a['result'] for a in bound(reg['initial_observer_ledger'])['attempts'] if a['task']==task));human=[r for r in read_rows(protocol['dataset']['trials_path']) if r['task']==task];sources={samples[i]['source_id'] for i in ids};k=int(task[0])
        if len(human)!={'3class':10800,'4class':14400}[task] or len({r['subject_id'] for r in human})!=20:raise ValueError('All original cohort observations required')
        with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=60):
            for oldctx in old['contexts']:
                fold=next(f for f in protocol['tasks'][task]['folds'][oldctx['grouping']] if f['fold']==oldctx['fold']);train,proof=own_pilot_rows(human,fold,oldctx['grouping'],sources)
                if proof!=oldctx['TRAIN_proof'] or set(oldctx['models'])!=set(initial):raise ValueError('Original owncontext maps/support changed')
                arm,item=owned(physical,task,oldctx['name'],proof);entry=deepcopy(oldctx);entry['reused_initial_models']=sorted(initial);entry['owned_counter_group']=item['group'];values=[r for r in item['rows'] if r['source_id'] in set(proof['source_ids'])];folder=out/entry['name']/arm
                def update(d):progress(dict(d,context=entry['name'],arm=arm,contexts_done=len(result['contexts'])))
                update(dict(phase='owned_counter_report_calibration'));fit=calibrate(train,values,k,fold,folder,limits=reg['per_fit_watchdog_seconds'],max_nfev=reg['confidence_max_nfev'],progress=update)
                entry['models'][arm]=dict(status=fit['status'],TRAIN_result=bind(folder/'TRAIN_result.json'),v29_objective=fit.get('v29_objective'),counter_endpoint=item['group']['endpoint'],setting=item['group']['setting'],owned_counter_group=item['group'])
                result['contexts'].append(entry);write_json(out/'TRAIN_task.json',result)
        result['status']='TRAIN_attempts_terminal' if len(result['contexts'])==10 else 'incomplete'
    except Exception as exc:result.update(status='failed_or_incomplete',error=type(exc).__name__+': '+str(exc))
    result.update(actual_process_seconds=time.process_time()-cpu,worker_wall_seconds=time.monotonic()-tick,human_fit_accepted=False,goal_complete=False);write_json(out/'TRAIN_task.json',result);return result

def run(registration,output):
    registration,output=Path(registration).resolve(),Path(output).resolve();reg=read(registration)
    if output.exists():raise FileExistsError('Revalidate same recorded attempt instead of repeating')
    for n,d in reg['source_sha256'].items():
        if sha(ROOT/n)!=d:raise ValueError('Prospective counter reporter changed')
    if shutil.disk_usage(ROOT.anchor).free<reg['forecast_local_bytes']+reg['save_reserve_bytes']:raise OSError('Save reserve insufficient')
    for task in ('3class','4class'):checked_inputs(reg,task)
    output.mkdir();write_json(output/'plan.json',dict(schema='owned_counter_reporting_plan_v29',registration=bind(registration),output=str(output),maximum_processes=2,held_evaluation_performed=False))
    def one(task):
        tick=time.monotonic();log=output/(task+'.log')
        with log.open('x',encoding='utf-8') as f:
            child=subprocess.Popen([sys.executable,'-X','utf8','-u',__file__,'--worker-plan',str(output/'plan.json'),'--task',task],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT);write_json(output/(task+'_process.json'),dict(pid=child.pid,status='running',task=task,script=__file__))
            try:code=child.wait(timeout=86400)
            except subprocess.TimeoutExpired:code=None
        p=output/task/'TRAIN_task.json';record=dict(task=task,pid=child.pid,returncode=code,status='terminal' if code is not None else 'watchdog_liveness_unresolved',worker_wall_seconds=time.monotonic()-tick,result=bind(p) if p.exists() else None,log=bind(log));write_json(output/(task+'_process.json'),record);return record
    with ThreadPoolExecutor(max_workers=2) as pool:attempts=list(pool.map(one,('3class','4class')))
    result=dict(schema='owned_counter_reporting_ledger_v29',status='TRAIN_attempts_terminal' if all(a['returncode'] is not None for a in attempts) else 'unresolved_live_worker',registration=bind(registration),plan=bind(output/'plan.json'),attempts=attempts,prior_local_ledgers=reg['prior_local_ledgers'],all_prior_costs_retained=True,independent_TRAIN_review_pending=True,full_native_Wang=False,new_Wang_paths=0,held_evaluation_performed=False,human_fit_accepted=False,goal_complete=False)
    write_json(output/'outer_ledger.json',result);return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--register',action='store_true');p.add_argument('--registration',type=Path,default=REG);p.add_argument('--output',type=Path);p.add_argument('--worker-plan',type=Path);p.add_argument('--task',choices=('3class','4class'));a=p.parse_args();r=register() if a.register else worker(a.worker_plan,a.task) if a.worker_plan else run(a.registration,a.output);print(json.dumps({k:r[k] for k in ('status','task','error') if k in r}))
