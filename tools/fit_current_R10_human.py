"""Two one-thread, budget-carrying fits of the fully verified current nativeR10.

No new model selection or remote calls. Use every original human observation,
both confidence families and unchanged source/subject folds and TRAIN margins.
"""
from __future__ import annotations
import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[n]='1'
import argparse,json,subprocess,sys,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,sha
from behavioral.research.pooled_protocol import read_rows
from behavioral.research.case_locked_readout import require_row_policy
from behavioral.research.current_R10_fit import evaluate_fold
from tools.fit_pooled_observation import checked_protocol,read_native
from tools.kaggle_parallel_vision import write_json


def checked_inputs(protocol_path,bank_path):
    protocol=checked_protocol(protocol_path);bank=read(bank_path)
    if bank.get('schema')!='current_trained_full_noisy_R10_bank_v1' or bank.get('status')!='verified' or bank['cohort_sha256']!=protocol['dataset']['cohort_sha256']:
        raise ValueError('Verified current trained fullR10 with the original human cohort required')
    if (bank['collector_sha256']!=sha(ROOT/'tools/collect_current_noisy_r10.py')
            or bank['parallel_verifier_sha256']!=sha(ROOT/'behavioral/research/current_repeat_validation.py')
            or len(bank['shards'])!=5 or any(s['status']!='verified' for s in bank['shards'])):
        raise ValueError('Independent actual native shard verification differs')
    registration=read(ROOT/'research/CURRENT_REFERENCE_R10_REGISTRATION_20261101.json')
    jobs=registration['jobs']
    if sha(jobs['path'])!=jobs['sha256'] or bank['jobs_manifest_sha256']!=jobs['sha256']:
        raise ValueError('Native bank is not the preregistered full currentR10 experiment')
    tasks={}
    for task in ('3class','4class'):
        k=int(task[0]);e=next(e for e in bank['jobs'] if e['task']==task);c=e['full_repeated_coverage']
        if (e['status']!='verified' or not e['readout_eligible'] or c['status']!='verified'
                or c['noisy_images']!=180*k or c['native_repeats_per_image']!=10
                or c['native_data_paths']!=1800*k or not c['final_R10_confirmation']
                or sha(e['endpoint_path'])!=e['endpoint_sha256']):raise ValueError('Full actualR10/control eligibility unproven')
        rows=read_native(e['endpoint_path']);keys={(r['index'],r['repeat']) for r in rows}
        if len(rows)!=1800*k or keys!={(i,r) for i in range(180*k) for r in range(10)}:raise ValueError('Incomplete/duplicated native observations')
        for row in rows:
            if row['setting']!=e['locked_candidate']:raise ValueError('Physical model changed within the bank')
            require_row_policy(row,e['decision_readout'])
        tasks[task]=dict(entry=e,rows=rows)
    return protocol,bank,tasks


def allowances(prior):
    if prior.get('status')!='complete' or prior.get('independent_arithmetic_review',{}).get('status')!='verified':
        raise ValueError('Completed independently replayed prior charge proof required')
    remaining={t:float(prior['retained_local_fit_seconds'][t]) for t in ('3class','4class')}
    limits={'3class':dict(histogram=1.5,parametric=16.),'4class':dict(histogram=1.5,parametric=18.)}
    reserve={t:10*sum(limits[t].values())+20 for t in remaining}
    if any(remaining[t]<reserve[t] for t in remaining):raise ValueError('Retained CPU budget cannot fund this bounded plan')
    return remaining,limits,reserve


def worker(planpath,task):
    plan=read(planpath);out=Path(plan['output'])/task;out.mkdir();tick=time.monotonic();deadline=tick+plan['remaining_before_run'][task]-10
    def progress(detail):
        d=dict(detail);d['solver_elapsed_seconds']=d.pop('elapsed_seconds',None)
        d.update(task=task,elapsed_seconds=time.monotonic()-tick,remaining_seconds=max(0,deadline-time.monotonic()))
        write_json(out/'progress.json',d);print('CURRENT_R10_FIT '+json.dumps(d,separators=(',',':')),flush=True)
    result=dict(schema='current_reference_R10_task_fit_v1',task=task,status='starting',outer_folds=[],goal_complete=False,independent_final_test=False)
    try:
        for n,d in plan['code_sha256'].items():
            if sha(ROOT/n)!=d:raise ValueError('Fitting code changed after preparation')
        for n in ('protocol','bank','budget_source'):
            if sha(plan[n])!=plan[n+'_sha256']:raise ValueError('Bound input changed: '+n)
        protocol,bank,tasks=checked_inputs(plan['protocol'],plan['bank']);state=tasks[task]
        human=[r for r in read_rows(protocol['dataset']['trials_path']) if r['task']==task]
        if len(human)!=(10800 if task=='3class' else 14400) or len({r['subject_id'] for r in human})!=20:
            raise ValueError('All original20 people and observations required')
        result.update(status='running',human_rows=len(human),subjects=20,classes=protocol['tasks'][task]['classes'],native_coverage=state['entry']['full_repeated_coverage'])
        write_json(out/'result.json',result)
        for grouping in ('source','subject'):
            for fold in protocol['tasks'][task]['folds'][grouping]:
                def update(d):progress(dict(d,grouping=grouping,fold=int(fold['fold'])))
                value=evaluate_fold(human,state['rows'],fold,grouping,int(task[0]),out/(grouping+'_'+str(fold['fold'])),
                    deadline=deadline,limits=plan['limits'][task],progress=update)
                result['outer_folds'].append(value);write_json(out/'result.json',result)
        result['status']='complete' if all(f['status']=='complete' for f in result['outer_folds']) else 'failed_calibrations'
    except Exception as exc:result.update(status='failed_or_incomplete',error=repr(exc))
    result['worker_wall_seconds']=time.monotonic()-tick;write_json(out/'result.json',result)
    progress(dict(stage='terminal',status=result['status'],outer_folds=len(result['outer_folds'])));return result


def run(protocol,bank,budget_source,output):
    protocol,bank,budget_source,output=map(lambda p:Path(p).resolve(),(protocol,bank,budget_source,output))
    if output.exists():raise FileExistsError('Keep each actual fit attempt immutable; no implicit retry')
    p,_,_=checked_inputs(protocol,bank);prior=read(budget_source);remaining,limits,reserve=allowances(prior)
    if sha(prior['binding']['plan_path'])!=prior['binding']['plan_sha256']:raise ValueError('Prior fitting charge plan changed')
    old=read(prior['binding']['plan_path'])
    parent=read(old['protocol'])['parent_protocol']
    if sha(protocol)!=parent['sha256']:raise ValueError('Prior retained costs belong to another human protocol')
    claims=ROOT.parent/'work/pooled_fit_budget_claims';claims.mkdir(exist_ok=True,parents=True);claim=claims/(sha(budget_source)+'.json')
    with claim.open('x',encoding='utf-8') as f:json.dump(dict(status='claimed',output=str(output),budget_source_sha256=sha(budget_source)),f)
    output.mkdir(parents=True)
    code=('tools/fit_current_R10_human.py','behavioral/research/current_R10_fit.py','behavioral/research/pooled_confidence_support.py',
        'behavioral/research/pooled_observation.py','behavioral/pilot/observation.py','behavioral/research/pooled_protocol.py',
        'tools/summarize_current_R10_human.py','tools/summarize_staged_pooled_fit.py',
        'tools/review_locked_pooled_means.py','tools/summarize_pooled_human_fit.py')
    plan=dict(schema='current_reference_R10_local_fit_plan_v1',output=str(output),protocol=str(protocol),protocol_sha256=sha(protocol),
        bank=str(bank),bank_sha256=sha(bank),budget_source=str(budget_source),budget_source_sha256=sha(budget_source),
        code_sha256={n:sha(ROOT/n) for n in code},remaining_before_run=remaining,limits=limits,reservations=reserve,
        native_model_search=False,maximum_processes=2,threads_per_process=1,goal_complete=False)
    write_json(output/'plan.json',plan)
    def one(task):
        tick=time.monotonic();log=output/(task+'.log');error=None
        command=[sys.executable,'-X','utf8','-u',str(Path(__file__).resolve()),'--worker-plan',str(output/'plan.json'),'--task',task]
        with log.open('w',encoding='utf-8') as f:
            try:code=subprocess.run(command,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,timeout=remaining[task],check=False).returncode
            except subprocess.TimeoutExpired:code=-1;error='Retained task deadline; no retry'
        elapsed=time.monotonic()-tick;path=output/task/'result.json';d=read(path) if path.exists() else {}
        return dict(task=task,status=d.get('status','failed_before_result'),returncode=code,external_error=error,
            process_wall_seconds=elapsed,retained_after_run=remaining[task]-elapsed,result_path=str(path),result_sha256=sha(path) if path.exists() else None,
            log_path=str(log),log_sha256=sha(log))
    with ThreadPoolExecutor(max_workers=2) as pool:attempts=list(pool.map(one,('3class','4class')))
    ledger=dict(schema='current_reference_R10_fit_outer_ledger_v1',status='complete' if all(a['status']=='complete' and a['returncode']==0 for a in attempts) else 'failed_or_incomplete',
        plan_path=str(output/'plan.json'),plan_sha256=sha(output/'plan.json'),attempts=attempts,
        retained_after_run={a['task']:a['retained_after_run'] for a in attempts},goal_complete=False)
    write_json(output/'outer_ledger.json',ledger);write_json(claim,dict(status='spent',ledger_path=str(output/'outer_ledger.json'),ledger_sha256=sha(output/'outer_ledger.json'),retained_after_run=ledger['retained_after_run']))
    return ledger


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--worker-plan',type=Path);p.add_argument('--task',choices=('3class','4class'))
    for n in ('protocol','bank','budget-source','output'):p.add_argument('--'+n,type=Path)
    a=p.parse_args()
    if a.worker_plan:
        if not a.task:p.error('Explicit worker task required')
        from tools.cpu_fit_slots import reserve
        with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=30):r=worker(a.worker_plan,a.task)
    else:
        if any(getattr(a,n) is None for n in ('protocol','bank','budget_source','output')):p.error('All fitting inputs required')
        r=run(a.protocol,a.bank,a.budget_source,a.output)
    print(json.dumps(dict(status=r['status'])));raise SystemExit(0 if r['status']=='complete' else 2)
