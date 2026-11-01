"""Two single-thread local fits of the registered, independently verified Wang screen.

No GPU submission, raw-data modification, implicit retry or budget reset occurs.
The selected point and its matched reference use identical held-out observations.
"""
from __future__ import annotations
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import argparse,json,subprocess,sys,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,sha
from behavioral.research.pooled_protocol import read_rows
from behavioral.research.staged_human_fit import evaluate_outer
from behavioral.research.case_locked_readout import require_row_policy
from tools.kaggle_parallel_vision import write_json
from tools.fit_pooled_observation import checked_protocol
from tools.collect_staged_intrinsic import registered_scope,validate_coverage


def inputs(protocol_path,registration_path,bank_path):
    protocol_path,registration_path,bank_path=map(lambda p:Path(p).resolve(),(protocol_path,registration_path,bank_path))
    registration=read(registration_path);protocol=read(protocol_path);bank=read(bank_path)
    if (registration['schema']!='staged_pooled_comparison_registration_v1'
            or protocol['schema']!='staged_pooled_human_protocol_v1'
            or bank['schema']!='staged_intrinsic_native_bank_v1' or bank['status']!='verified'
            or sha(protocol_path)!=registration['protocol']['sha256']
            or protocol_path!=Path(registration['protocol']['path']).resolve()):
        raise ValueError('Registered subset protocol and verified actual native bank required')
    for name,digest in registration['implementation_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Registered comparison implementation changed: '+name)
    parent_link=protocol['parent_protocol'];parent=checked_protocol(parent_link['path'])
    if sha(parent_link['path'])!=parent_link['sha256'] or protocol['dataset']!=parent['dataset']:
        raise ValueError('Original human source/protocol changed')
    jm=protocol['jobs_manifest'];manifest=read(jm['path'])
    if (sha(jm['path'])!=jm['sha256'] or bank['jobs_manifest_sha256']!=jm['sha256']
            or bank['cohort_sha256']!=protocol['dataset']['cohort_sha256']):
        raise ValueError('Native job, original cohort or source subset changed')
    tasks={}
    for job in manifest['jobs']:
        registered_scope(job);task=job['tasks'][0];entry=next(e for e in bank['jobs'] if e['task']==task)
        if (entry['status']!='verified' or entry['ref']!=job['kernel_slug'] or entry['version']!=1
                or entry['source_bundle_sha256']!=job['bundle_sha256']
                or sha(entry['endpoint_path'])!=entry['endpoint_sha256']):
            raise ValueError('Native endpoint/source identity differs')
        with Path(entry['endpoint_path']).open(encoding='utf-8') as f:rows=[json.loads(line) for line in f if line.strip()]
        coverage=validate_coverage(rows,job['native_plan'],job['decision_readout'])
        if coverage!=entry['staged_intrinsic_coverage']:raise ValueError('Native coverage proof differs')
        specification=protocol['tasks'][task]
        if (specification['sources']!=sorted(job['native_plan']['sources'])
                or specification['source_folds']!=job['native_plan']['source_folds']
                or entry['decision_readout']!=job['decision_readout']):
            raise ValueError('Subset memberships or native readout changed')
        ids=[c['id'] for c in job['native_plan']['candidates']]
        if set(entry['technical_eligibility'])!=set(ids):raise ValueError('Point controls incomplete')
        points={}
        for point in job['native_plan']['candidates']:
            name=point['id']
            data=[r for r in rows if r['candidate']==name and r['phase']=='staged_intrinsic_evaluation']
            for row in data:
                require_row_policy(row,job['decision_readout'])
                if row['setting']!=point:raise ValueError('A native point mixes physical model settings')
            if entry['technical_eligibility'][name] is True:points[name]=data
        tasks[task]=dict(job=job,entry=entry,points=points,ordered_points=ids)
    if set(tasks)!={'3class','4class'}:raise ValueError('Both task banks required')
    return protocol,bank,tasks


def reservations(prior):
    if not prior.get('all_40_fits_converged'):raise ValueError('Completed charged full-current comparison required')
    remaining={t:float(prior['observed_fit_costs'][t]['retained_after_outer_process_charges']) for t in ('3class','4class')}
    limits={'3class':{'histogram':1.,'parametric':3.},'4class':{'histogram':1.,'parametric':6.}}
    # Measured full-stimulus maxima were .141/.328s and .188/1.391s.
    # Reuse imports/targets and identical selected/reference fits. At most20
    # calibrations per arm/task; leave20s for selection, imports and saving.
    reserved={t:20*sum(limits[t].values())+20 for t in remaining}
    if any(remaining[t]<reserved[t] for t in remaining):raise ValueError('Retained local budget cannot cover the bounded fit plan')
    return remaining,limits,reserved


def worker(plan_path,task):
    plan=read(plan_path);output=Path(plan['output'])/task;output.mkdir()
    started=time.monotonic();deadline=started+plan['remaining_before_run'][task]-10
    progress_path=output/'progress.json'
    def progress(detail):
        value=dict(detail);value['solver_elapsed_seconds']=value.pop('elapsed_seconds',None)
        value.update(task=task,elapsed_seconds=time.monotonic()-started,remaining_seconds=max(0,deadline-time.monotonic()))
        write_json(progress_path,value)
        print('STAGED_HUMAN '+json.dumps(value,separators=(',',':')),flush=True)
    result=dict(schema='staged_pooled_task_fit_v1',status='starting',task=task,outer_folds=[],
        plan_path=str(Path(plan_path).resolve()),plan_sha256=sha(plan_path),goal_complete=False,independent_final_test=False)
    try:
        for name,digest in plan['code_sha256'].items():
            if sha(ROOT/name)!=digest:raise ValueError('Fitting implementation changed after preparation: '+name)
        for name in ('protocol','registration','bank','budget_source'):
            if sha(plan[name])!=plan[name+'_sha256']:raise ValueError('Prepared fitting input changed: '+name)
        protocol,bank,tasks=inputs(plan['protocol'],plan['registration'],plan['bank']);state=tasks[task]
        if 'staged-reference' not in state['points']:raise ValueError('Matched reference failed controls; no human fit created')
        specification=protocol['tasks'][task];selected=set(specification['sources'])
        rows=[r for r in read_rows(protocol['dataset']['trials_path']) if r['task']==task and r['source_id'] in selected]
        if len(rows)!=specification['human_rows']:raise ValueError('Original selected human observation count differs')
        result.update(status='running',human_rows=len(rows),subjects=len(specification['subjects']),
            classes=specification['classes'],technically_eligible_points=list(state['points']),
            native_repeats_per_image_per_point=1,selection_scope='Nested choice-only inner selection; both confidence arms evaluated on outer held-out observations')
        write_json(output/'result.json',result)
        for grouping in ('source','subject'):
            for context in specification['folds'][grouping]:
                fold=context['validation_fold']
                def update(detail):progress(dict(detail,grouping=grouping,fold=fold))
                update(dict(stage='outer_fold'))
                value=evaluate_outer(rows,context,grouping,state['points'],state['ordered_points'],int(task[0]),
                    output/(grouping+'_'+str(fold)),deadline=deadline,limits=plan['limits'][task],progress=update)
                result['outer_folds'].append(value);write_json(output/'result.json',result)
        result['status']='complete' if all(f['status']=='complete' for f in result['outer_folds']) else 'failed_calibrations'
    except BaseException as exc:result.update(status='failed_or_incomplete',error=repr(exc))
    result['worker_wall_seconds']=time.monotonic()-started;write_json(output/'result.json',result)
    progress(dict(stage='terminal',status=result['status'],folds_complete=len(result['outer_folds'])))
    return result


def run(protocol,registration,bank,budget_source,output):
    protocol,registration,bank,budget_source,output=map(lambda p:Path(p).resolve(),(protocol,registration,bank,budget_source,output))
    if output.exists():raise FileExistsError('Preserve every fitting attempt; no implicit retry')
    context,_,tasks=inputs(protocol,registration,bank);prior=read(budget_source)
    if prior['binding']['protocol_sha256']!=context['parent_protocol']['sha256']:raise ValueError('Prior fitting charge belongs to another original protocol')
    remaining,limits,reserved=reservations(prior)
    claims=ROOT.parent/'work/pooled_fit_budget_claims';claims.mkdir(parents=True,exist_ok=True);claim=claims/(sha(budget_source)+'.json')
    with claim.open('x',encoding='utf-8') as f:json.dump(dict(status='claimed',output=str(output),budget_source=str(budget_source),budget_source_sha256=sha(budget_source),remaining_before_run=remaining),f,indent=2)
    output.mkdir(parents=True)
    plan=dict(schema='staged_pooled_fit_execution_plan_v1',output=str(output),protocol=str(protocol),protocol_sha256=sha(protocol),
        registration=str(registration),registration_sha256=sha(registration),bank=str(bank),bank_sha256=sha(bank),
        budget_source=str(budget_source),budget_source_sha256=sha(budget_source),remaining_before_run=remaining,
        limits=limits,reservations=reserved,max_active_processes=2,software_threads_per_process=1,
        code_sha256={n:sha(ROOT/n) for n in ('tools/fit_staged_pooled_human.py','behavioral/research/staged_human_fit.py',
            'behavioral/research/pooled_observation.py','behavioral/pilot/observation.py','tools/summarize_pooled_human_fit.py')},goal_complete=False)
    write_json(output/'plan.json',plan)
    def one(task):
        cmd=[sys.executable,'-X','utf8','-u',str(Path(__file__).resolve()),'--worker-plan',str(output/'plan.json'),'--task',task]
        tick=time.monotonic();log=output/(task+'.log');error=None
        with log.open('w',encoding='utf-8') as f:
            try:code=subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,timeout=remaining[task],check=False).returncode
            except subprocess.TimeoutExpired:code=-1;error='Retained outer-process deadline; no retry'
        elapsed=time.monotonic()-tick;path=output/task/'result.json'
        value=read(path) if path.is_file() else {}
        return dict(task=task,status=value.get('status','failed_before_result'),returncode=code,external_error=error,
            process_wall_seconds=elapsed,retained_after_run=remaining[task]-elapsed,result_path=str(path),
            result_sha256=sha(path) if path.exists() else None,log_path=str(log),log_sha256=sha(log))
    with ThreadPoolExecutor(max_workers=2) as pool:attempts=list(pool.map(one,('3class','4class')))
    result=dict(schema='staged_pooled_fit_outer_ledger_v1',status='complete' if all(a['status']=='complete' and a['returncode']==0 for a in attempts) else 'failed_or_incomplete',
        plan_path=str(output/'plan.json'),plan_sha256=sha(output/'plan.json'),attempts=attempts,
        retained_after_run={a['task']:a['retained_after_run'] for a in attempts},goal_complete=False)
    write_json(output/'outer_ledger.json',result)
    write_json(claim,dict(status='spent',output=str(output),budget_source=str(budget_source),budget_source_sha256=sha(budget_source),
        ledger_path=str(output/'outer_ledger.json'),ledger_sha256=sha(output/'outer_ledger.json'),retained_after_run=result['retained_after_run']))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--worker-plan',type=Path);p.add_argument('--task',choices=('3class','4class'))
    for name in ('protocol','registration','bank','budget-source','output'):p.add_argument('--'+name,type=Path)
    args=p.parse_args()
    if args.worker_plan:
        if not args.task:p.error('worker task required')
        from tools.cpu_fit_slots import reserve
        with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=30):r=worker(args.worker_plan,args.task)
    else:
        if any(getattr(args,n.replace('-','_')) is None for n in ('protocol','registration','bank','budget-source','output')):p.error('all execution inputs required')
        r=run(args.protocol,args.registration,args.bank,args.budget_source,args.output)
    print(json.dumps(dict(status=r['status'])),flush=True)
    raise SystemExit(0 if r['status']=='complete' else 2)
