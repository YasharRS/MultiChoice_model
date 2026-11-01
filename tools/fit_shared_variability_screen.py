"""Bounded two-worker TRAIN-only observer fits and GP input proposals.

Run only after independent collection of every native pilot artifact. This
stage does not evaluate held human responses or launch adaptive simulations.
"""
from __future__ import annotations
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
import argparse,json,subprocess,sys,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,sha
from behavioral.research.pooled_protocol import read_rows,training_signature
from behavioral.research.shared_variability_fit import train_cases,select_train,propose,REFERENCE
from behavioral.research.shared_variability_plan import input_setting,SENSORY_SEED
from tools.fit_current_R10_human import checked_inputs as checked_reference
from tools.fit_pooled_observation import read_native
from tools.kaggle_parallel_vision import write_json


def checked_inputs(protocol_path,bank_path,reference_path):
    protocol,reference,baseline=checked_reference(protocol_path,reference_path)
    bank=read(bank_path)
    if (bank.get('schema')!='shared_variability_noisy_R1_bank_v1' or bank.get('status')!='verified'
            or bank.get('cohort_sha256')!=protocol['dataset']['cohort_sha256']
            or bank['collector_sha256']!=sha(ROOT/'tools/collect_shared_variability.py')
            or bank['parallel_verifier_sha256']!=sha(ROOT/'behavioral/research/shared_variability_validation.py')):
        raise ValueError('Independently verified full native pilot and unchanged cohort required')
    result={}
    for task,state in baseline.items():
        rows=[r for r in state['rows'] if r['repeat']==0];slots={r['index']:r['slot'] for r in rows}
        result[task]={REFERENCE:dict(rows=rows,specification=dict(condition='unchanged',relative_sigma=0.,seed=SENSORY_SEED),
            readout_eligible=state['entry']['readout_eligible'],native_proof=dict(path=str(reference_path),sha256=sha(reference_path),view='actual_repeat0_only'))}
        for entry in bank['candidates']:
            if entry['task']!=task:continue
            if sha(entry['endpoint_path'])!=entry['endpoint_sha256']:raise ValueError('Verified native endpoint changed')
            actual=read_native(entry['endpoint_path']);setting=entry['candidate']
            if len(actual)!=len(rows) or {r['index'] for r in actual}!=set(slots):raise ValueError('All noisy stimuli required')
            for r in actual:
                if r['repeat']!=0 or r['slot']!=slots[r['index']] or r['native_seed']!=rows[0]['native_seed'] or r['setting']!=setting:
                    raise ValueError('Baseline and intervention native seed/physical slot are not paired')
            name=setting['id']
            if name in result[task]:raise ValueError('Duplicate native candidate')
            result[task][name]=dict(rows=actual,specification=setting['sensory_variability'],readout_eligible=entry['readout_eligible'],
                native_proof=dict(path=entry['endpoint_path'],sha256=entry['endpoint_sha256']))
        if len(result[task])!=4:raise ValueError('Reference plus all three registered input conditions required')
    return protocol,bank,result


def worker(planpath,task):
    plan=read(planpath);tick=time.monotonic();end=tick+plan['worker_seconds']-2;out=Path(plan['output'])/task;out.mkdir()
    result=dict(schema='shared_variability_TRAIN_screen_task_v1',status='starting',task=task,contexts=[],
        held_outcomes_evaluated=False,native_forward_predictions_from_surrogate=False,goal_complete=False)
    def progress(fields):
        fields=dict(fields,task=task,elapsed_seconds=time.monotonic()-tick,remaining_seconds=max(0,end-time.monotonic()))
        write_json(out/'progress.json',fields);print('VARIABILITY_FIT '+json.dumps(fields,separators=(',',':')),flush=True)
    try:
        for name,d in plan['code_sha256'].items():
            if sha(ROOT/name)!=d:raise ValueError('Bound optimization code changed')
        for name in ('protocol','bank','reference','budget_source'):
            if sha(plan[name])!=plan[name+'_sha256']:raise ValueError('Bound optimization input changed')
        protocol,_,bank=checked_inputs(plan['protocol'],plan['bank'],plan['reference'])
        human=[r for r in read_rows(protocol['dataset']['trials_path']) if r['task']==task];native=bank[task]
        if len(human)!=(10800 if task=='3class' else 14400) or len({r['subject_id'] for r in human})!=20:raise ValueError('All20 original people required')
        for grouping in ('source','subject'):
            field='source_id' if grouping=='source' else 'subject_id'
            for fold in protocol['tasks'][task]['folds'][grouping]:
                train_ids=set(fold['train_ids']);held_ids=set(fold['validation_ids'])
                if train_ids&held_ids or train_ids|held_ids!={r[field] for r in human}:raise ValueError('Original disjoint outer folds required')
                train=[r for r in human if r[field] in train_ids]
                if training_signature(train)!=fold['train_signature']:raise ValueError('Original TRAIN rows changed')
                label=grouping+'_'+str(fold['fold']);progress(dict(stage='TRAIN_context',context=label))
                cases=train_cases(train,native,fold['norms'],int(task[0]),out/label,
                    deadline=end,histogram_limit=.35,parametric_limit=1.65,progress=progress)
                allowed=list(native);selection=select_train(cases,allowed);proposal=propose(cases,allowed)
                specs=[]
                if proposal['proposal'] is not None:
                    base=next(r['setting'] for r in native[REFERENCE]['rows'])
                    for spec in (proposal['proposal'],proposal['paired_control']):
                        specs.append(input_setting(base,dict(condition=spec['condition'],relative_sigma=spec['relative_sigma'],seed=SENSORY_SEED)))
                context=dict(grouping=grouping,fold=int(fold['fold']),train_signature=fold['train_signature'],
                    initial_selection=selection,GP_proposal=proposal,own_adaptive_candidates=specs,
                    own_allowed_candidates=allowed+[s['id'] for s in specs],
                    cases={name:dict(path=str(out/label/(name+'.json')),sha256=sha(out/label/(name+'.json')),status=c['status']) for name,c in cases.items()},
                    held_outcomes_used=False)
                result['contexts'].append(context);write_json(out/'result.json',result)
        result['status']='initial_TRAIN_screen_complete'
    except Exception as exc:result.update(status='failed_or_incomplete',error=type(exc).__name__+': '+str(exc))
    result['worker_wall_seconds']=time.monotonic()-tick;write_json(out/'result.json',result)
    progress(dict(stage='terminal',status=result['status'],contexts=len(result['contexts'])));return result


def run(protocol,bank,reference,budget_source,output):
    protocol,bank,reference,budget_source,output=map(lambda p:Path(p).resolve(),(protocol,bank,reference,budget_source,output))
    if output.exists():raise FileExistsError('Preserve each actual bounded fit; no automatic retry')
    checked_inputs(protocol,bank,reference);prior=read(budget_source)
    if prior['status']!='complete' or prior['independent_arithmetic_review']['status']!='verified':raise ValueError('Retained reviewed fitting ledger required')
    remaining=prior['retained_local_fit_seconds'];worker_seconds=92.5
    if any(remaining[t]<worker_seconds+52.5+35. for t in ('3class','4class')):raise ValueError('Retain adaptive optimization and final-calibration reserves')
    claims=ROOT.parent/'work/pooled_fit_budget_claims';claims.mkdir(exist_ok=True,parents=True);claim=claims/(sha(budget_source)+'.json')
    with claim.open('x',encoding='utf-8') as f:json.dump(dict(status='claimed',output=str(output)),f)
    output.mkdir(parents=True)
    code=('tools/fit_shared_variability_screen.py','behavioral/research/shared_variability_fit.py','tools/collect_shared_variability.py',
        'behavioral/research/shared_variability_validation.py','behavioral/research/pooled_observation.py',
        'behavioral/research/pooled_confidence_support.py','behavioral/research/current_R10_fit.py')
    plan=dict(schema='shared_variability_initial_TRAIN_screen_plan_v1',output=str(output),worker_seconds=worker_seconds,
        remaining_before_run=remaining,code_sha256={n:sha(ROOT/n) for n in code},maximum_processes=2,threads_per_process=1,
        max_adaptive_points_per_context=2,raw_human_uploaded=False,held_outcomes_used=False,goal_complete=False)
    for name,path in (('protocol',protocol),('bank',bank),('reference',reference),('budget_source',budget_source)):
        plan[name]=str(path);plan[name+'_sha256']=sha(path)
    write_json(output/'plan.json',plan)
    def one(task):
        started=time.monotonic();log=output/(task+'.log');error=None
        cmd=[sys.executable,'-X','utf8','-u',str(Path(__file__).resolve()),'--worker-plan',str(output/'plan.json'),'--task',task]
        with log.open('w',encoding='utf-8') as f:
            try:code=subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,timeout=worker_seconds,check=False).returncode
            except subprocess.TimeoutExpired:code=-1;error='Retained initial-screen deadline; no retry'
        elapsed=time.monotonic()-started;p=output/task/'result.json';d=read(p) if p.exists() else {}
        return dict(task=task,status=d.get('status','no_result'),returncode=code,error=error,process_wall_seconds=elapsed,
            retained_after_run=remaining[task]-elapsed,result_path=str(p),result_sha256=sha(p) if p.exists() else None,log_sha256=sha(log))
    with ThreadPoolExecutor(max_workers=2) as pool:attempts=list(pool.map(one,('3class','4class')))
    ledger=dict(schema='shared_variability_TRAIN_screen_ledger_v1',status='complete' if all(a['returncode']==0 for a in attempts) else 'incomplete',
        plan_path=str(output/'plan.json'),plan_sha256=sha(output/'plan.json'),attempts=attempts,
        retained_local_fit_seconds={a['task']:a['retained_after_run'] for a in attempts},goal_complete=False)
    write_json(output/'outer_ledger.json',ledger);write_json(claim,dict(status='spent',ledger=str(output/'outer_ledger.json'),sha256=sha(output/'outer_ledger.json')))
    return ledger


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--worker-plan',type=Path);p.add_argument('--task',choices=('3class','4class'))
    for n in ('protocol','bank','reference','budget-source','output'):p.add_argument('--'+n,type=Path)
    a=p.parse_args()
    if a.worker_plan:
        from tools.cpu_fit_slots import reserve
        with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=30):r=worker(a.worker_plan,a.task)
    else:
        if any(getattr(a,n) is None for n in ('protocol','bank','reference','budget_source','output')):p.error('All immutable inputs required')
        r=run(a.protocol,a.bank,a.reference,a.budget_source,a.output)
    print(json.dumps(dict(status=r['status'])));raise SystemExit(0 if r['status'] in ('complete','initial_TRAIN_screen_complete') else 2)
