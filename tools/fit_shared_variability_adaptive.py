"""Fit only own-fold GP points, retain initial fits, then lock TRAIN selection.

No held outcome is scored here. The initial failed calibrations remain failed;
their exact bytes and cache identities are reused rather than retried. At most
two fresh, single-thread processes share the remaining local fitting budget.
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
from behavioral.research.shared_variability_fit import train_cases,select_train
from tools.build_shared_variability_adaptive import checked_review
from tools.fit_shared_variability_screen import checked_inputs as initial_inputs
from tools.fit_pooled_observation import read_native
from tools.kaggle_parallel_vision import write_json


def checked_inputs(bank_path):
    bank=read(bank_path)
    if (bank.get('schema')!='shared_variability_adaptive_noisy_R1_bank_v1' or bank.get('status')!='verified'
            or bank.get('held_outcomes_evaluated') is not False
            or bank['collector_sha256']!=sha(ROOT/'tools/collect_shared_variability_adaptive.py')
            or bank['initial_collector_sha256']!=sha(ROOT/'tools/collect_shared_variability.py')
            or bank['parallel_verifier_sha256']!=sha(ROOT/'behavioral/research/shared_variability_validation.py')):
        raise ValueError('Independently verified actual full-native adaptive wave required')
    review,plan,initial,proposals=checked_review(bank['TRAIN_review'])
    if (sha(bank['TRAIN_review'])!=bank['TRAIN_review_sha256'] or proposals!=bank['own_TRAIN_proposals']
            or bank['initial_bank']!=plan['bank'] or bank['initial_bank_sha256']!=sha(plan['bank'])
            or bank['cohort_sha256']!=initial['cohort_sha256']):raise ValueError('Adaptive/initial TRAIN scope changed')
    protocol,_,native=initial_inputs(plan['protocol'],plan['bank'],plan['reference'])
    initial_results={}
    ledger=read(review['binding']['fit_ledger_path'])
    for task in ('3class','4class'):
        attempt=next(a for a in ledger['attempts'] if a['task']==task)
        initial_results[task]=read(attempt['result_path'])
        expected={s['id']:s for s in proposals[task]['settings']};seen=set()
        baseline=native[task]['unchanged']['rows'];slots={r['index']:r['slot'] for r in baseline}
        for entry in bank['candidates']:
            if entry['task']!=task:continue
            setting=entry['candidate'];name=setting['id']
            if name in seen or setting!=expected.get(name) or name in native[task]:
                raise ValueError('Duplicate or unproposed adaptive native candidate')
            seen.add(name)
            if sha(entry['endpoint_path'])!=entry['endpoint_sha256']:raise ValueError('Actual adaptive native endpoints changed')
            rows=read_native(entry['endpoint_path'])
            if len(rows)!=len(baseline) or {r['index'] for r in rows}!=set(slots):raise ValueError('Full presented stimuli required')
            if any(r['repeat']!=0 or r['slot']!=slots[r['index']] or r['native_seed']!=baseline[0]['native_seed']
                    or r['setting']!=setting for r in rows):raise ValueError('Reference native seed/physical-slot pairing changed')
            native[task][name]=dict(rows=rows,specification=setting['sensory_variability'],readout_eligible=entry['readout_eligible'],
                native_proof=dict(path=entry['endpoint_path'],sha256=entry['endpoint_sha256']))
        if seen!=set(expected):raise ValueError('Not every registered GP proposal/control was run')
    return protocol,review,initial_results,native


def own_bank(context,native):
    allowed=list(context['own_allowed_candidates']);initial=set(context['cases'])
    proposed={s['id'] for s in context['own_adaptive_candidates']}
    if len(allowed)!=len(set(allowed)) or set(allowed)!=initial|proposed or not set(allowed)<=set(native):
        raise ValueError('Only initial candidates and this context own proposals may enter selection')
    return {name:native[name] for name in allowed}


def preserve_initial(context,folder):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
    for name,item in context['cases'].items():
        path=Path(item['path']);raw=path.read_bytes()
        if sha(path)!=item['sha256']:raise ValueError('Initial completed/failed fit changed')
        target=folder/(name+'.json');target.write_bytes(raw)
        if sha(target)!=item['sha256']:raise ValueError('Original observer cache was altered')


def worker(plan_path,task):
    plan=read(plan_path);tick=time.monotonic();deadline=tick+plan['worker_seconds']-2
    out=Path(plan['output'])/task;out.mkdir()
    result=dict(schema='shared_variability_own_TRAIN_selection_v1',task=task,status='starting',contexts=[],
        held_outcomes_evaluated=False,new_GP_proposals_created=False,goal_complete=False)
    def progress(detail):
        fields=dict(detail,task=task,elapsed_seconds=time.monotonic()-tick,remaining_seconds=max(0,deadline-time.monotonic()))
        write_json(out/'progress.json',fields);print('VARIABILITY_ADAPTIVE_FIT '+json.dumps(fields,separators=(',',':')),flush=True)
    try:
        for name,digest in plan['code_sha256'].items():
            if sha(ROOT/name)!=digest:raise ValueError('Bound adaptive fitting code changed: '+name)
        for name in ('bank','budget_source'):
            if sha(plan[name])!=plan[name+'_sha256']:raise ValueError('Bound adaptive fit input changed: '+name)
        protocol,review,initial,native=checked_inputs(plan['bank'])
        human=[r for r in read_rows(protocol['dataset']['trials_path']) if r['task']==task]
        if len(human)!=(10800 if task=='3class' else 14400) or len({r['subject_id'] for r in human})!=20:
            raise ValueError('All20 original people and observations required')
        for context in initial[task]['contexts']:
            grouping=context['grouping'];field='source_id' if grouping=='source' else 'subject_id'
            fold=next(f for f in protocol['tasks'][task]['folds'][grouping] if int(f['fold'])==context['fold'])
            train=[r for r in human if r[field] in set(fold['train_ids'])]
            if training_signature(train)!=context['train_signature'] or context['train_signature']!=fold['train_signature']:
                raise ValueError('Original own-TRAIN identities changed')
            label=grouping+'_'+str(context['fold']);progress(dict(stage='own_TRAIN_context',context=label))
            folder=out/label;preserve_initial(context,folder)
            candidates=own_bank(context,native[task])
            cases=train_cases(train,candidates,fold['norms'],int(task[0]),folder,deadline=deadline,
                histogram_limit=.35,parametric_limit=1.65,progress=progress)
            selection=select_train(cases,context['own_allowed_candidates'])
            for name,item in context['cases'].items():
                if sha(folder/(name+'.json'))!=item['sha256']:raise ValueError('An initial fit was unexpectedly retried or changed')
            record=dict(grouping=grouping,fold=context['fold'],train_signature=context['train_signature'],
                selection=selection,initial_selection=context['initial_selection'],
                own_allowed_candidates=context['own_allowed_candidates'],own_proposed_candidates=[s['id'] for s in context['own_adaptive_candidates']],
                cases={name:dict(path=str(folder/(name+'.json')),sha256=sha(folder/(name+'.json')),status=case['status']) for name,case in cases.items()},
                initial_case_bytes_unchanged=True,held_outcomes_used=False)
            result['contexts'].append(record);write_json(out/'result.json',result)
        if len(result['contexts'])!=10:raise ValueError('All five source and five subject contexts required')
        result['status']='own_TRAIN_selection_locked'
    except Exception as exc:result.update(status='failed_or_incomplete',error=type(exc).__name__+': '+str(exc))
    result['worker_wall_seconds']=time.monotonic()-tick;write_json(out/'result.json',result)
    progress(dict(stage='terminal',status=result['status'],contexts=len(result['contexts'])));return result


def run(bank_path,output):
    bank_path,output=map(lambda p:Path(p).resolve(),(bank_path,output))
    if output.exists():raise FileExistsError('Keep every actual adaptive fitting attempt; no implicit retry')
    _,review,initial,_=checked_inputs(bank_path);budget_source=Path(read(bank_path)['TRAIN_review'])
    remaining=review['retained_local_fit_seconds'];worker_seconds=52.5
    if any(remaining[t]<worker_seconds+35. for t in ('3class','4class')):raise ValueError('Retain final R10 calibration allowance')
    claims=ROOT.parent/'work/pooled_fit_budget_claims';claims.mkdir(parents=True,exist_ok=True);claim=claims/(sha(budget_source)+'.json')
    with claim.open('x',encoding='utf-8') as stream:json.dump(dict(status='claimed',output=str(output)),stream)
    output.mkdir(parents=True)
    names=('tools/fit_shared_variability_adaptive.py','tools/build_shared_variability_adaptive.py',
        'tools/collect_shared_variability_adaptive.py','behavioral/research/shared_variability_fit.py',
        'behavioral/research/shared_variability_proposals.py','behavioral/research/pooled_observation.py',
        'behavioral/research/pooled_confidence_support.py','tools/review_shared_variability_train.py')
    plan=dict(schema='own_TRAIN_shared_variability_adaptive_fit_plan_v1',output=str(output),worker_seconds=worker_seconds,
        remaining_before_run=remaining,maximum_processes=2,threads_per_process=1,held_outcomes_used=False,
        histogram_limit_seconds=.35,parametric_limit_seconds=1.65,final_R10_calibration_reserve_seconds=35.,
        expected_calibrations={task:sum(2*len(c['own_allowed_candidates']) for c in initial[task]['contexts']) for task in initial},
        code_sha256={name:sha(ROOT/name) for name in names},goal_complete=False)
    for name,path in (('bank',bank_path),('budget_source',budget_source)):
        plan[name]=str(path);plan[name+'_sha256']=sha(path)
    write_json(output/'plan.json',plan)
    def one(task):
        start=time.monotonic();log=output/(task+'.log');error=None
        command=[sys.executable,'-X','utf8','-u',str(Path(__file__).resolve()),'--worker-plan',str(output/'plan.json'),'--task',task]
        with log.open('w',encoding='utf-8') as stream:
            try:code=subprocess.run(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,timeout=worker_seconds,check=False).returncode
            except subprocess.TimeoutExpired:code=-1;error='Retained adaptive fitting deadline; no retry'
        elapsed=time.monotonic()-start;result_path=output/task/'result.json';value=read(result_path) if result_path.exists() else {}
        return dict(task=task,status=value.get('status','no_result'),returncode=code,error=error,process_wall_seconds=elapsed,
            retained_after_run=remaining[task]-elapsed,result_path=str(result_path),result_sha256=sha(result_path) if result_path.exists() else None,
            log_path=str(log),log_sha256=sha(log))
    with ThreadPoolExecutor(max_workers=2) as pool:attempts=list(pool.map(one,('3class','4class')))
    ledger=dict(schema='own_TRAIN_shared_variability_adaptive_fit_ledger_v1',
        status='complete' if all(a['returncode']==0 and a['status']=='own_TRAIN_selection_locked' for a in attempts) else 'incomplete',
        plan_path=str(output/'plan.json'),plan_sha256=sha(output/'plan.json'),attempts=attempts,
        retained_local_fit_seconds={a['task']:a['retained_after_run'] for a in attempts},goal_complete=False)
    write_json(output/'outer_ledger.json',ledger)
    write_json(claim,dict(status='spent',ledger=str(output/'outer_ledger.json'),sha256=sha(output/'outer_ledger.json')));return ledger


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--worker-plan',type=Path);p.add_argument('--task',choices=('3class','4class'))
    p.add_argument('--bank',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    if a.worker_plan:
        from tools.cpu_fit_slots import reserve
        with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=30):r=worker(a.worker_plan,a.task)
    else:
        if a.bank is None or a.output is None:p.error('Both actual verified native bank and new output required')
        r=run(a.bank,a.output)
    print(json.dumps(dict(status=r['status'])));raise SystemExit(0 if r['status'] in ('complete','own_TRAIN_selection_locked') else 2)
