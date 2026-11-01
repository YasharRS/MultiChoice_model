"""One explicit numerical continuation of only evaluation-limited calibrations.

No neural simulation, model selection or successful fit is repeated. The original
failed attempt remains immutable; this separate ledger spends its retained CPU
budget. Only the maximum Powell evaluations changes from1000 to2000.
"""
from __future__ import annotations
import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[n]='1'
import argparse,copy,json,sys,time
from pathlib import Path
PROCESS_STARTED=time.monotonic()
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,sha
from behavioral.pilot.observation import make_native
from behavioral.research.pooled_protocol import read_rows
from behavioral.research.pooled_observation import make_target,fit_staged,score
from behavioral.research.staged_human_fit import split_context,native_context
from tools.fit_staged_pooled_human import inputs
from tools.summarize_pooled_human_fit import ratios
from tools.kaggle_parallel_vision import write_json


def require_evaluation_limit(case):
    a=case.get('calibration',{}).get('confidence_attempt',{})
    if (case.get('confidence')!='parametric' or case.get('status')!='confidence_fit_failed'
            or a.get('evaluations')!=1000 or a.get('status')!='nonconverged_or_regressed'
            or 'Maximum number of function evaluations' not in a.get('message','')
            or 'validation' in case):
        raise ValueError('Only original evaluation-limited, unscored confidence failures may continue')


def run(fits,output):
    tick=PROCESS_STARTED;fits=Path(fits).resolve();output=Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve the one explicit continuation; no implicit retry')
    old_path=fits/'outer_ledger.json';ledger=read(old_path);plan=read(ledger['plan_path'])
    if sha(ledger['plan_path'])!=ledger['plan_sha256']:raise ValueError('Original fitting plan changed')
    for name,digest in plan['code_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Original fitting implementation changed')
    for name in ('protocol','registration','bank','budget_source'):
        if sha(plan[name])!=plan[name+'_sha256']:raise ValueError('Original fitting inputs changed')
    protocol,bank,tasks=inputs(plan['protocol'],plan['registration'],plan['bank'])
    failures=[]
    for a in ledger['attempts']:
        if sha(a['result_path'])!=a['result_sha256']:raise ValueError('Original task result changed')
        for fold in read(a['result_path'])['outer_folds']:
            for case in fold['calibrations']:
                if case['status']=='converged':continue
                require_evaluation_limit(case)
                failures.append((a['task'],fold['grouping'],fold['fold'],case))
    if len(failures)!=4 or {f[0] for f in failures}!={'4class'}:
        raise ValueError('This explicit numerical continuation is restricted to the four recorded4class failures')
    task='4class';remaining=float(ledger['retained_after_run'][task])
    if remaining<40:raise ValueError('Retained local budget insufficient; no reset')
    claims=ROOT.parent/'work/pooled_fit_budget_claims';claims.mkdir(exist_ok=True,parents=True)
    claim=claims/(sha(old_path)+'.json')
    with claim.open('x',encoding='utf-8') as f:json.dump(dict(status='claimed',output=str(output),prior_ledger_sha256=sha(old_path)),f)
    output.mkdir(parents=True)
    result=dict(schema='staged_confidence_numerical_continuation_v1',status='running',
        prior_ledger_path=str(old_path),prior_ledger_sha256=sha(old_path),prior_plan_sha256=sha(ledger['plan_path']),
        code_sha256=sha(__file__),maximum_function_evaluations=2000,per_attempt_limit_seconds=6.,
        solver='unchanged bounded Powell; unchanged TRAIN moment start and objective',
        tasks_refitted=['4class'],successful_cases_refitted=0,new_native_paths=0,new_gpu_jobs=0,
        selection_changed=False,human_values_changed=False,cases=[],goal_complete=False)
    write_json(output/'recovery.json',result)
    sources=set(protocol['tasks'][task]['sources'])
    rows=[r for r in read_rows(protocol['dataset']['trials_path']) if r['task']==task and r['source_id'] in sources]
    from tools.cpu_fit_slots import reserve
    with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=30):
        for task,grouping,fold_id,old in failures:
            context=next(c for c in protocol['tasks'][task]['folds'][grouping] if c['validation_fold']==fold_id)
            train,held=split_context(rows,context,grouping);point=tasks[task]['points'][old['point']]
            nf=make_native(native_context(point,context,grouping,training=True),4)
            nv=make_native(native_context(point,context,grouping,training=False),4)
            case=copy.deepcopy(old)
            case['numerical_continuation']=dict(prior_status=old['status'],prior_ledger_sha256=sha(old_path),max_nfev=2000)
            detail=dict(task=task,grouping=grouping,fold=fold_id,point=old['point'],confidence='parametric')
            def progress(value):
                write_json(output/'progress.json',dict(detail,**value))
            try:
                deadline=min(tick+remaining-10,time.monotonic()+6.)
                fit=fit_staged(make_target(train,4,norms=context['norms']),nf,'parametric',
                    deadline=deadline,max_nfev=2000,progress=progress)
                case.update(status=fit['status'],calibration=fit)
                if fit['status']=='converged':
                    case['validation']=score(make_target(held,4,norms=context['norms']),nv,fit)
                    case['ratios']=ratios(case['validation'],context)
            except Exception as exc:case.update(status='failed',error=repr(exc))
            result['cases'].append(dict(detail,case=case))
            write_json(output/'recovery.json',result)
            print(json.dumps(dict(detail,status=case['status'])),flush=True)
    elapsed=time.monotonic()-tick
    result.update(status='complete' if all(c['case']['status']=='converged' for c in result['cases']) else 'incomplete',
        process_wall_seconds=elapsed,retained_after_run=dict(ledger['retained_after_run']))
    result['retained_after_run'][task]-=elapsed
    write_json(output/'recovery.json',result)
    write_json(claim,dict(status='spent',output=str(output),prior_ledger_sha256=sha(old_path),
        recovery_sha256=sha(output/'recovery.json'),retained_after_run=result['retained_after_run']))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--fits',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    a=p.parse_args();r=run(a.fits,a.output);print(json.dumps(dict(status=r['status'])))
    raise SystemExit(0 if r['status']=='complete' else 2)
