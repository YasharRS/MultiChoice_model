"""Replay TRAIN observer arithmetic and own-fold GP proposals, never held scores.

The existing independent mean/histogram replayer is used with TRAIN as both
arguments intentionally: no validation observation enters this review.
"""
from __future__ import annotations
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
import argparse,json,sys
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,sha
from behavioral.research.pooled_protocol import read_rows,training_signature
from behavioral.research.shared_variability_proposals import task_settings
from tools.fit_shared_variability_screen import checked_inputs
from tools.summarize_staged_pooled_fit import replay_case
from tools.kaggle_parallel_vision import write_json


def review(fits,output):
    fits,output=Path(fits).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every independent TRAIN review')
    ledger=read(fits/'outer_ledger.json');plan=read(ledger['plan_path'])
    if ledger['status']!='complete' or sha(ledger['plan_path'])!=ledger['plan_sha256']:
        raise ValueError('Completed bound initial TRAIN fit required')
    for name,digest in plan['code_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Bound fitting interpretation changed: '+name)
    for name in ('protocol','bank','reference','budget_source'):
        if sha(plan[name])!=plan[name+'_sha256']:raise ValueError('Bound input changed: '+name)
    protocol,bank,native=checked_inputs(plan['protocol'],plan['bank'],plan['reference'])
    people=read_rows(protocol['dataset']['trials_path']);tasks={};proof=[];maxerr=0.
    for task in ('3class','4class'):
        attempt=next(a for a in ledger['attempts'] if a['task']==task)
        if (attempt['returncode']!=0 or sha(attempt['result_path'])!=attempt['result_sha256']
                or sha(fits/(task+'.log'))!=attempt['log_sha256']):raise ValueError('Actual fit result/log changed')
        result=read(attempt['result_path']);human=[r for r in people if r['task']==task];k=int(task[0]);loaded={};failures=[]
        def load_cases(context):
            nonlocal maxerr
            key=context['grouping'],context['fold']
            if key in loaded:return loaded[key]
            fold=next(f for f in protocol['tasks'][task]['folds'][key[0]] if int(f['fold'])==key[1])
            field='source_id' if key[0]=='source' else 'subject_id'
            train=[r for r in human if r[field] in set(fold['train_ids'])]
            if training_signature(train)!=fold['train_signature']:raise ValueError('Original TRAIN observations changed')
            sources={r['source_id'] for r in train};cases={}
            for name,item in context['cases'].items():
                path=Path(item['path']).resolve()
                if not path.is_relative_to(fits/task) or sha(path)!=item['sha256']:raise ValueError('Own-TRAIN case path/hash changed')
                case=read(path)
                if case['train_signature']!=fold['train_signature']:raise ValueError('Another fold supplied a calibration')
                rows=[r for r in native[task][name]['rows'] if r['source_id'] in sources]
                for confidence,calibration in case['calibrations'].items():
                    if calibration['status']!='converged':
                        failures.append(dict(context=str(key),candidate=name,confidence=confidence,status=calibration['status']));continue
                    record=dict(calibration=calibration,confidence=confidence,validation=calibration['training'])
                    check=replay_case(train,train,rows,rows,record,k)
                    maxerr=max(maxerr,check['max_absolute_mean_error'])
                    proof.append(dict(task=task,grouping=key[0],fold=key[1],candidate=name,confidence=confidence,scope='TRAIN_only',**check))
                if case['status']!='converged' and not any(f['context']==str(key) and f['candidate']==name for f in failures):
                    failures.append(dict(context=str(key),candidate=name,status=case['status'],error=case.get('error')))
                cases[name]=case
            loaded[key]=cases;return cases
        base=next(r['setting'] for r in native[task]['unchanged']['rows'])
        proposals=task_settings(result,protocol['tasks'][task]['folds'],base,load_cases)
        selected=Counter(c['initial_selection'].get('selected') or 'no_valid_candidate' for c in result['contexts'])
        tasks[task]=dict(status='verified_TRAIN_only',human_rows=len(human),subjects=len({r['subject_id'] for r in human}),
            contexts=10,converged_calibrations=sum(p['task']==task for p in proof),invalid_calibrations=failures,
            initial_training_selection_counts=dict(selected),own_TRAIN_proposals=proposals,
            held_outcomes_evaluated=False,independent_final_test=False,human_fit_accepted=False)
    summary=dict(schema='shared_variability_TRAIN_review_v1',status='verified',
        binding=dict(fit_ledger_path=str(fits/'outer_ledger.json'),fit_ledger_sha256=sha(fits/'outer_ledger.json'),
            plan_path=ledger['plan_path'],plan_sha256=ledger['plan_sha256']),
        tasks=tasks,independent_arithmetic_review=dict(status='verified',calibrations_replayed=len(proof),maximum_absolute_mean_error=maxerr,proof=proof),
        retained_local_fit_seconds=ledger['retained_local_fit_seconds'],
        code_sha256={n:sha(ROOT/n) for n in ('tools/review_shared_variability_train.py','behavioral/research/shared_variability_proposals.py')},
        native_forward_scores_from_surrogate=False,held_outcomes_evaluated=False,human_fit_accepted=False,goal_complete=False)
    output.mkdir(parents=True);write_json(output/'comparison.json',summary);return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--fits',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=review(a.fits,a.output)
    print(json.dumps(dict(status=r['status'],replayed=r['independent_arithmetic_review']['calibrations_replayed'],
        tasks={t:dict(converged=d['converged_calibrations'],failed=len(d['invalid_calibrations']),unique_new_settings=len(d['own_TRAIN_proposals']['settings']),selections=d['initial_training_selection_counts']) for t,d in r['tasks'].items()})))
