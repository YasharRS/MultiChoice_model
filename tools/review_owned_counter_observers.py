"""Independent ownTRAIN replay, preserving initial counter fits byte-exactly."""
import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[n]='1'
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha
from behavioral.research.pooled_protocol import read_rows,training_signature
from tools.owned_counter_observer_inputs import bind,bound,checked_inputs,owned
from tools.observer_replay_roundoff import check_reporting_calibration
from tools.kaggle_parallel_vision import write_json

def review(fits,output):
    fits,output=Path(fits).resolve(),Path(output).resolve();tick,cpu=time.monotonic(),time.process_time()
    if output.exists():raise FileExistsError('Keep every independent owned counter review')
    ledger=read(fits/'outer_ledger.json');reg=bound(ledger['registration']);plan=bound(ledger['plan']);oldledger=bound(reg['initial_observer_ledger'])
    if ledger['schema']!='owned_counter_reporting_ledger_v29' or plan['registration']!=ledger['registration'] or {a['task'] for a in ledger['attempts']}!={'3class','4class'} or len(ledger['attempts'])!=2:raise ValueError('Both registered task attempts required')
    for n,d in reg['source_sha256'].items():
        if sha(ROOT/n)!=d:raise ValueError('Prospectively registered counter reviewer source changed')
    output.mkdir(parents=True);checked=[];invalid=[];reuses=[]
    try:
        for a in ledger['attempts']:
            task=a['task'];k=int(task[0]);saved=bound(a['result']);old=bound(next(v['result'] for v in oldledger['attempts'] if v['task']==task))
            if a['returncode']!=0 or saved['status']!='TRAIN_attempts_terminal' or len(saved['contexts'])!=10 or {c['name'] for c in saved['contexts']}!={f'{g}_{i}' for g in ('source','subject') for i in range(5)}:raise ValueError('Incomplete original10contexts')
            protocol,ids,samples,initial,physical=checked_inputs(reg,task);human=[r for r in read_rows(protocol['dataset']['trials_path']) if r['task']==task];sources={samples[i]['source_id'] for i in ids}
            for ctx in saved['contexts']:
                fold=next(f for f in protocol['tasks'][task]['folds'][ctx['grouping']] if f['fold']==ctx['fold']);field='source_id' if ctx['grouping']=='source' else 'subject_id';full=[r for r in human if r[field] in fold['train_ids']];train=[r for r in full if r['source_id'] in sources];oldctx=next(c for c in old['contexts'] if c['name']==ctx['name'])
                proof=dict(original_ownTRAIN_signature=fold['train_signature'],original_ownTRAIN_rows=len(full),pilot_TRAIN_signature=training_signature(train),pilot_TRAIN_rows=len(train),source_ids=sorted({r['source_id'] for r in train}),held_rows_used_for_fitting=False)
                if training_signature(full)!=fold['train_signature'] or proof!=ctx['TRAIN_proof'] or proof!=oldctx['TRAIN_proof'] or set(fold['train_ids'])&set(fold['validation_ids']):raise ValueError('Original/pilot TRAIN rows differ')
                arm,item=owned(physical,task,ctx['name'],proof);g=item['group']
                if set(ctx['models'])!=set(initial)|{arm} or ctx['reused_initial_models']!=sorted(initial) or ctx['owned_counter_group']!=g:raise ValueError('Foreign or missing logical control point')
                for common in initial:
                    if ctx['models'][common]!=oldctx['models'][common]:raise ValueError('Reused counter map changed/refitted')
                    reuses.append(dict(task=task,context=ctx['name'],arm=common,prior_TRAIN_review=reg['initial_observer_TRAIN_review']))
                model=ctx['models'][arm];fit=bound(model['TRAIN_result']);values=[r for r in item['rows'] if r['source_id'] in set(proof['source_ids'])];meta=dict(task=task,context=ctx['name'],arm=arm,physical_group=g['id'])
                if model['counter_endpoint']!=g['endpoint'] or model['setting']!=g['setting'] or model['owned_counter_group']!=g:raise ValueError('Counter physical setting differs')
                if fit['pilot_TRAIN_signature']!=proof['pilot_TRAIN_signature'] or fit['human_rows']!=len(train) or fit['native_paths']!=len(values) or fit['held_evaluation_performed']:raise ValueError('Counter report support differs')
                if fit['status'] not in ('TRAIN_calibration_locked','invalid_missing_behavioral_support'):
                    if fit.get('v29_objective') is not None:raise ValueError('Nonconverged control report got valid score')
                    invalid.append(dict(meta,status=fit['status']));continue
                checks=[check_reporting_calibration(train,values,k,fold,c) for c in fit['calibrations'].values()]
                if {c['kind'] for c in checks}!={'parametric','histogram'}:raise ValueError('Unequal reporter freedom')
                rec=next(c for c in checks if c['kind']=='parametric')['replay'];o=fit['v29_objective']
                if o['original_TRAIN_margins']!=fold['human_human_margins'] or model['v29_objective']!=o:raise ValueError('Original margins/objective changed')
                for n,v in rec['raw'].items():
                    if v is None:
                        if o['raw'][n] is not None:raise ValueError('Invented endpoint mean')
                    else:np.testing.assert_allclose(o['raw'][n],v,rtol=0,atol=1e-9)
                if rec['components'] is None:
                    if o['total'] is not None or fit['status']!='invalid_missing_behavioral_support':raise ValueError('Missing group got valid objective')
                else:
                    if fit['status']!='TRAIN_calibration_locked':raise ValueError('Convergence mislabeled')
                    for n,v in rec['components'].items():np.testing.assert_allclose(o[n],v,rtol=0,atol=1e-9)
                checked.append(dict(meta,status=fit['status'],TRAIN_result=model['TRAIN_result'],checks=checks))
        result=dict(schema='independent_owned_counter_reporting_TRAIN_v29',status='verified_available_invalid_preserved' if invalid else 'verified',checked=checked,invalid=invalid,exact_initial_reuses=reuses,observer_ledger=bind(fits/'outer_ledger.json'),registration=ledger['registration'],actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,new_fits=False,new_Wang_paths=0,held_evaluation_performed=False,Wang_added_value_established=False,human_fit_accepted=False,goal_complete=False)
        write_json(output/'TRAIN_verification.json',result);return result
    except Exception as exc:
        write_json(output/'failure.json',dict(status='review_failed',error=type(exc).__name__+': '+str(exc),checked=checked,invalid=invalid,observer_ledger=bind(fits/'outer_ledger.json'),actual_process_seconds=time.process_time()-cpu,new_fits=False));raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--fits',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=review(a.fits,a.output);print(json.dumps(dict(status=r['status'],checked=len(r['checked']),invalid=len(r['invalid']))))
