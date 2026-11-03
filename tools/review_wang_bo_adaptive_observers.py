"""Rebuild owned TRAIN masks, prove reuse, replay only genuinely new reports."""
import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[n]='1'
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha
from behavioral.research.pooled_protocol import read_rows,training_signature
from tools.wang_bo_adaptive_observer_inputs import bind,bound,checked_inputs,owned_view,CONTEXTS
from tools.observer_replay_roundoff import check_reporting_calibration
from tools.kaggle_parallel_vision import write_json

def review(fits,output):
    fits,output=Path(fits).resolve(),Path(output).resolve();tick,cpu=time.monotonic(),time.process_time()
    if output.exists():raise FileExistsError('Keep every independent TRAIN review attempt')
    ledger=read(fits/'outer_ledger.json');reg=bound(ledger['registration']);plan=bound(ledger['plan']);policy=bound(reg['policy'])
    for n,d in reg['source_sha256'].items():
        if sha(ROOT/n)!=d:raise ValueError('Prospectively registered adaptive report/reviewer source changed')
    if ledger['schema']!='owned_adaptive_Wang_observer_ledger_v29' or ledger['registration']!=plan['registration']:raise ValueError('Exact adaptive observer plan required')
    previous=bound(policy['initial_observer_ledger']);previous_seal=bound(policy['initial_TRAIN_review'])
    if previous_seal['observer_ledger']!=policy['initial_observer_ledger'] or previous_seal['held_evaluation_performed']:raise ValueError('Original common-model seal differs')
    output.mkdir(parents=True);checked=[];invalid=[];reuses=[]
    try:
        for attempt in ledger['attempts']:
            task=attempt['task'];k=int(task[0]);saved=bound(attempt['result']);old=bound(next(a['result'] for a in previous['attempts'] if a['task']==task))
            if attempt['returncode']!=0 or saved['status']!='TRAIN_attempts_terminal' or {c['name'] for c in saved['contexts']}!=CONTEXTS or len(saved['contexts'])!=10:raise ValueError('All original context attempts must be terminal')
            protocol,ids,samples,initial,adaptive,bank=checked_inputs(reg,task,plan['candidate_bank']['path']);human=[r for r in read_rows(protocol['dataset']['trials_path']) if r['task']==task];sources={samples[i]['source_id'] for i in ids}
            for entry in saved['contexts']:
                oldctx=next(c for c in old['contexts'] if c['name']==entry['name']);grouping=entry['grouping'];fold=next(f for f in protocol['tasks'][task]['folds'][grouping] if f['fold']==entry['fold']);field='source_id' if grouping=='source' else 'subject_id'
                full=[r for r in human if r[field] in fold['train_ids']];train=[r for r in full if r['source_id'] in sources]
                proof=dict(original_ownTRAIN_signature=fold['train_signature'],original_ownTRAIN_rows=len(full),pilot_TRAIN_signature=training_signature(train),pilot_TRAIN_rows=len(train),source_ids=sorted({r['source_id'] for r in train}),held_rows_used_for_fitting=False)
                if training_signature(full)!=fold['train_signature'] or proof!=entry['TRAIN_proof'] or proof!=oldctx['TRAIN_proof'] or set(fold['train_ids'])&set(fold['validation_ids']):raise ValueError('Original/pilot ownTRAIN partition differs')
                view=owned_view(bank,task,entry['name'],proof);arm=view['logical_candidate_id'];info=adaptive[view['physical_group_id']]
                if (entry['owned_native_view']!=view or set(entry['models'])!=set(initial)|{arm}
                        or entry['reused_common_models']!=sorted(initial)):raise ValueError('A foreign adaptive point entered this context')
                for common in initial:
                    if entry['models'][common]!=oldctx['models'][common]:raise ValueError('A supposedly reused baseline was changed/refit')
                    reuses.append(dict(task=task,context=entry['name'],arm=common,prior_TRAIN_review=policy['initial_TRAIN_review']))
                m=entry['models'][arm];meta=dict(task=task,context=entry['name'],arm=arm,physical_group_id=view['physical_group_id'])
                if m.get('owned_native_view')!=view:raise ValueError('New model lacks exact logical owner')
                if not info['eligible']:
                    if m['status']!='ineligible_native_controls' or m['v29_objective'] is not None:raise ValueError('Invalid native controls received fit score')
                    invalid.append(dict(meta,status=m['status']));continue
                if m['native_endpoint']!=info['endpoint'] or m['candidate']!=info['candidate']:raise ValueError('New model endpoint/setting differs')
                fitted=bound(m['TRAIN_result']);values=[r for r in info['rows'] if r['source_id'] in set(proof['source_ids'])]
                if (fitted['pilot_TRAIN_signature']!=proof['pilot_TRAIN_signature'] or fitted['human_rows']!=len(train)
                        or fitted['native_paths']!=len(values) or fitted['held_evaluation_performed']):raise ValueError('Wrong adaptive calibration support')
                if fitted['status'] not in ('TRAIN_calibration_locked','invalid_missing_behavioral_support'):
                    if fitted.get('v29_objective') is not None:raise ValueError('Failed observer got GP score')
                    invalid.append(dict(meta,status=fitted['status']));continue
                checks=[check_reporting_calibration(train,values,k,fold,c) for c in fitted['calibrations'].values()]
                if {c['kind'] for c in checks}!={'parametric','histogram'}:raise ValueError('Report model freedom differs')
                rec=next(c for c in checks if c['kind']=='parametric')['replay'];o=fitted['v29_objective']
                for n,v in rec['raw'].items():
                    if v is None:
                        if o['raw'][n] is not None:raise ValueError('Invented missing mean')
                    else:np.testing.assert_allclose(v,o['raw'][n],rtol=0,atol=1e-9)
                if o['original_TRAIN_margins']!=fold['human_human_margins'] or m['v29_objective']!=o:raise ValueError('Original objective/margins changed')
                if rec['components'] is None:
                    if o['total'] is not None or fitted['status']!='invalid_missing_behavioral_support':raise ValueError('Missing group received valid GP score')
                else:
                    if fitted['status']!='TRAIN_calibration_locked':raise ValueError('Misreported convergence')
                    for n,v in rec['components'].items():np.testing.assert_allclose(v,o[n],rtol=0,atol=1e-9)
                checked.append(dict(meta,status=fitted['status'],TRAIN_result=m['TRAIN_result'],checks=checks))
        result=dict(schema='independent_owned_adaptive_Wang_observers_TRAIN_v29',status='verified_available_invalid_preserved' if invalid else 'verified',
            checked=checked,invalid=invalid,exact_common_reuses=reuses,common_model_seal=policy['initial_TRAIN_review'],observer_ledger=bind(fits/'outer_ledger.json'),registration=ledger['registration'],
            actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,new_fits=False,new_native_paths=0,held_evaluation_performed=False,human_fit_accepted=False,goal_complete=False)
        write_json(output/'TRAIN_verification.json',result);return result
    except Exception as exc:
        write_json(output/'failure.json',dict(status='review_failed',error=type(exc).__name__+': '+str(exc),checked=checked,invalid=invalid,observer_ledger=bind(fits/'outer_ledger.json'),actual_process_seconds=time.process_time()-cpu,new_fits=False));raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--fits',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=review(a.fits,a.output);print(json.dumps(dict(status=r['status'],checked=len(r['checked']),invalid=len(r['invalid']))))
