"""Independent TRAIN arithmetic/mean-time optimum replay for non-Wang reports."""
import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[n]='1'
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha
from behavioral.research.pooled_protocol import read_rows,training_signature
from tools.simple_race_observer_inputs import bind,bound,checked_inputs
from tools.counter_observer_review_v2 import check_counter_calibration as check_calibration
from tools.kaggle_parallel_vision import write_json

def review(fits,output):
    fits,output=Path(fits).resolve(),Path(output).resolve();tick,cpu=time.monotonic(),time.process_time()
    if output.exists():raise FileExistsError('Retain every independent review attempt')
    repair_path=ROOT/'research/SIMPLE_RACE_REVIEW_REPAIR_20261103_v29.json';repair=read(repair_path)
    for name,digest in repair['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Registered counter-only independent review repair changed')
    ledger=read(fits/'outer_ledger.json');reg=bound(ledger['registration']);plan=bound(ledger['plan'])
    if ledger['registration']!=repair['original_fitter_registration']:raise ValueError('Different producer registration')
    if ledger['schema']!='counter_ownTRAIN_reporting_ledger_v29' or ledger['full_native_Wang'] is not False or plan['registration']!=ledger['registration']:raise ValueError('Explicit counter model/report ledger required')
    for n,d in reg['source_sha256'].items():
        if sha(ROOT/n)!=d:raise ValueError('Prospective review/report source changed')
    output.mkdir(parents=True);checked=[];invalid=[]
    try:
        for attempt in ledger['attempts']:
            task=attempt['task'];k=int(task[0]);saved=bound(attempt['result'])
            if attempt['returncode']!=0 or saved['status']!='TRAIN_attempts_terminal' or len(saved['contexts'])!=10:raise ValueError('Counter fit attempt incomplete')
            protocol,ids,samples,arms=checked_inputs(reg,task);human=[r for r in read_rows(protocol['dataset']['trials_path']) if r['task']==task];sources={samples[i]['source_id'] for i in ids}
            seen=set()
            for entry in saved['contexts']:
                if entry['name'] in seen:raise ValueError('Repeated outer context')
                seen.add(entry['name']);grouping=entry['grouping'];fold=next(f for f in protocol['tasks'][task]['folds'][grouping] if f['fold']==entry['fold']);field='source_id' if grouping=='source' else 'subject_id'
                full=[r for r in human if r[field] in fold['train_ids']];train=[r for r in full if r['source_id'] in sources];proof=entry['TRAIN_proof']
                expected=dict(original_ownTRAIN_signature=fold['train_signature'],original_ownTRAIN_rows=len(full),pilot_TRAIN_signature=training_signature(train),pilot_TRAIN_rows=len(train),source_ids=sorted({r['source_id'] for r in train}),held_rows_used_for_fitting=False)
                if training_signature(full)!=fold['train_signature'] or proof!=expected or set(fold['train_ids'])&set(fold['validation_ids']) or set(entry['models'])!=set(arms):raise ValueError('Original/pilot ownTRAIN scope differs')
                for arm,m in entry['models'].items():
                    meta=dict(task=task,context=entry['name'],arm=arm)
                    if not arms[arm]['eligible']:
                        if m['status']!='invalid_counter_domain' or m['v29_objective'] is not None:raise ValueError('Invalid-domain counter got score')
                        invalid.append(dict(meta,status=m['status']));continue
                    if m['counter_endpoint']!=arms[arm]['endpoint'] or m['setting']!=arms[arm]['setting']:raise ValueError('Counter support/setting changed')
                    fitted=bound(m['TRAIN_result']);values=[r for r in arms[arm]['rows'] if r['source_id'] in set(proof['source_ids'])]
                    if fitted['pilot_TRAIN_signature']!=proof['pilot_TRAIN_signature'] or fitted['human_rows']!=len(train) or fitted['native_paths']!=len(values) or fitted['held_evaluation_performed']:raise ValueError('Wrong counter calibration rows')
                    if fitted['status'] not in ('TRAIN_calibration_locked','invalid_missing_behavioral_support'):
                        if fitted.get('v29_objective') is not None:raise ValueError('Failed observer got valid score')
                        invalid.append(dict(meta,status=fitted['status']));continue
                    checks=[check_calibration(train,values,k,fold,c) for c in fitted['calibrations'].values()]
                    if {c['kind'] for c in checks}!={'histogram','parametric'}:raise ValueError('Unequal report freedom')
                    rec=next(c for c in checks if c['kind']=='parametric')['replay'];o=fitted['v29_objective']
                    for n,v in rec['raw'].items():
                        if v is None:
                            if o['raw'][n] is not None:raise ValueError('Invented missing score')
                        else:np.testing.assert_allclose(v,o['raw'][n],rtol=0,atol=1e-9)
                    if o['original_TRAIN_margins']!=fold['human_human_margins'] or m['v29_objective']!=o:raise ValueError('Original margins/objective changed')
                    if rec['components'] is None:
                        if o['total'] is not None or fitted['status']!='invalid_missing_behavioral_support':raise ValueError('Missing group got valid objective')
                    else:
                        if fitted['status']!='TRAIN_calibration_locked':raise ValueError('Valid observer mislabeled')
                        for n,v in rec['components'].items():np.testing.assert_allclose(v,o[n],rtol=0,atol=1e-9)
                    checked.append(dict(meta,status=fitted['status'],TRAIN_result=m['TRAIN_result'],checks=checks))
            if seen!={f'{g}_{i}' for g in ('source','subject') for i in range(5)}:raise ValueError('All original ten contexts required')
        result=dict(schema='independent_counter_observer_TRAIN_verification_v29',status='verified_available_invalid_preserved' if invalid else 'verified',checked=checked,invalid=invalid,observer_ledger=bind(fits/'outer_ledger.json'),registration=ledger['registration'],review_repair=bind(repair_path),actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,new_fits=False,new_Wang_paths=0,held_evaluation_performed=False,Wang_added_value_established=False,human_fit_accepted=False,goal_complete=False)
        write_json(output/'TRAIN_verification.json',result);return result
    except Exception as exc:
        write_json(output/'failure.json',dict(status='review_failed',error=type(exc).__name__+': '+str(exc),checked=checked,invalid=invalid,observer_ledger=bind(fits/'outer_ledger.json'),actual_process_seconds=time.process_time()-cpu,new_fits=False));raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--fits',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=review(a.fits,a.output);print(json.dumps(dict(status=r['status'],checked=len(r['checked']),invalid=len(r['invalid']))))
