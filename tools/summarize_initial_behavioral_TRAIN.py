"""Compare independently sealed initial TRAIN components, never select on held.

Per-point source-context summaries require all five valid complete cells. The
overlapping TRAIN sets are not independent observations or held performance.
This diagnostic does not promote an incumbent or feed a new search history.
"""
import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[n]='1'
from pathlib import Path
from datetime import datetime,timezone
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha
from tools.kaggle_parallel_vision import write_json
from tools.simple_race_observer_inputs import bind,bound

BASE=ROOT.parent/'work/pooled_human_fit_20261103_v29'

def summarize(output):
    tick,cpu=time.monotonic(),time.process_time();output=Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every behavioral diagnostic')
    sources=[('full_Wang',BASE/'Wang_BO_initial_observers_01',BASE/'Wang_BO_initial_observers_TRAIN_review_01/TRAIN_verification.json'),
        ('independent_counter',BASE/'simple_temporal_race_observers_01',BASE/'simple_temporal_race_observers_TRAIN_review_02/TRAIN_verification.json')]
    rows=[];bindings=[]
    for family,folder,path in sources:
        seal=read(path);ledger=read(folder/'outer_ledger.json')
        if (seal['observer_ledger']!=bind(folder/'outer_ledger.json') or seal['status'] not in ('verified','verified_available_invalid_preserved')
                or seal['held_evaluation_performed'] or ledger['held_evaluation_performed']):raise ValueError('Independent ownTRAIN seals required')
        bindings.append(dict(family=family,ledger=bind(folder/'outer_ledger.json'),TRAIN_review=bind(path)))
        for a in ledger['attempts']:
            task=a['task'];k=int(task[0]);saved=bound(a['result'])
            for ctx in saved['contexts']:
                for arm,m in ctx['models'].items():
                    row=dict(family=family,task=task,context=ctx['name'],grouping=ctx['grouping'],model=arm,status=m['status'],J=None,raw=None,max_response_bias=None)
                    if m['status']=='TRAIN_calibration_locked':
                        if not any(v['task']==task and v['context']==ctx['name'] and v['arm']==arm and v['TRAIN_result']==m['TRAIN_result'] for v in seal['checked']):raise ValueError('Unsealed diagnostic model')
                        fit=bound(m['TRAIN_result']);c=fit['calibrations']['parametric'];o=fit['v29_objective'];p=np.array(c['training']['native_response_matrix']);h=np.array(c['training']['human_response_matrix'])
                        if o['status']!='valid_complete_means' or o['total'] is None:raise ValueError('Incomplete mean labeled valid')
                        bias=float(np.max(abs(p[:,:k].mean(0)-h[:,:k].mean(0))))
                        row.update(J=o['total'],raw=o['raw'],components={n:o[n] for n in ('choice_component','time_component','confidence_component')},max_response_bias=bias,tie_fraction=float(p[:,k].mean()),timeout_fraction=float(p[:,k+1].mean()),TRAIN_result=m['TRAIN_result'])
                    rows.append(row)
    summaries=[]
    for family,task,model in sorted({(r['family'],r['task'],r['model']) for r in rows}):
        group=[r for r in rows if (r['family'],r['task'],r['model'],r['grouping'])==(family,task,model,'source')];valid=[r for r in group if r['J'] is not None]
        result=dict(family=family,task=task,model=model,source_contexts=len(group),valid_complete_contexts=len(valid),status='complete_ownTRAIN_diagnostic' if len(valid)==5 else 'incomplete_no_average',mean_J=None,mean_raw=None)
        if len(valid)==5:
            result.update(mean_J=float(np.mean([r['J'] for r in valid])),mean_raw={n:float(np.mean([r['raw'][n] for r in valid])) for n in valid[0]['raw']},mean_components={n:float(np.mean([r['components'][n] for r in valid])) for n in valid[0]['components']},mean_max_response_bias=float(np.mean([r['max_response_bias'] for r in valid])),mean_tie_fraction=float(np.mean([r['tie_fraction'] for r in valid])),mean_timeout_fraction=float(np.mean([r['timeout_fraction'] for r in valid])))
        summaries.append(result)
    result=dict(schema='independently_sealed_initial_behavioral_TRAIN_diagnostic_v29',recorded_at=datetime.now(timezone.utc).isoformat(),source_sha256=sha(__file__),inputs=bindings,rows=rows,source_context_summaries=summaries,
        interpretation='Overlapping ownTRAIN diagnostic only. No global model selection, confidence interval, held validation, acceptance, recurrence necessity or incumbent replacement. Counter needs fair further tuning and locked held comparison.',
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,new_fits=0,new_native_paths=0,held_rows_read=False,feeds_GP_history=False,human_fit_accepted=False,Wang_added_value_established=False,goal_complete=False)
    write_json(output,result);return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    from tools.cpu_fit_slots import reserve
    with reserve(BASE.parent/'cpu_fit_slots',timeout=60):r=summarize(a.output)
    print(json.dumps(dict(status='TRAIN_only_diagnostic_saved',models=len(r['source_context_summaries']),held_rows_read=False)))
