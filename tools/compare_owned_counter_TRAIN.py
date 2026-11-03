"""Actual ownTRAIN control versus matching reference; no held/global selection."""
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha
from tools.simple_race_observer_inputs import bind,bound
from tools.kaggle_parallel_vision import write_json
from behavioral.research.wang_bo_search import CONSTRAINTS
BASE=ROOT.parent/'work/pooled_human_fit_20261103_v29'

def choice_metrics(training,k):
    p=np.array(training['native_response_matrix']);h=np.array(training['human_response_matrix'])
    return dict(choice_jsd=training['choice_jsd'],accuracy_mae=training['accuracy_mae'],max_response_bias=float(np.max(abs(p[:,:k].mean(0)-h[:,:k].mean(0)))),tie_fraction=float(p[:,k].mean()),timeout_fraction=float(p[:,k+1].mean()))

def compare(fits,TRAIN_review,output):
    fits,TRAIN_review,output=map(lambda p:Path(p).resolve(),(fits,TRAIN_review,output));tick,cpu=time.monotonic(),time.process_time()
    if output.exists():raise FileExistsError('Preserve every comparison attempt')
    ledger=read(fits/'outer_ledger.json');seal=read(TRAIN_review);refpath=BASE/'Wang_BO_reference_observers_01/outer_ledger.json';refs=read(refpath);refsealpath=BASE/'Wang_BO_reference_observers_TRAIN_review_01/TRAIN_verification.json';refseal=read(refsealpath)
    if (seal['observer_ledger']!=bind(fits/'outer_ledger.json') or seal['status'] not in ('verified','verified_available_invalid_preserved')
            or seal['held_evaluation_performed'] or refseal['observer_ledger']!=bind(refpath) or refseal['held_evaluation_performed']):raise ValueError('Independently sealed matching TRAIN reports required')
    records=[]
    for a in ledger['attempts']:
        task=a['task'];k=int(task[0]);saved=bound(a['result']);ref=bound(next(v['result'] for v in refs['attempts'] if v['task']==task))
        for ctx in saved['contexts']:
            new=[n for n in ctx['models'] if n.startswith('race-v29-')]
            if len(new)!=1:raise ValueError('Exactly one owned point required, no diagnostic best-point picking')
            name=new[0];m=ctx['models'][name];rc=next(c for c in ref['contexts'] if c['name']==ctx['name']);baseline=bound(rc['models']['reference']['TRAIN_result'])
            if ctx['TRAIN_proof']!=rc['TRAIN_proof']:raise ValueError('Reference/counter TRAIN scope differs')
            row=dict(task=task,context=ctx['name'],model=name,status=m['status'],feasible=False,report=m.get('TRAIN_result'))
            if m['status']=='TRAIN_calibration_locked':
                if not any(c['task']==task and c['context']==ctx['name'] and c['arm']==name and c['TRAIN_result']==m['TRAIN_result'] for c in seal['checked']):raise ValueError('Unverified new control score')
                fit=bound(m['TRAIN_result']);ta=fit['calibrations']['parametric']['training'];tb=baseline['calibrations']['parametric']['training'];np.testing.assert_allclose(ta['human_response_matrix'],tb['human_response_matrix'],rtol=0,atol=1e-12)
                ma,mb=choice_metrics(ta,k),choice_metrics(tb,k);dif={n:ma[n]-mb[n] for n in CONSTRAINTS}
                row.update(setting=m['setting'],new_J=fit['v29_objective']['total'],reference_J=baseline['v29_objective']['total'],raw=fit['v29_objective']['raw'],reference_raw=baseline['v29_objective']['raw'],choice_guard_differences=dif,feasible=max(dif.values())<=1e-12)
            records.append(row)
    result=dict(schema='owned_counter_actual_TRAIN_comparison_v29',source_sha256=sha(__file__),TRAIN_review=bind(TRAIN_review),reference_observers=bind(refpath),reference_TRAIN_review=bind(refsealpath),records=records,feasible_contexts=sum(r['feasible'] for r in records),
        interpretation='OwnTRAIN-only, context-specific parameters, not one finalidentity. No held scores/modelselection or recurrence necessity/acceptance claim. Original endpoint and relative choice guards remain separate from joint loss.',
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,new_fits=0,held_outcomes_used=False,human_fit_accepted=False,Wang_added_value_established=False,goal_complete=False)
    write_json(output,result);return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--fits',type=Path,required=True);p.add_argument('--TRAIN-review',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=compare(a.fits,a.TRAIN_review,a.output);print(json.dumps(dict(feasible_contexts=r['feasible_contexts'],records=len(r['records']),held_outcomes_used=False)))
