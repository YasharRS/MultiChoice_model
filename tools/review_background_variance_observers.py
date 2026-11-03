"""Independently recount ownTRAIN choices before checking any report calibration."""
import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[n]='1'
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha
from behavioral.research.pooled_protocol import read_rows,training_signature
from tools.background_variance_behavior_inputs import bind,bound,checked_inputs,ARMS,CONTEXTS
from tools.review_native_residual_observers import direct_probabilities,direct_scores
from tools.review_native_residual_rank1 import observed_counts
from tools.observer_replay_roundoff import check_reporting_calibration
from tools.kaggle_parallel_vision import write_json


def need(x,message):
    if not x:raise ValueError(message)


def choose(models):
    reference=models['reference'];objective=reference.get('v29_objective')
    need(reference['status']=='TRAIN_calibration_locked' and objective and np.isfinite(objective['total']),
         'Valid unchanged reference map required')
    arm,score='reference',float(objective['total'])
    for name in ARMS:
        item=models[name];value=item.get('adapter_penalized_J')
        if item.get('status')=='TRAIN_calibration_locked' and value is not None and np.isfinite(value) and value<score-1e-12:
            arm,score=name,float(value)
    return dict(selected_arm=arm,selection_score=score,reference_preferred_on_tie=True,
        scope='OwnTRAIN fold pipeline; not a single final identity, held score or R10')


def review(fits,output):
    fits,output=Path(fits).resolve(),Path(output).resolve();cpu,tick=time.process_time(),time.monotonic()
    if output.exists():raise FileExistsError('Retain every independent reporting review')
    ledger=read(fits/'outer_ledger.json');reg=bound(ledger['registration']);plan=bound(ledger['plan']);policy=bound(reg['policy'])
    for name,digest in reg['source_sha256'].items():
        need(sha(ROOT/name)==digest,'Registered observer/reviewer source changed: '+name)
    need(ledger['status']=='TRAIN_attempts_terminal' and ledger['registration']==plan['registration'],'Every fitter handle must be terminal before review')
    need(reg['candidate_ids']==list(ARMS) and policy['head_complexity_penalty']==0.,'No bridge adaptation/extra penalty in noise-only comparison')
    output.mkdir();choices=[];reuses=[];checked=[];invalid=[];selections=[]
    try:
        for attempt in ledger['attempts']:
            task=attempt['task'];k=int(task[0]);saved=bound(attempt['result'])
            need(attempt['returncode']==0 and saved['status']=='TRAIN_attempts_terminal'
                and len(saved['contexts'])==10 and {c['name'] for c in saved['contexts']}==CONTEXTS,'All five source and five subject contexts/task required')
            protocol,pilot,samples,reference,oldtask,points,bank=checked_inputs(policy,task,plan['candidate_bank']['path'])
            humans=[r for r in read_rows(protocol['dataset']['trials_path']) if r['task']==task]
            pilot_sources={samples[i]['source_id'] for i in pilot}
            for entry in saved['contexts']:
                name=entry['name'];grouping=entry['grouping']
                fold=next(f for f in protocol['tasks'][task]['folds'][grouping] if f['fold']==entry['fold'])
                key='source_id' if grouping=='source' else 'subject_id'
                full=[r for r in humans if r[key] in set(fold['train_ids'])]
                train=[r for r in full if r['source_id'] in pilot_sources]
                proof=dict(original_ownTRAIN_signature=fold['train_signature'],original_ownTRAIN_rows=len(full),
                    pilot_TRAIN_signature=training_signature(train),pilot_TRAIN_rows=len(train),
                    source_ids=sorted({r['source_id'] for r in train}),held_rows_used_for_fitting=False)
                old=next(c for c in oldtask['contexts'] if c['name']==name)
                need(training_signature(full)==fold['train_signature'] and proof==entry['TRAIN_proof']==old['TRAIN_proof'],'Original ownTRAIN rows/partitions changed')
                need(entry['reference_reused_exactly'] and entry['models']['reference']==old['models']['reference'],'Baseline refit or mismatched reporter reuse')
                need(set(entry['models'])=={'reference',*ARMS} and set(entry['variants'])==set(ARMS),'Unregistered reporting model')
                reuses.append(dict(task=task,context=name,reference=old['models']['reference']['TRAIN_result']))
                ids=[i for i in pilot if samples[i]['source_id'] in set(proof['source_ids'])]
                baseline=[r for r in reference['rows'] if r['index'] in set(ids)]
                rp,ref_lookup=direct_probabilities(baseline,ids,samples,k)
                counts=observed_counts(train,samples,k)
                rs,rf=direct_scores(counts,rp,samples,ids)
                for arm in ARMS:
                    point=points[arm];item=point['entry'];rows=[r for r in point['rows'] if r['index'] in set(ids)]
                    p,lookup=direct_probabilities(rows,ids,samples,k)
                    need(all(all(row[f]==ref_lookup[a][f] for f in ('index','repeat','source_id','label','noise_level','slot','native_seed')) for a,row in lookup.items()),'Candidate and reference physical streams differ')
                    score,fields=direct_scores(counts,p,samples,ids)
                    differences={n:float(fields[n]-rf[n]) for n in fields}
                    allowed=bool(item['readout_eligible'] and max(differences.values())<=1e-12)
                    variant=entry['variants'][arm]
                    need(variant['native_eligible']==item['readout_eligible'] and variant['valid_native_choice_metrics']==item['readout_eligible']
                        and variant['choice_gate_passed']==allowed and variant['head_complexity_penalty']==0.,'Native eligibility or choice guard changed')
                    for n,v in differences.items():np.testing.assert_allclose(v,variant['choice_guard_differences'][n],rtol=0,atol=1e-12)
                    for label,data in [('candidate',score),('reference',rs)]:
                        for n,v in data.items():np.testing.assert_allclose(v,variant['choice_scores'][label][n],rtol=0,atol=1e-12)
                    record=dict(task=task,context=name,arm=arm,native_eligible=item['readout_eligible'],choice_guard_passed=allowed,choice_guard_differences=differences,independent_choice_scores=dict(candidate=score,reference=rs))
                    choices.append(record);model=entry['models'][arm]
                    if not allowed:
                        need(model['status']==('choice_guard_failed' if item['readout_eligible'] else 'ineligible_native_controls') and model['v29_objective'] is None
                            and model['adapter_penalized_J'] is None and not model['calibration_performed'] and 'TRAIN_result' not in model,'Rejected choices received a reporting fit/score')
                        invalid.append(dict(task=task,context=name,arm=arm,status=model['status']));continue
                    fitted=bound(model['TRAIN_result'])
                    need(fitted['pilot_TRAIN_signature']==proof['pilot_TRAIN_signature'] and fitted['human_rows']==len(train)
                        and fitted['native_paths']==len(rows) and not fitted['held_evaluation_performed'],'Reporter support changed')
                    if fitted['status']!='TRAIN_calibration_locked':
                        need(model['v29_objective'] is None and model['adapter_penalized_J'] is None,'Invalid reporter received valid score')
                        invalid.append(dict(task=task,context=name,arm=arm,status=fitted['status']));continue
                    checks=[check_reporting_calibration(train,rows,k,fold,c) for c in fitted['calibrations'].values()]
                    need({c['kind'] for c in checks}=={'parametric','histogram'},'Reference/candidate report freedom differs')
                    replay=next(c for c in checks if c['kind']=='parametric')['replay'];objective=fitted['v29_objective']
                    need(model['v29_objective']==objective and objective['original_TRAIN_margins']==fold['human_human_margins'],'Original objective/margins changed')
                    need(replay['components'] is not None and objective['total'] is not None,'Missing behavioral support')
                    for n,v in replay['raw'].items():np.testing.assert_allclose(v,objective['raw'][n],rtol=0,atol=1e-9)
                    for n,v in replay['components'].items():np.testing.assert_allclose(v,objective[n],rtol=0,atol=1e-9)
                    np.testing.assert_allclose(model['adapter_penalized_J'],objective['total'],rtol=0,atol=1e-9)
                    checked.append(dict(task=task,context=name,arm=arm,TRAIN_result=model['TRAIN_result'],checks=checks))
                selections.append(dict(task=task,context=name,**choose(entry['models'])))
        need(len(choices)==40 and len(reuses)==20 and len(selections)==20,'Complete twenty-context/two-point review required')
        result=dict(schema='independent_native_variance_observers_TRAIN_v29',status='verified_available_invalid_preserved' if invalid else 'verified',
            observer_ledger=bind(fits/'outer_ledger.json'),registration=ledger['registration'],checked=checked,invalid=invalid,
            choice_recounts=choices,exact_reference_reuses=reuses,ownTRAIN_selection=selections,
            reference_reporting_TRAIN_review=policy['reference_TRAIN_review'],reviewer=bind(__file__),
            actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,new_fits=False,
            held_evaluation_performed=False,human_fit_accepted=False,Wang_added_value_established=False,goal_complete=False)
        write_json(output/'TRAIN_verification.json',result);return result
    except Exception as exc:
        write_json(output/'failure.json',dict(status='review_failed',error=type(exc).__name__+': '+str(exc),observer_ledger=bind(fits/'outer_ledger.json'),checked=checked,invalid=invalid,actual_process_seconds=time.process_time()-cpu,new_fits=False));raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--fits',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=review(a.fits,a.output);print(json.dumps(dict(status=r['status'],checked=len(r['checked']),invalid=len(r['invalid']))))
