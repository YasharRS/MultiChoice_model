"""Independently recount each amplitude and replay matched ownTRAIN reporters."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[name]='1'
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read
from behavioral.research.pooled_protocol import read_rows,training_signature
from tools.native_step_behavior_inputs import bind,bound,checked_inputs,CONTEXTS
from tools.review_native_residual_observers import direct_probabilities,direct_scores
from tools.review_native_residual_rank1 import observed_counts
from tools.observer_replay_roundoff import check_reporting_calibration
from tools.fit_pooled_observation import read_native
from tools.kaggle_parallel_vision import write_json


def need(value,message):
    if not value:raise ValueError(message)


def choose_ownTRAIN(models):
    """Reference first for exact/numerical ties; invalid reporters never compete."""
    reference=models['reference'];objective=reference.get('v29_objective')
    need(reference['status']=='TRAIN_calibration_locked' and objective and np.isfinite(objective['total']),
         'A valid exact reference reporter is required')
    winner='reference';score=float(objective['total'])
    for arm in ('native-step-g025','native-step-g050'):
        model=models[arm];value=model.get('adapter_penalized_J')
        if (model.get('status')=='TRAIN_calibration_locked' and value is not None
                and np.isfinite(value) and value<score-1e-12):winner,score=arm,float(value)
    return dict(selected_arm=winner,selection_score=score,reference_preferred_on_tie=True,
        scope='ownTRAIN_only_not_a_held_result_or_single_final_identity')


def review(fits,output):
    fits,output=Path(fits).resolve(),Path(output).resolve();cpu,tick=time.process_time(),time.monotonic()
    if output.exists():raise FileExistsError('Retain every independent review attempt')
    ledger=read(fits/'outer_ledger.json');reg=bound(ledger['registration']);plan=bound(ledger['plan'])
    observer_policy=bound(reg['policy'])
    need(ledger['status']=='TRAIN_attempts_terminal' and plan['registration']==ledger['registration'],
         'Every fitter handle must be terminal before review')
    need(reg['gamma_values']==[.25,.5] and reg['adapter_penalty_eta']==1.,'Prospective amplitudes/penalty changed')
    output.mkdir();checked=[];invalid=[];reuses=[];choices=[];selections=[]
    try:
        for attempt in ledger['attempts']:
            task=attempt['task'];k=int(task[0]);saved=bound(attempt['result'])
            need(attempt['returncode']==0 and saved['status']=='TRAIN_attempts_terminal'
                and len(saved['contexts'])==5 and {c['name'] for c in saved['contexts']}==CONTEXTS,
                'Exactly five original source contexts/task required')
            protocol,pilot,samples,reference,oldtask,bank,CPU,capsule=checked_inputs(reg,task,plan['candidate_bank']['path'])
            human=[r for r in read_rows(protocol['dataset']['trials_path']) if r['task']==task]
            pilot_sources={samples[i]['source_id'] for i in pilot}
            for entry in saved['contexts']:
                name=entry['name'];fold=next(f for f in protocol['tasks'][task]['folds']['source'] if 'source_'+str(f['fold'])==name)
                full=[r for r in human if r['source_id'] in set(fold['train_ids'])]
                train=[r for r in full if r['source_id'] in pilot_sources]
                proof=dict(original_ownTRAIN_signature=fold['train_signature'],original_ownTRAIN_rows=len(full),
                    pilot_TRAIN_signature=training_signature(train),pilot_TRAIN_rows=len(train),
                    source_ids=sorted({r['source_id'] for r in train}),held_rows_used_for_fitting=False)
                old=next(c for c in oldtask['contexts'] if c['name']==name)
                need(training_signature(full)==fold['train_signature'] and proof==entry['TRAIN_proof']==old['TRAIN_proof'],
                    'Original ownTRAIN cohort/partition changed')
                need(entry['reference_reused_exactly'] and entry['models']['reference']==old['models']['reference'],
                    'Original reference model record was changed or refit')
                reuses.append(dict(task=task,context=name,reference_TRAIN_result=old['models']['reference']['TRAIN_result']))
                need(set(entry['models'])=={'reference','native-step-g025','native-step-g050'}
                    and set(entry['variants'])=={'native-step-g025','native-step-g050'},'Two and only two amplitudes required')
                indices=[i for i in pilot if samples[i]['source_id'] in set(proof['source_ids'])]
                baseline=[r for r in reference['rows'] if r['index'] in set(indices)]
                rp,ref_lookup=direct_probabilities(baseline,indices,samples,k)
                counts=observed_counts(train,samples,k)
                policies=[j['decision_readout'] for j in bank['jobs'] if j['task']==task]
                need(bool(policies) and all(p==policies[0] for p in policies),'Verified task readouts differ across shards')
                readout_policy=policies[0]
                row_fields=dict(threshold_hz=readout_policy['threshold_hz'],readout_gate_fraction=readout_policy['gate_fraction'],
                    readout_rule=readout_policy['rule'],readout_dwell_ms=readout_policy['dwell_ms'],readout_margin_hz=readout_policy['margin_hz'])
                for gamma,gamma_id in ((.25,'g025'),(.5,'g050')):
                    arm='native-step-'+gamma_id;meta=entry['variants'][arm];model=entry['models'][arm]
                    native=next(c for c in bank['candidates'] if c['task']==task and c['head_training_context']==name and c['step_gamma']==gamma)
                    need(native['image_indices']==indices,'OwnTRAIN image coverage differs')
                    rows=read_native(native['endpoint_path'])
                    need(all(all(row[n]==v for n,v in row_fields.items()) for row in rows+baseline),'Original task-specific readout changed')
                    prob,lookup=direct_probabilities(rows,indices,samples,k)
                    for key,row in lookup.items():
                        need(all(row[n]==ref_lookup[key][n] for n in ('slot','index','repeat','source_id','label','noise_level','native_seed')),
                             'Actual paired reference stream differs')
                    raw={};fields={}
                    for kind,p in (('candidate',prob),('reference',rp)):
                        raw[kind],fields[kind]=direct_scores(counts,p,samples,indices)
                        need(set(raw[kind])==set(meta['choice_scores'][kind]),'Choice summary fields changed')
                        for n,value in raw[kind].items():np.testing.assert_allclose(value,meta['choice_scores'][kind][n],rtol=0,atol=1e-12)
                    differences={n:fields['candidate'][n]-fields['reference'][n] for n in fields['candidate']}
                    allowed=bool(native['readout_eligible'] and max(differences.values())<=1e-12)
                    need(meta['native_eligible']==meta['valid_native_choice_metrics']==native['readout_eligible']
                        and meta['choice_gate_passed']==allowed and meta['gamma']==gamma and meta['gamma_id']==gamma_id,
                        'Choice gate, original native eligibility or amplitude changed')
                    for n,value in differences.items():np.testing.assert_allclose(value,meta['choice_guard_differences'][n],rtol=0,atol=1e-12)
                    case=capsule['contexts'][name+'__native_step_'+gamma_id]
                    head=Path(capsule['_local_manifest_path']).parent/case['head_path'];prior=CPU['features']['prior']
                    need(bind(head)['sha256']==case['mapping_sha256'] and bind(prior['path'])==prior,'Actual head/reference changed')
                    w,w0=np.load(head,allow_pickle=False),np.load(prior['path'],allow_pickle=False)
                    penalty=float(np.sum((w-w0)**2)/np.sum(w0**2))
                    np.testing.assert_allclose(penalty,meta['head_complexity_penalty'],rtol=0,atol=1e-12)
                    need(meta['source_head']==dict(mapping_sha256=case['mapping_sha256'],head_training_context=name,step_gamma=gamma),
                        'Different source or amplitude head entered the reporting model')
                    need(model['candidate']==native['candidate'] and model['native_endpoint']==bind(native['endpoint_path']),'Wrong native model/endpoint')
                    item=dict(task=task,context=name,arm=arm,gamma=gamma,choice_gate_passed=allowed,
                        native_eligible=native['readout_eligible'],raw=raw,head_penalty=penalty)
                    choices.append(item)
                    if not allowed:
                        expected='ineligible_native_controls' if not native['readout_eligible'] else 'choice_guard_failed'
                        need(model['status']==expected and not model['calibration_performed'] and model['v29_objective'] is None
                            and model['adapter_penalized_J'] is None and 'TRAIN_result' not in model,'Rejected choices acquired a reporter or score')
                        invalid.append(dict(item,status=expected));continue
                    fitted=bound(model['TRAIN_result'])
                    need(fitted['pilot_TRAIN_signature']==proof['pilot_TRAIN_signature'] and fitted['human_rows']==len(train)
                        and fitted['native_paths']==len(rows) and not fitted['held_evaluation_performed'],'Report fitting support changed')
                    if fitted['status']!='TRAIN_calibration_locked':
                        need(model['v29_objective'] is None and model['adapter_penalized_J'] is None,'Invalid reporting fit received a valid score')
                        invalid.append(dict(item,status=fitted['status']));continue
                    replay_checks=[check_reporting_calibration(train,rows,k,fold,c) for c in fitted['calibrations'].values()]
                    need({c['kind'] for c in replay_checks}=={'parametric','histogram'},'Reference/candidate report freedom differs')
                    replay=next(c for c in replay_checks if c['kind']=='parametric')['replay'];objective=fitted['v29_objective']
                    need(model['v29_objective']==objective and objective['original_TRAIN_margins']==fold['human_human_margins'],
                        'Original fixed endpoint objective or human-human margins changed')
                    need(replay['components'] is not None and objective['total'] is not None,'A valid reporter has missing behavioral support')
                    for n,value in replay['raw'].items():np.testing.assert_allclose(value,objective['raw'][n],rtol=0,atol=1e-9)
                    for n,value in replay['components'].items():np.testing.assert_allclose(value,objective[n],rtol=0,atol=1e-9)
                    np.testing.assert_allclose(model['adapter_penalized_J'],objective['total']+penalty,rtol=0,atol=1e-9)
                    checked.append(dict(item,status=fitted['status'],TRAIN_result=model['TRAIN_result'],checks=replay_checks))
                selections.append(dict(task=task,context=name,**choose_ownTRAIN(entry['models'])))
        need(len(choices)==20 and len(reuses)==10 and len(selections)==10,'Complete ten-context/twenty-amplitude review required')
        result=dict(schema='independent_native_step_observers_TRAIN_v29',status='verified_available_invalid_preserved' if invalid else 'verified',
            observer_ledger=bind(fits/'outer_ledger.json'),registration=ledger['registration'],checked=checked,invalid=invalid,
            choice_recounts=choices,exact_reference_reuses=reuses,ownTRAIN_selection=selections,
            reference_reporting_TRAIN_review=observer_policy['reference_reporting_TRAIN_review'],reviewer=bind(__file__),
            actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,new_fits=False,
            held_evaluation_performed=False,human_fit_accepted=False,goal_complete=False)
        write_json(output/'TRAIN_verification.json',result);return result
    except Exception as exc:
        write_json(output/'failure.json',dict(status='review_failed',error=type(exc).__name__+': '+str(exc),
            observer_ledger=bind(fits/'outer_ledger.json'),checked=checked,invalid=invalid,
            actual_process_seconds=time.process_time()-cpu,new_fits=False));raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--fits',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    r=review(a.fits,a.output);print(json.dumps(dict(status=r['status'],checked=len(r['checked']),invalid=len(r['invalid']),actual_process_seconds=r['actual_process_seconds'])))
