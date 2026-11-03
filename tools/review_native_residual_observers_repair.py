"""Independently recount native choices and replay the new TRAIN reporters."""
import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[n]='1'
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.spatial.distance import jensenshannon
from behavioral.pilot.common import read
from behavioral.research.pooled_protocol import read_rows,training_signature
from tools.native_residual_behavior_inputs import bind,bound,checked_inputs,CONTEXTS
from tools.review_native_residual_rank1 import observed_counts
from tools.observer_replay_roundoff import check_reporting_calibration
from tools.fit_pooled_observation import read_native
from tools.kaggle_parallel_vision import write_json


def need(value,message):
    if not value:raise ValueError(message)


def direct_probabilities(rows,indices,samples,k):
    counts=np.zeros((len(samples),k+2),int);seen={};physical=set()
    for row in rows:
        i,r=row['index'],row['repeat'];key=i,r
        need(i in indices and r in (0,1,2) and key not in seen,'Unexpected/duplicate actual R3 choice')
        need(all(row[n]==samples[i][n] for n in ('source_id','label','noise_level')) and row['split']=='test_noisy','Native stimulus alignment changed')
        choice,tie,timeout=row['choice'],row['tie'],row['timeout']
        need(type(choice) is int and -1<=choice<k and type(tie) is bool and type(timeout) is bool
             and int(choice>=0)+int(tie)+int(timeout)==1,'Native responses not disjoint')
        path=row['physical_native_path'];identity=tuple(path[n] for n in ('ref','version','batch','slot','seed'))
        need(identity not in physical and path['version']==1 and path['seed']==row['native_seed']==2026110201
            and path['slot']==row['slot'] and path['batch']==row['batch'],'Physical R3 path differs')
        physical.add(identity);seen[key]=row;counts[i,choice if choice>=0 else k if tie else k+1]+=1
    need(set(seen)=={(i,r) for i in indices for r in (0,1,2)},'Incomplete R3 coverage')
    need(all(len({seen[i,r]['slot'] for r in (0,1,2)})==3 for i in indices),'Repetitions share a physical stream')
    return counts/3.,seen


def direct_scores(counts,p,samples,indices):
    k=counts.shape[1];mass=counts.sum(axis=1)
    groups=sorted({(float(samples[i]['noise_level']),int(samples[i]['label'])) for i in indices})
    h,m=[],[]
    for noise,label in groups:
        use=[i for i in indices if samples[i]['noise_level']==noise and samples[i]['label']==label]
        need(sum(mass[use])>0,'Missing observed class/noise support')
        h.append(np.r_[counts[use].sum(axis=0)/mass[use].sum(),0.,0.])
        m.append(np.average(p[use],weights=mass[use],axis=0))
    h,m=np.asarray(h),np.asarray(m);labels=np.asarray([g[1] for g in groups]);ix=np.arange(len(labels))
    score=dict(choice_jsd=float(np.mean([jensenshannon(a,b,base=2)**2 for a,b in zip(h,m)])),
        accuracy_mae=float(np.mean(abs(h[ix,labels]-m[ix,labels]))),groups=[list(g) for g in groups],
        human_matrix=h.tolist(),model_matrix=m.tolist(),
        unique_fraction=float(sum(p[i,:k].sum()*mass[i] for i in indices)/sum(mass[indices])),
        tie_fraction=float(sum(p[i,k]*mass[i] for i in indices)/sum(mass[indices])),
        timeout_fraction=float(sum(p[i,k+1]*mass[i] for i in indices)/sum(mass[indices])),
        human_balanced_accuracy=float(np.mean(h[ix,labels])),native_expected_balanced_accuracy=float(np.mean(m[ix,labels])))
    fields=dict(choice_jsd=score['choice_jsd'],accuracy_mae=score['accuracy_mae'],
        max_response_bias=float(np.max(abs(np.mean(m[:,:k],axis=0)-np.mean(h[:,:k],axis=0)))),
        tie_fraction=float(np.mean(m[:,k])),timeout_fraction=float(np.mean(m[:,k+1])))
    return score,fields


def review(fits,output):
    repair_path=ROOT/'research/NATIVE_RESIDUAL_RANK1_REVIEW_REPAIR_20261103_v29.json'
    repair=read(repair_path)
    need(bind(__file__)==repair['corrected_reviewer'] and bind(ROOT/'tools/review_native_residual_observers.py')==repair['failed_reviewer'],'Registered independent review repair source changed')
    need(bind(Path(fits)/'outer_ledger.json')==repair['unchanged_fit_ledger'],'Only the unchanged completed fit bank may be reviewed')
    fits,output=Path(fits).resolve(),Path(output).resolve();tick,cpu=time.monotonic(),time.process_time()
    if output.exists():raise FileExistsError('Preserve every independent review attempt')
    ledger=read(fits/'outer_ledger.json');reg=bound(ledger['registration']);plan=bound(ledger['plan']);policy=bound(reg['policy'])
    need(ledger['status']=='TRAIN_attempts_terminal' and plan['registration']==ledger['registration'],'All fitter handles must be terminal')
    output.mkdir();checked=[];invalid=[];reuses=[];choices=[]
    try:
        for attempt in ledger['attempts']:
            task=attempt['task'];k=int(task[0]);saved=bound(attempt['result'])
            if attempt.get('terminal_task_reused_exactly'):
                reuse=reg['reuse_terminal_tasks'][task];prior=bound(reuse['ledger'])
                original=next(a for a in prior['attempts'] if a['task']==task)
                need(attempt['source_ledger']==reuse['ledger'] and attempt['source_result']==reuse['result']==original['result']
                    and attempt['result']['sha256']==original['result']['sha256'] and original['returncode']==0
                    and saved==bound(original['result']) and attempt['new_fitting_processes']==0
                    and attempt['new_worker_process_seconds']==0.,'Terminal task reuse changed old bytes or costs')
            need(attempt['returncode']==0 and saved['status']=='TRAIN_attempts_terminal'
                and len(saved['contexts'])==5 and {c['name'] for c in saved['contexts']}==CONTEXTS,'Exactly five original source contexts/task required')
            protocol,pilot_ids,samples,ref,oldtask,bank,CPU_input,capsule=checked_inputs(reg,task,plan['candidate_bank']['path'])
            humans=[r for r in read_rows(protocol['dataset']['trials_path']) if r['task']==task]
            pilot_sources={samples[i]['source_id'] for i in pilot_ids}
            for entry in saved['contexts']:
                name=entry['name'];fold=next(f for f in protocol['tasks'][task]['folds']['source'] if 'source_'+str(f['fold'])==name)
                full=[r for r in humans if r['source_id'] in set(fold['train_ids'])]
                train=[r for r in full if r['source_id'] in pilot_sources]
                proof=dict(original_ownTRAIN_signature=fold['train_signature'],original_ownTRAIN_rows=len(full),
                    pilot_TRAIN_signature=training_signature(train),pilot_TRAIN_rows=len(train),
                    source_ids=sorted({r['source_id'] for r in train}),held_rows_used_for_fitting=False)
                old=next(c for c in oldtask['contexts'] if c['name']==name)
                need(training_signature(full)==fold['train_signature'] and proof==entry['TRAIN_proof']==old['TRAIN_proof'],'Original/pilot ownTRAIN partition differs')
                need(entry['models']['reference']==old['models']['reference'] and entry['reference_reused_exactly'],'Reference map changed or refit')
                reuses.append(dict(task=task,context=name,reference_TRAIN_result=old['models']['reference']['TRAIN_result']))
                native=next(c for c in bank['candidates'] if c['task']==task and c['head_training_context']==name)
                indices=[i for i in pilot_ids if samples[i]['source_id'] in set(proof['source_ids'])]
                need(native['image_indices']==indices,'OwnTRAIN native coverage differs')
                new=read_native(native['endpoint_path']);baseline=[r for r in ref['rows'] if r['index'] in set(indices)]
                policies=[j['decision_readout'] for j in bank['jobs'] if j['task']==task]
                need(bool(policies) and all(p==policies[0] for p in policies),'Native task readout differs across shards')
                native_policy=policies[0]
                fields=dict(threshold_hz=native_policy['threshold_hz'],readout_gate_fraction=native_policy['gate_fraction'],
                    readout_rule=native_policy['rule'],readout_dwell_ms=native_policy['dwell_ms'],readout_margin_hz=native_policy['margin_hz'])
                need(all(all(row[n]==v for n,v in fields.items()) for row in new+baseline),'Original per-task readout changed')
                p,lookup=direct_probabilities(new,indices,samples,k);rp,ref_lookup=direct_probabilities(baseline,indices,samples,k)
                for key,row in lookup.items():
                    need(all(row[n]==ref_lookup[key][n] for n in ('slot','index','repeat','source_id','label','noise_level','native_seed')),'Actual paired stream differs')
                counts=observed_counts(train,samples,k);raw={};fields={}
                for arm,prob in (('candidate',p),('reference',rp)):
                    raw[arm],fields[arm]=direct_scores(counts,prob,samples,indices)
                    need(set(raw[arm])==set(entry['choice_scores'][arm]),'Extra/missing choice summaries')
                    for n,value in raw[arm].items():np.testing.assert_allclose(value,entry['choice_scores'][arm][n],rtol=0,atol=1e-12)
                differences={n:fields['candidate'][n]-fields['reference'][n] for n in fields['candidate']}
                allowed=bool(native['readout_eligible'] and max(differences.values())<=1e-12)
                need(entry['native_eligible']==native['readout_eligible']==entry['valid_native_choice_metrics'],'Native control eligibility changed')
                need(allowed==entry['choice_gate_passed'],'Choice-first gate differs')
                for n,value in differences.items():np.testing.assert_allclose(value,entry['choice_guard_differences'][n],rtol=0,atol=1e-12)
                case=capsule['contexts'][name+'__native_residual_rank1'];head=Path(capsule['_local_manifest_path']).parent/case['head_path']
                need(bind(head)['sha256']==case['mapping_sha256'],'Actual head changed')
                prior=CPU_input['features']['prior'];need(bind(prior['path'])==prior,'Original visual head changed')
                w=np.load(head,allow_pickle=False);w0=np.load(prior['path'],allow_pickle=False)
                penalty=float(np.sum((w-w0)**2)/np.sum(w0**2));np.testing.assert_allclose(penalty,entry['head_complexity_penalty'],rtol=0,atol=1e-12)
                m=entry['models']['rank1-native-residual'];meta=dict(task=task,context=name,choice_gate_passed=allowed,native_eligible=native['readout_eligible'],raw=raw,head_penalty=penalty)
                choices.append(meta)
                need(m['candidate']==native['candidate'] and m['native_endpoint']==bind(native['endpoint_path']),'Wrong new model identity')
                if not allowed:
                    expected='ineligible_native_controls' if not native['readout_eligible'] else 'choice_guard_failed'
                    need(m['status']==expected and not m['calibration_performed'] and m['v29_objective'] is None and m['adapter_penalized_J'] is None and 'TRAIN_result' not in m,'Rejected choices gained a fitted joint score')
                    invalid.append(dict(meta,status=expected));continue
                fitted=bound(m['TRAIN_result'])
                need(fitted['pilot_TRAIN_signature']==proof['pilot_TRAIN_signature'] and fitted['human_rows']==len(train)
                    and fitted['native_paths']==len(new) and not fitted['held_evaluation_performed'],'Report fit support differs')
                if fitted['status'] not in ('TRAIN_calibration_locked','invalid_missing_behavioral_support'):
                    need(m['v29_objective'] is None or m['v29_objective']['total'] is None,'Nonconverged report acquired a score')
                    need(m['adapter_penalized_J'] is None,'Invalid report acquired penalized score')
                    invalid.append(dict(meta,status=fitted['status']));continue
                checks=[check_reporting_calibration(train,new,k,fold,c) for c in fitted['calibrations'].values()]
                need({c['kind'] for c in checks}=={'parametric','histogram'},'Candidate/reference reporting freedom differs')
                replay=next(c for c in checks if c['kind']=='parametric')['replay'];objective=fitted['v29_objective']
                need(m['v29_objective']==objective and objective['original_TRAIN_margins']==fold['human_human_margins'],'Original objective/margins changed')
                for n,value in replay['raw'].items():
                    if value is None:need(objective['raw'][n] is None,'Missing behavioral mean invented')
                    else:np.testing.assert_allclose(value,objective['raw'][n],rtol=0,atol=1e-9)
                if replay['components'] is None:
                    need(m['adapter_penalized_J'] is None and objective['total'] is None,'Incomplete groups received a valid joint score')
                else:
                    need(fitted['status']=='TRAIN_calibration_locked','Incorrect convergence status')
                    for n,value in replay['components'].items():np.testing.assert_allclose(value,objective[n],rtol=0,atol=1e-9)
                    np.testing.assert_allclose(m['adapter_penalized_J'],objective['total']+penalty,rtol=0,atol=1e-9)
                checked.append(dict(meta,status=fitted['status'],TRAIN_result=m['TRAIN_result'],checks=checks))
        result=dict(schema='independent_rank1_native_residual_observers_TRAIN_v29',status='verified_available_invalid_preserved' if invalid else 'verified',
            observer_ledger=bind(fits/'outer_ledger.json'),registration=ledger['registration'],checked=checked,invalid=invalid,
            exact_reference_reuses=reuses,choice_recounts=choices,reference_reporting_TRAIN_review=policy['reference_reporting_TRAIN_review'],
            reviewer=bind(__file__),review_repair=bind(repair_path),
            actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,new_fits=False,
            held_evaluation_performed=False,human_fit_accepted=False,goal_complete=False)
        write_json(output/'TRAIN_verification.json',result);return result
    except Exception as exc:
        write_json(output/'failure.json',dict(status='review_failed',error=type(exc).__name__+': '+str(exc),observer_ledger=bind(fits/'outer_ledger.json'),
            checked=checked,invalid=invalid,actual_process_seconds=time.process_time()-cpu,new_fits=False));raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--fits',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    r=review(a.fits,a.output);print(json.dumps(dict(status=r['status'],checked=len(r['checked']),invalid=len(r['invalid']),actual_process_seconds=r['actual_process_seconds'])))
