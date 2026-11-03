"""Update each ownTRAIN GP only after its actual owned native point is sealed."""
import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[n]='1'
from pathlib import Path
from datetime import datetime,timezone
from copy import deepcopy
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha
from behavioral.research.pooled_protocol import read_rows
from behavioral.research.wang_bo_observation import own_pilot_rows
from behavioral.research.wang_bo_search_v3 import propose
from behavioral.research.wang_bo_plan import BOUNDS
from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule
from decision.extended import ExtendedCircuit
from tools.propose_wang_bo_contexts import history_for_context
from tools.wang_bo_adaptive_observer_inputs import bind,bound,checked_inputs,context_arms
from tools.kaggle_parallel_vision import write_json
REG=ROOT/'research/WANG_BO_AFTER_NATIVE_GP_20261103_v29.json'

def register():
    if REG.exists():raise FileExistsError('Retain prospective actual-measurement GP update registration')
    parent=ROOT/'research/WANG_BO_CONTEXT_GP_FACTORED_20261103_v29.json';r=deepcopy(read(parent))
    policy=ROOT/'research/WANG_BO_ADAPTIVE_OBSERVER_POLICY_20261103_v29.json';p=read(policy)
    names=('tools/propose_wang_bo_after_native.py','behavioral/research/wang_bo_search_v3.py','behavioral/research/wang_bo_search_v2.py',
        'behavioral/research/wang_bo_search.py','tools/propose_wang_bo_contexts.py','tools/wang_bo_adaptive_observer_inputs.py')
    r.update(schema='prospective_owned_native_GP_history_update_v29',registered_at=datetime.now(timezone.utc).isoformat(),parent_factored_registration=bind(parent),
        source_sha256={n:sha(ROOT/n) for n in names},adaptive_observer_registration=bind(ROOT/'research/WANG_BO_ADAPTIVE_OBSERVERS_20261103_v29.json'),
        policy=bind(policy),previous_proposals=p['proposals'],update='Admit exactly the original9records plus actual independently sealed f1 owned by the same context. Reuse byteexact9prior records, calibrations and all costs; no foreign proposal coordinates or losses.',
        future_native_wave=2,history_admission_revision=3,acquisition_unchanged_from_factored_revision2=True,
        technical_retry=False,native_measurement_required=True,held_evaluation_performed=False,goal_complete=False)
    write_json(REG,r);return r

def run(fits,TRAIN_review,output):
    fits,output=Path(fits).resolve(),Path(output).resolve();tick,cpu=time.monotonic(),time.process_time()
    if output.exists():raise FileExistsError('Preserve every adaptive suggestion attempt')
    r=read(REG)
    for n,d in r['source_sha256'].items():
        if sha(ROOT/n)!=d:raise ValueError('Prospective GP source changed')
    reg=bound(r['adaptive_observer_registration']);policy=bound(r['policy']);previous=bound(r['previous_proposals']);review=read(TRAIN_review);ledger=read(fits/'outer_ledger.json');plan=bound(ledger['plan'])
    if (ledger['registration']!=r['adaptive_observer_registration'] or review['observer_ledger']!=bind(fits/'outer_ledger.json')
            or review['registration']!=ledger['registration'] or review['held_evaluation_performed'] or review['status'] not in ('verified','verified_available_invalid_preserved')
            or previous['status']!='proposals_require_full_native_measurement'):raise ValueError('Independently sealed actual owned native/report history required')
    initial_seal=bound(policy['initial_TRAIN_review']);reviewed=initial_seal['checked']+review['checked'];output.mkdir(parents=True);histories=[];proposals=[]
    for attempt in ledger['attempts']:
        task=attempt['task'];saved=bound(attempt['result']);protocol,ids,samples,initial,adaptive,bank=checked_inputs(reg,task,plan['candidate_bank']['path'])
        human=[v for v in read_rows(protocol['dataset']['trials_path']) if v['task']==task];sources={samples[i]['source_id'] for i in ids};jobs=bound(policy['jobs_manifest']);j=next(j for j in jobs['jobs'] if j['tasks']==[task])
        cap=FrozenCaseEvidenceCapsule(Path(j['evidence_origin_manifest']).parent,j['evidence_capsule']['manifest_sha256'],task,j['expected_checkpoint_sha256'][task]);e=np.asarray(cap.arrays['causal-kernel']['test_noisy']);mean=e.mean(2,keepdims=True);scale=cap.gain_hz('causal-kernel',initial['reference']['candidate']['gain']);cache={}
        def domain(pool):
            if 'pool' in cache and np.array_equal(cache['pool'],pool):return cache['allowed'].copy()
            values=np.asarray(BOUNDS)[:,0]+pool*np.diff(np.asarray(BOUNDS),axis=1).ravel();allowed=[];flat=(e-mean).ravel();base=np.broadcast_to(mean,e.shape).ravel()
            for start in range(0,len(values),32):
                block=values[start:start+32];maximum=(base[None,:]+block[:,1,None]*flat[None,:]).max(1);allowed.extend(maximum*scale*2**block[:,0]*.0001<=1.)
            result=np.asarray(allowed,bool);cache.update(pool=pool.copy(),allowed=result.copy());return result
        for entry in saved['contexts']:
            fold=next(f for f in protocol['tasks'][task]['folds'][entry['grouping']] if f['fold']==entry['fold']);train,proof=own_pilot_rows(human,fold,entry['grouping'],sources)
            if proof!=entry['TRAIN_proof']:raise ValueError('OwnTRAIN support changed')
            arms,arm,view=context_arms(bank,adaptive,task,entry['name'],proof,initial)
            minimal=dict(entry,models={n:entry['models'][n] for n in ('reference',arm)})
            mini=history_for_context(task,minimal,fold,train,{n:arms[n] for n in ('reference',arm)},r,reviewed)
            prior=deepcopy([v for v in previous['histories'] if v['task']==task and v['context']==entry['name']])
            if len(prior)!=9:raise ValueError('Missing immutable common initial history')
            for row in mini:
                row['native_control_eligible']=bool(arms[row['id']]['eligible']);row['observer_fit_eligible']=(entry['models'][row['id']]['status']=='TRAIN_calibration_locked') if row['native_control_eligible'] else None
            if mini[0]!=next(v for v in prior if v['id']=='reference'):raise ValueError('Recomputed matched reference differs from exact prior history')
            new=mini[1];new.update(proposal_origin=entry['name'],adaptive_owner=entry['name'],native_observation_verified=True,owned_native_view=view)
            proposed=next(v for v in previous['proposals'] if v['task']==task and v['context']==entry['name'])['new_proposals'][0]
            np.testing.assert_allclose(new['unit_point'],proposed['unit_point'],rtol=0,atol=1e-12)
            if {n:v for n,v in new['candidate'].items() if n!='id'}!={n:v for n,v in proposed['candidate'].items() if n!='id'}:raise ValueError('Measured parameters differ from the owned proposal')
            records=prior+[new];histories.extend(records);suggestion=propose(records,task,entry['name'],seed=0,domain=domain)
            for point in suggestion.get('new_proposals',[]):
                values=np.asarray(BOUNDS)[:,0]+np.asarray(point['unit_point'])*np.diff(np.asarray(BOUNDS),axis=1).ravel();candidate=deepcopy(initial['reference']['candidate']);candidate.update(id='bo-v29-'+task+'-'+entry['name']+'-f2',gain=candidate['gain']*2**values[0],contrast=values[1]);candidate['circuit']=ExtendedCircuit.from_dict(dict(candidate['circuit'],w_plus=values[2],inhibition_scale=values[3])).to_dict()
                point.update(candidate=candidate,original_ownTRAIN_signature=proof['original_ownTRAIN_signature'],pilot_TRAIN_signature=proof['pilot_TRAIN_signature'])
            proposals.append(suggestion);write_json(output/'progress.json',dict(task=task,context=entry['name'],contexts_done=len(proposals),stage='actual_owned_f1_to_unmeasured_f2_suggestions'))
    result=dict(schema='owned_native_Wang_GP_updated_proposals_v29',status='proposals_require_full_native_measurement',registration=bind(REG),observer_ledger=bind(fits/'outer_ledger.json'),TRAIN_review=bind(TRAIN_review),histories=histories,proposals=proposals,actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,prior_local_ledger=policy['proposals'],native_submissions=0,held_evaluation_performed=False,human_fit_accepted=False,goal_complete=False)
    write_json(output/'proposals.json',result);return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--register',action='store_true');p.add_argument('--fits',type=Path);p.add_argument('--TRAIN-review',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    if a.register:result=register()
    else:
        from tools.cpu_fit_slots import reserve
        with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=60):result=run(a.fits,a.TRAIN_review,a.output)
    print(json.dumps(dict(status=result.get('status'))))
