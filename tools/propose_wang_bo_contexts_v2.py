"""Scientific acquisition revision: known-invariant native feasibility.

Reuse every sealed observer/native outcome without refitting. Preserve the
first proposal model and its actual costs; none of its suggestions were run.
"""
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
from behavioral.research.wang_bo_search_v2 import propose
from behavioral.research.wang_bo_plan import BOUNDS
from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule
from decision.extended import ExtendedCircuit
from tools.propose_wang_bo_contexts import bind,bound,history_for_context
from tools.fit_wang_bo_observers import checked_inputs
from tools.kaggle_parallel_vision import write_json
REG=ROOT/'research/WANG_BO_CONTEXT_GP_FACTORED_20261103_v29.json'
BASE=ROOT.parent/'work/pooled_human_fit_20261103_v29'

def register():
    if REG.exists():raise FileExistsError('Keep prospective factorization registration')
    parent=ROOT/'research/WANG_BO_CONTEXT_GP_20261103_v29.json';r=deepcopy(read(parent));proof=BASE/'native_control_input_invariance_01.json'
    if read(proof)['status']!='verified' or read(proof)['max_rate_error_Hz']>1e-10:raise ValueError('Actual nominal control-input invariance proof required')
    names=('tools/propose_wang_bo_contexts_v2.py','behavioral/research/wang_bo_search_v2.py',
        'tools/propose_wang_bo_contexts.py','behavioral/research/wang_bo_search.py')
    r.update(schema='ownTRAIN_factored_noise_aware_constrained_Wang_GP_v29',registered_at=datetime.now(timezone.utc).isoformat(),
        source_sha256={n:sha(ROOT/n) for n in names},parent_registration=bind(parent),control_input_invariance=bind(proof),
        retained_first_proposal_bank=bind(BASE/'Wang_BO_ownTRAIN_GP_proposals_01/proposals.json'),scientific_search_model_revision=2,technical_retry=False,
        rationale='Actual44nominalcontrolbatches have identical sensory rates at every gain/contrast. Model physical native-control eligibility using only varied recurrent parameters; separately model conditional observer support with all4dimensions. Avoid treating accidental Sobol sensory/control correlations as physical dependence.',
        technical_feasibility='P(nativecontrolvalid|w_plus,inhibition)*P(observercomplete|gain,contrast,w_plus,inhibition,ownTRAIN,nativecontrolvalid)',
        unchanged=['all native outcomes','all observer fits','ownTRAIN targets and signatures','objective and original margins','noise proxy','choice constraints','EI quadrature/pool/seed','native equations and acceptance'],
        physics_mask_cache='Task-local exact same Sobol-pool/rate mask reused; it contains no human outcomes and changes no proposal probabilities.',
        first_proposals_actually_measured=False,held_outcomes_used=False)
    write_json(REG,r);return r

def run(fits,TRAIN_review,output):
    fits,output=Path(fits).resolve(),Path(output).resolve();tick,cpu=time.monotonic(),time.process_time()
    if output.exists():raise FileExistsError('Never replace a GP proposal attempt')
    r=read(REG)
    for n,d in r['source_sha256'].items():
        if sha(ROOT/n)!=d:raise ValueError('Registered proposal revision changed')
    obs=bound(r['observation_registration']);previous=bound(r['retained_first_proposal_bank']);review=read(TRAIN_review);ledger=read(fits/'outer_ledger.json');plan=bound(ledger['plan'])
    if (review['observer_ledger']!=bind(fits/'outer_ledger.json') or review['status'] not in ('verified','verified_available_invalid_preserved')
        or review['review_registration']!=r['observation_review_registration'] or review['held_evaluation_performed'] or not plan['candidate_bank']):raise ValueError('Complete independently sealed native point observers required')
    if ledger['registration']!=r['observation_registration'] or previous['observer_ledger']!=bind(fits/'outer_ledger.json'):raise ValueError('Behavioral history changed')
    for n,d in obs['source_sha256'].items():
        if sha(ROOT/n)!=d:raise ValueError('Immutable behavioral scoring source changed')
    output.mkdir(parents=True);proposals=[];histories=[]
    for attempt in ledger['attempts']:
        task=attempt['task'];saved=bound(attempt['result']);protocol,ids,samples,arms=checked_inputs(obs,task,plan['candidate_bank'])
        human=[v for v in read_rows(protocol['dataset']['trials_path']) if v['task']==task];sources={samples[i]['source_id'] for i in ids}
        job=next(j for j in bound(obs['native_jobs'])['jobs'] if j['tasks']==[task])
        cap=FrozenCaseEvidenceCapsule(Path(job['evidence_origin_manifest']).parent,job['evidence_capsule']['manifest_sha256'],task,job['expected_checkpoint_sha256'][task])
        e=np.asarray(cap.arrays['causal-kernel']['test_noisy']);mean=e.mean(2,keepdims=True);scale=cap.gain_hz('causal-kernel',arms['reference']['candidate']['gain']);cache={}
        def domain(pool):
            if 'pool' in cache and np.array_equal(cache['pool'],pool):return cache['allowed'].copy()
            values=np.asarray(BOUNDS)[:,0]+pool*np.diff(np.asarray(BOUNDS),axis=1).ravel();allowed=[];flat=(e-mean).ravel();base=np.broadcast_to(mean,e.shape).ravel()
            for start in range(0,len(values),32):
                block=values[start:start+32];maximum=(base[None,:]+block[:,1,None]*flat[None,:]).max(1);allowed.extend(maximum*scale*2**block[:,0]*.0001<=1.)
            result=np.asarray(allowed,bool);cache.update(pool=pool.copy(),allowed=result.copy());return result
        for entry in saved['contexts']:
            fold=next(f for f in protocol['tasks'][task]['folds'][entry['grouping']] if f['fold']==entry['fold'])
            train,proof=own_pilot_rows(human,fold,entry['grouping'],sources)
            if proof!=entry['TRAIN_proof']:raise ValueError('OwnTRAIN pilot partition changed')
            records=history_for_context(task,entry,fold,train,arms,r,review['checked'])
            old={v['id']:v for v in previous['histories'] if v['task']==task and v['context']==entry['name']}
            for v in records:
                if old.get(v['id'])!=v:raise ValueError('This context actual objective/noise/constraint history changed')
                v['native_control_eligible']=bool(arms[v['id']]['eligible'])
                v['observer_fit_eligible']=(entry['models'][v['id']]['status']=='TRAIN_calibration_locked') if v['native_control_eligible'] else None
            histories.extend(records);result=propose(records,task,entry['name'],seed=0,domain=domain)
            for p in result.get('new_proposals',[]):
                values=np.asarray(BOUNDS)[:,0]+np.array(p['unit_point'])*np.diff(np.asarray(BOUNDS),axis=1).ravel();candidate=deepcopy(arms['reference']['candidate'])
                candidate.update(id='bo-v29-'+task+'-'+entry['name']+'-f1',gain=candidate['gain']*2**values[0],contrast=values[1]);candidate['circuit']=ExtendedCircuit.from_dict(dict(candidate['circuit'],w_plus=values[2],inhibition_scale=values[3])).to_dict()
                p.update(candidate=candidate,original_ownTRAIN_signature=proof['original_ownTRAIN_signature'],pilot_TRAIN_signature=proof['pilot_TRAIN_signature'])
            proposals.append(result);write_json(output/'progress.json',dict(task=task,context=entry['name'],contexts_done=len(proposals),stage='physics_factored_ownTRAIN_GP_suggestions_not_results'))
    result=dict(schema='ownTRAIN_Wang_GP_factored_proposals_v29',status='proposals_require_full_native_measurement',registration=bind(REG),observer_ledger=bind(fits/'outer_ledger.json'),
        TRAIN_review=bind(TRAIN_review),histories=histories,proposals=proposals,actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
        prior_local_ledger=r['retained_first_proposal_bank'],native_submissions=0,held_evaluation_performed=False,human_fit_accepted=False,goal_complete=False)
    write_json(output/'proposals.json',result);return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--register',action='store_true');p.add_argument('--fits',type=Path);p.add_argument('--TRAIN-review',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    if a.register:result=register()
    else:
        from tools.cpu_fit_slots import reserve
        with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=60):result=run(a.fits,a.TRAIN_review,a.output)
    print(json.dumps(dict(status=result.get('status'))))
