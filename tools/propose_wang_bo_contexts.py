"""Prepare one real-Wang proposal per original ownTRAIN context, no upload.

Only independently sealed current R3 outcomes enter these histories. A GP
proposal and its surrogate prediction are never a measured behavioral fit.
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
from behavioral.pilot.observation import make_native
from behavioral.research.pooled_protocol import read_rows
from behavioral.research.pooled_observation import make_target,score
from behavioral.research.wang_bo_observation import own_pilot_rows,revision29_objective
from behavioral.research.wang_bo_search import propose,CONSTRAINTS
from behavioral.research.wang_bo_plan import BOUNDS
from tools.fit_wang_bo_observers import checked_inputs
from tools.kaggle_parallel_vision import write_json
from decision.extended import ExtendedCircuit

REG=ROOT/'research/WANG_BO_CONTEXT_GP_20261103_v29.json'
def bind(p):return dict(path=str(Path(p).resolve()),sha256=sha(p))
def bound(b):
    if bind(b['path'])!=b:raise ValueError('Immutable registered input changed')
    return read(b['path'])

def register():
    if REG.exists():raise FileExistsError('Preserve prospective GP registration')
    result=dict(schema='ownTRAIN_noise_aware_constrained_Wang_GP_v29',registered_at=datetime.now(timezone.utc).isoformat(),
        source_sha256={n:sha(ROOT/n) for n in ('tools/propose_wang_bo_contexts.py','behavioral/research/wang_bo_search.py')},
        observation_registration=bind(ROOT/'research/WANG_BO_OBSERVER_SCORE_20261103_v29.json'),
        observation_review_registration=bind(ROOT/'research/WANG_BO_OBSERVER_REVIEW_20261103_v29.json'),
        scope='One proposal/task/original outerTRAIN context; fixed visual-only connector and original4D domain. No mixing outcomes or outcome-adaptive proposals across contexts.',
        required_history='Exact independently verified matchedreference R3 plus common outcome-independent8initialpoints in the same context.',
        covariance='Heteroscedastic Matérn5/2, marginal-likelihood hyperparameters; manually standardized objective and alpha variance.',
        acquisition='64fixedSobol integration of latent noisy-incumbent expected improvement times product of marginal choice-feasibility probabilities and technical eligibility probability; 4096Sobol pool, seed0.',
        constraints=list(CONSTRAINTS),constraint_direction='Each raw ownTRAIN discrepancy/rate <= matching reference; constraints guide acquisition, do not replace endpoint acceptance.',
        variance='Paired delete-one-physical-repeat jackknife with lockedR3 observers; (2/3)sum((Tminus-mean(Tminus))**2). Conditional MC proxy, not full uncertainty.',
        unavailable_variance_proxy=1.,minimum_scaled_GP_alpha=1e-6,
        invalid_observation='No joint score for failed native controls/nonconverged observer/missing endpoint group. Binary technical feasibility only; no invented discrepancy penalty.',
        physical_domain='Reject p>1; exact mean-preserving compression on frozen input features, no human outcomes used by Hz guard. No hidden clipping.',
        minimum_eligible_history_points_including_reference=4,max_new_proposals_per_context=1,
        native_measurement_required=True,held_evaluation_performed=False,surrogate_predictions_are_not_results=True,
        old_or_other_identity_losses_allowed=False,raw_human_uploaded=False,goal_complete=False)
    write_json(REG,result);return result

def metrics(native,k,human_matrix):
    m=make_native(native,k).matrix;h=np.asarray(human_matrix,float);mid=(m+h)/2
    from scipy.special import rel_entr
    return dict(choice_jsd=float(np.mean(np.sum(.5*rel_entr(m,mid)+.5*rel_entr(h,mid),axis=1))/np.log(2)),
        accuracy_mae=float(np.mean(abs(np.diagonal(h[:,:k].reshape(-1,k,k),axis1=1,axis2=2)-np.diagonal(m[:,:k].reshape(-1,k,k),axis1=1,axis2=2)))),
        max_response_bias=float(np.max(abs(m[:,:k].mean(0)-h[:,:k].mean(0)))),tie_fraction=float(m[:,k].mean()),timeout_fraction=float(m[:,k+1].mean()))

def jackknife(values):
    values=np.asarray(values,float);return float(2./3*np.sum((values-values.mean())**2))

def history_for_context(task,entry,fold,train,arms,registration,reviewed):
    k=int(task[0]);name=entry['name'];reference=entry['models']['reference'];ref=bound(reference['TRAIN_result'])
    human=ref['calibrations']['parametric']['training']['human_response_matrix'];sources={r['source_id'] for r in train}
    native={n:[r for r in a['rows'] if r['source_id'] in sources] for n,a in arms.items()}
    baseline=metrics(native['reference'],k,human)
    baseline_leave={r:metrics([v for v in native['reference'] if v['repeat']!=r],k,human) for r in (0,1,2)}
    target=make_target(train,k,norms=fold['norms']);records=[];limits=np.asarray(BOUNDS)
    for arm,model in entry['models'].items():
        candidate=arms[arm]['candidate'];v=np.array([np.log2(candidate['gain']/arms['reference']['candidate']['gain']),candidate['contrast'],candidate['circuit']['w_plus'],candidate['circuit']['inhibition_scale']]);unit=(v-limits[:,0])/(limits[:,1]-limits[:,0])
        row=dict(task=task,context=name,id=arm,proposal_origin='fixed_reference' if arm=='reference' else 'common_outcome_independent_initial',
            unit_point=unit.tolist(),parameters=v.tolist(),candidate=candidate,eligible=False,joint=None,variance=None,
            constraints=None,constraint_variance=None,source_TRAIN_result=model.get('TRAIN_result'),native_endpoint=arms[arm]['endpoint'],held_outcomes_used=False)
        if model['status']=='TRAIN_calibration_locked':
            record=next((c for c in reviewed if c['task']==task and c['context']==name and c['arm']==arm),None)
            if not record or record['TRAIN_result']!=model['TRAIN_result']:raise ValueError('This actual context/arm lacks independent TRAIN seal')
            fitted=bound(model['TRAIN_result']);objective=fitted['v29_objective'];c=fitted['calibrations']['parametric']
            if objective['total'] is None:raise ValueError('No complete actual joint objective')
            values=metrics(native[arm],k,human);differences={n:values[n]-baseline[n] for n in CONSTRAINTS}
            leave=[];dc={n:[] for n in CONSTRAINTS}
            for repeat in (0,1,2):
                subset=[r for r in native[arm] if r['repeat']!=repeat]
                estimate=revision29_objective(score(target,make_native(subset,k),c),fold);leave.append(estimate['total'])
                pieces=metrics(subset,k,human)
                for n in CONSTRAINTS:dc[n].append(pieces[n]-baseline_leave[repeat][n])
            complete=all(v is not None for v in leave)
            row.update(eligible=True,joint=objective['total'],variance=jackknife(leave) if complete else registration['unavailable_variance_proxy'],
                variance_proxy_kind='paired_delete_one_repeat_conditional' if complete else 'registered_conservative_unknown_support_proxy',
                locked_observer_jackknife_values=leave,constraints=differences,constraint_variance={n:jackknife(v) for n,v in dc.items()})
        records.append(row)
    return records

def run(fits,TRAIN_review,output):
    fits,output=Path(fits).resolve(),Path(output).resolve();tick,cpu=time.monotonic(),time.process_time()
    if output.exists():raise FileExistsError('Never replace proposed histories')
    reg=read(REG)
    for n,d in reg['source_sha256'].items():
        if sha(ROOT/n)!=d:raise ValueError('Registered GP source changed')
    review=read(TRAIN_review);ledger=read(fits/'outer_ledger.json');plan=bound(ledger['plan']);obs=bound(reg['observation_registration'])
    for n,d in obs['source_sha256'].items():
        if sha(ROOT/n)!=d:raise ValueError('Prospective behavioral scoring source changed')
    if (review['observer_ledger']!=bind(fits/'outer_ledger.json') or review['status'] not in ('verified','verified_available_invalid_preserved')
        or review['review_registration']!=reg['observation_review_registration'] or review['held_evaluation_performed'] or not plan['candidate_bank']):raise ValueError('Full native point observers and independent TRAIN seal required')
    if ledger['registration']!=reg['observation_registration']:raise ValueError('Mixed observer history')
    output.mkdir(parents=True);proposals=[];histories=[]
    for attempt in ledger['attempts']:
        task=attempt['task'];saved=bound(attempt['result']);protocol,ids,samples,arms=checked_inputs(obs,task,plan['candidate_bank'])
        human=[r for r in read_rows(protocol['dataset']['trials_path']) if r['task']==task];source_ids={samples[i]['source_id'] for i in ids}
        # Input-only physical feasibility uses every immutable noisy image;
        # outcome labels, human choices and report values do not enter.
        from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule
        job=next(j for j in bound(obs['native_jobs'])['jobs'] if j['tasks']==[task])
        cap=FrozenCaseEvidenceCapsule(Path(job['evidence_origin_manifest']).parent,job['evidence_capsule']['manifest_sha256'],task,job['expected_checkpoint_sha256'][task])
        e=np.asarray(cap.arrays['causal-kernel']['test_noisy']);mean=e.mean(axis=2,keepdims=True);scale=cap.gain_hz('causal-kernel',arms['reference']['candidate']['gain'])
        def domain(pool):
            values=np.asarray(BOUNDS)[:,0]+pool*np.diff(np.asarray(BOUNDS),axis=1).ravel();result=[]
            flat=(e-mean).ravel();base=np.broadcast_to(mean,e.shape).ravel()
            for start in range(0,len(values),32):
                block=values[start:start+32];maximum=(base[None,:]+block[:,1,None]*flat[None,:]).max(1)
                result.extend(maximum*scale*2**block[:,0]*.0001<=1.)
            return np.asarray(result,bool)
        for entry in saved['contexts']:
            grouping=entry['grouping'];fold=next(f for f in protocol['tasks'][task]['folds'][grouping] if f['fold']==entry['fold'])
            train,proof=own_pilot_rows(human,fold,grouping,source_ids)
            if proof!=entry['TRAIN_proof']:raise ValueError('OwnTRAIN scope changed')
            records=history_for_context(task,entry,fold,train,arms,reg,review['checked']);histories.extend(records)
            result=propose(records,task,entry['name'],seed=0,domain=domain)
            for p in result.get('new_proposals',[]):
                values=np.asarray(BOUNDS)[:,0]+np.array(p['unit_point'])*np.diff(np.asarray(BOUNDS),axis=1).ravel()
                from copy import deepcopy
                candidate=deepcopy(arms['reference']['candidate']);candidate.update(id='bo-v29-'+task+'-'+entry['name']+'-01',gain=candidate['gain']*2**values[0],contrast=values[1]);candidate['circuit']=ExtendedCircuit.from_dict(dict(candidate['circuit'],w_plus=values[2],inhibition_scale=values[3])).to_dict()
                p['candidate']=candidate;p['original_ownTRAIN_signature']=proof['original_ownTRAIN_signature'];p['pilot_TRAIN_signature']=proof['pilot_TRAIN_signature']
            proposals.append(result);write_json(output/'progress.json',dict(task=task,context=entry['name'],contexts_done=len(proposals),stage='ownTRAIN_GP_proposals_not_native_results'))
    result=dict(schema='ownTRAIN_Wang_GP_proposals_v29',status='proposals_require_full_native_measurement',registration=bind(REG),observer_ledger=bind(fits/'outer_ledger.json'),
        TRAIN_review=bind(TRAIN_review),histories=histories,proposals=proposals,actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
        prior_local_ledger=bind(fits/'outer_ledger.json'),native_submissions=0,held_evaluation_performed=False,human_fit_accepted=False,goal_complete=False)
    write_json(output/'proposals.json',result);return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--register',action='store_true');p.add_argument('--fits',type=Path);p.add_argument('--TRAIN-review',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    if a.register:result=register()
    else:
        from tools.cpu_fit_slots import reserve
        tick,cpu=time.monotonic(),time.process_time();existed=a.output.exists()
        try:
            with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=60):result=run(a.fits,a.TRAIN_review,a.output)
        except Exception as exc:
            if not existed and a.output.is_dir():write_json(a.output/'failure_receipt.json',dict(status='proposal_attempt_failed',error=type(exc).__name__+': '+str(exc),actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,registration=bind(REG),new_native_paths=0))
            raise
    print(json.dumps(dict(status=result.get('status'))))
