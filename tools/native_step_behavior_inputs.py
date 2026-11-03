"""Exact ownTRAIN support and choice-first constraints for the rank1 transfer."""
from pathlib import Path
import numpy as np
from behavioral.pilot.common import read,sha
from behavioral.research.human_spike_bridge import human_counts
from behavioral.research.wang_bo_observation import own_pilot_rows
from tools.fit_wang_bo_observers import checked_inputs as reference_inputs
from tools.fit_pooled_observation import read_native
from tools.check_native_precision_metrics import frequencies
from tools.check_drive_matched_native_metrics import metrics

ROOT=Path(__file__).resolve().parents[1]
CONTEXTS={f'source_{i}' for i in range(5)}
FIELDS=('choice_jsd','accuracy_mae','max_response_bias','tie_fraction','timeout_fraction')


def bind(path):return dict(path=str(Path(path).resolve()),sha256=sha(path))


def bound(ref):
    if bind(ref['path'])!=ref:raise ValueError('Registered input bytes changed')
    return read(ref['path'])


def check_sources(reg):
    for name,digest in reg['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Registered behavioral source changed: '+name)


def choice_fields(m,k):
    h,p=np.asarray(m['human_matrix']),np.asarray(m['model_matrix'])
    return dict(choice_jsd=m['choice_jsd'],accuracy_mae=m['accuracy_mae'],
        max_response_bias=float(np.max(abs(p[:,:k].mean(axis=0)-h[:,:k].mean(axis=0)))),
        tie_fraction=float(p[:,k].mean()),timeout_fraction=float(p[:,k+1].mean()))


def choice_scores(counts,p,samples,ids):
    # R3 accuracy is the expected fraction of actual correct choices, not the
    # argmax/modal class of a three-sample per-image frequency vector.
    full=metrics(counts,p,samples,ids)
    answer={n:full[n] for n in ('choice_jsd','accuracy_mae','groups','human_matrix','model_matrix',
        'unique_fraction','tie_fraction','timeout_fraction')}
    labels=[group[1] for group in answer['groups']]
    answer['human_balanced_accuracy']=float(np.mean([r[c] for r,c in zip(answer['human_matrix'],labels)]))
    answer['native_expected_balanced_accuracy']=float(np.mean([r[c] for r,c in zip(answer['model_matrix'],labels)]))
    return answer


def choice_gate(new,reference,eligible):
    if set(new)!=set(FIELDS) or set(reference)!=set(FIELDS):raise ValueError('All original choice guards required')
    if any(not np.isfinite(v) or v<0 for v in (*new.values(),*reference.values())):raise ValueError('Finite nonnegative choice metrics required')
    differences={n:float(new[n]-reference[n]) for n in FIELDS}
    return bool(eligible and max(differences.values())<=1e-12),differences


def penalty_for_head(prior,head):
    prior,head=np.asarray(prior,float),np.asarray(head,float)
    if prior.shape!=head.shape or not np.isfinite(head).all() or not np.isfinite(prior).all() or not np.linalg.norm(prior)>0:
        raise ValueError('Finite aligned actual heads required')
    return float(np.sum((head-prior)**2)/np.sum(prior**2))


def native_readout_policy(bank,task):
    policies=[j['decision_readout'] for j in bank['jobs'] if j['task']==task]
    if not policies or any(p!=policies[0] for p in policies):
        raise ValueError('The verified per-task native readout must be identical across shards')
    return dict(policies[0])


def validate_candidate_scope(bank):
    expected={(t,c,g) for t in ('3class','4class') for c in CONTEXTS for g in (.25,.5)}
    actual={(c['task'],c['head_training_context'],c['step_gamma']) for c in bank['candidates']}
    if len(bank['candidates'])!=20 or actual!=expected:
        raise ValueError('Exactly five owned source contexts and two registered amplitudes/task required')


def checked_inputs(reg,task,bank_path):
    check_sources(reg);policy=bound(reg['policy']);geometry=bound(policy['original_observer_geometry'])
    reference_ledger=bound(policy['reference_reporting_ledger']);reference_seal=bound(policy['reference_reporting_TRAIN_review'])
    if (reference_seal['observer_ledger']!=policy['reference_reporting_ledger'] or reference_seal['status']!='verified'
            or reference_seal['held_evaluation_performed'] or reference_ledger['registration']!=policy['original_observer_geometry']):
        raise ValueError('Unchanged independently sealed reference reporting maps required')
    for name,digest in geometry['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Original reference reporting geometry changed')
    protocol,pilot_ids,samples,reference=reference_inputs(geometry,task)
    ledger_task=bound(next(a['result'] for a in reference_ledger['attempts'] if a['task']==task))
    if Path(bank_path).resolve()!=Path(policy['prospective_native_bank']).resolve():raise ValueError('Unexpected native bank')
    bank=read(bank_path);execution=bound(policy['native_execution']);design=bound(policy['native_design'])
    if (bank.get('schema')!='rank1_native_step_ownTRAIN_R3_bank_v29' or bank['status']!='verified'
            or bank['collector_sha256']!=reg['native_source_sha256']['tools/collect_native_step.py']
            or bank['jobs_manifest_sha256']!=execution['jobs_manifest']['sha256'] or bank['native_data_paths']!=10080
            or len(bank['jobs'])!=6 or any(j['status']!='verified' for j in bank['jobs'])):
        raise ValueError('All10080paths and independent source/spike/device proofs required')
    for name,digest in reg['native_source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Native interpretation source changed')
    cpu_review=bound(policy['CPU_source_review']);cpu_inputs=bound(cpu_review['inputs']);task_input=bound(cpu_inputs['tasks'][task])
    capref=design['tasks'][task]['manifest'];capsule_manifest=bound(capref)
    capsule_manifest=dict(capsule_manifest,_local_manifest_path=capref['path'])
    validate_candidate_scope(bank)
    return protocol,pilot_ids,samples,reference['reference'],ledger_task,bank,task_input,capsule_manifest


def context_inputs(task,fold,human,all_pilot_ids,samples,ref,oldtask,bank,CPU_input,capsule_manifest,gamma):
    if gamma not in (.25,.5):raise ValueError('Only the two registered new amplitudes may be scored')
    gamma_id={.25:'g025',.5:'g050'}[gamma]
    name='source_'+str(fold['fold']);k=int(task[0]);sources={samples[i]['source_id'] for i in all_pilot_ids}
    train,proof=own_pilot_rows(human,fold,'source',sources)
    old=next(c for c in oldtask['contexts'] if c['name']==name)
    if proof!=old['TRAIN_proof']:raise ValueError('Reference ownTRAIN row/source signature differs')
    entry=next(c for c in bank['candidates'] if c['task']==task and c['head_training_context']==name and c['step_gamma']==gamma)
    fullname=name+'__native_step_'+gamma_id;c=capsule_manifest['contexts'][fullname]
    if (entry['context']!=fullname or entry['candidate']['evidence_case']!=fullname or c['gamma']!=gamma or c['gamma_id']!=gamma_id
            or entry['candidate']['mapping_sha256']!=c['mapping_sha256'] or not c['independently_TRAIN_probe_qualified']
            or c['ownTRAIN_signature_sha256']!=proof['original_ownTRAIN_signature']
            or c['pilot_TRAIN_signature_sha256']!=proof['pilot_TRAIN_signature']
            or c['allowed_TRAIN_source_ids']!=proof['source_ids']):raise ValueError('Wrong ownTRAIN human head or mapping')
    ids=[i for i in all_pilot_ids if samples[i]['source_id'] in set(proof['source_ids'])]
    if entry['image_indices']!=ids or entry['native_repeats_per_image']!=3 or bind(entry['endpoint_path'])['sha256']!=entry['endpoint_sha256']:
        raise ValueError('Native source/image/R3 scope changed')
    new=read_native(entry['endpoint_path']);baseline=[r for r in ref['rows'] if r['index'] in set(ids)]
    # Only head identity may differ. Sensory gain/clock and intrinsic/readout
    # parameters are exactly those of the reference, with actual paired slots.
    setting=dict(entry['candidate'])
    for field in ('id','mapping_sha256','evidence_case'):setting[field]=ref['candidate'][field]
    if setting!=ref['candidate']:raise ValueError('A Wang parameter changed in a connector-only test')
    policy=native_readout_policy(bank,task)
    p,lookup,_=frequencies(new,ids,samples,k,policy);rp,old_lookup,_=frequencies(baseline,ids,samples,k,policy)
    for key,row in lookup.items():
        oldrow=old_lookup[key]
        if any(row[f]!=oldrow[f] for f in ('index','repeat','source_id','label','noise_level','slot','native_seed')):
            raise ValueError('Actual native paired stream differs')
    counts=human_counts(train,samples,k);cpu=next(c for c in CPU_input['contexts'] if c['name']==name)
    if cpu['TRAIN_proof']!=proof or bind(cpu['targets']['path'])!=cpu['targets']:raise ValueError('Learned head ownTRAIN origin changed')
    with np.load(cpu['targets']['path'],allow_pickle=False) as data:np.testing.assert_array_equal(counts[all_pilot_ids],data['full'])
    scores={'candidate':choice_scores(counts,p,samples,ids),'reference':choice_scores(counts,rp,samples,ids)}
    fields={arm:choice_fields(v,k) for arm,v in scores.items()}
    allowed,differences=choice_gate(fields['candidate'],fields['reference'],entry['readout_eligible'])
    oldmap=bound(old['models']['reference']['TRAIN_result']);record=oldmap['calibrations']['parametric']['training']
    np.testing.assert_allclose(scores['reference']['human_matrix'],record['human_response_matrix'],rtol=0,atol=1e-12)
    np.testing.assert_allclose(scores['reference']['model_matrix'],record['native_response_matrix'],rtol=0,atol=1e-12)
    if abs(scores['reference']['choice_jsd']-record['choice_jsd'])>1e-12 or abs(scores['reference']['accuracy_mae']-record['accuracy_mae'])>1e-12:
        raise ValueError('Reused reference reporter is not these exact actual R3 choices')
    prior=CPU_input['features']['prior']
    if bind(prior['path'])!=prior:raise ValueError('Original visual head changed')
    original=np.load(prior['path'],allow_pickle=False)
    # The learned head is separately bound in the explicitly supervised
    # transport; the original visual mapping is never overwritten.
    design_path=Path(capsule_manifest['_local_manifest_path']) if '_local_manifest_path' in capsule_manifest else None
    if design_path is None:raise ValueError('Bound local supervised capsule location required')
    headpath=design_path.parent/c['head_path']
    if sha(headpath)!=c['mapping_sha256']:raise ValueError('Transported numerical head changed')
    penalty=penalty_for_head(original,np.load(headpath,allow_pickle=False))
    if abs(penalty-c['squared_relative_head_step'])>1e-12:raise ValueError('Prospective model penalty changed')
    return dict(name=name,gamma=gamma,gamma_id=gamma_id,train=train,TRAIN_proof=proof,old=old,native=new,candidate=entry['candidate'],
        native_endpoint=bind(entry['endpoint_path']),native_eligible=entry['readout_eligible'],
        choice_gate_passed=allowed,choice_guard_differences=differences,choice_scores=scores,
        head_complexity_penalty=penalty,source_head=dict(mapping_sha256=c['mapping_sha256'],head_training_context=name,step_gamma=gamma))
