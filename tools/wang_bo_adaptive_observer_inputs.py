"""Actual adaptive Wang paths with explicit, indivisible ownTRAIN ownership."""
from pathlib import Path
from copy import deepcopy
from behavioral.pilot.common import read,sha
from tools.fit_wang_bo_observers import checked_inputs as initial_inputs
from tools.fit_pooled_observation import read_native
from tools.check_native_precision_metrics import frequencies
from tools.kaggle_parallel_vision import write_json

ROOT=Path(__file__).resolve().parents[1]
CONTEXTS={f'{g}_{i}' for g in ('source','subject') for i in range(5)}

def bind(p):return dict(path=str(Path(p).resolve()),sha256=sha(p))

def bound(b):
    if bind(b['path'])!=b:raise ValueError('Immutable adaptive observer input changed')
    return read(b['path'])

def owned_view(bank,task,context,proof):
    """No fallback to another context head/point even if it has a better score."""
    if task not in ('3class','4class') or context not in CONTEXTS:raise ValueError('Unregistered task/context')
    views=bank['logical_context_views'];keys=[(v['task'],v['context']) for v in views]
    if len(keys)!=20 or set(keys)!={(t,c) for t in ('3class','4class') for c in CONTEXTS}:raise ValueError('Exactly one logical owner in all20contexts required')
    view=next(v for v in views if (v['task'],v['context'])==(task,context))
    if (view['original_ownTRAIN_signature']!=proof['original_ownTRAIN_signature']
            or view['pilot_TRAIN_signature']!=proof['pilot_TRAIN_signature']):raise ValueError('Own original/pilot TRAIN signatures differ')
    members=[v for v in bank['physical_candidates'] if v['task']==task and v['candidate']['id']==view['physical_group_id']]
    if len(members)!=1:raise ValueError('Physical owner point missing/duplicated')
    member=members[0]
    if (any(view[n]!=member[n] for n in ('candidate','endpoint_path','endpoint_sha256','readout_eligible','native_repeats_per_image'))
            or not any(all(owner[n]==view[n] for n in ('context','logical_candidate_id','original_ownTRAIN_signature','pilot_TRAIN_signature')) for owner in member['owners'])):
        raise ValueError('Logical view does not own this identical physical simulation')
    return deepcopy(view)

def checked_inputs(reg,task,bank_path):
    policy=bound(reg['policy']);oldreg=bound(policy['observer_geometry']);priorplan=bound(bound(policy['initial_observer_ledger'])['plan'])
    for n,digest in oldreg['source_sha256'].items():
        if sha(ROOT/n)!=digest:raise ValueError('Registered common initial/reference source changed')
    seal=bound(policy['initial_TRAIN_review'])
    if seal['observer_ledger']!=policy['initial_observer_ledger'] or seal['status'] not in ('verified','verified_available_invalid_preserved') or seal['held_evaluation_performed']:
        raise ValueError('Independently sealed unchanged common observers required')
    protocol,ids,samples,arms=initial_inputs(oldreg,task,priorplan['candidate_bank'])
    if Path(bank_path).resolve()!=Path(policy['prospective_native_bank']).resolve():raise ValueError('Unexpected adaptive native bank')
    bank=read(bank_path);jobs=bound(policy['jobs_manifest'])
    if (bank.get('schema')!='native_Wang_context_GP_bank_v29' or bank['status']!='verified'
            or bank['collector_sha256']!=reg['collector_sha256'] or bank['jobs_manifest_sha256']!=policy['jobs_manifest']['sha256']
            or bank['native_data_paths']!=9000 or len(bank['physical_candidates'])!=14
            or len(bank['jobs'])!=6 or any(v['status']!='verified' for v in bank['jobs'])):
        raise ValueError('Full independently verified physical native bank required')
    for n,digest in reg['native_source_sha256'].items():
        if sha(ROOT/n)!=digest:raise ValueError('Verified native collector/source changed')
    job=next(j for j in jobs['jobs'] if j['tasks']==[task]);adaptive={}
    for member in bank['physical_candidates']:
        if member['task']!=task:continue
        if (member['image_indices']!=ids or member['native_repeats_per_image']!=3
                or sha(member['endpoint_path'])!=member['endpoint_sha256']):raise ValueError('Actual adaptive support/path bytes changed')
        rows=read_native(member['endpoint_path']);frequencies(rows,ids,samples,int(task[0]),job['decision_readout'])
        adaptive[member['candidate']['id']]=dict(rows=rows,eligible=member['readout_eligible'],candidate=member['candidate'],endpoint=bind(member['endpoint_path']))
    return protocol,ids,samples,arms,adaptive,bank

def context_arms(bank,adaptive,task,name,proof,initial_arms):
    view=owned_view(bank,task,name,proof);arm=view['logical_candidate_id'];info=deepcopy(adaptive[view['physical_group_id']])
    if arm in initial_arms:raise ValueError('Adaptive ID overwrites a common initial/reference identity')
    result=dict(initial_arms);result[arm]=info
    return result,arm,view
