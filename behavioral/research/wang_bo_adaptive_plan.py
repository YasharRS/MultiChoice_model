"""Own-context Bayesian proposals; deduplicate physics, never human histories.

If two contexts independently propose the identical physical model, simulate
it once and retain both logical owners. Shared paths are not extra independent
repetitions. A context may only select its own suggestion or common initial
points/reference, never another context's outcome-dependent suggestion.
"""
from copy import deepcopy
import re
from behavioral.pilot.common import fingerprint
from behavioral.pilot.gpu import validate_plan
from behavioral.research.current_noisy_r10 import make_plan as reference_plan,NATIVE_SEED
from behavioral.research.wang_bo_plan import reference_items,selected_indices,PARAMETERS,BOUNDS
from decision.extended import ExtendedCircuit

STAGE='native_Wang_ownTRAIN_factored_GP_R3_v29'
DATA_PHASE='Wang_context_GP_R3_images'
BACKEND='two_gpu_native_Wang_factored_GP_v29'
CONTEXTS=tuple(f'{g}_{i}' for g in ('source','subject') for i in range(5))

def physical_groups(task,logical):
    if task not in ('3class','4class') or sorted(e['context'] for e in logical)!=sorted(CONTEXTS):raise ValueError('One independently proposed model in every original context required')
    groups={}
    for entry in logical:
        candidate=deepcopy(entry['candidate']);logical_id=candidate.pop('id');full=fingerprint(dict(task=task,setting=candidate));name='gp'+task[0]+'-'+full[:12]
        owner=dict(context=entry['context'],logical_candidate_id=logical_id,original_ownTRAIN_signature=entry['original_ownTRAIN_signature'],pilot_TRAIN_signature=entry['pilot_TRAIN_signature'])
        for key in ('original_ownTRAIN_signature','pilot_TRAIN_signature'):
            if not re.fullmatch('[0-9a-f]{64}',owner[key]):raise ValueError('Explicit original/pilot training signatures required')
        if name not in groups:groups[name]=dict(id=name,physical_sha256=full,setting=dict(candidate,id=name),owners=[])
        if groups[name]['setting']!=dict(candidate,id=name) or groups[name]['physical_sha256']!=full:raise ValueError('Physical fingerprint collision')
        groups[name]['owners'].append(owner)
    return [dict(groups[n],owners=sorted(groups[n]['owners'],key=lambda o:o['context'])) for n in sorted(groups)]

def validate_groups(task,reference,groups):
    if not 3<=len(groups)<=10 or [g['id'] for g in groups]!=sorted({g['id'] for g in groups}):raise ValueError('Three nonempty distinct physical shards/task required')
    logical=[]
    for g in groups:
        c=g['setting'];expected=deepcopy(reference);expected.update(id=c['id'],gain=c['gain'],contrast=c['contrast'])
        if not reference['gain']/4<=c['gain']<=reference['gain']*2 or not 1/16<=c['contrast']<=1:raise ValueError('Outside registered sensory domain')
        p=c['circuit']
        if not 1.4<=p['w_plus']<=1.9 or not .75<=p['inhibition_scale']<=1.25:raise ValueError('Outside registered intrinsic domain')
        expected['circuit']=ExtendedCircuit.from_dict(dict(reference['circuit'],w_plus=p['w_plus'],inhibition_scale=p['inhibition_scale'])).to_dict()
        if c!=expected or g['id']!=c['id'] or not g['owners']:raise ValueError('Non-registered physics/empty logical ownership')
        for o in g['owners']:
            logical.append(dict(context=o['context'],candidate=dict(c,id=o['logical_candidate_id']),original_ownTRAIN_signature=o['original_ownTRAIN_signature'],pilot_TRAIN_signature=o['pilot_TRAIN_signature']))
    if physical_groups(task,logical)!=groups:raise ValueError('Owners or deduplicated physics changed')

def make_plan(capsule,task,reference,groups,shard_index,shard_count=3):
    if shard_count!=3 or shard_index not in (0,1,2) or reference['gain']!={'3class':16.,'4class':8.}[task]:raise ValueError('Exact paired task/reference/three-shard allocation required')
    validate_groups(task,reference,groups);base=reference_plan(capsule,task,reference,shard_index=0,shard_count=1)
    streams=[reference_items(base,r,len(capsule.samples['test_noisy'])) for r in (0,1,2)];ids=selected_indices(capsule)
    if any(len({streams[r][i]['expected_slot'] for r in (0,1,2)})!=3 for i in ids):raise ValueError('Three independent actual reference slots per image required')
    batches=deepcopy(base['batches'][:3]);batches[2]['phase']='baseline_anchor';assigned=groups[shard_index::3]
    for group in assigned:
        candidate=group['setting']
        for control in base['batches'][:2]:
            b=deepcopy(control);b.update(index=len(batches),setting=deepcopy(candidate));batches.append(b)
        buckets={s:[] for s in range(20)}
        for repeat in (0,1,2):
            for i in ids:
                item=dict(streams[repeat][i],role='ownTRAIN_factored_GP_paired_R3');buckets[item['expected_slot']].append(item)
        for offset in range(max(map(len,buckets.values()))):
            batches.append(dict(index=len(batches),phase=DATA_PHASE,setting=deepcopy(candidate),items=[buckets[s][offset] if offset<len(buckets[s]) else None for s in range(20)]))
    logical=sum(len(g['owners']) for g in assigned)
    plan=dict(schema='human_pilot_native_plan_v1',stage=STAGE,task=task,seed=1729,neural_seed=NATIVE_SEED,batch_size=20,
        batches=batches,candidates=[deepcopy(g['setting']) for g in assigned],physical_groups=deepcopy(groups),
        reference_candidate=deepcopy(reference),reference_unsharded_plan_sha256=base['plan_sha256'],native_execution=BACKEND,
        human_outcomes_included=False,raw_human_records_included=False,human_supervised_connector=False,
        sensory_kind='prepared_evidence_capsule',sensory_training_scope='fixed_visual_TRAIN_only_reference_connector',
        behavioral_parameter_supervision='Local ownTRAIN summaries; raw human outcomes/targets are not uploaded',
        parameter_order=list(PARAMETERS),bounds=[list(b) for b in BOUNDS],
        coverage=dict(scope='ownTRAIN_factored_GP_pilot_R3',shard_index=shard_index,shard_count=3,candidate_ids=[g['id'] for g in assigned],
            candidate_owners={g['id']:deepcopy(g['owners']) for g in assigned},image_indices=ids,source_images=12*len(capsule.classes),noisy_images=len(ids),
            native_repeats_per_image=3,native_data_paths=len(assigned)*len(ids)*3,logical_context_path_views=logical*len(ids)*3,
            shared_physical_paths_are_not_extra_repetitions=True,full_presented_noisy_coverage=False,final_R10_confirmation=False),
        stream_pairing='Same actual reference seed2026110201/repeats0/1/2/rotated slots; images and parameter cases share streams. Logical owners of identical physics share paths, not extra replications.',
        controls='Perphysicalmodel nominal background/rotating-preference; first3canonical batches retain exact reference controls and old raw-image replay.',
        selection_policy='Each context may use only its own adaptive suggestion plus common outcome-independent initial points/reference. Physical deduplication never grants another context permission to use a suggestion.',
        adaptive_proposals_started=True,goal_complete=False,independent_final_test=False)
    plan['plan_sha256']=fingerprint(plan);dispatch(plan);return plan

def dispatch(plan):
    validate_plan(plan)
    if plan['stage']!=STAGE or plan['native_execution']!=BACKEND or plan['neural_seed']!=NATIVE_SEED or plan['human_outcomes_included'] or plan['human_supervised_connector']:raise ValueError('Explicit human-free frozen-connector adaptive scope required')
    c=plan['coverage'];groups=plan['physical_groups'];reference=plan['reference_candidate'];validate_groups(plan['task'],reference,groups)
    expected=groups[c['shard_index']::3]
    if c['shard_count']!=3 or [g['setting'] for g in expected]!=plan['candidates'] or c['candidate_owners']!={g['id']:g['owners'] for g in expected}:raise ValueError('Physical allocation/logical owners changed')
    known={g['id']:g['setting'] for g in expected};seen=set();controls={n:set() for n in known}
    for b in plan['batches']:
        if b['index']<3:
            if b['setting']!=reference or b['phase']!=('background_control','rotating_control','baseline_anchor')[b['index']]:raise ValueError('Old reference controls/replay changed')
            continue
        if b['setting']!=known.get(b['setting']['id']):raise ValueError('Unregistered physical candidate')
        name=b['setting']['id']
        if b['phase'] in ('background_control','rotating_control'):
            if b['phase'] in controls[name]:raise ValueError('Repeated physical control')
            controls[name].add(b['phase']);continue
        if b['phase']!=DATA_PHASE:raise ValueError('Unexpected adaptive data phase')
        for slot,item in enumerate(b['items']):
            if item is None:continue
            key=name,item['index'],item['repeat']
            if key in seen or item['index'] not in c['image_indices'] or item['repeat'] not in (0,1,2) or item['expected_slot']!=slot or item['split']!='test_noisy' or 'control' in item:raise ValueError('Adaptive image/stream/slot duplicated or changed')
            seen.add(key)
    required={(n,i,r) for n in known for i in c['image_indices'] for r in (0,1,2)}
    if seen!=required or len(seen)!=c['native_data_paths'] or any(v!={'background_control','rotating_control'} for v in controls.values()):raise ValueError('Complete physical data and controls required')
    if c['logical_context_path_views']!=sum(len(g['owners']) for g in expected)*len(c['image_indices'])*3:raise ValueError('Logical views cannot add physical repetitions')
    return dict(batches_by_gpu={str(g):list(range(g,len(plan['batches']),2)) for g in (0,1)},replay_batch_index=2,replay_owner=0,native_plan_sha256=plan['plan_sha256'])

def native_seed_for_job(job):
    dispatch(job['native_plan'])
    if job.get('native_seed')!=NATIVE_SEED:raise ValueError('Exact paired seed required')
    return NATIVE_SEED

def reconstruct_plan(job,capsule):
    if (job.get('current_Wang_BO_adaptive_v29') is not True or job.get('current_Wang_BO_initial_v29') is not False
        or job.get('native_execution')!=BACKEND or job.get('required_GPU_workers')!=2 or job.get('recurrent_fitting') is not True
        or any(job.get(n) is not False for n in ('snn_training','human_data_uploaded','human_supervised_connector'))):raise ValueError('Truthful full-native ownTRAIN GP stage required')
    p=job['native_plan'];c=p['coverage'];groups=job['bo_design']['physical_groups'][job['tasks'][0]]
    actual=make_plan(capsule,job['tasks'][0],p['reference_candidate'],groups,c['shard_index'],c['shard_count'])
    if actual!=p:raise ValueError('Adaptive source/parameters/owners/input/slots changed')
    return actual
