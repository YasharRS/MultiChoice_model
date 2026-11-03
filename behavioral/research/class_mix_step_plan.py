"""Three outcome-independent native points on the same source0 TRAIN support."""
from copy import deepcopy
from behavioral.pilot.common import fingerprint
from behavioral.pilot.gpu import validate_plan
from behavioral.research.current_noisy_r10 import make_plan as reference_plan,NATIVE_SEED
from behavioral.research.wang_bo_plan import reference_items
from behavioral.research.class_mix_image_plan import physical_reference
from bridge.class_mix_step_capsule import EvidenceCapsule,NAME
from decision.nmda_charge import ExtendedCircuit

STAGE='human_ownTRAIN_native_mix_step_initial_v29'
DATA_PHASE='native_class_mix_step_source0_TRAIN_R3'
BACKEND='two_gpu_class_mix_native_step_R3_v29'


def load_capsule(root,manifest_sha256,task,checkpoint_sha256):
    return EvidenceCapsule(root,manifest_sha256,task,checkpoint_sha256)


def make_plan(capsule,reference,owner,image_indices,point_index):
    if (type(capsule) is not EvidenceCapsule or owner['context']!='source_0'
            or owner['original_ownTRAIN_signature']!=capsule.manifest['original_ownTRAIN_signature']
            or point_index!=capsule.manifest['point_index'] or point_index not in (0,1,2)):
        raise ValueError('Exact original ownTRAIN owner/native point required')
    ids=list(image_indices)
    if len(ids)!=200 or ids!=sorted(set(ids)):raise ValueError('Same immutable200image TRAIN support required')
    original=reference_plan(capsule.base,'4class',reference,shard_index=0,shard_count=1)
    streams=[reference_items(original,r,720) for r in (0,1,2)]
    point=physical_reference(reference)
    point.update(id='K4-native-mix-step-p'+str(point_index),evidence_case=NAME,
        class_mix_strength=capsule.manifest['strength'],contrast=capsule.manifest['contrast'],
        mapping_sha256=capsule.cases[NAME]['mapping_sha256'])
    batches=deepcopy(original['batches'][:3])
    for b in batches:b['setting']=physical_reference(reference)
    batches[2]['phase']='baseline_anchor'
    for b in original['batches'][:2]:
        v=deepcopy(b);v.update(index=len(batches),setting=deepcopy(point));batches.append(v)
    buckets={s:[] for s in range(20)}
    for repeat in (0,1,2):
        for index in ids:
            item=deepcopy(streams[repeat][index]);item['role']='source0_human_TRAIN_native_optimizer_initial_not_held'
            buckets[item['expected_slot']].append(item)
    for offset in range(max(map(len,buckets.values()))):
        items=[buckets[s][offset] if offset<len(buckets[s]) else None for s in range(20)]
        batches.append(dict(index=len(batches),phase=DATA_PHASE,setting=deepcopy(point),items=items))
    plan=dict(schema='human_pilot_native_plan_v1',stage=STAGE,task='4class',seed=1729,
        neural_seed=NATIVE_SEED,batch_size=20,batches=batches,candidates=[point],
        reference_candidate=physical_reference(reference),reference_visual_candidate=deepcopy(reference),
        owner=deepcopy(owner),native_execution=BACKEND,human_outcomes_included=False,
        raw_human_records_included=False,human_supervised_connector=True,
        sensory_kind='prepared_evidence_capsule',sensory_training_scope='source0_human_TRAIN_matrix_direction_actual_native_search',
        Wang_parameters_changed=True,Wang_intrinsic_parameters_changed=False,
        Wang_sensory_parameters_changed=True,connector_weights_changed=True,new_SNN_training=False,
        point='native_step_p'+str(point_index),reference_unsharded_plan_sha256=original['plan_sha256'],
        coverage=dict(scope='source0_TRAIN_native_optimizer_initial_R3',point_index=point_index,
            point_count=3,image_indices=ids,candidate_ids=[point['id']],noisy_images=200,
            native_repeats_per_image=3,native_data_paths=600,logical_context_path_views=600,
            full_presented_noisy_coverage=False,final_R10_confirmation=False),
        stream_pairing='Exact cached reference and previousM1 R0/R1/R2 seed2026110201 and distinct physical slots; technical replays add no data.',
        selection_policy='Original source0 TRAIN only; all five native guards before matched reporting; no held selection.',
        independent_final_test=False,goal_complete=False)
    plan['plan_sha256']=fingerprint(plan);dispatch(plan);return plan


def dispatch(plan):
    validate_plan(plan);c=plan['coverage'];point,=plan['candidates']
    if (plan['task']!='4class' or plan['stage']!=STAGE or plan['native_execution']!=BACKEND
            or plan['neural_seed']!=NATIVE_SEED or plan['Wang_intrinsic_parameters_changed']
            or not plan['Wang_sensory_parameters_changed'] or not plan['human_supervised_connector']
            or plan['new_SNN_training'] or plan['raw_human_records_included']
            or point['circuit']!=ExtendedCircuit().to_dict() or point['evidence_case']!=NAME
            or not 1<=point['class_mix_strength']<=3.5 or not .0625<=point['contrast']<=.5
            or point['gain']!=8. or point['window_ms']!=1000. or c['native_data_paths']!=600):
        raise ValueError('Registered native proposal/full-neuron contract changed')
    seen=set();slots={};controls=set()
    for batch in plan['batches']:
        if batch['index']<3:
            if batch['setting']!=plan['reference_candidate'] or batch['phase']!=('background_control','rotating_control','baseline_anchor')[batch['index']]:
                raise ValueError('Original actual-input replay changed')
            continue
        if batch['setting']!=point:raise ValueError('Foreign native proposal')
        if batch['phase'] in ('background_control','rotating_control'):
            if batch['phase'] in controls:raise ValueError('Duplicated nominal control')
            controls.add(batch['phase']);continue
        if batch['phase']!=DATA_PHASE:raise ValueError('Foreign data phase')
        for slot,item in enumerate(batch['items']):
            if item is None:continue
            key=item['index'],item['repeat']
            if (key in seen or item['index'] not in c['image_indices'] or item['repeat'] not in (0,1,2)
                    or item['expected_slot']!=slot or item['split']!='test_noisy' or 'control' in item):
                raise ValueError('Paired image/repeat/slot/padding mismatch')
            seen.add(key);slots.setdefault(item['index'],set()).add(slot)
    if (seen!={(i,r) for i in c['image_indices'] for r in (0,1,2)}
            or any(len(v)!=3 for v in slots.values()) or controls!={'background_control','rotating_control'}):
        raise ValueError('All600distinct actual native paths required')
    return dict(batches_by_gpu={str(g):list(range(g,len(plan['batches']),2)) for g in (0,1)},
        replay_batch_index=2,replay_owner=0,native_plan_sha256=plan['plan_sha256'])


def native_seed_for_job(job):
    dispatch(job['native_plan'])
    if job['native_seed']!=NATIVE_SEED:raise ValueError('Original physical seed required')
    return NATIVE_SEED


def reconstruct_plan(job,capsule):
    if (not job.get('current_class_mix_step_v29') or job['recurrent_fitting']
            or job['snn_training'] or job['human_data_uploaded'] or job['required_GPU_workers']!=2):
        raise ValueError('Explicit native input/connector-only proposal required')
    spec=job['class_mix_step_design']
    result=make_plan(capsule,spec['reference'],spec['owner'],spec['image_indices'],spec['point_index'])
    if result!=job['native_plan']:raise ValueError('Registered native program differs')
    return result
