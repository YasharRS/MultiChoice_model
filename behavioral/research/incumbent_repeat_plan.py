"""Only missing K4t5 repetitions1/2; legacy R1 guards remain unchanged."""
from copy import deepcopy
from behavioral.pilot.common import fingerprint
from behavioral.research import class_shared_coupling_plan as parent
from behavioral.research.class_shared_coupling_plan import load_capsule,NATIVE_SEED,PARENT_PHASE
from behavioral.research.current_noisy_r10 import make_plan as reference_plan
from behavioral.research.wang_bo_plan import reference_items
from decision.extended import ExtendedCircuit

STAGE='goal34_frozen_K4t5_additional_repeat_confirmation'
DATA_PHASE='goal34_incumbent_additional_repeat_images'
CURRENT_PHASE='repeat_confirmation_current_t5_R0_anchor'
BACKEND='two_gpu_incumbent_repeat_confirmation_v34'
REPEATS=(1,2)
FIELDS=('source_id','label','noise_level','index','split')


def original_items(base):
    result={}
    for b in base['batches']:
        if b['phase']!=parent.DATA_PHASE:continue
        for slot,item in enumerate(b['items']):
            if item is None:continue
            if item['repeat']!=0 or item['expected_slot']!=slot or item['index'] in result:
                raise ValueError('Original R0 image/slot ownership changed')
            result[item['index']]=deepcopy(item)
    if set(result)!=set(range(720)):raise ValueError('Original complete K4 R0 required')
    return result


def extend(base,repeat,anchor):
    parent.dispatch(base)
    if base['task']!='4class' or type(repeat) is not int or repeat not in REPEATS:
        raise ValueError('Only missing K4 repeats1/2 are authorized; do not duplicate R0')
    point=deepcopy(base['candidates'][0])
    if point['circuit']['sensory_event_scale']!=1. or point['circuit']['ampa_decay_ms']!=2.:
        raise ValueError('Frozen a1/2ms K4t5 input and circuit required')
    current=deepcopy(anchor['batch'])
    if current['setting']!=point or anchor['mapping_sha256']!=point['mapping_sha256']:
        raise ValueError('Current R0 replay must be the exact selected K4t5 identity')
    for slot,item in enumerate(current['items']):
        if item is not None and (item.get('repeat')!=0 or item.get('expected_slot')!=slot
                or 'control' in item or item.get('split')!='test_noisy'):
            raise ValueError('Technical current anchor cannot add another data repeat')
    batches=deepcopy(base['batches'][:6]);current.update(index=6,phase=CURRENT_PHASE);batches.append(current)
    buckets={s:[] for s in range(20)}
    for i,item in sorted(original_items(base).items()):
        slot=(item['expected_slot']+repeat)%20
        row=dict(item,repeat=repeat,expected_slot=slot,role='fixed_incumbent_missing_native_repeat')
        buckets[slot].append(row)
    for offset in range(max(map(len,buckets.values()))):
        items=[buckets[s][offset] if offset<len(buckets[s]) else None for s in range(20)]
        batches.append(dict(index=len(batches),phase=DATA_PHASE,setting=deepcopy(point),items=items))
    p=deepcopy(base)
    p.update(stage=STAGE,native_execution=BACKEND,batches=batches,base_plan=base,
        additional_repeat=repeat,current_input_anchor=anchor,connector_weights_changed=False,
        point=dict(base['point'],method='frozen_K4t5_missing_repeat_confirmation'),
        parameter_order=[],changed_parameters=[],model_selected_in_this_block=False,
        confirmation_scope='Only one previously unmeasured additional native stream per720images. R0 is reused, never rerun as data.',
        stream_pairing='Same seed2026110201; referenceR10 slot=(R0slot+repeat)%20. Different images reuse(seed,slot)streams.',
        observer_fitting=False,held_human_outcomes_used=False,goal_complete=False)
    p['coverage'].update(scope=STAGE,native_data_paths=720,native_repeats_per_image=1,
        registered_additional_repeat=repeat,final_R10_confirmation=False)
    p['plan_sha256']=fingerprint({n:v for n,v in p.items() if n!='plan_sha256'})
    return p


def make_plan(capsule,task,spec):
    if set(spec)!={'base_design','repeat','current_anchor'} or task!='4class':
        raise ValueError('Explicit separate fixed K4 repetition design required')
    base=parent.make_plan(capsule,task,spec['base_design'])
    plan=extend(base,spec['repeat'],spec['current_anchor'])
    reference=deepcopy(spec['base_design']['reference_candidate']);reference['circuit']=ExtendedCircuit().to_dict()
    full=reference_plan(capsule.base,task,reference,shard_index=0,shard_count=1)
    exact=reference_items(full,spec['repeat'],720)
    for b in plan['batches']:
        if b['phase']!=DATA_PHASE:continue
        for slot,item in enumerate(b['items']):
            if item is None:continue
            original=exact[item['index']]
            if (any(item[n]!=original[n] for n in (*FIELDS,'repeat','expected_slot'))
                    or slot!=original['expected_slot']):
                raise ValueError('Fresh repetition differs from exact cached reference stream placement')
    plan['reference_unsharded_R10_plan_sha256']=full['plan_sha256']
    plan['plan_sha256']=fingerprint({n:v for n,v in plan.items() if n!='plan_sha256'})
    return plan


def dispatch(plan):
    expected=extend(plan['base_plan'],plan['additional_repeat'],plan['current_input_anchor'])
    expected['reference_unsharded_R10_plan_sha256']=plan['reference_unsharded_R10_plan_sha256']
    expected['plan_sha256']=fingerprint({n:v for n,v in expected.items() if n!='plan_sha256'})
    if plan!=expected:raise ValueError('Registered repeat, model, old R0 slots, clock or canonical plan changed')
    return dict(batches_by_gpu={str(g):list(range(g,len(plan['batches']),2)) for g in (0,1)},
        replay_batch_index=2,replay_owner=0,parent_anchor_batch_index=3,current_anchor_batch_index=6,
        native_plan_sha256=plan['plan_sha256'])


def native_seed_for_job(job):
    dispatch(job['native_plan'])
    if job['native_seed']!=NATIVE_SEED:raise ValueError('Original paired physical seed required; rotate slots only')
    return NATIVE_SEED


def reconstruct_plan(job,capsule):
    if (job.get('incumbent_repeat_v34') is not True or job.get('snn_training') is not False
            or job.get('human_data_uploaded') is not False or job.get('connector_weights_changed') is not False
            or job.get('recurrent_fitting') is not False or job.get('coupling_fitting') is not False
            or job.get('required_GPU_workers')!=2 or job.get('native_execution')!=BACKEND):
        raise ValueError('Separate frozen identity additional-repeat execution required')
    actual=make_plan(capsule,'4class',job['incumbent_repeat_design'])
    if job['tasks']!=['4class'] or actual!=job['native_plan']:raise ValueError('Actual fixed K4 repeat differs')
    return actual
