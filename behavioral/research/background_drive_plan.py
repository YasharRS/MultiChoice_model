"""One prespecified intrinsic factor with exact old sensory inputs and slots."""
from copy import deepcopy
from behavioral.pilot.common import fingerprint
from behavioral.pilot.gpu import validate_plan
from behavioral.research.current_noisy_r10 import make_plan as reference_plan,NATIVE_SEED
from decision.extended import ExtendedCircuit

STAGE='native_background_drive'
DATA_PHASE='background_drive_noisy_R1'
BACKEND='two_gpu_background_drive_v1'
SETTINGS=(.975,1.025)


def checked_scale(value,*,reference=False):
    if type(value) not in (int,float) or value not in (SETTINGS+(1.,) if reference else SETTINGS):
        raise ValueError('Only registered background coefficients are permitted')
    return float(value)


def input_setting(candidate,scale):
    scale=checked_scale(scale,reference=True)
    if candidate['circuit']!=ExtendedCircuit().to_dict():
        raise ValueError('The unchanged current full-Wang reference is required')
    if any(n in candidate for n in ('background_drive','input_reliability','input_compression','sensory_variability')):
        raise ValueError('Do not combine physical intervention families')
    result=deepcopy(candidate)
    result.update(id={1.:'bg-reference',.975:'bg0975',1.025:'bg1025'}[scale],
        background_drive=dict(scale=scale),circuit=ExtendedCircuit(background_scale=scale).to_dict())
    return result


def make_plan(capsule,task,candidate):
    if (task not in ('3class','4class') or candidate.get('evidence_case')!='causal-kernel'
            or candidate.get('window_ms')!=1000. or candidate.get('contrast')!=1.
            or candidate.get('gain')!={'3class':16.,'4class':8.}[task]):
        raise ValueError('Preserve the exact current frozen sensory/readout reference')
    original=reference_plan(capsule,task,candidate,shard_index=0,shard_count=1)
    baseline=input_setting(candidate,1.)
    batches=deepcopy(original['batches'][:2])
    for b in batches:b['setting']=deepcopy(baseline)
    anchor=deepcopy(original['batches'][2]);anchor.update(index=2,phase='baseline_anchor',setting=deepcopy(baseline))
    batches.append(anchor)
    items={}
    for batch in original['batches'][2:]:
        for slot,item in enumerate(batch['items']):
            if item is not None and item['repeat']==0:
                if item['index'] in items or item['expected_slot']!=slot:raise ValueError('Ambiguous paired reference slot')
                items[item['index']]=deepcopy(item)
    if set(items)!=set(range(180*int(task[0]))):raise ValueError('Every presented noisy image is required')
    buckets={s:[] for s in range(20)}
    for _,item in sorted(items.items()):buckets[item['expected_slot']].append(item)
    candidates=[input_setting(candidate,s) for s in SETTINGS]
    for setting in candidates:
        for source in original['batches'][:2]:
            control=deepcopy(source);control.update(index=len(batches),setting=deepcopy(setting));batches.append(control)
        # This is a technical response-sensitivity check on the same old input,
        # not an extra human observation or an independent neural repetition.
        effect=deepcopy(anchor);effect.update(index=len(batches),phase='parameter_effect_anchor',setting=deepcopy(setting));batches.append(effect)
        for offset in range(max(map(len,buckets.values()))):
            values=[None]*20
            for slot,bucket in buckets.items():
                if offset<len(bucket):values[slot]=dict(bucket[offset],role='background_drive_R1')
            batches.append(dict(index=len(batches),phase=DATA_PHASE,setting=deepcopy(setting),items=values))
    plan=dict(schema='human_pilot_native_plan_v1',stage=STAGE,task=task,seed=1729,neural_seed=NATIVE_SEED,
        batch_size=20,human_outcomes_included=False,sensory_kind='prepared_evidence_capsule',
        batches=batches,candidates=candidates,reference_candidate=deepcopy(candidate),
        reference_unsharded_plan_sha256=original['plan_sha256'],
        coverage=dict(scope='all_presented_noisy_background_drive_R1',noisy_images=len(items),
            source_images=36*int(task[0]),clean_images_simulated=0,native_repeats_per_image=1,
            conditions=[c['id'] for c in candidates],native_data_paths=2*len(items),
            technical_anchor_paths=sum(i is not None for i in anchor['items'])*3,
            full_presented_stimulus_coverage=True,final_R10_confirmation=False),
        stream_pairing='Reference repeat0 seed/physical slot for every image; common native streams across coefficients. No extra sensory randomness.',
        independence='Twenty independent full2000-neuron circuits/device. Different images reuse slot streams; effect/concurrent replay anchors are not new data.',
        native_execution=BACKEND,parameter_order=['background_scale'],goal_complete=False,independent_final_test=False)
    plan['plan_sha256']=fingerprint(plan);dispatch(plan)
    return plan


def dispatch(plan):
    validate_plan(plan)
    if plan['stage']!=STAGE or plan.get('native_execution')!=BACKEND or plan.get('neural_seed')!=NATIVE_SEED:
        raise ValueError('Registered native background-drive stage required')
    reference=plan['reference_candidate'];known={c['id']:c for c in plan['candidates']}
    if set(known)!={'bg0975','bg1025'} or len(plan['candidates'])!=2:raise ValueError('Both registered points exactly once')
    controls={name:[] for name in ['bg-reference',*known]}
    effects=[]
    for b in plan['batches']:
        scale=checked_scale(b['setting']['background_drive']['scale'],reference=True)
        if b['setting']!=input_setting(reference,scale):raise ValueError('A non-background parameter or sensory field changed')
        if b['phase']==DATA_PHASE:
            if b['setting']!=known.get(b['setting']['id']):raise ValueError('The reference is cached, not resimulated as data')
        elif b['phase'] in ('background_control','rotating_control'):
            controls[b['setting']['id']].append(b['phase'])
        elif b['phase']=='baseline_anchor':
            if b['index']!=2 or scale!=1.:raise ValueError('Exact old-spike reference anchor required')
        elif b['phase']=='parameter_effect_anchor':
            if scale==1. or b['items']!=plan['batches'][2]['items']:raise ValueError('Same unchanged input for parameter sensitivity')
            effects.append(b['setting']['id'])
        else:raise ValueError('Undeclared batch phase')
    if (plan['batches'][2]['phase']!='baseline_anchor' or sorted(effects)!=sorted(known)
            or any(sorted(v)!=['background_control','rotating_control'] for v in controls.values())):
        raise ValueError('All reference/candidate technical controls must be retained')
    return dict(batches_by_gpu={str(g):list(range(g,len(plan['batches']),2)) for g in (0,1)},
        replay_batch_index=2,replay_owner=0,native_plan_sha256=plan['plan_sha256'])


def native_seed_for_job(job):
    dispatch(job['native_plan'])
    if type(job.get('native_seed')) is not int or job['native_seed']!=NATIVE_SEED:raise ValueError('Actual paired native seed required')
    return NATIVE_SEED


def reconstruct_plan(job,capsule):
    if (job.get('native_execution')!=BACKEND or job.get('required_GPU_workers')!=2
            or job.get('recurrent_fitting') is not True or job.get('snn_training') is not False
            or job.get('human_data_uploaded') is not False or job.get('varied_intrinsic_dimensions')!=['background_scale']):
        raise ValueError('Only one declared intrinsic parameter may vary')
    native_seed_for_job(job)
    actual=make_plan(capsule,job['tasks'][0],job['native_plan']['reference_candidate'])
    if actual!=job['native_plan']:raise ValueError('Actual coefficient/input/slot plan differs')
    return actual
