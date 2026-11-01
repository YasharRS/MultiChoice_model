"""Controlled input variability on every presented image, with paired streams.

The unchanged reference is actual repeat0 of the verified R10 bank. Technical
replays use a separately bound old batch and are never counted as new data.
Only source identities and scheduled slots enter planning, not human outcomes.
"""
from __future__ import annotations
from copy import deepcopy
from behavioral.pilot.common import fingerprint
from behavioral.pilot.gpu import validate_plan
from behavioral.research.current_noisy_r10 import make_plan as reference_plan,NATIVE_SEED
from bridge.shared_variability_capsule import checked_spec

STAGE='shared_sensory_variability'
DATA_PHASE='shared_variability_noisy_R1'
BACKEND='two_gpu_shared_variability_v1'
SENSORY_SEED=20261102


def input_setting(candidate,spec):
    spec=checked_spec(spec)
    if spec['seed']!=SENSORY_SEED:raise ValueError('Keep the preregistered sensory seed')
    result=deepcopy(candidate)
    if 'sensory_variability' in result:raise ValueError('Do not nest a sensory intervention')
    result.update(id='sv-'+spec['condition']+'-'+format(spec['relative_sigma'],'.8g'),sensory_variability=spec)
    return result


def make_plan(capsule,task,candidate,specs):
    if (task not in ('3class','4class') or candidate.get('evidence_case')!='causal-kernel'
            or candidate.get('window_ms')!=1000. or candidate.get('contrast')!=1.
            or candidate.get('gain')!=({'3class':16.,'4class':8.}.get(task))):
        raise ValueError('The current reference drive remains fixed')
    specs=[checked_spec(s) for s in specs]
    if not specs or any(s['condition']=='unchanged' for s in specs):
        raise ValueError('The unchanged scored reference is cached, not resimulated')
    candidates=[input_setting(candidate,s) for s in specs]
    if len({c['id'] for c in candidates})!=len(candidates):raise ValueError('Duplicate input condition')
    reference=reference_plan(capsule,task,candidate,shard_index=0,shard_count=1)
    baseline=input_setting(candidate,dict(condition='unchanged',relative_sigma=0.,seed=SENSORY_SEED))
    batches=deepcopy(reference['batches'][:2])
    for b in batches:b['setting']=deepcopy(baseline)
    anchor=deepcopy(reference['batches'][2]);anchor.update(index=2,phase='baseline_anchor',setting=deepcopy(baseline))
    batches.append(anchor)
    items={}
    for batch in reference['batches'][2:]:
        for slot,item in enumerate(batch['items']):
            if item is not None and item['repeat']==0:
                if item['index'] in items or item['expected_slot']!=slot:raise ValueError('Reference repeat0 slot is ambiguous')
                items[item['index']]=deepcopy(item)
    k=int(task[0])
    if set(items)!=set(range(180*k)):raise ValueError('All actual presented noisy images required')
    buckets={s:[] for s in range(20)}
    for index,item in sorted(items.items()):buckets[item['expected_slot']].append(item)
    for setting in candidates:
        for offset in range(max(map(len,buckets.values()))):
            values=[None]*20
            for slot,bucket in buckets.items():
                if offset<len(bucket):values[slot]=dict(bucket[offset],role='input_variability_R1')
            batches.append(dict(index=len(batches),phase=DATA_PHASE,setting=deepcopy(setting),items=values))
    plan=dict(schema='human_pilot_native_plan_v1',stage=STAGE,task=task,seed=1729,
        neural_seed=NATIVE_SEED,batch_size=20,human_outcomes_included=False,
        sensory_kind='prepared_evidence_capsule',batches=batches,candidates=candidates,
        reference_candidate=deepcopy(candidate),reference_unsharded_plan_sha256=reference['plan_sha256'],
        coverage=dict(scope='all_presented_noisy_input_variability_R1',noisy_images=180*k,
            source_images=36*k,clean_images_simulated=0,native_repeats_per_image=1,
            conditions=[c['id'] for c in candidates],native_data_paths=180*k*len(candidates),
            technical_anchor_paths=sum(i is not None for i in anchor['items']),
            controls_bypass_visual_variability=True,final_R10_confirmation=False),
        stream_pairing='Actual reference repeat0 seed/physical slot retained per image across conditions; images reuse native slot streams.',
        independence='Sensory draws keyed by source/noise/repeat/class name. Technical replays and controls are not extra image repetitions.',
        native_execution=BACKEND,goal_complete=False,independent_final_test=False)
    plan['plan_sha256']=fingerprint(plan);dispatch(plan);return plan


def dispatch(plan):
    validate_plan(plan)
    if plan['stage']!=STAGE or plan.get('native_execution')!=BACKEND or plan.get('neural_seed')!=NATIVE_SEED:
        raise ValueError('Explicit paired input-variability stage required')
    reference=plan['reference_candidate'];known={c['id']:c for c in plan['candidates']}
    if not known or len(known)!=len(plan['candidates']):raise ValueError('Distinct registered conditions required')
    for batch in plan['batches']:
        setting=deepcopy(batch['setting']);spec=checked_spec(setting.pop('sensory_variability'))
        setting['id']=reference['id']
        if setting!=reference:raise ValueError('The circuit, connector, gain, contrast and window remain fixed')
        if batch['phase']==DATA_PHASE:
            if batch['setting']!=known.get(batch['setting']['id']):raise ValueError('Unregistered scored input')
            if spec['condition']=='unchanged':raise ValueError('Cached unchanged paths cannot become new trials')
        elif batch['phase'] not in ('background_control','rotating_control','baseline_anchor') or spec['condition']!='unchanged':
            raise ValueError('Technical controls/anchor use explicit unchanged deterministic inputs')
    if (len(plan['batches'])<4 or plan['batches'][2]['phase']!='baseline_anchor'
            or any(b['phase']=='baseline_anchor' for b in plan['batches'][3:])):
        raise ValueError('One separate technical old-input anchor required')
    indices=list(range(len(plan['batches'])))
    return dict(batches_by_gpu={str(g):indices[g::2] for g in (0,1)},replay_batch_index=2,
        replay_owner=0,native_plan_sha256=plan['plan_sha256'])


def native_seed_for_job(job):
    dispatch(job['native_plan'])
    if type(job.get('native_seed')) is not int or job['native_seed']!=NATIVE_SEED:
        raise ValueError('Actual baseline native seed required for paired simulations')
    return NATIVE_SEED


def reconstruct_plan(job,capsule):
    if (job.get('native_execution')!=BACKEND or job.get('required_GPU_workers')!=2
            or job.get('recurrent_fitting') is not False or job.get('snn_training') is not False
            or job.get('human_data_uploaded') is not False):raise ValueError('Frozen full-Wang private input experiment required')
    native_seed_for_job(job)
    plan=job['native_plan']
    actual=make_plan(capsule,job['tasks'][0],plan['reference_candidate'],
                     [c['sensory_variability'] for c in plan['candidates']])
    if actual!=plan:raise ValueError('Actual image/slot/condition plan changed')
    return actual
