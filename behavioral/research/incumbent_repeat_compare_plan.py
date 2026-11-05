"""Paired missing R1/R2 for two LOCKED K4t5 sensory precision conditions.

Static v1 R0/repeat contracts are invoked unchanged. This is a separately
registered comparison of a1 and a1.5, not a new grid or a final R10 claim.
"""
from copy import deepcopy
from behavioral.pilot.common import fingerprint
from behavioral.research import incumbent_repeat_plan as static
from behavioral.research import incumbent_precision_plan as precision
from behavioral.research.incumbent_repeat_plan import load_capsule,NATIVE_SEED,PARENT_PHASE

STAGE='goal34_paired_K4t5_a1_a1p5_missing_repeat_confirmation'
DATA_PHASE='goal34_K4t5_paired_precision_additional_repeat_images'
CURRENT_PHASE='paired_confirmation_current_a1_R0_anchor'
VARIANCE_ANCHOR_PHASE='paired_confirmation_current_a1p5_R0_anchor'
BACKEND='two_gpu_incumbent_repeat_compare_v34'
AMPLITUDES=(1.,1.5)


def extend(static_plan,variance_anchor):
    static.dispatch(static_plan)
    if static_plan['task']!='4class':raise ValueError('Only fixed K4t5 comparison authorized')
    a1=deepcopy(static_plan['candidates'][0])
    measured=precision.extend(static_plan['base_plan'],1.5,static_plan['current_input_anchor'])
    a15=deepcopy(measured['candidates'][0])
    anchor=deepcopy(variance_anchor['batch'])
    if (anchor['setting']!=a15 or variance_anchor['mapping_sha256']!=a15['mapping_sha256']
            or a1['mapping_sha256']!=a15['mapping_sha256']):
        raise ValueError('a1.5 anchor must be the already measured same-head same-circuit condition')
    retained=dict(a15['circuit'],sensory_event_scale=1.)
    if retained!=a1['circuit']:raise ValueError('Comparison changed an intrinsic/input parameter besides native event scale')
    for slot,item in enumerate(anchor['items']):
        if item is not None and (item.get('repeat')!=0 or item.get('expected_slot')!=slot
                or item.get('split')!='test_noisy' or 'control' in item):
            raise ValueError('a1.5 technical R0 replay cannot become an extra data repetition')
    batches=deepcopy(static_plan['batches'][:7]);batches[6]['phase']=CURRENT_PHASE
    anchor.update(index=7,phase=VARIANCE_ANCHOR_PHASE);batches.append(anchor)
    points=[a1,a15]
    for point in points:
        for source in static_plan['batches'][7:]:
            b=deepcopy(source);b.update(index=len(batches),setting=deepcopy(point),phase=DATA_PHASE)
            batches.append(b)
    p=deepcopy(static_plan)
    p.update(stage=STAGE,native_execution=BACKEND,batches=batches,candidates=points,
        static_plan=static_plan,variance_input_anchor=variance_anchor,
        parameter_order=[],changed_parameters=[],frozen_precision_conditions=list(AMPLITUDES),
        case_labels={a1['id']:'a1',a15['id']:'a1p5'},model_selected_in_this_block=False,
        point=dict(method='paired_frozen_a1_a1p5_missing_repeat_confirmation',parameters={},
            fixed_identities=[p['id'] for p in points]),
        observer_fitting=False,human_outcomes_included=False,held_human_outcomes_used=False,
        controls_scope='a1 nominal controls replayed; independent matching a1.5 R0 nominal control proof is reused, not new independent controls.',
        native_random_policy='Same originalseed2026110201; each image uses cachedR10 rotated slot for its repeat. Competing precision conditions share paired(seed,slot)streams.',
        final_R10_confirmation=False,goal_complete=False)
    p['coverage'].update(scope=STAGE,native_data_paths=1440,noisy_images=720,
        candidate_ids=[p['id'] for p in points],native_conditions_per_image=2,
        native_repeats_per_image_per_condition=1,native_repeats_per_image=1,
        reused_R0_paths_per_condition=720,new_R1_R2_union_paths_across_jobs=2880,
        full_R3_union_paths_both_conditions=4320,final_R10_confirmation=False)
    p['plan_sha256']=fingerprint({n:v for n,v in p.items() if n!='plan_sha256'})
    return p


def make_plan(capsule,task,spec):
    if set(spec)!={'static_design','variance_anchor'} or task!='4class':
        raise ValueError('Explicit new paired comparison design required')
    base=static.make_plan(capsule,task,spec['static_design'])
    return extend(base,spec['variance_anchor'])


def dispatch(plan):
    expected=extend(plan['static_plan'],plan['variance_input_anchor'])
    if plan!=expected:raise ValueError('Paired case/model/repeat/slot/seed/canonical plan changed')
    if len(plan['batches'])!=80:raise ValueError('Eight technical plus seventy-two actual canonical batches required')
    return dict(batches_by_gpu={str(g):list(range(g,len(plan['batches']),2)) for g in (0,1)},
        replay_batch_index=2,replay_owner=0,parent_anchor_batch_index=3,current_anchor_batch_index=6,
        variance_anchor_batch_index=7,native_plan_sha256=plan['plan_sha256'])


def native_seed_for_job(job):
    dispatch(job['native_plan'])
    if job['native_seed']!=NATIVE_SEED:raise ValueError('Keep original physicalseed, rotate registered slots only')
    return NATIVE_SEED


def reconstruct_plan(job,capsule):
    if (job.get('incumbent_repeat_compare_v34') is not True or job.get('incumbent_repeat_v34') is True
            or job.get('snn_training') is not False or job.get('human_data_uploaded') is not False
            or job.get('connector_weights_changed') is not False or job.get('recurrent_fitting') is not False
            or job.get('coupling_fitting') is not False or job.get('required_GPU_workers')!=2
            or job.get('native_execution')!=BACKEND or job.get('tasks')!=['4class']):
        raise ValueError('Separate immutable paired precision repetition job required')
    result=make_plan(capsule,'4class',job['incumbent_repeat_compare_design'])
    if result!=job['native_plan']:raise ValueError('Registered paired K4 precision plan differs')
    return result
