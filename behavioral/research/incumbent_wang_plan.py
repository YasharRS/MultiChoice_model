"""Two-arm, separately declared human-TRAIN incumbent Wang comparison."""
from copy import deepcopy
from behavioral.pilot.common import fingerprint
from behavioral.pilot.gpu import validate_plan
from behavioral.research.native_critic_wang_plan import make_plan as visual_plan, candidate_contract
from behavioral.research.current_noisy_r10 import NATIVE_SEED

STAGE='protected_K3_incumbent_paired_Wang_transfer_R3_v29'
DATA_PHASE='incumbent_paired_Wang_TRAIN_R3_images'
BACKEND='two_gpu_protected_incumbent_Wang_transfer_v29'


def visual_projection(setting):
    value=deepcopy(setting);value['evidence_case']='causal-kernel';return value


def make_plan(capsule,reference,settings,owner,image_indices):
    if (capsule.task!='3class' or len(settings)!=2 or settings[0]['evidence_case']!='source_0'
            or settings[1]['evidence_case']!='source_0' or settings[0]['contrast']!=.25
            or settings[0]['gain']!=16. or settings[0]['circuit']!=reference['circuit']
            or len(set(s['id'] for s in settings))!=2 or owner['context']!='source_0'):
        raise ValueError('Protected K3 baseline and one separately registered relative Wang perturbation required')
    cores=[];owners={}
    for setting in settings:
        own=dict(owner,logical_candidate_id=setting['id']);owners[setting['id']]=[own]
        cores.append(visual_plan(capsule,'3class',reference,visual_projection(setting),own,image_indices))
    batches=deepcopy(cores[0]['batches'][:3])
    for setting,core in zip(settings,cores):
        for original in core['batches'][3:]:
            batch=deepcopy(original);batch.update(index=len(batches),setting=deepcopy(setting))
            if batch['phase']=='Wang_critic_guided_GP_R3_images':batch['phase']=DATA_PHASE
            batches.append(batch)
    plan=deepcopy(cores[0]);plan.pop('plan_sha256')
    plan.update(stage=STAGE,batches=batches,candidates=deepcopy(settings),native_execution=BACKEND,
        human_supervised_connector=True,sensory_training_scope='Frozen source_0 human-TRAIN-supervised incumbent, explicitly separate from visual-only W0',
        behavioral_parameter_supervision='Same-ownTRAIN W0 Wang proposal transferred as a preregistered relative perturbation; not an H GP observation',
        selection_policy='Compare both actually measured R3 arms on original ownTRAIN; all5 native choice guards and matched empirical reporting before any promotion; no held selection',
        raw_human_records_included=False,human_outcomes_included=False,absolute_factorial_established=False,
        coverage=dict(scope='protected_K3_source0_incumbent_relative_Wang_paired_R3',image_indices=list(image_indices),
            candidate_ids=[s['id'] for s in settings],candidate_owners=owners,contexts=['source_0'],
            noisy_images=len(image_indices),source_images=len({capsule.samples['test_noisy'][i]['source_id'] for i in image_indices}),
            native_repeats_per_image=3,native_data_paths=6*len(image_indices),logical_context_path_views=6*len(image_indices),
            shared_physical_paths_are_not_extra_repetitions=True,full_presented_noisy_coverage=False,final_R10_confirmation=False))
    plan['plan_sha256']=fingerprint(plan);dispatch(plan);return plan


def dispatch(plan):
    validate_plan(plan)
    if (plan['stage']!=STAGE or plan['native_execution']!=BACKEND or plan['task']!='3class'
            or plan['neural_seed']!=NATIVE_SEED or plan['batch_size']!=20 or len(plan['candidates'])!=2
            or plan['human_supervised_connector'] is not True or plan['human_outcomes_included']
            or plan['raw_human_records_included']):raise ValueError('Explicit incumbent supervised-head scope required')
    coverage=plan['coverage'];settings={s['id']:s for s in plan['candidates']};seen=set();controls=set()
    if set(coverage['candidate_owners'])!=set(settings) or coverage['contexts']!=['source_0']:
        raise ValueError('Extra or foreign adaptive owner')
    for name,s in settings.items():
        owner=coverage['candidate_owners'][name]
        if len(owner)!=1 or s['evidence_case']!='source_0':raise ValueError('One original owner/head per physical arm')
        candidate_contract('3class',plan['reference_candidate'],visual_projection(s),owner[0],coverage['image_indices'])
    for b in plan['batches']:
        if b['index']<3:
            if b['setting']!=plan['reference_candidate'] or b['phase']!=('background_control','rotating_control','baseline_anchor')[b['index']]:
                raise ValueError('Original visual control/raw-anchor changed')
            continue
        name=b['setting']['id']
        if name not in settings or b['setting']!=settings[name]:raise ValueError('Undeclared Wang arm')
        if b['phase'] in ('background_control','rotating_control'):
            key=name,b['phase']
            if key in controls:raise ValueError('Repeated physical control')
            controls.add(key);continue
        if b['phase']!=DATA_PHASE:raise ValueError('Foreign native phase')
        for slot,item in enumerate(b['items']):
            if item is None:continue
            key=name,item['index'],item['repeat']
            if (key in seen or item['index'] not in coverage['image_indices'] or item['repeat'] not in (0,1,2)
                    or item['expected_slot']!=slot or item['split']!='test_noisy' or 'control' in item):
                raise ValueError('Image/noise/slot/repeat mismatch or duplicate native path')
            seen.add(key)
    expected={(s,i,r) for s in settings for i in coverage['image_indices'] for r in (0,1,2)}
    if (seen!=expected or len(seen)!=coverage['native_data_paths'] or len(seen)!=coverage['logical_context_path_views']
            or controls!={(s,c) for s in settings for c in ('background_control','rotating_control')}):
        raise ValueError('Complete two-arm actual R3 required')
    return dict(batches_by_gpu={str(g):list(range(g,len(plan['batches']),2)) for g in (0,1)},
        replay_batch_index=2,replay_owner=0,native_plan_sha256=plan['plan_sha256'])


def native_seed_for_job(job):
    dispatch(job['native_plan'])
    if job.get('native_seed')!=NATIVE_SEED:raise ValueError('Original physical seed changed')
    return NATIVE_SEED


def reconstruct_plan(job,capsule):
    if (job.get('current_incumbent_Wang_transfer_v29') is not True or job.get('current_native_critic_Wang_GP_v29') is not False
            or job.get('current_Wang_BO_initial_v29') is not False or job.get('current_Wang_BO_adaptive_v29') is not False
            or job.get('native_execution')!=BACKEND or job.get('human_supervised_connector') is not True
            or job.get('required_GPU_workers')!=2 or job.get('recurrent_fitting') is not True
            or any(job.get(n) is not False for n in ('snn_training','human_data_uploaded'))):
        raise ValueError('Truthful separate incumbent native scope required')
    spec=job['incumbent_native_design'];p=make_plan(capsule,job['native_plan']['reference_candidate'],spec['settings'],spec['owner'],spec['image_indices'])
    if p!=job['native_plan']:raise ValueError('Frozen incumbent/native plan differs')
    return p
