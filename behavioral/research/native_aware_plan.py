"""One bounded K3 coupling point; fixed Wang, original actual R3 streams."""
from copy import deepcopy
import re
from behavioral.pilot.common import fingerprint
from behavioral.pilot.gpu import validate_plan
from behavioral.research.native_critic_wang_plan import make_plan as visual_plan,candidate_contract
from behavioral.research.current_noisy_r10 import NATIVE_SEED

STAGE='bounded_native_aware_K3_link_source0_R3_v29'
DATA_PHASE='bounded_coupling_TRAIN_paired_R3_images'
BACKEND='two_gpu_bounded_native_aware_link_v29'


def projection(setting,reference):
    value=deepcopy(setting);value['evidence_case']='causal-kernel';value['mapping_sha256']=reference['mapping_sha256'];return value


def contract(reference,candidate,owner,ids):
    expected=deepcopy(reference)
    expected.update(id=candidate['id'],evidence_case=candidate['evidence_case'],mapping_sha256=candidate['mapping_sha256'],contrast=.25)
    if (candidate!=expected or candidate['evidence_case'] not in ('coupling_positive','coupling_negative')
            or not re.fullmatch('[0-9a-f]{64}',candidate['mapping_sha256'])):
        raise ValueError('Only one bounded new head; all Wang parameters/gain/window fixed')
    candidate_contract('3class',reference,projection(candidate,reference),owner,ids)


def make_plan(capsule,reference,candidate,owner,image_indices):
    contract(reference,candidate,owner,image_indices)
    case=capsule.coupling_manifest['cases'][candidate['evidence_case']]
    if (case['mapping_sha256']!=candidate['mapping_sha256'] or case['id']!=candidate['id']
            or image_indices!=capsule.coupling_manifest['native_image_indices']):raise ValueError('Wrong actual coupling hash or scope')
    plan=visual_plan(capsule,'3class',reference,projection(candidate,reference),owner,image_indices)
    plan=deepcopy(plan);plan.pop('plan_sha256')
    for batch in plan['batches'][3:]:
        batch['setting']=deepcopy(candidate)
        if batch['phase']=='Wang_critic_guided_GP_R3_images':batch['phase']=DATA_PHASE
        for item in batch['items']:
            if item is not None and 'control' not in item:item['role']='bounded_new_head_actual_paired_R3'
    plan.update(stage=STAGE,native_execution=BACKEND,candidates=[deepcopy(candidate)],human_supervised_connector=True,
        sensory_training_scope='Protectedhuman-TRAINbasehead pluspredeclaredsmalloffdiagonalmodifier; newexplicitcapsule/hash',
        behavioral_parameter_supervision='Twohuman-blindopposedSobol couplingdirections; actualownTRAINJ afterphysicalverification',
        parameter_order=[f'off_diagonal_{i}' for i in range(6)],bounds=[[-.05,.05] for _ in range(6)],
        Wang_parameters_changed=False,new_SNN_training=False,adaptive_proposals_started=False,
        selection_policy='Source0only; pairedcachedHbaselineR3 andoriginal5choiceguards/J; nohelperorheldselection',
        raw_human_records_included=False,human_outcomes_included=False,absolute_factorial_established=False)
    coverage=plan['coverage'];coverage.update(scope='source0_bounded_link_actual_paired_R3',
        candidate_ids=[candidate['id']],candidate_owners={candidate['id']:[deepcopy(owner)]})
    plan['plan_sha256']=fingerprint(plan);dispatch(plan);return plan


def dispatch(plan):
    validate_plan(plan)
    if (plan['stage']!=STAGE or plan['native_execution']!=BACKEND or plan['task']!='3class'
            or plan['neural_seed']!=NATIVE_SEED or plan['batch_size']!=20 or len(plan['candidates'])!=1
            or not plan['human_supervised_connector'] or plan['human_outcomes_included'] or plan['raw_human_records_included']
            or plan['Wang_parameters_changed'] or plan['new_SNN_training']):raise ValueError('Explicit bounded-head/full-circuit scope required')
    candidate=plan['candidates'][0];coverage=plan['coverage'];owners=coverage['candidate_owners']
    if set(owners)!={candidate['id']} or len(owners[candidate['id']])!=1:raise ValueError('No foreign owner or duplicated logical data')
    contract(plan['reference_candidate'],candidate,owners[candidate['id']][0],coverage['image_indices'])
    seen=set();controls=set()
    for batch in plan['batches']:
        if batch['index']<3:
            if batch['setting']!=plan['reference_candidate'] or batch['phase']!=('background_control','rotating_control','baseline_anchor')[batch['index']]:
                raise ValueError('Original visual raw replay/reference controls changed')
            continue
        if batch['setting']!=candidate:raise ValueError('Unregistered input mapping or circuit')
        if batch['phase'] in ('background_control','rotating_control'):
            if batch['phase'] in controls:raise ValueError('Repeated nominal control')
            controls.add(batch['phase']);continue
        if batch['phase']!=DATA_PHASE:raise ValueError('Foreign native phase')
        for slot,item in enumerate(batch['items']):
            if item is None:continue
            key=item['index'],item['repeat']
            if (key in seen or item['index'] not in coverage['image_indices'] or item['repeat'] not in (0,1,2)
                    or item['expected_slot']!=slot or item['split']!='test_noisy' or 'control' in item):
                raise ValueError('Image/source/noise/repeat/slot misalignment')
            seen.add(key)
    if (seen!={(i,r) for i in coverage['image_indices'] for r in (0,1,2)} or len(seen)!=405
            or coverage['native_data_paths']!=405 or coverage['logical_context_path_views']!=405
            or controls!={'background_control','rotating_control'}):raise ValueError('Complete actual R3 required')
    return dict(batches_by_gpu={str(g):list(range(g,len(plan['batches']),2)) for g in (0,1)},
                replay_batch_index=2,replay_owner=0,native_plan_sha256=plan['plan_sha256'])


def native_seed_for_job(job):
    dispatch(job['native_plan'])
    if job['native_seed']!=NATIVE_SEED:raise ValueError('Original paired neural streams required')
    return NATIVE_SEED


def reconstruct_plan(job,capsule):
    if (job.get('current_native_aware_coupling_v29') is not True or job.get('required_GPU_workers')!=2
            or job.get('native_execution')!=BACKEND or job.get('recurrent_fitting') is not False
            or job.get('human_supervised_connector') is not True
            or any(job.get(n) is not False for n in ('snn_training','human_data_uploaded','current_incumbent_Wang_transfer_v29',
                'current_native_critic_Wang_GP_v29','current_Wang_BO_initial_v29','current_Wang_BO_adaptive_v29'))):
        raise ValueError('Truthful new-link, fixed-Wang scope required')
    spec=job['native_aware_design'];plan=make_plan(capsule,job['native_plan']['reference_candidate'],spec['candidate'],spec['owner'],spec['image_indices'])
    if plan!=job['native_plan']:raise ValueError('Declared model/input plan changed')
    return plan
