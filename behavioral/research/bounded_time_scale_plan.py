"""Four prospective intrinsic points on one qualified fixed input head.

The cached reference's original three physical streams and slots are retained.
No new bridge training, human targets or fictitious repetitions are introduced.
"""
from copy import deepcopy
from behavioral.pilot.common import fingerprint
from behavioral.pilot.gpu import validate_plan
from behavioral.research.native_aware_plan import make_plan as coupling_plan
from behavioral.research.current_noisy_r10 import NATIVE_SEED
from decision.extended import ExtendedCircuit

STAGE='qualified_K3_head_Wang_time_scale_source0_R3_v29'
DATA_PHASE='qualified_head_intrinsic_time_scale_TRAIN_R3_images'
BACKEND='two_gpu_qualified_head_Wang_time_scale_v29'
HEAD='80dac5c591ea3201765031cd3f090da826952cc6c764b9999ab938924a483405'
POINTS={'E15':(15.,100.),'E30':(30.,100.),'N75':(20.,75.),'N150':(20.,150.)}


def candidate(base,point):
    if (point not in POINTS or base['evidence_case']!='coupling_positive'
            or base['mapping_sha256']!=HEAD or base['gain']!=16.
            or base['contrast']!=.25 or base['window_ms']!=1000.
            or base['circuit']!=ExtendedCircuit().to_dict()):
        raise ValueError('Exact qualified positive head and default Wang required')
    tau,nmda=POINTS[point]
    result=deepcopy(base)
    result.update(id='time-K3-source0-'+point,
                  circuit=ExtendedCircuit(excitatory_tau_ms=tau,tau_nmda_ms=nmda).to_dict())
    return result


def make_plan(capsule,reference,base,owner,image_indices,point_ids):
    if not point_ids or len(point_ids)>2 or len(set(point_ids))!=len(point_ids):
        raise ValueError('One or two distinct preregistered points per notebook')
    old_owner=dict(owner,logical_candidate_id=base['id'])
    template=coupling_plan(capsule,reference,base,old_owner,image_indices)
    candidates=[candidate(base,p) for p in point_ids]
    batches=deepcopy(template['batches'][:3])
    for point in candidates:
        for old in template['batches'][3:]:
            batch=deepcopy(old)
            batch.update(index=len(batches),setting=deepcopy(point))
            if batch['phase'] not in ('background_control','rotating_control'):
                batch['phase']=DATA_PHASE
                for item in batch['items']:
                    if item is not None:item['role']='fixed_qualified_head_time_scale_sensitivity_R3'
            batches.append(batch)
    plan=deepcopy(template)
    plan.pop('plan_sha256')
    plan.update(stage=STAGE,native_execution=BACKEND,batches=batches,candidates=candidates,
        fixed_link_candidate=deepcopy(base),time_scale_point_ids=list(point_ids),
        parameter_order=['excitatory_tau_ms','tau_nmda_ms'],bounds=[[5.,60.],[20.,300.]],
        Wang_parameters_changed=True,connector_weights_changed=False,
        sensory_training_scope='Previously qualified human-TRAIN prior and fixed bounded modifier; no new link training',
        behavioral_parameter_supervision='Prospective intrinsic sensitivity controls; ownTRAIN selection only after native verification',
        selection_policy='Source0 only; same actual positive-head R3 baseline and unchanged five choice guards/J',
        adaptive_proposals_started=False)
    coverage=plan['coverage']
    coverage.update(scope='source0_fixed_qualified_head_intrinsic_time_scale_R3',
        candidate_ids=[c['id'] for c in candidates],
        candidate_owners={c['id']:[dict(owner,logical_candidate_id=c['id'])] for c in candidates},
        native_data_paths=405*len(candidates),logical_context_path_views=405*len(candidates))
    plan['plan_sha256']=fingerprint(plan)
    dispatch(plan)
    return plan


def dispatch(plan):
    validate_plan(plan)
    if (plan['stage']!=STAGE or plan['native_execution']!=BACKEND or plan['task']!='3class'
            or plan['neural_seed']!=NATIVE_SEED or plan['batch_size']!=20
            or plan['human_outcomes_included'] or plan['raw_human_records_included']
            or not plan['human_supervised_connector'] or not plan['Wang_parameters_changed']
            or plan['connector_weights_changed'] or plan['new_SNN_training']):
        raise ValueError('Explicit fixed-link/full-neuron intrinsic sensitivity scope required')
    points=plan['time_scale_point_ids']
    if (not points or len(points)>2 or len(set(points))!=len(points)
            or plan['candidates']!=[candidate(plan['fixed_link_candidate'],p) for p in points]):
        raise ValueError('An unregistered point, head or input parameter changed')
    coverage=plan['coverage'];cases={c['id']:c for c in plan['candidates']}
    if set(coverage['candidate_owners'])!=set(cases):
        raise ValueError('Every point needs its own original source0 ownership')
    for name,owners in coverage['candidate_owners'].items():
        if (len(owners)!=1 or owners[0]['context']!='source_0'
                or owners[0]['logical_candidate_id']!=name):
            raise ValueError('Foreign context or duplicated logical ownership')
    ids=coverage['image_indices']
    if len(ids)!=135 or ids!=sorted(set(ids)):
        raise ValueError('Original135ownTRAINimage support required')
    seen={name:set() for name in cases};controls={name:set() for name in cases}
    for batch in plan['batches']:
        if batch['index']<3:
            if (batch['setting']!=plan['reference_candidate']
                    or batch['phase']!=('background_control','rotating_control','baseline_anchor')[batch['index']]):
                raise ValueError('Original visual controls/raw anchor changed')
            continue
        name=batch['setting']['id']
        if name not in cases or batch['setting']!=cases[name]:
            raise ValueError('Unregistered full-Wang/input combination')
        if batch['phase'] in ('background_control','rotating_control'):
            if batch['phase'] in controls[name]:raise ValueError('Repeated nominal control')
            controls[name].add(batch['phase']);continue
        if batch['phase']!=DATA_PHASE:raise ValueError('Foreign native phase')
        for slot,item in enumerate(batch['items']):
            if item is None:continue
            key=item['index'],item['repeat']
            if (key in seen[name] or item['index'] not in ids or item['repeat'] not in (0,1,2)
                    or item['expected_slot']!=slot or item['split']!='test_noisy' or 'control' in item):
                raise ValueError('Wrong image, slot, padding or repeated stream')
            seen[name].add(key)
    expected={(i,r) for i in ids for r in (0,1,2)}
    if (any(v!=expected for v in seen.values())
            or any(v!={'background_control','rotating_control'} for v in controls.values())
            or coverage['native_data_paths']!=405*len(cases)
            or coverage['logical_context_path_views']!=405*len(cases)):
        raise ValueError('Complete actualR3 and controls for every point required')
    return dict(batches_by_gpu={str(g):list(range(g,len(plan['batches']),2)) for g in (0,1)},
                replay_batch_index=2,replay_owner=0,native_plan_sha256=plan['plan_sha256'])


def native_seed_for_job(job):
    dispatch(job['native_plan'])
    if job['native_seed']!=NATIVE_SEED:raise ValueError('Original paired neural seed required')
    return NATIVE_SEED


def reconstruct_plan(job,capsule):
    if (job.get('current_Wang_time_scale_v29') is not True or job.get('recurrent_fitting') is not True
            or job.get('native_execution')!=BACKEND or job.get('required_GPU_workers')!=2
            or job.get('human_supervised_connector') is not True
            or any(job.get(n) is not False for n in ('snn_training','human_data_uploaded',
                'current_native_aware_coupling_v29','current_incumbent_Wang_transfer_v29',
                'current_native_critic_Wang_GP_v29','current_Wang_BO_initial_v29','current_Wang_BO_adaptive_v29'))):
        raise ValueError('Truthful intrinsic sensitivity scope required')
    spec=job['time_scale_design']
    actual=make_plan(capsule,job['native_plan']['reference_candidate'],spec['fixed_link_candidate'],
                     spec['owner'],spec['image_indices'],spec['point_ids'])
    if actual!=job['native_plan']:raise ValueError('Registered source, point or stream plan changed')
    return actual
