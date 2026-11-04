"""Single qualified kinetic perturbation, exact protected head and cachedR3 slots."""
from copy import deepcopy
from pathlib import Path
from behavioral.pilot.common import fingerprint
from behavioral.pilot.gpu import validate_plan
from decision.synaptic_precision import SynapticCircuit

STAGE='exact_protected_kinetic_source0_TRAIN_R3_v30'
DATA_PHASE='exact_protected_kinetic_source0_TRAIN_R3_images'
BACKEND='two_gpu_exact_protected_kinetic_image_v30'
NATIVE_SEED=2026110201
HEAD='9506e75dee5b07623b66fcde7646c6b8a285ff5203bb350a0c99e801ed1f8591'
POINT=dict(id='K3_N120',task='3class',changed={'tau_nmda_ms':120.})


def load_capsule(root,manifest_sha256,task,checkpoint_sha256):
    from bridge.incumbent_wang_capsule import EvidenceCapsule
    if task!='3class':raise ValueError('Only the independently qualified exact K3 head is registered here')
    return EvidenceCapsule(root,manifest_sha256,task,checkpoint_sha256)


def make_plan(parent,paired_paths):
    if parent['task']!='3class' or parent['candidates'][0]['id']!='incumbent-K3-source0-baseline':
        raise ValueError('Exact original protected-head layout required')
    old_id=parent['candidates'][0]['id'];base=deepcopy(parent['candidates'][0])
    if base['evidence_case']!='source_0' or base['gain']!=16. or base['contrast']!=.25 or base['window_ms']!=1000.:
        raise ValueError('Protected sensory input must remain unchanged')
    base.update(id=POINT['id'],mapping_sha256=HEAD,circuit=SynapticCircuit(**POINT['changed']).to_dict())
    batches=[]
    for b in parent['batches']:
        if b['index']>=3 and b['setting']['id']!=old_id:continue
        row=deepcopy(b);row['index']=len(batches)
        if b['index']<3:row['setting']['circuit']=SynapticCircuit().to_dict()
        else:
            row['setting']=deepcopy(base)
            if row['phase'] not in ('background_control','rotating_control'):
                row['phase']=DATA_PHASE
                for item in row['items']:
                    if item is not None:item['role']='ownTRAIN_exact_protected_kinetic_R3'
        batches.append(row)
    owner=deepcopy(parent['coverage']['candidate_owners'][old_id][0]);owner['logical_candidate_id']=POINT['id']
    plan=dict(schema=parent['schema'],stage=STAGE,task='3class',seed=1729,neural_seed=2026110201,batch_size=20,
        batches=batches,candidates=[base],reference_candidate=deepcopy(batches[0]['setting']),native_execution=BACKEND,
        human_outcomes_included=False,raw_human_records_included=False,human_supervised_connector=True,
        sensory_training_scope='Frozen independently qualified humanTRAIN source0 head9506; no relearning',
        connector_weights_changed=False,new_SNN_training=False,parameter_order=['tau_nmda_ms'],point=POINT,
        paired_reference_support=[{n:p[n] for n in ('index','repeat','slot','source_id','label','noise_level','native_seed')} for p in paired_paths],
        owner=owner,coverage=dict(scope='exact_protected_source0_kinetic_R3',image_indices=parent['coverage']['image_indices'],
            candidate_ids=[POINT['id']],candidate_owners={POINT['id']:[owner]},contexts=['source_0'],noisy_images=135,
            source_images=27,native_repeats_per_image=3,native_data_paths=405,logical_context_path_views=405,
            full_presented_noisy_coverage=False,final_R10_confirmation=False),
        legacy_parent_alias_resolved_by_bound_capsule=True,human_fit_accepted=False,goal_complete=False)
    plan['plan_sha256']=fingerprint(plan);dispatch(plan);return plan


def dispatch(plan):
    validate_plan(plan)
    point=plan['candidates'][0];c=plan['coverage'];seen={};controls=set()
    if (len(plan['candidates'])!=1 or len(plan['paired_reference_support'])!=405
        or plan['stage']!=STAGE or plan['native_execution']!=BACKEND or plan['task']!='3class'
        or plan['neural_seed']!=2026110201 or plan['point']!=POINT or plan['human_outcomes_included']
        or plan['raw_human_records_included'] or not plan['human_supervised_connector']
        or plan['connector_weights_changed'] or plan['new_SNN_training'] or plan['owner']['context']!='source_0'
        or point['mapping_sha256']!=HEAD or point['circuit']!=SynapticCircuit(**POINT['changed']).to_dict()
        or (point['id'],point['evidence_case'],point['gain'],point['contrast'],point['window_ms'])!=('K3_N120','source_0',16.,.25,1000.)):
        raise ValueError('Only prospective N120 on exact protectedK3 head/input allowed')
    for batch in plan['batches']:
        if batch['index']<3:
            if (batch['setting']!=plan['reference_candidate'] or batch['setting']['circuit']!=SynapticCircuit().to_dict()
                or batch['phase']!=('background_control','rotating_control','baseline_anchor')[batch['index']]):
                raise ValueError('Original visual/default raw replay must remain unchanged')
            continue
        if batch['setting']!=point:raise ValueError('An undeclared candidate entered a native path')
        if batch['phase'] in ('background_control','rotating_control'):
            if batch['phase'] in controls:raise ValueError('Duplicated physical control')
            controls.add(batch['phase']);continue
        if batch['phase']!=DATA_PHASE:raise ValueError('Foreign scored phase')
        for slot,item in enumerate(batch['items']):
            if item is None:continue
            key=item['index'],item['repeat']
            if (key in seen or item['expected_slot']!=slot or item['split']!='test_noisy'
                or item['index'] not in c['image_indices'] or item['repeat'] not in (0,1,2) or 'control' in item):
                raise ValueError('Image/repeat/physical slot alignment changed')
            seen[key]=dict(index=item['index'],repeat=item['repeat'],slot=slot,source_id=item['source_id'],
                           label=item['label'],noise_level=item['noise_level'],native_seed=2026110201)
    expected={(p['index'],p['repeat']):p for p in plan['paired_reference_support']}
    if (seen!=expected or len(seen)!=405 or c['native_data_paths']!=405 or controls!={'background_control','rotating_control'}):
        raise ValueError('Exact complete cached pairedR3 support required')
    return dict(batches_by_gpu={str(g):list(range(g,len(plan['batches']),2)) for g in (0,1)},
                replay_batch_index=2,replay_owner=0,native_plan_sha256=plan['plan_sha256'])


def native_seed_for_job(job):
    dispatch(job['native_plan'])
    if job['native_seed']!=2026110201:raise ValueError('Paired original seed required')
    return 2026110201


def reconstruct_plan(job,capsule):
    if (not job.get('current_protected_kinetic_image_v30') or job['required_GPU_workers']!=2
        or job['snn_training'] or job['human_data_uploaded'] or not job['human_supervised_connector']
        or capsule.cases['source_0']['mapping_sha256']!=HEAD):raise ValueError('Explicit exact frozen humanTRAIN head required')
    spec=job['protected_kinetic_image_design'];plan=make_plan(spec['parent_plan'],spec['paired_paths'])
    if plan!=job['native_plan']:raise ValueError('Registered canonical image plan changed')
    return plan
