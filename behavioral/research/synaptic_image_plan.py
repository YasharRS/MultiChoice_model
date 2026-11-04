"""Registered same-input native sensory-precision initial measurements, per task."""
from copy import deepcopy
from behavioral.pilot.common import fingerprint
from behavioral.pilot.gpu import validate_plan
from behavioral.research.recurrence_image_plan import (make_plan as structural_plan,
    selected_indices,load_capsule,HEADS,NATIVE_SEED)
from decision.extended import ExtendedCircuit as RetainedCircuit
from decision.synaptic_precision import SynapticCircuit

STAGE='mean_matched_sensory_precision_source0_TRAIN_R3_v30'
DATA_PHASE='mean_matched_sensory_precision_source0_TRAIN_R3_images'
BACKEND='two_gpu_sensory_precision_frozen_input_v30'
INITIAL_AMPLITUDES=(1.5,2.5)


def physical_reference(base):
    result=deepcopy(base);p=RetainedCircuit.from_dict(base['circuit'])
    if p!=RetainedCircuit() or set(base['circuit'])-set(p.to_dict()):raise ValueError('Default retained physical circuit required')
    result['circuit']=SynapticCircuit().to_dict();return result


def candidate(task,base,amplitude):
    if amplitude not in INITIAL_AMPLITUDES:raise ValueError('Only the two prospective initial physical amplitudes')
    name='coupling_positive' if task=='3class' else 'causal-kernel';gain,contrast=(16.,.25) if task=='3class' else (8.,1.)
    if (task not in HEADS or base['evidence_case']!=name or base['mapping_sha256']!=HEADS[task][name]
            or base['gain']!=gain or base['contrast']!=contrast or base['window_ms']!=1000.):
        raise ValueError('Exact protected input family/scale/contrast/window required')
    result=physical_reference(base);result.update(id=f'sensory-a{amplitude:g}-K{task[0]}-source0',
        circuit=SynapticCircuit(sensory_event_scale=amplitude).to_dict())
    return result


def make_plan(capsule,task,reference,base,owner,image_indices,amplitude):
    # Reuse only the independently guarded canonical source/repeat/physical-slot
    # allocation. This is a distinct physical model, not a recurrence ablation.
    plan=structural_plan(capsule,task,reference,base,owner,image_indices)
    old_phase=plan['batches'][-1]['phase'];point=candidate(task,base,amplitude)
    for batch in plan['batches']:
        batch['setting']=physical_reference(reference) if batch['index']<3 else deepcopy(point)
        if batch['phase']==old_phase:batch['phase']=DATA_PHASE
        for item in batch['items']:
            if item is not None and item.get('role')=='same_input_source0_TRAIN_true_recurrence_OFF':
                item['role']='same_input_source0_TRAIN_mean_matched_sensory_precision'
    plan.update(stage=STAGE,native_execution=BACKEND,candidates=[point],
        reference_candidate=physical_reference(reference),amplitude=amplitude,
        parameter_order=['sensory_event_scale'],input_mean_matching='physical_rate_gain divided by sensory_event_scale; AMPA remains2ms',
        proposal_kind='registered_initial_native_measurement_not_GP_acquisition',
        limitation='Source0 ownTRAIN pilot, not a final identity or held validation. Future GP histories remain task/context/input/objective specific.')
    coverage=plan['coverage'];coverage.update(scope='source0_current_head_sensory_precision_R3',candidate_ids=[point['id']],
        candidate_owners={point['id']:[dict(owner,logical_candidate_id=point['id'])]})
    plan['plan_sha256']=fingerprint({k:v for k,v in plan.items() if k!='plan_sha256'})
    dispatch(plan);return plan


def dispatch(plan):
    validate_plan(plan);task=plan['task'];c=plan['coverage'];point=candidate(task,plan['fixed_link_candidate'],plan['amplitude'])
    if (plan['stage']!=STAGE or plan['native_execution']!=BACKEND or plan['neural_seed']!=NATIVE_SEED
            or plan['human_outcomes_included'] or plan['raw_human_records_included']
            or plan['human_supervised_connector']!=(task=='3class') or plan['new_SNN_training']
            or plan['connector_weights_changed'] or plan['owner']['context']!='source_0'
            or plan['candidates']!=[point] or c['candidate_ids']!=[point['id']]):
        raise ValueError('Only the registered new physical coefficient on frozen current inputs')
    ids=c['image_indices'];seen=set();slots={};controls=set()
    if not ids or ids!=sorted(set(ids)):raise ValueError('Explicit unique TRAIN support required')
    for batch in plan['batches']:
        if batch['index']<3:
            if (batch['setting']!=plan['reference_candidate'] or batch['setting']['circuit']!=SynapticCircuit().to_dict()
                    or batch['phase']!=('background_control','rotating_control','baseline_anchor')[batch['index']]):
                raise ValueError('Original exact full-native reference replay changed')
            continue
        if batch['setting']!=point:raise ValueError('An undeclared parameter entered a scored batch')
        if batch['phase'] in ('background_control','rotating_control'):
            if batch['phase'] in controls:raise ValueError('Duplicated nominal control')
            controls.add(batch['phase']);continue
        if batch['phase']!=DATA_PHASE:raise ValueError('Foreign scored data phase')
        for slot,item in enumerate(batch['items']):
            if item is None:continue
            key=item['index'],item['repeat']
            if (key in seen or item['index'] not in ids or item['repeat'] not in range(3)
                    or item['expected_slot']!=slot or item['split']!='test_noisy' or 'control' in item):
                raise ValueError('Image/repeat/physical-slot alignment differs')
            seen.add(key);slots.setdefault(item['index'],set()).add(slot)
    if (seen!={(i,r) for i in ids for r in range(3)} or any(len(s)!=3 for s in slots.values())
            or c['native_data_paths']!=len(seen) or controls!={'background_control','rotating_control'}):
        raise ValueError('Complete isolated actualR3 support and both controls required')
    return dict(batches_by_gpu={str(g):list(range(g,len(plan['batches']),2)) for g in (0,1)},
        replay_batch_index=2,replay_owner=0,native_plan_sha256=plan['plan_sha256'])


def native_seed_for_job(job):
    dispatch(job['native_plan'])
    if job['native_seed']!=NATIVE_SEED:raise ValueError('Original paired native seed required')
    return NATIVE_SEED


def reconstruct_plan(job,capsule):
    if (job.get('current_synaptic_image_v30') is not True or job['native_execution']!=BACKEND
            or job['required_GPU_workers']!=2 or job['human_supervised_connector']!=(job['tasks'][0]=='3class')
            or job['snn_training'] or job['human_data_uploaded']):raise ValueError('Explicit sensory-precision scientific scope required')
    spec=job['synaptic_image_design'];plan=make_plan(capsule,job['tasks'][0],spec['reference'],spec['base'],spec['owner'],spec['image_indices'],spec['amplitude'])
    if plan!=job['native_plan']:raise ValueError('Actual registered plan differs')
    return plan
