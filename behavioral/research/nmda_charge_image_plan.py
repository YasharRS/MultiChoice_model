"""Prospective isolated-area-matched NMDA test on frozen, paired image inputs."""
from copy import deepcopy
from behavioral.pilot.common import fingerprint
from behavioral.pilot.gpu import validate_plan
from behavioral.research.current_noisy_r10 import make_plan as reference_plan, NATIVE_SEED
from behavioral.research.wang_bo_plan import reference_items
from decision.extended import ExtendedCircuit as RetainedCircuit
from decision.nmda_charge import ExtendedCircuit

STAGE = 'NMDA_area75_fixed_input_ownTRAIN_R3_v29'
DATA_PHASE = 'NMDA_area75_paired_ownTRAIN_R3_images'
BACKEND = 'two_gpu_NMDA_area75_frozen_input_v29'
SCALE = 1.3294215237444917
HEADS = {'3class': {
    'coupling_positive': '80dac5c591ea3201765031cd3f090da826952cc6c764b9999ab938924a483405',
    'causal-kernel': '5ffa78db6547a7ff901ca5dfc5dcf4091ecf6da2a2b2f945a61b69ef8ea50d67'},
    '4class': {'causal-kernel': '03ab44a8d98c7a2e80d1847a450060a20842b4130fb01264c744c8b1fd7bc14c'}}


def load_capsule(root, manifest_sha256, task, checkpoint_sha256):
    if task == '3class':
        from bridge.native_aware_capsule import EvidenceCapsule
    elif task == '4class':
        from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule as EvidenceCapsule
    else:
        raise ValueError('Only the two declared frozen task interfaces')
    return EvidenceCapsule(root, manifest_sha256, task, checkpoint_sha256)


def physical_reference(setting):
    result = deepcopy(setting)
    if setting['circuit'] != RetainedCircuit().to_dict():
        raise ValueError('Unchanged retained default parameters required')
    result['circuit'] = ExtendedCircuit().to_dict()
    return result


def candidate(task, base, point='75'):
    gain, contrast = (16., .25) if task == '3class' else (8., 1.)
    if (base['evidence_case'] not in HEADS[task]
            or base['mapping_sha256'] != HEADS[task][base['evidence_case']]
            or base['gain'] != gain or base['contrast'] != contrast or base['window_ms'] != 1000.):
        raise ValueError('Frozen current task head, gain, contrast and duration required')
    if point not in ('75', '100') or point == '100' and (task != '3class' or base['evidence_case'] != 'causal-kernel'):
        raise ValueError('Only the qualified point and the missing matched visual reference cell')
    result = physical_reference(base)
    result.update(id='nmda-area'+point+'-K'+task[0]+'-'+base['evidence_case']+'-source0',
                  circuit=ExtendedCircuit(tau_nmda_ms=float(point),
                      nmda_conductance_scale=SCALE if point == '75' else 1.).to_dict())
    return result


def make_plan(capsule, task, reference, base, owner, image_indices, point='75'):
    if task not in HEADS or owner['context'] != 'source_0':
        raise ValueError('Each pilot has one declared original source0 owner')
    ids = list(image_indices)
    samples = capsule.samples['test_noisy']
    if not ids or ids != sorted(set(ids)) or any(not 0 <= i < len(samples) for i in ids):
        raise ValueError('Explicit immutable ownTRAIN image support required')
    if task == '3class' and ids != capsule.coupling_manifest['native_image_indices']:
        raise ValueError('Original qualified positive-head support changed')
    if base['mapping_sha256'] != capsule.cases[base['evidence_case']]['mapping_sha256']:
        raise ValueError('Frozen current task head differs from the capsule')
    original = reference_plan(capsule, task, reference, shard_index=0, shard_count=1)
    streams = [reference_items(original, r, len(samples)) for r in (0, 1, 2)]
    point_id = point
    point = candidate(task, base, point_id)
    batches = deepcopy(original['batches'][:3])
    for b in batches:
        b['setting'] = physical_reference(reference)
    batches[2]['phase'] = 'baseline_anchor'
    for b in original['batches'][:2]:
        control = deepcopy(b)
        control.update(index=len(batches), setting=deepcopy(point))
        batches.append(control)
    buckets = {slot: [] for slot in range(20)}
    for repeat in (0, 1, 2):
        for i in ids:
            item = dict(streams[repeat][i], role='fixed_head_NMDA_area75_ownTRAIN_R3')
            buckets[item['expected_slot']].append(item)
    for offset in range(max(map(len, buckets.values()))):
        items = [buckets[s][offset] if offset < len(buckets[s]) else None for s in range(20)]
        batches.append(dict(index=len(batches), phase=DATA_PHASE, setting=deepcopy(point), items=items))
    plan = dict(schema='human_pilot_native_plan_v1', stage=STAGE, task=task,
        seed=1729, neural_seed=NATIVE_SEED, batch_size=20, batches=batches,
        candidates=[point], reference_candidate=physical_reference(reference),
        fixed_link_candidate=deepcopy(base), owner=deepcopy(owner), native_execution=BACKEND,
        reference_unsharded_plan_sha256=original['plan_sha256'],
        human_outcomes_included=False, raw_human_records_included=False,
        human_supervised_connector=base['evidence_case'] != 'causal-kernel', new_SNN_training=False,
        sensory_kind='prepared_evidence_capsule',
        sensory_training_scope='bounded_human_TRAIN' if base['evidence_case'] != 'causal-kernel' else 'visual_TRAIN_only',
        Wang_parameters_changed=point_id == '75', connector_weights_changed=False, point=point_id,
        parameter_order=['tau_nmda_ms', 'nmda_conductance_scale'],
        coverage=dict(scope='source0_fixed_head_NMDA_area75_paired_R3',
            image_indices=ids, candidate_ids=[point['id']],
            candidate_owners={point['id']: [dict(owner, logical_candidate_id=point['id'])]},
            noisy_images=len(ids), native_repeats_per_image=3, native_data_paths=3*len(ids),
            logical_context_path_views=3*len(ids), full_presented_noisy_coverage=False,
            final_R10_confirmation=False),
        stream_pairing='Exact cached reference repeats0/1/2,seed2026110201 and physical slots; no new independent evidence from technical replays.',
        selection_policy='Original source0 ownTRAIN only; fixed nominal/readout eligibility and five nonworse choice guards precede matched time/confidence fitting.',
        absolute_factorial_established=False, adaptive_proposals_started=False,
        independent_final_test=False, goal_complete=False)
    plan['plan_sha256'] = fingerprint(plan)
    dispatch(plan)
    return plan


def dispatch(plan):
    validate_plan(plan)
    task = plan['task']
    if (task not in HEADS or plan['stage'] != STAGE or plan['native_execution'] != BACKEND
            or plan['neural_seed'] != NATIVE_SEED or plan['batch_size'] != 20
            or plan['human_outcomes_included'] or plan['raw_human_records_included']
            or plan['human_supervised_connector'] != (plan['fixed_link_candidate']['evidence_case'] != 'causal-kernel')
            or plan['Wang_parameters_changed'] != (plan['point'] == '75') or plan['connector_weights_changed']
            or plan['new_SNN_training'] or plan['owner']['context'] != 'source_0'):
        raise ValueError('Declared fixed-input, full-neuron task scope changed')
    point = candidate(task, plan['fixed_link_candidate'], plan['point'])
    c = plan['coverage']
    if plan['candidates'] != [point] or c['candidate_ids'] != [point['id']]:
        raise ValueError('An undeclared point or head entered the native plan')
    ids = c['image_indices']
    if not ids or ids != sorted(set(ids)):
        raise ValueError('OwnTRAIN support missing or duplicated')
    seen, controls, slots = set(), set(), {}
    for b in plan['batches']:
        if b['index'] < 3:
            if (b['setting'] != plan['reference_candidate']
                    or b['setting']['circuit'] != ExtendedCircuit().to_dict()
                    or b['phase'] != ('background_control', 'rotating_control', 'baseline_anchor')[b['index']]):
                raise ValueError('Original default replay anchor or reference controls changed')
            continue
        if b['setting'] != point:
            raise ValueError('Unregistered neuronal/input parameters')
        if b['phase'] in ('background_control', 'rotating_control'):
            if b['phase'] in controls:
                raise ValueError('Duplicated nominal control')
            controls.add(b['phase'])
            continue
        if b['phase'] != DATA_PHASE:
            raise ValueError('Foreign data phase')
        for slot, item in enumerate(b['items']):
            if item is None:
                continue
            key = item['index'], item['repeat']
            if (key in seen or item['index'] not in ids or item['repeat'] not in (0, 1, 2)
                    or item['expected_slot'] != slot or item['split'] != 'test_noisy' or 'control' in item):
                raise ValueError('Image/source/repeat/slot identity differs')
            seen.add(key)
            slots.setdefault(item['index'], set()).add(slot)
    expected = {(i, r) for i in ids for r in (0, 1, 2)}
    if (seen != expected or any(len(v) != 3 for v in slots.values())
            or c['native_data_paths'] != len(expected) or c['logical_context_path_views'] != len(expected)
            or controls != {'background_control', 'rotating_control'}):
        raise ValueError('Complete actualR3 with three distinct slots required')
    return dict(batches_by_gpu={str(g): list(range(g, len(plan['batches']), 2)) for g in (0, 1)},
                replay_batch_index=2, replay_owner=0, native_plan_sha256=plan['plan_sha256'])


def native_seed_for_job(job):
    dispatch(job['native_plan'])
    if job['native_seed'] != NATIVE_SEED:
        raise ValueError('Original paired native seed required')
    return NATIVE_SEED


def reconstruct_plan(job, capsule):
    task = job['tasks'][0]
    if (job.get('current_NMDA_area_image_v29') is not True
            or job.get('native_execution') != BACKEND or job.get('required_GPU_workers') != 2
            or job.get('human_supervised_connector') != (job['nmda_image_design']['base']['evidence_case'] != 'causal-kernel')
            or job.get('recurrent_fitting') is not True
            or job.get('snn_training') is not False or job.get('human_data_uploaded') is not False):
        raise ValueError('Truthful fixed-head full-Wang NMDA image scope required')
    spec = job['nmda_image_design']
    result = make_plan(capsule, task, spec['reference'], spec['base'], spec['owner'], spec['image_indices'], spec['point'])
    if result != job['native_plan']:
        raise ValueError('Registered native plan differs')
    return result
