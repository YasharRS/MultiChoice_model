"""Prospective persistent, class-common sensory-gain component measurements.

Each component is a complete native Wang trajectory. Population weights are
not extra neural repetitions, and no participant targets enter this scheduler.
"""
from copy import deepcopy
from behavioral.pilot.common import fingerprint
from behavioral.pilot.gpu import validate_plan
from behavioral.research.recurrence_image_plan import make_plan as structural_plan
from behavioral.research.synaptic_image_plan import physical_reference, HEADS, NATIVE_SEED, load_capsule
from decision.synaptic_precision import SynapticCircuit

STAGE = 'persistent_population_common_gain_source0_TRAIN_R3_v30'
DATA_PHASE = 'population_common_gain_source0_TRAIN_R3_images'
BACKEND = 'two_gpu_population_common_gain_frozen_input_v30'
FRACTIONS = (.25, .5, 2.)


def population_weights(family, fraction):
    """Finite persistent-person distributions with exactly unit expected gain."""
    if not 0 <= fraction <= 1:
        raise ValueError('Population variance weight must be in [0,1]')
    if family == 'moderate':
        return {.5: 2 * fraction / 3, 1.: 1 - fraction, 2.: fraction / 3}
    if family == 'wide':
        return {.25: 4 * fraction / 7, 1.: 1 - fraction, 2.: 3 * fraction / 7}
    raise ValueError('Only the two registered mean-preserving families')


def candidate(task, base, gain_fraction):
    name = 'coupling_positive' if task == '3class' else 'causal-kernel'
    gain, contrast = (16., .25) if task == '3class' else (8., 1.)
    if (gain_fraction not in FRACTIONS or task not in HEADS
            or base['evidence_case'] != name or base['mapping_sha256'] != HEADS[task][name]
            or base['gain'] != gain or base['contrast'] != contrast or base['window_ms'] != 1000.):
        raise ValueError('Exact protected input and registered gain fractions required')
    result = physical_reference(base)
    result.update(id=f'population-gain-{gain_fraction:g}-K{task[0]}-source0', gain=gain * gain_fraction)
    return result


def make_plan(capsule, task, reference, base, owner, image_indices, gain_fraction):
    plan = structural_plan(capsule, task, reference, base, owner, image_indices)
    old_phase = plan['batches'][-1]['phase']
    point = candidate(task, base, gain_fraction)
    for batch in plan['batches']:
        batch['setting'] = physical_reference(reference) if batch['index'] < 3 else deepcopy(point)
        if batch['phase'] == old_phase:
            batch['phase'] = DATA_PHASE
        for item in batch['items']:
            if item is not None and item.get('role') == 'same_input_source0_TRAIN_true_recurrence_OFF':
                item['role'] = 'persistent_population_common_gain_native_component'
    plan.update(stage=STAGE, native_execution=BACKEND, candidates=[point],
                reference_candidate=physical_reference(reference), gain_fraction=gain_fraction,
                parameter_order=['common_sensory_gain_fraction'],
                population_scope='One virtual person keeps one class-common gain across all images/noises. Task-specific distribution; no individual fitting.',
                input_mean_matching='Population mixture E[gain_fraction]=1; individual components intentionally have different mean drive.',
                proposal_kind='registered_native_component_not_GP_or_synthetic_trajectory',
                limitation='Source0 ownTRAIN pilot/R3 components, not an original outer-fold test, selected identity or R10.')
    plan['coverage'].update(scope='source0_persistent_common_gain_components_R3',
                            candidate_ids=[point['id']],
                            candidate_owners={point['id']: [dict(owner, logical_candidate_id=point['id'])]})
    plan['plan_sha256'] = fingerprint({k: v for k, v in plan.items() if k != 'plan_sha256'})
    dispatch(plan)
    return plan


def dispatch(plan):
    validate_plan(plan)
    task, coverage = plan['task'], plan['coverage']
    point = candidate(task, plan['fixed_link_candidate'], plan['gain_fraction'])
    if (plan['stage'] != STAGE or plan['native_execution'] != BACKEND
            or plan['neural_seed'] != NATIVE_SEED or plan['human_outcomes_included']
            or plan['raw_human_records_included'] or plan['new_SNN_training']
            or plan['connector_weights_changed'] or plan['owner']['context'] != 'source_0'
            or plan['human_supervised_connector'] != (task == '3class')
            or plan['candidates'] != [point] or coverage['candidate_ids'] != [point['id']]):
        raise ValueError('Registered frozen-input common-gain component required')
    ids = coverage['image_indices']
    if not ids or ids != sorted(set(ids)):
        raise ValueError('Explicit unique ownTRAIN support required')
    seen, slots, controls = set(), {}, set()
    for batch in plan['batches']:
        if batch['index'] < 3:
            if (batch['setting'] != plan['reference_candidate']
                    or batch['setting']['circuit'] != SynapticCircuit().to_dict()
                    or batch['phase'] != ('background_control', 'rotating_control', 'baseline_anchor')[batch['index']]):
                raise ValueError('Byte-exact default reference/old-spike anchor changed')
            continue
        if batch['setting'] != point:
            raise ValueError('An undeclared gain/physical change entered a batch')
        if batch['phase'] in ('background_control', 'rotating_control'):
            if batch['phase'] in controls:
                raise ValueError('Duplicated nominal control')
            controls.add(batch['phase'])
            continue
        if batch['phase'] != DATA_PHASE:
            raise ValueError('Foreign scored phase')
        for slot, item in enumerate(batch['items']):
            if item is None:
                continue
            key = item['index'], item['repeat']
            if (key in seen or item['index'] not in ids or item['repeat'] not in range(3)
                    or item['expected_slot'] != slot or item['split'] != 'test_noisy' or 'control' in item):
                raise ValueError('Image/repeat/physical-slot alignment differs')
            seen.add(key)
            slots.setdefault(item['index'], set()).add(slot)
    if (seen != {(i, r) for i in ids for r in range(3)} or any(len(s) != 3 for s in slots.values())
            or coverage['native_data_paths'] != len(seen) or controls != {'background_control', 'rotating_control'}):
        raise ValueError('Complete real R3 component coverage and nominal controls required')
    return dict(batches_by_gpu={str(g): list(range(g, len(plan['batches']), 2)) for g in (0, 1)},
                replay_batch_index=2, replay_owner=0, native_plan_sha256=plan['plan_sha256'])


def native_seed_for_job(job):
    dispatch(job['native_plan'])
    if job['native_seed'] != NATIVE_SEED:
        raise ValueError('Original paired streams required')
    return NATIVE_SEED


def reconstruct_plan(job, capsule):
    if (job.get('current_population_gain_v30') is not True or job['native_execution'] != BACKEND
            or job['required_GPU_workers'] != 2 or job['human_supervised_connector'] != (job['tasks'][0] == '3class')
            or job['snn_training'] or job['human_data_uploaded']):
        raise ValueError('Explicit population-gain scientific family required')
    spec = job['population_gain_design']
    actual = make_plan(capsule, job['tasks'][0], spec['reference'], spec['base'], spec['owner'], spec['image_indices'], spec['gain_fraction'])
    if actual != job['native_plan']:
        raise ValueError('Actual registered plan differs')
    return actual
