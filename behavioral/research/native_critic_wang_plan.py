"""Explicit one-owncontext/point native pilot, not the old twenty-view wave."""
from copy import deepcopy
import re
from behavioral.pilot.common import fingerprint
from behavioral.pilot.gpu import validate_plan
from behavioral.research.current_noisy_r10 import make_plan as reference_plan, NATIVE_SEED
from behavioral.research.wang_bo_plan import reference_items, PARAMETERS, BOUNDS
from decision.extended import ExtendedCircuit

STAGE = 'native_Wang_critic_guided_source_pilot_R3_v29'
DATA_PHASE = 'Wang_critic_guided_GP_R3_images'
BACKEND = 'two_gpu_native_Wang_critic_guided_GP_v29'


def candidate_contract(task, reference, candidate, owner, image_indices):
    if task not in ('3class', '4class') or reference['gain'] != {'3class': 16., '4class': 8.}[task]:
        raise ValueError('Exact frozen task reference required')
    if owner['context'] != 'source_0' or owner['logical_candidate_id'] != candidate['id']:
        raise ValueError('Only independently proposed source_0/task is eligible')
    for key in ('original_ownTRAIN_signature', 'pilot_TRAIN_signature'):
        if not re.fullmatch('[0-9a-f]{64}', owner[key]):
            raise ValueError('Both original and pilot TRAIN signatures required')
    expected = deepcopy(reference)
    expected.update(id=candidate['id'], gain=candidate['gain'], contrast=candidate['contrast'])
    params = candidate['circuit']
    if (not reference['gain']/4 <= candidate['gain'] <= reference['gain']*2
            or not 1/16 <= candidate['contrast'] <= 1 or not 1.4 <= params['w_plus'] <= 1.9
            or not .75 <= params['inhibition_scale'] <= 1.25):
        raise ValueError('Unchanged four-dimensional native domain required')
    expected['circuit'] = ExtendedCircuit.from_dict(dict(reference['circuit'], w_plus=params['w_plus'],
                                                        inhibition_scale=params['inhibition_scale'])).to_dict()
    if candidate != expected or image_indices != sorted(set(image_indices)) or not image_indices:
        raise ValueError('Non-registered model change or repeated/empty image support')


def make_plan(capsule, task, reference, candidate, owner, image_indices):
    candidate_contract(task, reference, candidate, owner, image_indices)
    samples = capsule.samples['test_noisy']
    if any(type(i) is not int or not 0 <= i < len(samples) for i in image_indices):
        raise ValueError('Unregistered native image identity')
    base = reference_plan(capsule, task, reference, shard_index=0, shard_count=1)
    streams = [reference_items(base, r, len(samples)) for r in (0, 1, 2)]
    if any(len({streams[r][i]['expected_slot'] for r in (0, 1, 2)}) != 3 for i in image_indices):
        raise ValueError('Three distinct original physical streams/image required')
    batches = deepcopy(base['batches'][:3])
    batches[2]['phase'] = 'baseline_anchor'
    for control in base['batches'][:2]:
        b = deepcopy(control)
        b.update(index=len(batches), setting=deepcopy(candidate))
        batches.append(b)
    buckets = {s: [] for s in range(20)}
    for repeat in (0, 1, 2):
        for i in image_indices:
            item = dict(streams[repeat][i], role='ownTRAIN_native_critic_GP_paired_R3')
            buckets[item['expected_slot']].append(item)
    for offset in range(max(map(len, buckets.values()))):
        batches.append(dict(index=len(batches), phase=DATA_PHASE, setting=deepcopy(candidate),
                            items=[buckets[s][offset] if offset < len(buckets[s]) else None for s in range(20)]))
    plan = dict(schema='human_pilot_native_plan_v1', stage=STAGE, task=task, seed=1729, neural_seed=NATIVE_SEED,
                batch_size=20, batches=batches, candidates=[deepcopy(candidate)], reference_candidate=deepcopy(reference),
                reference_unsharded_plan_sha256=base['plan_sha256'], native_execution=BACKEND,
                human_outcomes_included=False, raw_human_records_included=False, human_supervised_connector=False,
                sensory_kind='prepared_evidence_capsule', sensory_training_scope='fixed_visual_TRAIN_only_reference_connector',
                behavioral_parameter_supervision='Local ownTRAIN native-emulator-screened GP; no human rows/targets uploaded',
                parameter_order=list(PARAMETERS), bounds=[list(b) for b in BOUNDS],
                coverage=dict(scope='source0_ownTRAIN_native_critic_GP_pilot_R3', image_indices=list(image_indices),
                    candidate_ids=[candidate['id']], candidate_owners={candidate['id']: [deepcopy(owner)]},
                    noisy_images=len(image_indices), source_images=len({samples[i]['source_id'] for i in image_indices}),
                    native_repeats_per_image=3, native_data_paths=3*len(image_indices), logical_context_path_views=3*len(image_indices),
                    shared_physical_paths_are_not_extra_repetitions=True, full_presented_noisy_coverage=False, final_R10_confirmation=False),
                stream_pairing='Exact cached reference seed2026110201, repeats0/1/2 and original rotated physicalslots; replay/control paths are not additional data.',
                controls='Reference and candidate nominal background/rotating-preference; actual unchanged old image is serial/cross-device replayed.',
                selection_policy='Only source_0 owns this adaptive point; no other context may import it.',
                adaptive_proposals_started=True, goal_complete=False, independent_final_test=False)
    plan['plan_sha256'] = fingerprint(plan)
    dispatch(plan)
    return plan


def dispatch(plan):
    validate_plan(plan)
    if (plan['stage'] != STAGE or plan['native_execution'] != BACKEND or plan['neural_seed'] != NATIVE_SEED
            or plan['batch_size'] != 20 or plan['human_outcomes_included'] or plan['human_supervised_connector']):
        raise ValueError('Explicit frozen-connector native critic pilot required')
    if len(plan['candidates']) != 1:
        raise ValueError('Exactly one owned physical point/task is registered')
    candidate = plan['candidates'][0]
    coverage = plan['coverage']
    owners = coverage['candidate_owners']
    if set(owners) != {candidate['id']} or len(owners[candidate['id']]) != 1:
        raise ValueError('No extra logical owner or repetition allowed')
    candidate_contract(plan['task'], plan['reference_candidate'], candidate, owners[candidate['id']][0], coverage['image_indices'])
    seen, controls = set(), set()
    for batch in plan['batches']:
        if batch['index'] < 3:
            if (batch['setting'] != plan['reference_candidate']
                    or batch['phase'] != ('background_control', 'rotating_control', 'baseline_anchor')[batch['index']]):
                raise ValueError('Original reference controls/raw-anchor changed')
            continue
        if batch['setting'] != candidate:
            raise ValueError('Unregistered physical parameter point')
        if batch['phase'] in ('background_control', 'rotating_control'):
            if batch['phase'] in controls:
                raise ValueError('Repeated physical control')
            controls.add(batch['phase'])
            continue
        if batch['phase'] != DATA_PHASE:
            raise ValueError('Unregistered source-pilot phase')
        for slot, item in enumerate(batch['items']):
            if item is None:
                continue
            key = item['index'], item['repeat']
            if (key in seen or item['index'] not in coverage['image_indices'] or item['repeat'] not in (0, 1, 2)
                    or item['expected_slot'] != slot or item['split'] != 'test_noisy' or 'control' in item):
                raise ValueError('Repeated/misaligned native trial or padding')
            seen.add(key)
    expected = {(i, r) for i in coverage['image_indices'] for r in (0, 1, 2)}
    if (seen != expected or len(seen) != coverage['native_data_paths']
            or coverage['logical_context_path_views'] != len(seen)
            or controls != {'background_control', 'rotating_control'}):
        raise ValueError('Complete native R3 and controls required')
    return dict(batches_by_gpu={str(g): list(range(g, len(plan['batches']), 2)) for g in (0, 1)},
                replay_batch_index=2, replay_owner=0, native_plan_sha256=plan['plan_sha256'])


def native_seed_for_job(job):
    dispatch(job['native_plan'])
    if job.get('native_seed') != NATIVE_SEED:
        raise ValueError('Exact actual-reference seed required')
    return NATIVE_SEED


def reconstruct_plan(job, capsule):
    if (job.get('current_native_critic_Wang_GP_v29') is not True
            or job.get('current_Wang_BO_adaptive_v29') is not False
            or job.get('current_Wang_BO_initial_v29') is not False
            or job.get('native_execution') != BACKEND or job.get('required_GPU_workers') != 2
            or job.get('recurrent_fitting') is not True
            or any(job.get(n) is not False for n in ('snn_training', 'human_data_uploaded', 'human_supervised_connector'))):
        raise ValueError('Truthful source-pilot scope, not old full-context wave, required')
    registered = job['native_critic_design']['tasks'][job['tasks'][0]]
    actual = make_plan(capsule, job['tasks'][0], job['native_plan']['reference_candidate'],
                       registered['candidate'], registered['owner'], registered['image_indices'])
    if actual != job['native_plan']:
        raise ValueError('Source, ownership, parameters, pixels or slots changed')
    return actual
