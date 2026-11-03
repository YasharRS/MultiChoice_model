"""A paired native R3 source0 TRAIN pilot, not a final identity or held test."""
from copy import deepcopy

from behavioral.pilot.common import fingerprint
from behavioral.pilot.gpu import validate_plan
from behavioral.research.current_noisy_r10 import make_plan as reference_plan, NATIVE_SEED
from behavioral.research.wang_bo_plan import reference_items
from bridge.class_mix_capsule import EvidenceCapsule, NAME
from decision.extended import ExtendedCircuit as RetainedCircuit
from decision.nmda_charge import ExtendedCircuit

STAGE = 'human_ownTRAIN_post_ReLU_class_mix_R3_v29'
DATA_PHASE = 'class_mix_paired_source0_TRAIN_R3'
BACKEND = 'two_gpu_fixed_Wang_class_mix_R3_v29'


def load_capsule(root, manifest_sha256, task, checkpoint_sha256):
    return EvidenceCapsule(root, manifest_sha256, task, checkpoint_sha256)


def physical_reference(reference):
    if (reference['evidence_case'] != 'causal-kernel' or reference['gain'] != 8.
            or reference['contrast'] != 1. or reference['window_ms'] != 1000.
            or reference['circuit'] != RetainedCircuit().to_dict()):
        raise ValueError('Exact unchanged K4 visual-reference model required')
    result = deepcopy(reference)
    result['circuit'] = ExtendedCircuit().to_dict()
    return result


def make_plan(capsule, reference, owner, image_indices, shard_index, shard_count):
    if (type(capsule) is not EvidenceCapsule or owner['context'] != 'source_0'
            or owner['original_ownTRAIN_signature'] != capsule.manifest['original_ownTRAIN_signature']
            or shard_count != 2 or shard_index not in (0, 1)):
        raise ValueError('Exact ownTRAIN owner and two disjoint shards required')
    ids = list(image_indices)
    if not ids or ids != sorted(set(ids)):
        raise ValueError('Explicit immutable ownTRAIN image support required')
    original = reference_plan(capsule.base, '4class', reference, shard_index=0, shard_count=1)
    streams = [reference_items(original, r, 720) for r in (0, 1, 2)]
    point = physical_reference(reference)
    point.update(id='K4-class-mix-source0-alpha01-fixed-Wang', evidence_case=NAME,
                 mapping_sha256=capsule.cases[NAME]['mapping_sha256'])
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
        for index in ids:
            item = deepcopy(streams[repeat][index])
            item['role'] = 'source0_human_TRAIN_connector_proposal_not_held'
            buckets[item['expected_slot']].append(item)
    for offset in range(max(map(len, buckets.values()))):
        items = [buckets[s][offset] if offset < len(buckets[s]) else None for s in range(20)]
        batches.append(dict(index=len(batches), phase=DATA_PHASE, setting=deepcopy(point), items=items))
    plan = dict(schema='human_pilot_native_plan_v1', stage=STAGE, task='4class',
        seed=1729, neural_seed=NATIVE_SEED, batch_size=20, batches=batches,
        candidates=[point], reference_candidate=physical_reference(reference),
        reference_visual_candidate=deepcopy(reference), owner=deepcopy(owner),
        native_execution=BACKEND, human_outcomes_included=False, raw_human_records_included=False,
        human_supervised_connector=True, sensory_kind='prepared_evidence_capsule',
        sensory_training_scope='human_ownTRAIN_post_ReLU_global_class_mix',
        Wang_parameters_changed=False, connector_weights_changed=True, new_SNN_training=False,
        point='class_mix_source0', reference_unsharded_plan_sha256=original['plan_sha256'],
        coverage=dict(scope='source0_TRAIN_class_mix_paired_R3', shard_index=shard_index,
            shard_count=shard_count, image_indices=ids, candidate_ids=[point['id']],
            noisy_images=len(ids), native_repeats_per_image=3, native_data_paths=3*len(ids),
            logical_context_path_views=3*len(ids), full_presented_noisy_coverage=False,
            final_R10_confirmation=False),
        stream_pairing='Exact cached reference R0/R1/R2 seed2026110201 and physical slots; technical replays add no data.',
        selection_policy='Original source0 ownTRAIN only; all five original native choice/bias/tie/timeout guards before equal-freedom observation fitting.',
        independent_final_test=False, goal_complete=False)
    plan['plan_sha256'] = fingerprint(plan)
    dispatch(plan)
    return plan


def dispatch(plan):
    validate_plan(plan)
    if (plan['task'] != '4class' or plan['stage'] != STAGE or plan['native_execution'] != BACKEND
            or plan['neural_seed'] != NATIVE_SEED or plan['Wang_parameters_changed']
            or not plan['connector_weights_changed'] or not plan['human_supervised_connector']
            or plan['new_SNN_training'] or plan['owner']['context'] != 'source_0'
            or plan['raw_human_records_included']):
        raise ValueError('Truthful frozen-circuit/human-TRAIN connector scope required')
    c = plan['coverage']; point, = plan['candidates']
    if (point['circuit'] != ExtendedCircuit().to_dict() or point['evidence_case'] != NAME
            or point['gain'] != 8. or point['contrast'] != 1. or point['window_ms'] != 1000.
            or c['candidate_ids'] != [point['id']]):
        raise ValueError('Unregistered sensory/physical point')
    seen = set(); slots = {}; controls = set()
    for b in plan['batches']:
        if b['index'] < 3:
            if b['setting'] != plan['reference_candidate'] or b['phase'] != (
                    'background_control', 'rotating_control', 'baseline_anchor')[b['index']]:
                raise ValueError('Original default replay/control changed')
            continue
        if b['setting'] != point:
            raise ValueError('Unregistered candidate in canonical batches')
        if b['phase'] in ('background_control', 'rotating_control'):
            if b['phase'] in controls:
                raise ValueError('Duplicated nominal control')
            controls.add(b['phase']); continue
        if b['phase'] != DATA_PHASE:
            raise ValueError('Foreign data phase')
        for slot, item in enumerate(b['items']):
            if item is None:
                continue
            key = item['index'], item['repeat']
            if (key in seen or item['index'] not in c['image_indices'] or item['repeat'] not in (0, 1, 2)
                    or item['expected_slot'] != slot or item['split'] != 'test_noisy' or 'control' in item):
                raise ValueError('Image/repeat/padding/slot differs')
            seen.add(key); slots.setdefault(item['index'], set()).add(slot)
    if (seen != {(i, r) for i in c['image_indices'] for r in (0, 1, 2)}
            or any(len(v) != 3 for v in slots.values()) or len(seen) != c['native_data_paths']
            or controls != {'background_control', 'rotating_control'}):
        raise ValueError('Complete distinct actual R3 paths required')
    return dict(batches_by_gpu={str(g): list(range(g, len(plan['batches']), 2)) for g in (0, 1)},
                replay_batch_index=2, replay_owner=0, native_plan_sha256=plan['plan_sha256'])


def native_seed_for_job(job):
    dispatch(job['native_plan'])
    if job['native_seed'] != NATIVE_SEED:
        raise ValueError('Original native seed required')
    return NATIVE_SEED


def reconstruct_plan(job, capsule):
    if (job.get('current_class_mix_image_v29') is not True or job['snn_training']
            or job['human_data_uploaded'] or job['recurrent_fitting']
            or job['required_GPU_workers'] != 2 or not job['human_supervised_connector']):
        raise ValueError('Explicit prospective connector-only full-Wang stage required')
    spec = job['class_mix_design']
    result = make_plan(capsule, spec['reference'], spec['owner'], spec['image_indices'],
                       spec['shard_index'], spec['shard_count'])
    if result != job['native_plan']:
        raise ValueError('Registered image/slot/connector plan differs')
    return result
