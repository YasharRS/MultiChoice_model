"""Paired, complementary full-ownTRAIN confirmation of one frozen K3 head.

This is a new coverage plan. The earlier 135-image pilot's guards and source
are retained unchanged; its measured paths are reused only during collection.
"""
from copy import deepcopy
import hashlib

from behavioral.pilot.common import fingerprint
from behavioral.pilot.gpu import validate_plan
from behavioral.research.current_noisy_r10 import make_plan as reference_plan, NATIVE_SEED
from behavioral.research.wang_bo_plan import reference_items
from behavioral.research.nmda_charge_image_plan import load_capsule, physical_reference, HEADS, SCALE
from decision.nmda_charge import ExtendedCircuit

STAGE = 'NMDA_full_source0_TRAIN_paired10075_R3_v29'
DATA_PHASE = 'NMDA_full_TRAIN_complement_paired_R3_images'
BACKEND = 'two_gpu_NMDA_full_TRAIN_confirmation_v29'


def image_partition(capsule, full_ids, cached_ids):
    full, cached = list(full_ids), list(cached_ids)
    if (full != sorted(set(full)) or cached != sorted(set(cached))
            or len(full) != 420 or len(cached) != 135 or not set(cached) <= set(full)):
        raise ValueError('Original420 ownTRAIN images and measured135-image support required')
    sources = {}
    for i in sorted(set(full)-set(cached)):
        r = capsule.samples['test_noisy'][i]
        key = r['source_id']
        sources.setdefault(key, []).append(i)
    parts = [[], [], []]
    for label in range(3):
        group = [s for s, ids in sources.items()
                 if capsule.samples['test_noisy'][ids[0]]['label'] == label]
        if len(group) != (18,19,20)[label]:
            raise ValueError('Original measured pilot leaves exactly18/19/20 sources per class')
        group.sort(key=lambda s: (hashlib.sha256(('seed0|'+s).encode()).hexdigest(), s))
        for rank, source in enumerate(group):
            ids = sources[source]
            rows = [capsule.samples['test_noisy'][i] for i in ids]
            if len(ids) != 5 or len({r['noise_level'] for r in rows}) != 5 or {r['label'] for r in rows} != {label}:
                raise ValueError('All five noises of a source must stay together')
            parts[(rank+label) % 3].extend(ids)
    parts = [sorted(ids) for ids in parts]
    if ([len(ids) for ids in parts] != [95, 95, 95]
            or set().union(*map(set, parts)) != set(full)-set(cached)
            or sum(map(len, parts)) != len(set().union(*map(set, parts)))):
        raise ValueError('Complement must be three disjoint balanced95-image shards')
    return parts


def candidate(base, point):
    if (base['evidence_case'] != 'coupling_positive'
            or base['mapping_sha256'] != HEADS['3class']['coupling_positive']
            or base['gain'] != 16. or base['contrast'] != .25 or base['window_ms'] != 1000.
            or point not in ('100', '75')):
        raise ValueError('Only the frozen qualified positive head and paired100/75 point')
    result = physical_reference(base)
    result.update(id='nmda-fullTRAIN-K3-H'+point+'-source0',
        circuit=ExtendedCircuit(tau_nmda_ms=float(point),
            nmda_conductance_scale=SCALE if point == '75' else 1.).to_dict())
    return result


def make_plan(capsule, reference, base, owner, full_ids, cached_ids, shard_index):
    if owner['context'] != 'source_0' or type(shard_index) is not int or shard_index not in range(3):
        raise ValueError('Original source0 owner and one of three registered shards required')
    if list(cached_ids) != capsule.coupling_manifest['native_image_indices']:
        raise ValueError('Measured original pilot identity changed')
    parts = image_partition(capsule, full_ids, cached_ids)
    ids = parts[shard_index]
    if base['mapping_sha256'] != capsule.cases['coupling_positive']['mapping_sha256']:
        raise ValueError('Output weights changed during coverage confirmation')
    original = reference_plan(capsule, '3class', reference, shard_index=0, shard_count=1)
    streams = [reference_items(original, r, len(capsule.samples['test_noisy'])) for r in range(3)]
    points = [candidate(base, p) for p in ('100', '75')]
    batches = deepcopy(original['batches'][:3])
    for b in batches:
        b['setting'] = physical_reference(reference)
    batches[2]['phase'] = 'baseline_anchor'
    for point in points:
        for b in original['batches'][:2]:
            b = deepcopy(b)
            b.update(index=len(batches), setting=deepcopy(point))
            batches.append(b)
        buckets = {slot: [] for slot in range(20)}
        for repeat in range(3):
            for i in ids:
                item = dict(streams[repeat][i], role='full_ownTRAIN_unmeasured_complement_R3')
                buckets[item['expected_slot']].append(item)
        for offset in range(max(map(len, buckets.values()))):
            items = [buckets[s][offset] if offset < len(buckets[s]) else None for s in range(20)]
            batches.append(dict(index=len(batches), phase=DATA_PHASE,
                                setting=deepcopy(point), items=items))
    plan = dict(schema='human_pilot_native_plan_v1', stage=STAGE, task='3class',
        seed=1729, neural_seed=NATIVE_SEED, batch_size=20, batches=batches,
        candidates=points, reference_candidate=physical_reference(reference),
        fixed_link_candidate=deepcopy(base), owner=deepcopy(owner), native_execution=BACKEND,
        reference_unsharded_plan_sha256=original['plan_sha256'],
        human_outcomes_included=False, raw_human_records_included=False,
        human_supervised_connector=True, new_SNN_training=False,
        sensory_kind='prepared_evidence_capsule', sensory_training_scope='bounded_human_TRAIN',
        Wang_parameters_changed=True, connector_weights_changed=False,
        parameter_order=['tau_nmda_ms', 'nmda_conductance_scale'],
        shard_index=shard_index, shard_count=3, point='paired10075',
        coverage=dict(scope='source0_full_ownTRAIN_confirmation_complement_only',
            image_indices=ids, full_TRAIN_image_indices=list(full_ids),
            cached_pilot_image_indices=list(cached_ids),
            candidate_ids=[p['id'] for p in points],
            candidate_owners={p['id']:[dict(owner, logical_candidate_id=p['id'])] for p in points},
            noisy_images=len(ids), native_repeats_per_image=3,
            native_data_paths=2*3*len(ids), logical_context_path_views=2*3*len(ids),
            full_presented_noisy_coverage=False, final_R10_confirmation=False),
        stream_pairing='Exact original R10 repeats0/1/2, seed2026110201 and physical slots; replays add no repetitions',
        selection_policy='All original source0 ownTRAIN, original5 nonworse guards before equal-freedom reporters; no held scoring or incumbent promotion',
        absolute_factorial_established=False, adaptive_proposals_started=False,
        independent_final_test=False, goal_complete=False)
    plan['plan_sha256'] = fingerprint(plan)
    dispatch(plan)
    return plan


def dispatch(plan):
    validate_plan(plan)
    if (plan['stage'] != STAGE or plan['native_execution'] != BACKEND or plan['task'] != '3class'
            or plan['neural_seed'] != NATIVE_SEED or plan['batch_size'] != 20
            or plan['human_outcomes_included'] or plan['raw_human_records_included']
            or plan['human_supervised_connector'] is not True or plan['new_SNN_training']
            or plan['connector_weights_changed'] or plan['owner']['context'] != 'source_0'
            or plan['shard_count'] != 3 or plan['shard_index'] not in range(3)):
        raise ValueError('Registered full-neuron frozen-head confirmation scope differs')
    points = [candidate(plan['fixed_link_candidate'], p) for p in ('100', '75')]
    if plan['candidates'] != points:
        raise ValueError('Unregistered point or head')
    point_map = {p['id']:p for p in points}
    c = plan['coverage']; ids = c['image_indices']
    if (len(ids) != 95 or ids != sorted(set(ids)) or set(ids) & set(c['cached_pilot_image_indices'])
            or not set(ids) <= set(c['full_TRAIN_image_indices'])
            or len(c['full_TRAIN_image_indices']) != 420 or len(c['cached_pilot_image_indices']) != 135
            or c['candidate_ids'] != list(point_map)):
        raise ValueError('Measured or foreign image entered unmeasured complement')
    seen, controls, slots = set(), set(), {}
    for b in plan['batches']:
        if b['index'] < 3:
            if (b['setting'] != plan['reference_candidate']
                    or b['setting']['circuit'] != ExtendedCircuit().to_dict()
                    or b['phase'] != ('background_control','rotating_control','baseline_anchor')[b['index']]):
                raise ValueError('Original default native replay anchor changed')
            continue
        setting = b['setting']; name = setting['id']
        if setting != point_map.get(name):
            raise ValueError('Unregistered neuronal/input parameter')
        if b['phase'] in ('background_control','rotating_control'):
            key = name,b['phase']
            if key in controls:
                raise ValueError('Duplicated nominal control')
            controls.add(key)
            continue
        if b['phase'] != DATA_PHASE:
            raise ValueError('Foreign data phase')
        for slot,item in enumerate(b['items']):
            if item is None:
                continue
            key = name,item['index'],item['repeat']
            if (key in seen or item['index'] not in ids or item['repeat'] not in range(3)
                    or item['expected_slot'] != slot or item['split'] != 'test_noisy' or 'control' in item):
                raise ValueError('Image, repeat or physical slot differs')
            seen.add(key); slots.setdefault((name,item['index']),set()).add(slot)
    expected = {(p['id'],i,r) for p in points for i in ids for r in range(3)}
    if (seen != expected or any(len(v)!=3 for v in slots.values())
            or c['native_data_paths'] != len(expected) or c['logical_context_path_views'] != len(expected)
            or controls != {(p['id'],phase) for p in points for phase in ('background_control','rotating_control')}):
        raise ValueError('Complete paired actualR3 and nominal controls required')
    return dict(batches_by_gpu={str(g):list(range(g,len(plan['batches']),2)) for g in (0,1)},
                replay_batch_index=2, replay_owner=0, native_plan_sha256=plan['plan_sha256'])


def native_seed_for_job(job):
    dispatch(job['native_plan'])
    if job['native_seed'] != NATIVE_SEED:
        raise ValueError('Original paired native seed required')
    return NATIVE_SEED


def reconstruct_plan(job,capsule):
    if (job.get('current_NMDA_train_confirmation_v29') is not True
            or job.get('current_NMDA_area_image_v29') is not False
            or job.get('native_execution') != BACKEND or job.get('required_GPU_workers') != 2
            or job.get('human_supervised_connector') is not True
            or job.get('recurrent_fitting') is not True or job.get('snn_training') is not False
            or job.get('human_data_uploaded') is not False or job['tasks'] != ['3class']):
        raise ValueError('Explicit new confirmation job required; old pilot guards stay intact')
    s=job['nmda_confirmation_design']
    result=make_plan(capsule,s['reference'],s['base'],s['owner'],s['full_TRAIN_image_indices'],
                     s['cached_pilot_image_indices'],s['shard_index'])
    if result != job['native_plan']:
        raise ValueError('Registered full-TRAIN native plan changed')
    return result
