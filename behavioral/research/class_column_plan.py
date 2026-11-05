"""Separate five-point K3 ownTRAIN source-subset R3 native-credit design.

Three repeat shards retain original reference slots. All2250 paths are new;
technical anchors/controls never count as image repetitions. No human outcomes
are loaded here. Source membership needs the separate local authority audit.
"""
from copy import deepcopy
import hashlib

from behavioral.pilot.common import fingerprint
from behavioral.pilot.gpu import validate_plan
from behavioral.research.current_noisy_r10 import make_plan as reference_plan, NATIVE_SEED
from behavioral.research.wang_bo_plan import reference_items
from decision.extended import ExtendedCircuit
from decision.synaptic_precision import SynapticCircuit

STAGE = 'goal35_K3_class_column_five_point_source0_pilot_R3'
DATA_PHASE = 'goal35_class_column_actual_pilot_image_paths'
PARENT_PHASE = 'goal35_class_column_fixed_t11_parent_anchor'
CENTER_PHASE = 'goal35_class_column_typed_center_parent_anchor'
PROBE_PHASE = 'goal35_class_column_nonzero_input_probe'
BACKEND = 'two_gpu_class_column_pilot_v35'
ORDER = ('u_cow', 'u_dog')
# Canonical binary64 encoding of log(1.05). Do not recompute this with libm:
# plan construction happens on Windows while dispatch can run on Linux, and
# math.log may differ by an ULP across platforms, invalidating exact guards.
STEP = float.fromhex('0x1.8fb063ef2c7efp-5')
POINTS = (('center', 0., 0.), ('cow_plus_horse_minus', STEP, 0.),
    ('cow_minus_horse_plus', -STEP, 0.), ('dog_plus_horse_minus', 0., STEP),
    ('dog_minus_horse_plus', 0., -STEP))
LEVELS = {.68, .74, .80, .86, .92}
SPEC_FIELDS = {'task', 'context', 'parameter_key', 'repeat', 'ownTRAIN_source_ids',
    'pilot_selection', 'reference_candidate', 'anchor_batches', 'parent_anchor_batch',
    'parent_anchor', 'method'}


def point_parameters():
    return {name: dict(u_cow=u, u_dog=v) for name, u, v in POINTS}


def key(capsule):
    return fingerprint(dict(schema=STAGE, task='3class', context='source_0',
        aggregate_mapping_sha256=capsule.manifest['mapping_sha256'],
        TRAIN_signature=capsule.manifest['TRAIN_signature'], points=point_parameters()))


def load_capsule(root, digest, task, checkpoint):
    from bridge.class_column_capsule import ClassColumnEvidenceCapsule
    return ClassColumnEvidenceCapsule(root, digest, task, checkpoint)


def select_pilot(capsule, ownTRAIN_source_ids):
    """Outcome-free SHA ranking; preserve all five noises and source blocks."""
    samples = capsule.samples['test_noisy']
    ids = list(ownTRAIN_source_ids)
    if (capsule.task != '3class' or tuple(capsule.classes) != ('cow', 'dog', 'horse')
            or len(samples) != 540 or len(ids) != len(set(ids))):
        raise ValueError('Exact K3 metadata and84 declared source0 ownTRAIN sources required')
    if len(ids) != 84:
        raise ValueError('Exactly84 declared ownTRAIN sources required')
    labels = {}; noises = {}
    for row in samples:
        labels.setdefault(row['source_id'], set()).add(row['label'])
        noises.setdefault(row['source_id'], set()).add(float(row['noise_level']))
    if (len(labels) != 108 or any(len(v) != 1 for v in labels.values())
            or any(v != LEVELS for v in noises.values()) or not set(ids).issubset(labels)):
        raise ValueError('Complete original source/class/noise metadata required')
    selected = []; assignments = {}
    for label, name in enumerate(capsule.classes):
        sources = [s for s in ids if labels[s] == {label}]
        if len(sources) != 28:
            raise ValueError('Exactly28 ownTRAIN sources per class required')
        ranked = sorted(sources, key=lambda source: hashlib.sha256(
            ('goal35-k3-column-pilot-v1|seed=0|'+name+'|'+source).encode()).hexdigest())
        for rank, source in enumerate(ranked[:10]):
            selected.append(source); assignments[source] = rank % 5
    rows = [dict(index=i, split='test_noisy', source_id=row['source_id'], label=row['label'],
        noise_level=row['noise_level'], inner_source_block=assignments[row['source_id']])
        for i, row in enumerate(samples) if row['source_id'] in assignments]
    if (len(rows) != 150 or any(sum(r['inner_source_block'] == b for r in rows) != 30 for b in range(5))
            or any(sum(r['label'] == k for r in rows) != 50 for k in range(3))):
        raise ValueError('Balanced30-source/150-image/five-block pilot required')
    return dict(schema='outcome_free_K3_column_pilot_source_selection_v35',
        selected_source_ids=selected, image_indices=[r['index'] for r in rows], rows=rows,
        table_sha256=fingerprint(rows), ownTRAIN_source_ids_sha256=fingerprint(sorted(ids)),
        TRAIN_signature=capsule.manifest['TRAIN_signature'], original_noisy_images=540,
        pilot_noisy_images=150, source_images=30, five_inner_blocks=5,
        ownTRAIN_membership_requires_separate_local_authority_audit=True,
        human_outcomes_used=False, held_human_outcomes_used=False)


def candidates(capsule):
    if capsule.point_parameters != point_parameters() or set(capsule.point_cases) != set(point_parameters()):
        raise ValueError('Exactly the five prospective two-DoF central points required')
    m = capsule.manifest
    return [dict(id='column-'+capsule.cases[capsule.point_cases[name]]['mapping_sha256'][:12],
        gain=16., contrast=1., window_ms=1000., evidence_case=capsule.point_cases[name],
        mapping_sha256=capsule.cases[capsule.point_cases[name]]['mapping_sha256'],
        circuit=deepcopy(m['parent']['circuit'])) for name, _, _ in POINTS]


def _data_batches(points, streams, selection, repeat):
    batches = []
    for point in points:
        buckets = {slot: [] for slot in range(20)}
        for index in selection['image_indices']:
            item = deepcopy(streams[index])
            if item['repeat'] != repeat:
                raise ValueError('Registered repeat allocator differs')
            item['role'] = 'actual_class_column_pilot_R3_repeat_shard'
            buckets[item['expected_slot']].append(item)
        for offset in range(max(map(len, buckets.values()))):
            items = [buckets[s][offset] if offset < len(buckets[s]) else None for s in range(20)]
            batches.append(dict(phase=DATA_PHASE, setting=deepcopy(point), items=items))
    return batches


def make_plan(capsule, task, spec):
    if (set(spec) != SPEC_FIELDS or task != '3class' or capsule.task != task
            or spec['task'] != task or spec['context'] != 'source_0'
            or spec['parameter_key'] != key(capsule) or type(spec['repeat']) is not int
            or spec['repeat'] not in (0, 1, 2) or not spec['method']):
        raise ValueError('Separate registered five-point K3 repeat-shard design required')
    selection = select_pilot(capsule, spec['ownTRAIN_source_ids'])
    if spec['pilot_selection'] != selection:
        raise ValueError('Outcome-free pilot membership/table changed')
    points = candidates(capsule); m = capsule.manifest
    reference = deepcopy(spec['reference_candidate']); reference['circuit'] = SynapticCircuit().to_dict()
    if (reference['evidence_case'] != 'causal-kernel' or reference['gain'] != 16.
            or reference['contrast'] != 1. or reference['window_ms'] != 1000.
            or reference['mapping_sha256'] != capsule.base.cases['causal-kernel']['mapping_sha256']):
        raise ValueError('Unchanged visual/default anchor required')
    reference_geometry = deepcopy(reference); reference_geometry['circuit'] = ExtendedCircuit().to_dict()
    full = reference_plan(capsule.base, task, reference_geometry, shard_index=0, shard_count=1)
    streams = reference_items(full, spec['repeat'], 540)
    stream_table = {i: streams[i] for i in selection['image_indices']}
    batches = deepcopy(spec['anchor_batches'])
    if len(batches) != 3:
        raise ValueError('Three unchanged original nominal/replay batches required')
    for index, batch in enumerate(batches):
        batch['setting']['circuit'] = SynapticCircuit().to_dict()
        if (batch['index'] != index or batch['setting'] != reference
                or batch['phase'] != ('background_control', 'rotating_control', 'baseline_anchor')[index]):
            raise ValueError('Original default visual anchors changed')
    parent = deepcopy(spec['parent_anchor_batch'])
    parent.update(index=3, phase=PARENT_PHASE)
    expected = dict(gain=16., contrast=.25, window_ms=1000., evidence_case='source_0',
        mapping_sha256=m['parent']['mapping_sha256'], circuit=m['parent']['circuit'])
    if {name: parent['setting'][name] for name in expected} != expected:
        raise ValueError('Exact t11 parent physical/input identity required')
    for slot, item in enumerate(parent['items']):
        if item is None:
            continue
        row = capsule.samples['test_noisy'][item['index']]
        if ('control' in item or item['repeat'] != 0 or item['expected_slot'] != slot
                or item['split'] != 'test_noisy'
                or any(item[n] != row[n] for n in ('source_id', 'label', 'noise_level'))):
            raise ValueError('Technical parent replay cannot alter image/slot/clock')
    batches.append(parent)
    for phase in ('background_control', 'rotating_control'):
        control = deepcopy(next(b for b in batches[:2] if b['phase'] == phase))
        control.update(index=len(batches), setting=deepcopy(points[0])); batches.append(control)
    for phase, point in ((CENTER_PHASE, points[0]), (PROBE_PHASE, points[1])):
        probe = deepcopy(parent); probe.update(index=len(batches), phase=phase, setting=deepcopy(point))
        batches.append(probe)
    for row in _data_batches(points, stream_table, selection, spec['repeat']):
        row['index'] = len(batches); batches.append(row)
    plan = dict(schema='human_pilot_native_plan_v1', stage=STAGE, task=task, seed=1729,
        neural_seed=NATIVE_SEED, batch_size=20, batches=batches, candidates=points,
        reference_candidate=reference, reference_unsharded_R10_plan_sha256=full['plan_sha256'],
        native_execution=BACKEND, human_outcomes_included=False, raw_human_records_included=False,
        human_supervised_connector=True, connector_weights_changed=True, new_SNN_training=False,
        intrinsic_parameters_fitted_in_this_block=False, parameter_order=list(ORDER),
        point_parameters=point_parameters(), point_case_names=capsule.point_cases,
        owner=dict(task='3class', context='source_0'), aggregate_mapping_sha256=m['mapping_sha256'],
        TRAIN_signature=m['TRAIN_signature'], parent=dict(setting=parent['setting'], anchor=spec['parent_anchor']),
        ownTRAIN_source_ids=sorted(spec['ownTRAIN_source_ids']), pilot_selection=selection,
        repeat_shard=spec['repeat'], reference_stream_table={str(i): item for i, item in stream_table.items()},
        technical_batch_count=8, center_cache_reuse=False, cached_image_paths=0,
        coverage=dict(scope='150_noisy_ownTRAIN_pilot_five_points_one_of_three_native_repeat_shards',
            image_indices=selection['image_indices'], noisy_images=150, source_images=30,
            candidate_ids=[p['id'] for p in points], native_data_paths=750,
            native_repeats_per_image_in_this_job=1, target_native_repeats_per_image=3,
            registered_repeat=spec['repeat'], complete_union_requires_repeats=[0, 1, 2],
            full_presented_noisy_coverage=False, full_presented_stimulus_coverage=False,
            all_original_ownTRAIN_coverage=False, clean_images_simulated=0,
            full_pilot_union_paths=2250, all2250_are_new=True, final_R10_confirmation=False),
        source_selection_is_conditional_on_existing_human_head=True,
        control_scope='Direct nominal controls bypass image multipliers; repeated controls are not independent data.',
        neural_stream_policy='Original physical seed and reference R10 slots, repeats0/1/2; paired across all five points. Different images reuse streams.',
        interpretation='Conditional source0 TRAIN pilot only; not full540, full420, end-to-end cross-validation, R10 or accepted human fit.',
        observer_fitting=False, held_human_outcomes_used=False, goal_complete=False)
    plan['plan_sha256'] = fingerprint(plan); dispatch(plan); return plan


def dispatch(plan):
    validate_plan(plan); c = plan['coverage']; points = plan['candidates']
    if (plan['stage'] != STAGE or plan['task'] != '3class' or plan['native_execution'] != BACKEND
            or plan['neural_seed'] != NATIVE_SEED or plan['owner'] != dict(task='3class', context='source_0')
            or plan['parameter_order'] != list(ORDER) or plan['point_parameters'] != point_parameters()
            or len(points) != 5 or len({p['id'] for p in points}) != 5
            or plan['technical_batch_count'] != 8 or plan['center_cache_reuse'] or plan['cached_image_paths'] != 0
            or type(plan['repeat_shard']) is not int or plan['repeat_shard'] not in (0, 1, 2)
            or plan['observer_fitting'] or plan['held_human_outcomes_used']
            or not plan['human_supervised_connector'] or not plan['connector_weights_changed']
            or plan['new_SNN_training'] or plan['intrinsic_parameters_fitted_in_this_block']
            or plan['raw_human_records_included'] or plan['human_outcomes_included']
            or c['native_data_paths'] != 750 or c['noisy_images'] != 150 or c['source_images'] != 30
            or c['registered_repeat'] != plan['repeat_shard'] or c['target_native_repeats_per_image'] != 3
            or c['complete_union_requires_repeats'] != [0, 1, 2] or c['full_pilot_union_paths'] != 2250
            or c['all2250_are_new'] is not True or c['full_presented_noisy_coverage']
            or c['full_presented_stimulus_coverage'] or c['all_original_ownTRAIN_coverage']
            or c['final_R10_confirmation'] or c['clean_images_simulated'] != 0):
        raise ValueError('Separate two-DoF subsetR3 pilot scope changed')
    for point, (name, _, _) in zip(points, POINTS):
        if (point['evidence_case'] != plan['point_case_names'][name]
                or point['id'] != 'column-'+point['mapping_sha256'][:12]
                or (point['gain'], point['contrast'], point['window_ms']) != (16., 1., 1000.)
                or point['circuit'] != plan['parent']['setting']['circuit']):
            raise ValueError('Declared point, fixed physical identity or input scale changed')
        SynapticCircuit.from_dict(point['circuit'])
    technical = plan['batches'][:8]
    expected_phases = ['background_control', 'rotating_control', 'baseline_anchor', PARENT_PHASE,
        'background_control', 'rotating_control', CENTER_PHASE, PROBE_PHASE]
    for i, batch in enumerate(technical):
        expected = plan['reference_candidate'] if i < 3 else (
            plan['parent']['setting'] if i == 3 else points[1] if i == 7 else points[0])
        if batch['phase'] != expected_phases[i] or batch['setting'] != expected:
            raise ValueError('Technical visual/parent/center/nonzero control ownership changed')
    if (technical[3]['items'] != technical[6]['items'] or technical[3]['items'] != technical[7]['items']
            or any(i is not None and i['repeat'] != 0 for i in technical[3]['items'])):
        raise ValueError('Technical input anchors changed physical paths')
    selection = plan['pilot_selection']; rows = selection['rows']
    if (len(rows) != 150 or selection['table_sha256'] != fingerprint(rows)
            or c['image_indices'] != selection['image_indices']
            or c['candidate_ids'] != [p['id'] for p in points]):
        raise ValueError('Pilot identity/source table changed')
    streams = {int(i): item for i, item in plan['reference_stream_table'].items()}
    if set(streams) != set(c['image_indices']):
        raise ValueError('Every selected image needs its exact native stream')
    lookup = {r['index']: r for r in rows}; seen = set()
    for b in plan['batches'][8:]:
        if b['phase'] != DATA_PHASE or b['setting'] not in points:
            raise ValueError('Foreign native point or phase entered pilot')
        for slot, item in enumerate(b['items']):
            if item is None:
                continue
            index = item['index']; pair = b['setting']['id'], index
            if pair in seen or index not in lookup:
                raise ValueError('Duplicated or unselected pilot image')
            expected = dict(streams[index], role='actual_class_column_pilot_R3_repeat_shard')
            if (item != expected or item['repeat'] != plan['repeat_shard'] or item['expected_slot'] != slot
                    or any(item[n] != lookup[index][n] for n in ('source_id', 'label', 'noise_level', 'split'))):
                raise ValueError('Pilot source/noise/repeat/slot alignment changed')
            seen.add(pair)
    expected = {(p['id'], i) for p in points for i in c['image_indices']}
    if seen != expected:
        raise ValueError('Every150-image candidate path must be covered once')
    return dict(batches_by_gpu={str(g): list(range(g, len(plan['batches']), 2)) for g in (0, 1)},
        replay_batch_index=2, replay_owner=0, parent_anchor_batch_index=3,
        center_anchor_batch_index=6, nonzero_input_probe_batch_index=7,
        native_plan_sha256=plan['plan_sha256'])


def native_seed_for_job(job):
    dispatch(job['native_plan'])
    if job['native_seed'] != NATIVE_SEED:
        raise ValueError('Original paired physical seed required')
    return NATIVE_SEED


def reconstruct_plan(job, capsule):
    if (job.get('class_column_native_v35') is not True or job.get('coupling_fitting') is not True
            or job.get('recurrent_fitting') is not False or job.get('snn_training') is not False
            or job.get('human_data_uploaded') is not False or job.get('required_GPU_workers') != 2
            or job.get('human_supervised_connector') is not True or job.get('native_execution') != BACKEND
            or job.get('native_seed') != NATIVE_SEED or job.get('tasks') != ['3class']):
        raise ValueError('New typed supervised class-column native pilot required')
    actual = make_plan(capsule, '3class', job['class_column_design'])
    if actual != job['native_plan']:
        raise ValueError('Immutable column pilot/capsule/slot program changed')
    return actual
