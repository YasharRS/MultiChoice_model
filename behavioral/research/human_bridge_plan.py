"""Paired R1 runs of independently qualified, fold-specific human heads."""
from copy import deepcopy
from behavioral.pilot.common import fingerprint
from behavioral.pilot.gpu import validate_plan
from behavioral.research.current_noisy_r10 import make_plan as original, NATIVE_SEED

STAGE = 'human_TRAIN_bridge_native_R1'
DATA_PHASE = 'human_bridge_noisy_R1'
BACKEND = 'two_gpu_human_bridge_v1'


def make_plan(capsule, task, reference, contexts):
    if (task != '3class' or reference.get('evidence_case') != 'causal-kernel'
            or reference.get('gain') != 16. or reference.get('contrast') != 1.
            or reference.get('window_ms') != 1000.):
        raise ValueError('Current independently qualified three-class transfer only')
    if not contexts or len(contexts) != len(set(contexts)) or any(c not in capsule.human_contexts for c in contexts):
        raise ValueError('Exact independently qualified context list required')
    base = original(capsule, task, reference, shard_index=0, shard_count=1)
    batches = deepcopy(base['batches'][:3]); batches[2]['phase'] = 'baseline_anchor'
    items = {}
    for b in base['batches'][2:]:
        for slot, item in enumerate(b['items']):
            if item is not None and item['repeat'] == 0:
                if item['index'] in items or slot != item['expected_slot']:
                    raise ValueError('Reference stream/slot duplication')
                items[item['index']] = deepcopy(item)
    if set(items) != set(range(540)):
        raise ValueError('All540presented noisy images required')
    buckets = {s: [] for s in range(20)}
    for _, item in sorted(items.items()):
        buckets[item['expected_slot']].append(item)
    candidates = []
    for context in contexts:
        setting = deepcopy(reference)
        setting.update(id='human-'+context, evidence_case=context,
            mapping_sha256=capsule.cases[context]['mapping_sha256'])
        candidates.append(setting)
        for offset in range(max(map(len,buckets.values()))):
            values = [None]*20
            for slot, bucket in buckets.items():
                if offset < len(bucket):
                    values[slot] = dict(bucket[offset], role='fold_specific_human_head_R1')
            batches.append(dict(index=len(batches),phase=DATA_PHASE,setting=deepcopy(setting),items=values))
    plan = dict(schema='human_pilot_native_plan_v1', stage=STAGE, task=task, seed=1729,
        neural_seed=NATIVE_SEED, batch_size=20, batches=batches, candidates=candidates,
        reference_candidate=deepcopy(reference), reference_unsharded_plan_sha256=base['plan_sha256'],
        human_outcomes_included=False, human_supervised_connector=True, raw_human_records_included=False,
        sensory_kind='prepared_evidence_capsule', sensory_training_scope='human_TRAIN_supervised_evidence_capsule', native_execution=BACKEND,
        coverage=dict(scope='qualified_human_heads_full_presented_noisy_R1', source_images=108,
            noisy_images=540, clean_images_simulated=0, contexts=list(contexts), native_data_paths=540*len(contexts),
            native_repeats_per_image_per_head=1, final_R10_confirmation=False),
        reference_fallback='Use cached matching reference repeat0 for every unqualified outer context. Do not select a head by held outcomes.',
        stream_pairing='Same actual reference repeat0 seed and physical replica slot per image across heads; head comparisons are paired, not extra independent repetitions.',
        goal_complete=False,independent_final_test=False)
    plan['plan_sha256'] = fingerprint(plan)
    dispatch(plan)
    return plan


def dispatch(plan):
    validate_plan(plan)
    if plan['stage'] != STAGE or plan['native_execution'] != BACKEND or plan['neural_seed'] != NATIVE_SEED:
        raise ValueError('Explicit paired human-bridge plan required')
    known = {c['id']:c for c in plan['candidates']}
    if len(known) != len(plan['candidates']):
        raise ValueError('Unique human heads required')
    reference = plan['reference_candidate']
    for b in plan['batches']:
        if b['phase'] == DATA_PHASE:
            setting = deepcopy(b['setting'])
            if b['setting'] != known.get(setting['id']):
                raise ValueError('Unregistered human head')
            for key in ('id','evidence_case','mapping_sha256'):
                setting[key] = reference[key]
            if setting != reference:
                raise ValueError('Only the evidence head and its static TRAIN scale may differ')
        elif b['phase'] not in ('background_control','rotating_control','baseline_anchor') or b['setting'] != reference:
            raise ValueError('Exact unchanged native controls/anchor required')
    if len(plan['batches']) < 4 or plan['batches'][2]['phase'] != 'baseline_anchor':
        raise ValueError('Actual old-image replay anchor required')
    indices = list(range(len(plan['batches'])))
    return dict(batches_by_gpu={str(g):indices[g::2] for g in (0,1)}, replay_batch_index=2,
        replay_owner=0, native_plan_sha256=plan['plan_sha256'])


def native_seed_for_job(job):
    dispatch(job['native_plan'])
    if job.get('native_seed') != NATIVE_SEED:
        raise ValueError('Reference native seed must be retained')
    return NATIVE_SEED


def reconstruct_plan(job,capsule):
    if (job.get('native_execution') != BACKEND or job.get('required_GPU_workers') != 2
            or job.get('recurrent_fitting') is not False or job.get('snn_training') is not False
            or job.get('human_data_uploaded') is not False):
        raise ValueError('Full fixed Wang and private human-trained evidence required')
    native_seed_for_job(job)
    p = job['native_plan']
    actual = make_plan(capsule,job['tasks'][0],p['reference_candidate'],p['coverage']['contexts'])
    if actual != p:
        raise ValueError('Declared image/head/slot schedule changed')
    return actual
