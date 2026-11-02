"""A small registered sensory-drive control, retaining exact reference slots.

No human outcome enters scheduling. Each candidate covers every presented noisy
image once; cached reference repeat0 remains the scored paired control. The
unchanged actual-spike anchor and the nominal circuit controls are technical.
"""
from __future__ import annotations
from copy import deepcopy
from behavioral.pilot.common import fingerprint
from behavioral.pilot.gpu import validate_plan
from behavioral.research.current_noisy_r10 import make_plan as reference_plan, NATIVE_SEED
from bridge.input_reliability_capsule import checked_spec

STAGE = 'causal_input_reliability'
DATA_PHASE = 'input_reliability_noisy_R1'
BACKEND = 'two_gpu_input_reliability_v1'
IDENTITY = dict(condition='unchanged', absolute_sigma=0.)
SETTINGS = {
    '3class': [dict(condition=c, absolute_sigma=0.) for c in ('cumulative', 'ramp')],
    '4class': [dict(condition=c, absolute_sigma=1.) for c in ('absolute_trial', 'absolute_mean')],
}


def input_setting(candidate, spec):
    spec = checked_spec(spec); result = deepcopy(candidate)
    if any(n in result for n in ('input_reliability','input_compression','sensory_variability')):
        raise ValueError('Do not nest sensory families')
    result.update(id='ir-' + spec['condition'], input_reliability=spec)
    return result


def make_plan(capsule, task, candidate, specs):
    if (task not in SETTINGS or candidate.get('evidence_case') != 'causal-kernel'
            or candidate.get('window_ms') != 1000. or candidate.get('contrast') != 1.
            or candidate.get('gain') != {'3class': 16., '4class': 8.}.get(task)):
        raise ValueError('Only the exact current reference input/circuit may be wrapped')
    specs = [checked_spec(s) for s in specs]
    if not specs or any(s not in SETTINGS[task] or s == IDENTITY for s in specs):
        raise ValueError('Only preregistered new compression points; reuse cached identity')
    candidates = [input_setting(candidate, s) for s in specs]
    if len({c['id'] for c in candidates}) != len(candidates):
        raise ValueError('No duplicate input candidate')
    reference = reference_plan(capsule, task, candidate, shard_index=0, shard_count=1)
    baseline = input_setting(candidate, IDENTITY)
    batches = deepcopy(reference['batches'][:2])
    for b in batches:
        b['setting'] = deepcopy(baseline)
    anchor = deepcopy(reference['batches'][2]); anchor.update(index=2, phase='baseline_anchor', setting=deepcopy(baseline))
    batches.append(anchor)
    items = {}
    for batch in reference['batches'][2:]:
        for slot, item in enumerate(batch['items']):
            if item is not None and item['repeat'] == 0:
                if item['index'] in items or item['expected_slot'] != slot:
                    raise ValueError('Paired reference repeat0 has ambiguous physical slots')
                items[item['index']] = deepcopy(item)
    k = int(task[0])
    if set(items) != set(range(180 * k)):
        raise ValueError('All actual presented noisy stimuli required')
    buckets = {s: [] for s in range(20)}
    for _, item in sorted(items.items()):
        buckets[item['expected_slot']].append(item)
    for setting in candidates:
        for offset in range(max(map(len, buckets.values()))):
            values = [None] * 20
            for slot, bucket in buckets.items():
                if offset < len(bucket):
                    values[slot] = dict(bucket[offset], role='input_reliability_R1')
            batches.append(dict(index=len(batches), phase=DATA_PHASE, setting=deepcopy(setting), items=values))
    plan = dict(schema='human_pilot_native_plan_v1', stage=STAGE, task=task, seed=1729,
        neural_seed=NATIVE_SEED, batch_size=20, human_outcomes_included=False,
        sensory_kind='prepared_evidence_capsule', batches=batches, candidates=candidates,
        reference_candidate=deepcopy(candidate), reference_unsharded_plan_sha256=reference['plan_sha256'],
        coverage=dict(scope='all_presented_noisy_input_reliability_R1', noisy_images=180 * k,
            source_images=36 * k, clean_images_simulated=0, native_repeats_per_image=1,
            conditions=[c['id'] for c in candidates], native_data_paths=180 * k * len(candidates),
            technical_anchor_paths=sum(i is not None for i in anchor['items']),
            controls_bypass_visual_compression=True, final_R10_confirmation=False),
        stream_pairing='Actual reference repeat0 seed and physical slot retained for every image across conditions; images reuse native slot streams.',
        independence='Absolute per-trial noise uses source/class/repeat semantic streams, paired with prior relative-noise draws; deterministic controls add no draws. Each reported prediction requires an actual native trajectory; technical replays are excluded.',
        native_execution=BACKEND, goal_complete=False, independent_final_test=False)
    plan['plan_sha256'] = fingerprint(plan); dispatch(plan)
    return plan


def dispatch(plan):
    validate_plan(plan)
    if plan['stage'] != STAGE or plan.get('native_execution') != BACKEND or plan.get('neural_seed') != NATIVE_SEED:
        raise ValueError('Explicit deterministic input-compression native stage required')
    reference = plan['reference_candidate']; known = {c['id']: c for c in plan['candidates']}
    if not known or len(known) != len(plan['candidates']):
        raise ValueError('Distinct registered compression conditions required')
    for b in plan['batches']:
        setting = deepcopy(b['setting']); spec = checked_spec(setting.pop('input_reliability'))
        setting['id'] = reference['id']
        if setting != reference:
            raise ValueError('Neural equations, connector, gain metadata, contrast and input duration stay frozen')
        if b['phase'] == DATA_PHASE:
            if b['setting'] != known.get(b['setting']['id']) or spec not in SETTINGS[plan['task']]:
                raise ValueError('Unregistered scored input')
        elif b['phase'] not in ('background_control', 'rotating_control', 'baseline_anchor') or spec != IDENTITY:
            raise ValueError('Technical controls and old-spike anchor require the exact unchanged input')
    if len(plan['batches']) < 4 or plan['batches'][2]['phase'] != 'baseline_anchor' or any(b['phase'] == 'baseline_anchor' for b in plan['batches'][3:]):
        raise ValueError('Exactly one separately bound old-input anchor required')
    indices = list(range(len(plan['batches'])))
    return dict(batches_by_gpu={str(g): indices[g::2] for g in (0, 1)}, replay_batch_index=2,
                replay_owner=0, native_plan_sha256=plan['plan_sha256'])


def native_seed_for_job(job):
    dispatch(job['native_plan'])
    if type(job.get('native_seed')) is not int or job['native_seed'] != NATIVE_SEED:
        raise ValueError('Actual paired reference native seed required')
    return NATIVE_SEED


def reconstruct_plan(job, capsule):
    if (job.get('native_execution') != BACKEND or job.get('required_GPU_workers') != 2
            or job.get('recurrent_fitting') is not False or job.get('snn_training') is not False
            or job.get('human_data_uploaded') is not False):
        raise ValueError('Frozen private full-Wang input experiment required')
    native_seed_for_job(job); plan = job['native_plan']
    actual = make_plan(capsule, job['tasks'][0], plan['reference_candidate'],
                       [c['input_reliability'] for c in plan['candidates']])
    if actual != plan:
        raise ValueError('Actual image/slot/condition plan changed')
    return actual
