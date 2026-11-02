"""Full K3 frozen-family R3 extension with exact cached paths excluded.

GPU inputs may include held stimuli; human outcomes stay local and unscored
until the original ownTRAIN gates and observer policy have been frozen.
"""
from copy import deepcopy
from behavioral.pilot.common import fingerprint
from behavioral.pilot.gpu import validate_plan
from behavioral.research.current_noisy_r10 import make_plan as reference_plan, NATIVE_SEED
from behavioral.research.native_precision_plan import reference_items
from behavioral.research.drive_time_native_plan import selected_indices
from behavioral.research.drive_matched_native_plan import verify_training_gain

STAGE = 'frozen_K3_mean_matched_full_native_R3_extension'
DATA_PHASE = 'native_coverage_frozen_K3_R3'
BACKEND = 'two_gpu_frozen_native_coverage_v1'
CONTEXTS = [f'source_{i}__drive_time' for i in range(5)] + [f'subject_{i}__drive_time' for i in (0, 1, 2, 4)]


def cached_keys(capsule, name):
    """Existing mean-control R0 for nine heads, precision R1/2 for five."""
    ids = selected_indices(capsule, name, '3class')
    repeats = (0, 1, 2) if name.startswith('source_') else (0,)
    return {(i, r) for i in ids for r in repeats}


def make_plan(capsule, reference, contexts, gains, *, shard_index, shard_count=6):
    if len(capsule.classes) != 3 or contexts != CONTEXTS or set(contexts) != set(gains):
        raise ValueError('Exactly nine valid frozen K3 drive-time heads; subject3 remains reference fallback')
    if set(capsule.human_contexts) != set(contexts):
        raise ValueError('Transported numerical-validity scope changed')
    if type(shard_index) is not int or shard_count != 6 or not 0 <= shard_index < shard_count:
        raise ValueError('Six disjoint registered account shards required')
    if reference.get('evidence_case') != 'causal-kernel' or reference.get('gain') != 16. or reference.get('window_ms') != 1000. or reference.get('contrast') != 1.:
        raise ValueError('Fixed original visual reference required')
    base = reference_plan(capsule, '3class', reference, shard_index=0, shard_count=1)
    n = len(capsule.samples['test_noisy'])
    streams = [reference_items(base, r, n) for r in (0, 1, 2)]
    if any(len({s[i]['expected_slot'] for s in streams}) != 3 for i in range(n)):
        raise ValueError('Three distinct native reference streams/image required')
    batches = deepcopy(base['batches'][:3]); batches[2]['phase'] = 'baseline_anchor'
    candidates = []; assigned = {}; cached = {}
    for name in contexts:
        gain = float(gains[name]); verify_training_gain(capsule, name, reference, gain)
        setting = deepcopy(reference)
        setting.update(id='coverage-mean-matched-'+name, evidence_case=name,
            mapping_sha256=capsule.cases[name]['mapping_sha256'], gain=gain)
        candidates.append(setting)
        known = cached_keys(capsule, name); cached[name] = [list(k) for k in sorted(known)]
        queues = {s: [] for s in range(20)}
        for i in range(n):
            for r in (0, 1, 2):
                if (i, r) not in known:
                    item = streams[r][i]; queues[item['expected_slot']].append(item)
        # Split each physical-slot queue, avoiding index-modulo slot imbalance.
        queues = {s: q[shard_index::shard_count] for s, q in queues.items()}
        assigned[name] = sorted([[i['index'], i['repeat']] for q in queues.values() for i in q])
        for offset in range(max(map(len, queues.values()))):
            values = [None]*20
            for slot, queue in queues.items():
                if offset < len(queue):
                    values[slot] = dict(queue[offset], role='frozen_family_full_stimulus_native_extension')
            batches.append(dict(index=len(batches), phase=DATA_PHASE, setting=deepcopy(setting), items=values))
    plan = dict(schema='human_pilot_native_plan_v1', stage=STAGE, task='3class', seed=1729,
        neural_seed=NATIVE_SEED, batch_size=20, batches=batches, candidates=candidates,
        reference_candidate=deepcopy(reference), reference_unsharded_plan_sha256=base['plan_sha256'],
        gain_rule='mean_matched', calibrated_gain_by_context={n: float(gains[n]) for n in contexts},
        human_outcomes_included=False, human_supervised_connector=True, raw_human_records_included=False,
        sensory_kind='prepared_evidence_capsule', sensory_training_scope='frozen_human_ownTRAIN_heads_full_stimulus_transport_only',
        native_execution=BACKEND, coverage=dict(scope='frozen_K3_full_native_R3_disjoint_extension',
            shard_index=shard_index, shard_count=shard_count, contexts=list(contexts),
            path_keys_by_context=assigned, cached_path_keys_by_context=cached,
            native_data_paths=sum(map(len, assigned.values())),
            total_full_R3_model_paths=3*n*len(contexts), cached_native_paths=sum(map(len, cached.values())),
            combined_repetitions=3, full_presented_noisy_coverage=False,
            full_coverage_requires_all_shards_and_cached_paths=True, final_R10_confirmation=False),
        human_held_scoring_allowed=False,
        reference_fallback='Original ownTRAIN gates; numerically invalid subject3 and every unqualified context use byte-exact matched reference paths/observers.',
        stream_pairing='Exact actual reference repeats0/1/2 seed/slot. Conditions/images reuse streams; retain clustering.',
        goal_complete=False, independent_final_test=False)
    plan['plan_sha256'] = fingerprint(plan); dispatch(plan); return plan


def dispatch(plan):
    validate_plan(plan)
    if plan['stage'] != STAGE or plan['native_execution'] != BACKEND or plan['neural_seed'] != NATIVE_SEED:
        raise ValueError('Registered fixed-family full-coverage plan required')
    scope = plan['coverage']; reference = plan['reference_candidate']
    if scope['contexts'] != CONTEXTS or scope['shard_count'] != 6 or scope['final_R10_confirmation'] or scope['full_presented_noisy_coverage']:
        raise ValueError('A partial shard cannot assert full coverage/final R10')
    known = {c['id']: c for c in plan['candidates']}; seen = {n: set() for n in CONTEXTS}
    for b in plan['batches']:
        if b['phase'] == DATA_PHASE:
            s = deepcopy(b['setting']); name = s['evidence_case']
            if s != known.get(s['id']) or s['gain'] != plan['calibrated_gain_by_context'][name]:
                raise ValueError('Fixed head/gain changed')
            for key in ('id', 'evidence_case', 'mapping_sha256', 'gain'): s[key] = reference[key]
            if s != reference: raise ValueError('No new timing/circuit/readout parameter')
            cached = {tuple(k) for k in scope['cached_path_keys_by_context'][name]}
            for slot, item in enumerate(b['items']):
                if item is None: continue
                key = item['index'], item['repeat']
                if item['repeat'] not in (0, 1, 2) or item['expected_slot'] != slot or key in seen[name] or key in cached:
                    raise ValueError('Changed/duplicated/cached physical path')
                seen[name].add(key)
        elif b['phase'] not in ('background_control', 'rotating_control', 'baseline_anchor') or b['setting'] != reference:
            raise ValueError('Old control/anchor must remain exact')
    if {n: sorted(map(list, keys)) for n, keys in seen.items()} != scope['path_keys_by_context']:
        raise ValueError('Shard coverage differs')
    if sum(map(len, seen.values())) != scope['native_data_paths'] or plan['batches'][2]['phase'] != 'baseline_anchor':
        raise ValueError('Native path count/old anchor differs')
    return dict(batches_by_gpu={str(g): list(range(g, len(plan['batches']), 2)) for g in (0, 1)},
        replay_batch_index=2, replay_owner=0, native_plan_sha256=plan['plan_sha256'])


def native_seed_for_job(job):
    dispatch(job['native_plan'])
    if job.get('native_seed') != NATIVE_SEED: raise ValueError('Exact paired seed required')
    return NATIVE_SEED


def reconstruct_plan(job, capsule):
    if job.get('native_execution') != BACKEND or job.get('required_GPU_workers') != 2 or any(job.get(k) is not False for k in ('recurrent_fitting', 'snn_training', 'human_data_uploaded')):
        raise ValueError('Fixed full2000-neuron Wang and no raw human upload required')
    native_seed_for_job(job); p = job['native_plan']; c = p['coverage']
    actual = make_plan(capsule, p['reference_candidate'], c['contexts'], p['calibrated_gain_by_context'], shard_index=c['shard_index'], shard_count=c['shard_count'])
    if actual != p: raise ValueError('Immutable head/input/seed/slot/cache/shard plan changed')
    return actual
