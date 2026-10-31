"""Keep internal repeated sampling separate from full stimulus confirmation."""
from __future__ import annotations

from .repeated_plan import make_repeated_plan
from .repeated_subset_plan import make_subset_plan
from .repeated_validation import validate_rows
from .repeated_subset_validation import validate_subset_rows


STAGES = {
    'robust_full_repeated': ('full_repeated_coverage', 'robust_wang_full_repeated_bank_v1'),
    'robust_subset_repeated': ('subset_repeated_coverage', 'robust_wang_subset_repeated_bank_v1'),
}


def reconstruct_repeated_plan(job, capsule):
    """Rebuild a declared locked experiment, never substitute a search plan."""
    from .gated_readout import GATE_FRACTIONS
    from .intrinsic_gpu import neural_seed_for_job
    from behavioral.pilot.common import THRESHOLDS

    supplied = job['native_plan']
    stage = supplied['stage']
    if stage not in STAGES:
        raise ValueError('An explicit full or internal-subset repeated stage is required')
    if job.get('recurrent_fitting') is not False or len(supplied['candidates']) != 1:
        raise ValueError('Repeated sampling must retain one locked circuit')
    readout = job['decision_readout']
    if (readout.get('rule', 'threshold_gate') != 'threshold_gate' or
            readout['threshold_hz'] not in THRESHOLDS or
            readout['gate_fraction'] not in GATE_FRACTIONS):
        raise ValueError('Unsupported locked decision readout')
    coverage = supplied['coverage']
    options = dict(repeats=coverage['native_repeats_per_image'],
                   shard_index=coverage['shard_index'],
                   shard_count=coverage['shard_count'],
                   neural_seed=neural_seed_for_job(job))
    if stage == 'robust_full_repeated':
        if coverage.get('full_evaluation', True) is not True:
            raise ValueError('A subset cannot be relabeled as a full evaluation')
        return make_repeated_plan(capsule, job['tasks'][0], supplied['candidates'][0], **options)
    if (coverage.get('scope') != 'internal_noisy_search_subset' or
            coverage.get('full_evaluation') is not False):
        raise ValueError('Internal subset scope must remain explicit')
    return make_subset_plan(capsule, job['tasks'][0], supplied['candidates'][0],
                            coverage['source_ids'],pairing=coverage.get('native_pairing','packed_subset_v1'), **options)


def merge_coverage(entries, rows, capsule):
    """Validate all shards and every native path under exactly one coverage scope."""
    if not entries:
        raise ValueError('No verified native shards supplied')
    keys = [{key for key, _ in STAGES.values() if key in entry} for entry in entries]
    if any(len(key) != 1 for key in keys) or any(key != keys[0] for key in keys):
        raise ValueError('Search, subset and full repeated scopes cannot be mixed')
    field = next(iter(keys[0]))
    schema = next(schema for key, schema in STAGES.values() if key == field)
    first = entries[0]
    coverage = first[field]
    count = coverage['shard_count']
    if not isinstance(count, int) or count < 1:
        raise ValueError('Invalid declared native shard count')
    if len(entries) != count or {entry[field]['shard_index'] for entry in entries} != set(range(count)):
        raise ValueError('A native shard is missing or duplicated')
    per_shard = {'shard_index', 'shard_data_batches', 'shard_native_trials'}
    common = {key: value for key, value in coverage.items() if key not in per_shard}
    for entry in entries:
        if {key: value for key, value in entry[field].items() if key not in per_shard} != common:
            raise ValueError('Shard coverage protocols differ')
        for key in ('native_seed', 'decision_readout', 'locked_candidate',
                    'evaluation_lock_sha256', 'allowed_confidence'):
            if entry[key] != first[key]:
                raise ValueError('Selected model/readout differs across shards')
    options = dict(neural_seed=first['native_seed'])
    if field == 'full_repeated_coverage':
        validated, data = validate_rows(rows, capsule, first['locked_candidate'],
            first['decision_readout'], repeats=coverage['native_repeats_per_image'], **options)
    else:
        validated, data = validate_subset_rows(rows, capsule, first['locked_candidate'],
            first['decision_readout'], coverage, **options)
        validated.update(source_ids=coverage['source_ids'],
            source_ids_sha256=coverage['source_ids_sha256'],
            selected_noisy_indices=coverage['selected_noisy_indices'])
    return dict(schema=schema, coverage_field=field, coverage=validated, data=data)
