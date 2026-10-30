"""Native repetitions must not weaken full-coverage or locked-model checks."""
from copy import deepcopy
import pytest
from behavioral.research.repeated_scope import reconstruct_repeated_plan, merge_coverage
from behavioral.research.repeated_subset_plan import make_subset_plan
from tests.test_repeated_subset_plan import setting
from tests.test_repeated_wang_plan import Capsule


def fixture():
    capsule = Capsule(3)
    plans = [make_subset_plan(capsule, '3class', setting(), ['0/0', '1/0', '2/0'],
        shard_index=i, shard_count=2) for i in range(2)]
    readout = dict(threshold_hz=25., gate_fraction=.75)
    entries, rows = [], []
    for i, plan in enumerate(plans):
        candidate = plan['batches'][0]['setting']
        entries.append(dict(subset_repeated_coverage=plan['coverage'],
            native_seed=20261101, decision_readout=readout, locked_candidate=candidate,
            evaluation_lock_sha256='one-lock', allowed_confidence=['parametric']))
        for batch in plan['batches'][2:]:
            for slot, item in enumerate(batch['items']):
                if item is None:
                    continue
                rows.append(dict(item, phase=batch['phase'], setting=candidate,
                    candidate=candidate['id'], threshold_hz=25., readout_gate_fraction=.75,
                    native_seed=20261101, batch=batch['index'], slot=slot,
                    physical_native_path=dict(ref=f'owner/shard{i}', version=1,
                        batch=batch['index'], slot=slot, seed=20261101)))
    return capsule, plans, entries, rows


def test_subset_merger_certifies_only_its_actual_declared_sources():
    capsule, _, entries, rows = fixture()
    result = merge_coverage(entries, rows, capsule)
    assert result['schema'] == 'robust_wang_subset_repeated_bank_v1'
    assert result['coverage_field'] == 'subset_repeated_coverage'
    assert result['coverage']['native_data_paths'] == 150
    assert result['coverage']['full_evaluation'] is False
    assert result['coverage']['goal_complete'] is False


@pytest.mark.parametrize('damage', ['missing_shard', 'missing_path', 'duplicate_path',
    'scope', 'source', 'readout', 'circuit', 'seed', 'lock'])
def test_subset_merge_rejects_partial_or_inconsistent_native_experiments(damage):
    capsule, _, entries, rows = fixture()
    if damage == 'missing_shard': entries.pop()
    elif damage == 'missing_path': rows.pop()
    elif damage == 'duplicate_path': rows.append(deepcopy(rows[0]))
    elif damage == 'scope':
        entries[1]['full_repeated_coverage'] = entries[1].pop('subset_repeated_coverage')
    elif damage == 'source': entries[1]['subset_repeated_coverage']['source_ids'].append('0/1')
    elif damage == 'readout': entries[1]['decision_readout'] = dict(threshold_hz=30., gate_fraction=.75)
    elif damage == 'circuit': entries[1]['locked_candidate'] = dict(id='changed')
    elif damage == 'seed': entries[1]['native_seed'] += 1
    else: entries[1]['evaluation_lock_sha256'] = 'different'
    with pytest.raises(ValueError): merge_coverage(entries, rows, capsule)


def test_reconstruction_requires_fresh_seed_and_exact_subset_scope():
    capsule, plans, _, _ = fixture()
    job = dict(native_plan=plans[0], native_seed=20261101, tasks=['3class'],
               recurrent_fitting=False, decision_readout=dict(threshold_hz=25., gate_fraction=.75))
    assert reconstruct_repeated_plan(job, capsule) == plans[0]
    from tools.collect_robust_wang import reconstruct_plan
    assert reconstruct_plan(job,capsule)==plans[0]
    with pytest.raises(ValueError, match='fresh'):
        reconstruct_repeated_plan(dict(job, native_seed=1729), capsule)
    wrong = deepcopy(job)
    wrong['native_plan']['coverage']['full_evaluation'] = True
    with pytest.raises(ValueError, match='scope'):
        reconstruct_repeated_plan(wrong, capsule)
    with pytest.raises(ValueError, match='locked'):
        reconstruct_repeated_plan(dict(job, recurrent_fitting=True), capsule)
    unknown=deepcopy(job);unknown['native_plan']['stage']='unknown_repeated_experiment'
    with pytest.raises(ValueError,match='Unknown repeated scope'):
        reconstruct_plan(unknown,capsule)


def test_subset_paths_cannot_be_certified_as_full_coverage():
    capsule, _, entries, rows = fixture()
    for entry in entries:
        entry['full_repeated_coverage'] = entry.pop('subset_repeated_coverage')
    with pytest.raises(ValueError, match='incomplete'):
        merge_coverage(entries, rows, capsule)


def test_full_merger_keeps_both_clean_and_noisy_native_repetitions():
    from tests.test_repeated_wang_validation import fixture as full_fixture
    capsule, candidate, readout, rows = full_fixture()
    entry = dict(full_repeated_coverage=dict(shard_count=1, shard_index=0,
        native_repeats_per_image=10), native_seed=20261031,
        decision_readout=readout, locked_candidate=candidate,
        evaluation_lock_sha256='full-lock', allowed_confidence=['parametric'])
    result = merge_coverage([entry], rows, capsule)
    assert result['schema'] == 'robust_wang_full_repeated_bank_v1'
    assert result['coverage_field'] == 'full_repeated_coverage'
    assert result['coverage']['native_data_paths'] == 20
    assert result['coverage']['clean_images'] == result['coverage']['noisy_images'] == 1
    with pytest.raises(ValueError, match='incomplete'):
        merge_coverage([entry], [r for r in rows if r['split'] == 'test_noisy'], capsule)
