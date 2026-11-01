import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from bridge.data import sha256
from bridge.frozen_case_data import load_case
from tools.collect_frozen_case_cache import validate_events, check_noise_audit


def test_partition_equality_cannot_hide_repeated_first_event_counts():
    arrays = {}
    for case in ('original', 'physical_initial', 'trained'):
        regional = np.zeros((1, 30, 400, 3, 3), dtype=np.uint8)
        regional[0, 0, 4, 1, 2] = 25
        regional[0, 1, 4, 1, 2] = 1
        arrays[case + '__regional_sum'] = regional
        arrays[case + '__global_sum'] = regional.sum((-2, -1)).astype(np.uint16)
    with pytest.raises(ValueError, match='temporal bounds'):
        validate_events(arrays, 1)
    for case in ('original', 'physical_initial', 'trained'):
        arrays[case + '__regional_sum'][0, 1] = 0
        arrays[case + '__global_sum'][0, 1] = 0
    assert validate_events(arrays, 1)['trained'] == [25]


def test_train_audit_rejects_wrong_seed_and_noise_level():
    source = 'cow/object0'; level = .68
    seed = int.from_bytes(hashlib.blake2b(f'42|{source}|cumulative|shared-prefix'.encode(), digest_size=8).digest(), 'little')
    row = dict(source_id=source, noise_level=level, input=dict(kind='generated_visual_TRAIN', source_id=source,
        spec=dict(level=level, mode='cumulative', seed=42, gray=127, jpeg_quality=95), derived_seed=seed,
        visible_pixels=100, selected_pixels=68, changed_foreground_pixels=67, image_space_background=127,
        legacy_absolute_path_seed=False, mask_sha256='a'*64, encoded_sha256='b'*64))
    check_noise_audit(row)
    row['input']['derived_seed'] += 1
    with pytest.raises(ValueError, match='canonical random seed'):
        check_noise_audit(row)


def make_proof(tmp_path):
    def save(name, value):
        path = tmp_path / name; path.write_text(json.dumps(value)); return path
    binding = save('binding.json', {})
    # Two shards arrive out of image order; one chunk also contains TEST rows.
    chunk_rows = [[dict(split='train_augmented', row_index=1, source_id='dog/b', label=1),
                   dict(split='test_clean', row_index=0, source_id='cow/test', label=0)],
                  [dict(split='train_augmented', row_index=0, source_id='cow/a', label=0)]]
    chunks = []
    for number, values in enumerate(chunk_rows):
        arrays = {}
        for case in ('original', 'physical_initial', 'trained'):
            regional = np.zeros((len(values), 30, 400, 3, 3), dtype=np.uint8)
            for i, row in enumerate(values):
                regional[i, 4 + row['row_index'], 2, 1, 2] = 3 + row['row_index']
            arrays[case + '__regional_sum'] = regional
            arrays[case + '__global_sum'] = regional.sum((-2, -1)).astype(np.uint16)
        path = tmp_path / f'chunk{number}.npz'; np.savez_compressed(path, **arrays)
        rp = save(f'chunk{number}.json', values)
        chunks.append(dict(array_path=str(path), sha256=sha256(path), rows_path=str(rp), rows_sha256=sha256(rp)))
    samples = save('samples.json', [chunk_rows[1][0], chunk_rows[0][0]])
    test = save('test.json', [chunk_rows[0][1]])
    identity = dict(profile='gray_background', model_settings=dict(conv1_t=5., conv2_t=5., conv3_t=10.),
                    checkpoint_sha256='a'*64, parameter_sha256='b'*64, channel_threshold_sha256=None)
    proof = dict(schema='verified_frozen_SNN_cases_v1', status='verified', task='3class', classes=['cow', 'dog', 'horse'],
        ref='owner/cache', chunks=chunks, cases={c: identity for c in ('original', 'physical_initial', 'trained')},
        splits=dict(train_augmented=dict(n=2, samples_path=str(samples), samples_sha256=sha256(samples)),
                    test_clean=dict(n=1, samples_path=str(test), samples_sha256=sha256(test))),
        jobs_manifest=str(binding), jobs_manifest_sha256=sha256(binding), inventory=str(binding), inventory_sha256=sha256(binding),
        input_audit=str(binding), input_audit_sha256=sha256(binding))
    return save('proof.json', proof)


def test_sparse_reader_restores_image_bin_and_region_order_across_shards(tmp_path):
    proof = make_proof(tmp_path)
    data = load_case(proof, 'trained', 'train_augmented', 'regional_sum')
    assert data['matrices']['times'].shape == (60, 3600)
    values = data['matrices']['times'].toarray().reshape(2, 30, 400, 3, 3)
    assert values[0, 4, 2, 1, 2] == 3 and values[1, 5, 2, 1, 2] == 4
    assert values.sum() == 7
    assert data['matrices']['totals'][0, 2*9+5] == 3
    presence = load_case(proof, 'original', 'train_augmented', 'global_presence')
    assert presence['matrices']['times'].sum() == 2
    assert [r['source_id'] for r in presence['rows']] == ['cow/a', 'dog/b']
    test = load_case(proof, 'original', 'test_clean', 'global_sum')
    assert test['matrices']['times'].sum() == 3 and len(test['rows']) == 1


def test_sparse_reader_rejects_changed_published_arrays(tmp_path):
    proof = make_proof(tmp_path); p = json.loads(proof.read_text())['chunks'][0]['array_path']
    with Path(p).open('ab') as stream:
        stream.write(b'changed')
    with pytest.raises(ValueError, match='first-event array changed'):
        load_case(proof, 'trained', 'train_augmented', 'global_sum')


def test_matched_case_nested_fit_and_independent_replay_use_only_train_rows(tmp_path):
    from tools.fit_frozen_case_connectors import run
    from tools.review_frozen_case_connectors import review
    from tools.review_frozen_case_streamed import review as streamed_review
    from threadpoolctl import threadpool_limits
    proof = make_proof(tmp_path); p = json.loads(proof.read_text())
    rows = [dict(split='train_augmented', row_index=i*6+j, source_id=f'{c}/source{s}', label=label,
                 noise_level=level) for i, (label, c, s) in enumerate(
                     (label, c, s) for label, c in enumerate(p['classes']) for s in range(10))
            for j, level in enumerate((0., .68, .74, .8, .86, .92))]
    # A deliberately contradictory TEST label is present in the same NPZ.
    # Its strong signal must never enter the TRAIN contexts.
    raw_rows = rows + [dict(split='test_clean', row_index=0, source_id='cow/test', label=2, noise_level=0.)]
    regional = np.zeros((len(raw_rows), 30, 400, 3, 3), dtype=np.uint8)
    for i, row in enumerate(raw_rows):
        regional[i, 0, row['label'], 0, 0] = 12 if row['noise_level'] == 0 else 4
        regional[i, 3, 10 + i//6, 1, 1] = 1
    arrays = {case + '__' + rep: value for case in ('original', 'physical_initial', 'trained')
              for rep, value in [('regional_sum', regional), ('global_sum', regional.sum((-2, -1)).astype(np.uint16))]}
    ap = tmp_path/'train.npz'; np.savez_compressed(ap, **arrays)
    rp = tmp_path/'train_rows.json'; rp.write_text(json.dumps(raw_rows))
    sp = tmp_path/'samples.json'; sp.write_text(json.dumps(rows))
    p['chunks'] = [dict(array_path=str(ap), sha256=sha256(ap), rows_path=str(rp), rows_sha256=sha256(rp))]
    p['splits']['train_augmented'] = dict(n=len(rows), samples_path=str(sp), samples_sha256=sha256(sp))
    proof.write_text(json.dumps(p))
    with threadpool_limits(limits=1):
        result = run(proof, 'trained', tmp_path/'study', seconds=120)
        checked = review(tmp_path/'study', tmp_path/'review')
        streamed = streamed_review(tmp_path/'study', tmp_path/'streamed')
    assert result['status'] == 'complete' and checked['status'] == 'verified'
    assert checked['contexts_replayed'] == 41 and checked['normal_equation_fits_checked'] == 369
    assert result['row_count'] == 180 and result['source_count'] == 30
    assert checked['case'] == 'trained' and not checked['human_fit_accepted']
    assert streamed['memory_bounded_replay'] and streamed['replay_block_images'] == 64
    assert streamed['nested_metrics'] == checked['nested_metrics']
    for path in (tmp_path/'study').rglob('context.npz'):
        with np.load(path, allow_pickle=False) as a:
            assert not np.any(a['training_indices'] >= len(rows))
            assert not np.any(a['validation_indices'] >= len(rows))


def test_dashboard_requires_all_three_reviewed_cases_before_calling_analysis_complete(tmp_path):
    from tools.watch_research import linked_readout_progress
    root = tmp_path/'repo'; root.mkdir()
    base = tmp_path/'work/iterative_human_fit/round0'; folder = base/'cases'; folder.mkdir(parents=True)
    (base/'continuation.json').write_text(json.dumps(dict(frozen_case_analysis=dict(fits={'3class':str(folder)}))))
    (folder/'progress.json').write_text(json.dumps(dict(task='3class', status='complete')))
    assert linked_readout_progress('round0', root)[0]['status'] == 'progress_recorded'
    cases = {}
    for case in ('original', 'physical_initial', 'trained'):
        path = folder/(case+'.json'); path.write_text(json.dumps(dict(status='verified', contexts_replayed=41)))
        cases[case] = dict(review=str(path), review_sha256=sha256(path))
    (folder/'comparison.json').write_text(json.dumps(dict(schema='matched_fixed_SNN_case_readout_comparison_v1', status='complete', cases=cases)))
    result = linked_readout_progress('round0', root)[0]
    assert result['status'] == 'complete' and result['independent_review_verified']
    assert not result['human_fit_accepted'] and not result['process_liveness_verified']
    (folder/'trained.json').write_text(json.dumps(dict(status='verified', contexts_replayed=1)))
    assert linked_readout_progress('round0', root)[0]['status'] == 'progress_recorded'
