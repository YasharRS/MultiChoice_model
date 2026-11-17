"""Independent source-string, frozen-mask, target and C-resampling audit.

Does not import the producer or its pooled-protocol implementation, mutate data,
reload native paths, recompute unchanged endpoint bootstraps, or perform fits.
"""
from pathlib import Path
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
import os

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
            'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import numpy as np

OUT = Path(__file__).resolve().parent
NOISES = (.68, .74, .8, .86, .92)
EXPECTED = {'3class': (10800, 15, 122, 10785, 2435, 8350, 418, 5, 19),
            '4class': (14400, 76, 162, 14324, 3207, 11117, 558, 33, 18)}


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


verified = {}


def verify_pins(obj):
    if isinstance(obj, dict):
        if 'path' in obj and 'sha256' in obj:
            path = Path(obj['path'])
            actual = verified.get(str(path))
            if actual is None:
                actual = sha(path)
                verified[str(path)] = actual
            assert actual == obj['sha256'], ('Changed source pin', path.name)
            if 'bytes' in obj:
                assert path.stat().st_size == obj['bytes'], ('Changed byte count', path.name)
        for value in obj.values():
            verify_pins(value)
    elif isinstance(obj, list):
        for value in obj:
            verify_pins(value)


largest = defaultdict(float)


def close(actual, expected, label, atol=1e-10):
    a, b = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
    assert a.shape == b.shape, (label, a.shape, b.shape)
    assert np.isfinite(a).all() and np.isfinite(b).all(), label
    diff = float(np.max(np.abs(a - b))) if a.size else 0.0
    largest[label] = max(largest[label], diff)
    assert np.allclose(a, b, atol=atol, rtol=0), (label, diff)


def csv_rows(path):
    with Path(path).open(encoding='utf-8', newline='') as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        rows = list(reader)
    return fields, rows


def independent_summary(rows, k):
    groups = defaultdict(list)
    people = sorted({row['subject_id'] for row in rows})
    for row in rows:
        groups[row['subject_id'], int(row['true_label_vision']),
               float(row['noise_level'])].append(row)
    result = {name: [] for name in ('matrix', 'accuracy', 'DT', 'RT', 'C')}
    for noise in NOISES:
        for label in range(k):
            probabilities, endpoints = [], defaultdict(list)
            for person in people:
                group = groups[person, label, noise]
                choices = [int(row['choice_vision']) for row in group
                           if row['valid_choice'] == 'True']
                assert choices
                probabilities.append([sum(v == j for v in choices) / len(choices)
                                      for j in range(k + 2)])
                for name, field in [('DT', 'decision_time_s'),
                                    ('RT', 'reaction_time_s'),
                                    ('C', 'confidence_0_100')]:
                    values = [float(row[field]) for row in group
                              if row['valid_' + name] == 'True']
                    assert values and all(math.isfinite(v) for v in values)
                    endpoints[name].append(math.fsum(values) / len(values))
            matrix = [math.fsum(p[j] for p in probabilities) / len(people)
                      for j in range(k + 2)]
            result['matrix'].append(matrix)
            result['accuracy'].append(matrix[label])
            for name in ('DT', 'RT', 'C'):
                result[name].append(math.fsum(endpoints[name]) / len(people))
    return {name: np.asarray(values) for name, values in result.items()}


def independent_C_draws(rows, k, seed):
    """Rebuild only C cubes; finite sums/counts replace producer nanmeans."""
    people = sorted({row['subject_id'] for row in rows})
    sources = [sorted({row['source_id'] for row in rows
                       if int(row['true_label_vision']) == c}) for c in range(k)]
    assert len(people) == 20 and all(len(s) == 36 for s in sources)
    person_index = {person: i for i, person in enumerate(people)}
    source_index = [{source: i for i, source in enumerate(members)}
                    for members in sources]
    cubes = [np.full((20, 36, 5), np.nan) for _ in range(k)]
    seen = set()
    for row in rows:
        c = int(row['true_label_vision'])
        loc = (c, person_index[row['subject_id']], source_index[c][row['source_id']],
               NOISES.index(float(row['noise_level'])))
        assert loc not in seen
        seen.add(loc)
        if row['valid_C'] == 'True':
            cubes[c][loc[1:]] = float(row['confidence_0_100'])
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(200):
        source_draws = [rng.integers(len(group), size=36) for group in sources]
        arms = []
        for _arm in range(2):
            person_draw = rng.integers(20, size=20)
            conditions = []
            for cube, source_draw in zip(cubes, source_draws):
                selected = cube[person_draw[:, None], source_draw[None, :], :]
                count = np.isfinite(selected).sum(axis=1)
                assert np.all(count > 0)
                per_person = np.nansum(selected, axis=1) / count
                conditions.append(per_person.sum(axis=0) / len(person_draw))
            arms.append(np.asarray(conditions))
        values.append(float(np.abs(arms[0] - arms[1]).sum() / (k * len(NOISES))))
    margin = max(1e-4, float(np.quantile(values, .95, method='linear')))
    return values, margin


manifest = read(OUT / 'dataset_manifest.json')
targets = read(OUT / 'targets.json')
policy = read(OUT / 'protocol.json')
receipt = read(OUT / 'mask_receipt.json')
selected = read(receipt['private']['path'])
six = read(manifest['six_method_report']['path'])
six_review = read(manifest['six_method_review']['path'])
three = read(six['threeway_report']['path'])
three_review = read(six['threeway_review']['path'])
whole = read(six['DT_whole_trial_report']['path'])
frozen = read(selected['original_mask_source']['path'])
three_receipt = read(three['mask_freeze_receipt']['path'])
previous_C = read(three['prior_confidence_report']['path'])
resamples = read(targets['confidence_resamples']['path'])
for document in (manifest, targets, receipt, selected, six, three, whole,
                 frozen, three_receipt, previous_C):
    verify_pins(document)
# Native summary pins cited by the sealed confidence report are verified, without
# loading or rerunning native trial predictions.
assert six_review['status'] == three_review['status'] == 'passed'
assert six_review['report_sha256'] == manifest['six_method_report']['sha256']
assert three_review['report_sha256'] == six['threeway_report']['sha256']
assert manifest['source']['sha256'] == policy['source_sha256'] == (
    '590c2c6d5cca779476997af94557e560766297ae6a45e1f734850b3336c6ef45')
assert selected['new_thresholds'] == selected['new_variance_rankings'] == 0
assert receipt['frozen_DT_and_C_masks_reused'] is True
assert receipt['original_mask_source'] == selected['original_mask_source']
assert three_receipt['private_masks'] == selected['original_mask_source']
assert resamples['iterations'] == 200 and resamples['masks_fixed'] is True
assert resamples['only_confidence_recomputed'] is True
assert resamples['other_margins_reused_from_DT_method3'] is True
assert targets['new_observer_fits'] == 0
for name in ('new_thresholds', 'new_variance_rankings', 'new_native_runs',
             'new_model_fits', 'new_observer_fits', 'original_values_changed'):
    assert manifest[name] == 0
assert manifest['source_overwritten'] is False
assert manifest['fitting_handoff'] == dict(
    new_objective_registration_required=True, do_not_mix_old_target_scores=True,
    endpoint_aware_loader_required=True, confidence_uses_matching_native_image_mask=True,
    old_optimization_costs_and_failed_guards_preserved=True, fitting_started=False)
fields, source_rows = csv_rows(manifest['source']['path'])
assert len(source_rows) == len({r['trial_id'] for r in source_rows}) == 25200
allowed = {'valid_C', 'valid_joint', 'preprocess_flags', 'preprocess_reasons',
           'preprocess_record_role'}
extra = ['DT3_C1_policy_id', 'C_screen_Roshan_image', 'raw_valid_C', 'raw_valid_joint']
summary, lexical_cells_checked = {}, 0
for task, expected in EXPECTED.items():
    source_n, drop_n, screen_n, keep_n, masked_n, valid_n, c_images_n, overlap_n, minimum = expected
    k = 3 if task == '3class' else 4
    old = six['tasks'][task]['methods']['3']
    target = targets['tasks'][task]
    raw = [r for r in source_rows if r['task'] == task]
    dt = set(frozen['tasks'][task]['reasons']['DT_extreme_slow'])
    screen = set(frozen['tasks'][task]['roshan_excluded_image_indices'])
    assert selected['tasks'][task]['removed_DT_trial_ids'] == sorted(dt)
    assert selected['tasks'][task]['C_screened_image_indices'] == sorted(screen)
    assert len(dt) == drop_n and len(screen) == screen_n and len(raw) == source_n
    # Compare against the independently verified six-method private receipt too.
    six_private = read(read(six['mask_receipt']['path'])['private']['path'])
    verify_pins(six_private)
    assert dt == set(six_private['tasks'][task]['DT_whole_trial'])
    expected_retained = [r for r in raw if r['trial_id'] not in dt]
    out_fields, actual = csv_rows(manifest['datasets'][task]['path'])
    assert out_fields == fields + extra
    assert len(actual) == keep_n == len(expected_retained)
    assert len({r['trial_id'] for r in actual}) == keep_n
    for original, row in zip(expected_retained, actual):
        for field in fields:
            if field not in allowed:
                assert row[field] == original[field], ('Changed original source field', task, field)
                lexical_cells_checked += 1
        is_screened = int(original['vision_sample_index']) in screen
        assert row['raw_valid_C'] == original['valid_C']
        assert row['raw_valid_joint'] == original['valid_joint']
        assert row['C_screen_Roshan_image'] == str(is_screened)
        assert row['valid_C'] == str(original['valid_C'] == 'True' and not is_screened)
        assert row['valid_joint'] == str(original['valid_joint'] == 'True' and row['valid_C'] == 'True')
        assert row['DT3_C1_policy_id'] == 'DT3_C1_20261118_' + manifest['protocol']['sha256'][:12]
        flags = original['preprocess_flags'] + ('|' if original['preprocess_flags'] else '') + 'user_selected_DT3_C1_20261118'
        reasons = original['preprocess_reasons']
        if is_screened:
            flags += '|fixed_Roshan_image_C_mask_only'
            reasons += ('|' if reasons else '') + 'high_between_person_C_variance_image_not_recording_error'
        assert row['preprocess_flags'] == flags and row['preprocess_reasons'] == reasons
        assert row['preprocess_record_role'] == 'user_selected_DT3_C1_processed'
    counts = Counter(int(row['vision_sample_index']) for row in actual)
    valid_C = [row for row in actual if row['valid_C'] == 'True']
    overlap = sum(r['trial_id'] in dt and int(r['vision_sample_index']) in screen for r in raw)
    assert overlap == overlap_n
    assert sum(row['C_screen_Roshan_image'] == 'True' for row in actual) == masked_n
    assert len(valid_C) == valid_n
    assert len({r['vision_sample_index'] for r in valid_C}) == c_images_n
    assert len(counts) == (540 if k == 3 else 720)
    assert min(counts.values()) == minimum
    assert len({r['subject_id'] for r in actual}) == 20
    for endpoint in ('choice', 'DT', 'RT'):
        assert all(row['valid_' + endpoint] == 'True' for row in actual)
    independent = independent_summary(actual, k)
    close(independent['matrix'], target['choice_matrix'], 'choice_target')
    for endpoint in ('accuracy', 'DT', 'RT', 'C'):
        close(independent[endpoint].reshape(5, k).T, target['human'][endpoint], endpoint + '_target')
        if endpoint != 'C':
            assert target['human'][endpoint] == old['human'][endpoint]
    assert target['noise_levels'] == list(NOISES)
    assert target['classes'] == six['tasks'][task]['classes']
    assert target['source_dataset'] == manifest['datasets'][task]
    assert target['C_valid_images'] == c_images_n
    assert target['confidence_comparison_requires_matching_frozen_native_image_mask'] is True
    assert target['native_C_model_mask_source'] == selected['original_mask_source']
    for endpoint in ('choice_jsd', 'accuracy', 'DT', 'RT'):
        assert target['margins'][endpoint] == old['margins'][endpoint]
        largest['reused_nonC_margins'] = 0.0
    samples, margin = independent_C_draws(actual, k, 3003475188 if k == 3 else 3791137992)
    close(samples, resamples['samples'][task], 'C_HH_draw')
    close(margin, target['margins']['C'], 'C_HH_margin')
    computed_receipt = dict(source_rows=source_n, removed_whole_DT_trials=drop_n,
        retained_rows=keep_n, source_Roshan_C_images=screen_n,
        DT_and_C_mask_overlap_rows=overlap_n, C_masked_retained_rows=masked_n,
        valid_C_rows=valid_n, valid_choice_rows=keep_n, valid_DT_rows=keep_n,
        valid_RT_rows=keep_n, participants=20, images_choice_DT_RT=len(counts),
        images_C=c_images_n, minimum_rows_per_presented_image=minimum,
        all_retained_measured_values_and_original_order_preserved=True,
        valid_joint_consistent_with_selected_C_mask=True,
        local_file=manifest['datasets'][task])
    assert manifest['tasks'][task] == computed_receipt
    summary[task] = {key: value for key, value in computed_receipt.items() if key != 'local_file'}
    summary[task]['independent_C_HH_margin'] = margin
    summary[task]['all_200_combined_C_draws_reproduced'] = True
    print(json.dumps(dict(task=task, status='passed', retained=keep_n, valid_C=valid_n)), flush=True)
assert manifest['retained_observations'] == 25109
assert manifest['valid_C_observations'] == 19467
assert manifest['original_observations'] == 25200
assert sha(manifest['source']['path']) == manifest['source']['sha256']
audit = dict(schema='independent_user_selected_DT3_C1_audit_v1', status='passed',
    dataset_manifest_sha256=sha(OUT / 'dataset_manifest.json'),
    target_sha256=sha(OUT / 'targets.json'), producer_sha256=sha(OUT / 'prepare_combined.py'),
    protocol_sha256=sha(OUT / 'protocol.json'), review_code_sha256=sha(__file__),
    source_sha256=manifest['source']['sha256'], verified_unique_pins=len(verified),
    preserved_original_string_cells_checked=lexical_cells_checked,
    producer_imported=False, producer_summary_library_imported=False,
    exact_frozen_DT_and_C_mask_identities_verified=True,
    retained_measurements_identities_and_order_preserved=True,
    old_flags_retained_and_new_provenance_verified=True,
    derived_C_and_joint_validity_verified=True, all_targets_independently_reproduced=True,
    unchanged_nonC_margins_reused_exactly=True,
    combined_C_200_draws_each_task_independently_reproduced=True,
    old_nonC_bootstraps_or_native_paths_rerun=False, new_fits_or_simulation=False,
    maximum_absolute_differences=dict(largest), tasks=summary,
    findings=[
        'Exact previously frozen DT whole-trial and Roshan C-image identities were combined without reranking or refitting.',
        'Every original retained measurement and identity string and relative row order are preserved.',
        'Numerical C measurements remain present for provenance; valid_C and valid_joint explicitly exclude screened C.',
        'Choice, DT and RT targets and margins retain exact whole-DT support; only combined C margins were newly resampled.',
        'The 200 common-source/independent-person C draws per task reproduce independently with the original seeds.',
        'Future fitting requires the new dataset identity, endpoint-aware validity, matching native-C image support and preserved prior costs/guards.'
    ], limitations=[
        'This is a user-selected retrospective same-cohort policy; no prospective or held-out validation is established.',
        'No fitting process was launched by this audit; absence of separate concurrent runs is outside its data-artifact scope.'
    ])
with (OUT / 'independent_review.json').open('x', encoding='utf-8') as stream:
    json.dump(audit, stream, indent=2, allow_nan=False)
    stream.write('\n')
print(json.dumps(dict(status='passed', verified_unique_pins=len(verified),
                     maximum_absolute_differences=dict(largest))), flush=True)
