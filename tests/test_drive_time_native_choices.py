"""Actual-outcome, pairing, weighting and incomplete-coverage safeguards."""
from copy import deepcopy
import json
import numpy as np
import pytest

from behavioral.research.drive_time_native_choice import (
    actual_choices, paired_choices, score, noimage_choices, subset_counts,
    original_blocks, coverage, original_gate, pilot_gate, followup_family, matched_families,
)
from tools.review_drive_time_native_choices import check_bank


def fixture(sources=5):
    samples = [dict(source_id=f'{c}/image{s}', label=c, noise_level=n)
               for c in range(3) for s in range(sources) for n in (.68,.74,.8,.86,.92)]
    counts = np.array([[.9 if c == s['label'] else .05 for c in range(3)] for s in samples])
    correct = np.zeros((len(samples), 5))
    wrong = np.zeros_like(correct)
    for i, sample in enumerate(samples):
        correct[i, sample['label']] = 1.
        wrong[i, 2] = 1.
    rows = []
    for i, sample in enumerate(samples):
        rows.append(dict(sample, index=i, repeat=0, split='test_noisy', native_seed=2026110201,
                         batch=i//20, slot=i%20, choice=sample['label'], tie=False, timeout=False,
                         threshold_hz=20., readout_gate_fraction=.25,
                         readout_rule='gated_sustained_same_winner', readout_dwell_ms=50., readout_margin_hz=0.,
                         physical_native_path=dict(ref='account/run', version=1, batch=i//20, slot=i%20, seed=2026110201)))
    return samples, counts, correct, wrong, rows


def test_actual_ties_and_timeouts_remain_errors_with_no_fabricated_answers():
    samples, counts, _, _, rows = fixture(1)
    rows[0].update(choice=-1, tie=True)
    rows[1].update(choice=-1, timeout=True)
    p = actual_choices(rows, samples, list(range(len(samples))), 3)
    assert p[0, 3] == p[1, 4] == 1 and not p[:2, :3].any()
    result = score(counts, p, samples)
    assert result['unique_fraction'] == pytest.approx(13/15)
    assert result['tie_fraction'] == result['timeout_fraction'] == pytest.approx(1/15)
    rows[0]['timeout'] = True
    with pytest.raises(ValueError, match='disjoint'):
        actual_choices(rows, samples, list(range(len(samples))), 3)


@pytest.mark.parametrize('field', ['slot','native_seed','noise_level','source_id','label','readout_dwell_ms'])
def test_even_one_changed_stream_stimulus_or_readout_rejects_pairing(field):
    samples, _, _, _, rows = fixture(1)
    new = deepcopy(rows)
    new[0][field] = 'other' if field == 'source_id' else new[0][field] + 1
    if field == 'slot':
        new[0]['physical_native_path']['slot'] = new[0]['slot']
    with pytest.raises(ValueError):
        paired_choices(new, rows, samples, list(range(len(samples))), 3)


def test_missing_duplicate_or_reused_native_paths_are_never_imputed():
    samples, _, _, _, rows = fixture(1)
    ids = list(range(len(rows)))
    with pytest.raises(ValueError, match='Missing native'):
        actual_choices(rows[:-1], samples, ids, 3)
    bad = deepcopy(rows)
    bad[-1] = deepcopy(bad[0])
    with pytest.raises(ValueError, match='duplicate'):
        actual_choices(bad, samples, ids, 3)
    bad = deepcopy(rows)
    bad[-1].update(batch=bad[0]['batch'], slot=bad[0]['slot'], physical_native_path=deepcopy(bad[0]['physical_native_path']))
    with pytest.raises(ValueError, match='physical path'):
        actual_choices(bad, samples, ids, 3)


def test_condition_weighting_is_invariant_to_splitting_an_image_weight():
    samples, counts, p, _, _ = fixture(1)
    base = score(counts, p, samples)
    twice = samples + deepcopy(samples)
    result = score(np.concatenate([.3*counts,.7*counts]), np.concatenate([p,p]), twice)
    assert result['choice_jsd'] == pytest.approx(base['choice_jsd'])
    assert result['accuracy_mae'] == pytest.approx(.1)
    assert result['groups'] == base['groups']
    assert result['balanced_accuracy'] == 1.


def test_noimage_control_never_uses_image_class_or_test_outcomes():
    samples, counts, _, _, _ = fixture(2)
    p = noimage_choices(counts, samples)
    np.testing.assert_allclose(p[:, :3], 1/3, rtol=0, atol=1e-15)
    changed = deepcopy(samples)
    for s in changed:
        s['label'] = (s['label']+1)%3
        s['source_id'] += '-unseen'
    np.testing.assert_array_equal(p, noimage_choices(counts, changed))


def test_incomplete_original_blocks_cannot_pass_despite_perfect_pilot_choices():
    samples, counts, p, wrong, _ = fixture()
    blocks = original_blocks(counts, samples)
    ids = set(range(len(samples)))
    for sources in blocks:
        ids.remove(next(i for i, s in enumerate(samples) if s['source_id'] in sources))
    result = original_gate(counts, p, wrong, samples, sorted(ids))
    assert result['complete_blocks'] == result['improved_blocks'] == 0
    assert result['status'] == 'pending_original_block_coverage'
    assert not result['original_stability_pass']
    complete = original_gate(counts, p, wrong, samples, list(range(len(samples))))
    assert complete['complete_blocks'] == complete['improved_blocks'] == 5
    assert complete['original_stability_pass']


def test_no_held_train_mass_is_allowed_and_silence_cannot_pass_choice_gate():
    samples, counts, p, wrong, _ = fixture(1)
    counts[0] = 0
    with pytest.raises(ValueError, match='ownTRAIN'):
        subset_counts(counts, [0,1])
    samples, counts, p, wrong, _ = fixture(1)
    candidate, baseline = score(counts,p,samples), score(counts,wrong,samples)
    assert pilot_gate(candidate, baseline, 3, True)
    assert not pilot_gate(candidate, baseline, 3, False)
    silent = p.copy()
    silent[:, :3] = 0
    silent[:, -1] = 1
    assert not pilot_gate(score(counts,silent,samples), baseline, 3, True)


def test_family_needs_three_source_contexts_and_never_selects_held_winner():
    def records(n):
        return [dict(family=f, context=f'source_{i}', relative_jsd_gain=.1, pilot_gate_passed=True)
                for f in ('full','drive_time') for i in range(n)]
    assert followup_family(records(2))['next_TRAIN_family'] is None
    result = followup_family(records(3))
    assert result['next_TRAIN_family'] == 'full'
    assert not result['held_family_selection_performed'] and not result['final_identity_selected']
    assert result['original_stability_still_required']


def test_unverified_bank_is_rejected_before_native_endpoint_access(tmp_path):
    path = tmp_path/'comparison.json'
    path.write_text(json.dumps(dict(schema='drive_time_connector_prospective_TRAIN_native_bank_v1',
                                   status='incomplete_or_invalid')))
    with pytest.raises(ValueError, match='independently verified'):
        check_bank(path, {}, {}, {})


def test_matched_full_head_and_frozen_reference_fallback_are_distinct():
    a = dict(choice_jsd=.1, accuracy_mae=.2, groups=[[.8,0]])
    b = dict(choice_jsd=.2, accuracy_mae=.3, groups=[[.8,0]])
    rows = [dict(context='source_0', family='drive_time', candidate=a, reference=b),
            dict(context='source_0', family='full', candidate=b, reference=b),
            dict(context='source_1', family='drive_time', candidate=a, reference=b)]
    result = matched_families(rows)
    assert result[0]['full_arm'] == 'actual_full_head'
    assert result[1]['full_arm'] == 'frozen_reference_fallback'
    assert all(r['drive_minus_full_jsd'] == pytest.approx(-.1) for r in result)
    assert all(not r['held_evaluation_performed'] for r in result)
