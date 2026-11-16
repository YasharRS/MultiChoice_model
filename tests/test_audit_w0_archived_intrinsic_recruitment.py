import numpy as np

from tools import audit_w0_archived_intrinsic_recruitment as audit


def test_absolute_support_uses_strict_threshold_exact_duration_and_inclusive_cutoff():
    rolling = np.full(30000, 240, dtype=np.int64)
    rolling[500:1001] = 241
    assert audit.recruitment(rolling, 500) == (241/12, 241/12, 241/12, True, False)
    assert audit.recruitment(rolling, 999)[3:] == (True, False)
    assert audit.recruitment(rolling, 1000)[3:] == (True, True)
    rolling[700] = 240
    assert audit.recruitment(rolling, 1000)[3:] == (True, False)
    assert np.isfinite(audit.recruitment(rolling, -1)).sum() == 0


def test_three_cutoffs_keep_candidate_failure_separate_from_shared_window():
    assert audit.matched_windows(1100, 1000) == ((1100,1000), (1100,1100), (1000,1000))
    assert audit.matched_windows(1100, -1) == ((1100,-1), (1100,1100), (-1,-1))
    assert audit.matched_windows(-1, 1100) == ((-1,1100), (-1,-1), (-1,-1))


def test_summary_counts_threshold_support_without_treating_nan_as_failure():
    values = np.zeros((3, 3, 2, 5))
    values[:, 0, 0] = np.nan
    values[:, 2, 0] = [22, 15, 19, 1, 1]
    values[:, 1, 1] = [24, 18, 20, 1, 0]
    for summary in audit.compare_metrics(values).values():
        assert summary['pair_count'] == 2
        assert summary['undefined_pair_count'] == 1
        assert summary['ever_above_20hz'] == dict(reference=1, candidate=1, gained=1, lost=1)
        assert summary['sustained_above_20hz_50ms'] == dict(reference=1, candidate=0, gained=0, lost=1)
        assert summary['peak_hz']['mean_change'] == 1


def test_matching_rejects_slot_exchanges_or_wrong_stimulus_even_same_group():
    original = [dict(index=i, source_id=str(i), label=i % 4, noise_level=.92,
                     split='test_noisy', repeat=0, expected_slot=i) for i in range(20)]
    hosted = [dict(item, role='different transport label') for item in original]
    assert audit.same_slot_group(original, hosted)
    hosted[1]['noise_level'] = .86
    assert not audit.same_slot_group(original, hosted)
    hosted[1]['noise_level'] = .92
    hosted[0], hosted[1] = hosted[1], hosted[0]
    assert not audit.same_slot_group(original, hosted)
