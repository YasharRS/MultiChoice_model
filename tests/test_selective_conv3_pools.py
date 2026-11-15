import numpy as np
import pytest

from behavioral.research.selective_conv3_pools import (
    apply_pool_calibration,
    build_pool_candidates,
    coordinate,
    expanded_pool_candidates,
    expanded_sizes,
    fit_pool_calibration,
    spike_counts,
    visual_pool_candidates,
)


def test_pool_search_is_selective_fold_local_and_human_guided():
    labels = np.repeat(np.arange(3), 4)
    noise = np.tile([.68, .68, .92, .92], 3)
    prior = [np.arange(3600 * label, 3600 * (label + 1)) for label in range(3)]
    first = np.zeros((15, 90_000), dtype=np.uint8)
    choice = np.full((15, 3), np.nan)
    for row, (label, level) in enumerate(zip(labels, noise, strict=True)):
        first[row, prior[label][:16]] = 1
        bonus = level == .68
        if bonus:
            first[row, prior[label][16]] = 30
        probability = .9 if bonus else .6
        choice[row] = (1 - probability) / 2
        choice[row, label] = probability
    # This highly active first-bin cell has no own-class advantage.
    first[:12, prior[0][17]] = 1
    training = np.arange(12)
    labels, noise = np.r_[labels, 0, 1, 2], np.r_[noise, .68, .68, .68]
    candidates = build_pool_candidates(first, labels, noise, training, prior, choice)
    visual = next(candidate for candidate in candidates if 16 in candidate.visual_starts)
    guided = next(candidate for candidate in candidates if 16 in candidate.human_starts)
    assert guided.proxy_loss < visual.proxy_loss
    assert all(14 <= len(pool) <= 17 for pool in guided.pools)
    assert any(len(pool) != 16 for pool in guided.pools)
    assert all(set(pool) <= set(prior[label][:17]) for label, pool in enumerate(guided.pools))
    assert any(candidate.visual_starts == (32, 64) for candidate in candidates)
    assert len({candidate.pools for candidate in candidates}) == len(candidates)

    first[12:, :] = 15
    choice[12:, :] = 1 / 3
    labels[12:], noise[12:] = -1, np.nan
    assert build_pool_candidates(first, labels, noise, training, prior, choice) == candidates


def test_exact_first_bin_counts_and_physical_identity():
    first = np.zeros((2, 90_000), dtype=np.uint8)
    first[0, [0, 1, 2, 89999]] = [1, 30, 30, 2]
    counts = spike_counts(first, [(0, 1), (2,), (89999,)])
    assert counts.shape == (2, 30, 3)
    assert counts[0, 0, 0] == 1
    assert counts[0, 29, 0] == counts[0, 29, 1] == counts[0, 1, 2] == 1
    assert not counts[1].any() and counts.sum() == 4
    assert coordinate(89999) == (399, 14, 14)
    first[0, 0] = 31
    with pytest.raises(ValueError, match="First bins"):
        spike_counts(first, [(0, 1), (2,), (89999,)])


def test_visual_and_expanded_stages_have_separate_eligibility_and_no_128_cap():
    labels = np.repeat(np.arange(3), 4)
    noise = np.tile([.68, .68, .92, .92], 3)
    training = np.arange(12)
    prior = [np.arange(3600 * label, 3600 * (label + 1)) for label in range(3)]
    first = np.zeros((13, 90_000), dtype=np.uint8)
    human = np.full((13, 3), np.nan)
    for label, n in enumerate((190, 220, 310)):
        rows = np.flatnonzero(labels == label)
        first[np.ix_(rows, prior[label][:n - 20])] = 1
        first[np.ix_(rows[:2], prior[label][n - 20:n])] = 30
        first[training, prior[label][n]] = 1  # No class advantage despite many spikes.
        for row, probability in zip(rows, (.9, .9, .6, .6), strict=True):
            human[row] = (1 - probability) / 2
            human[row, label] = probability

    args = (first, np.r_[labels, -1], np.r_[noise, np.nan], training, prior)
    visual = visual_pool_candidates(*args)
    assert [tuple(map(len, candidate.pools)) for candidate in visual] == [(16,)*3, (32,)*3, (64,)*3]
    assert all(not candidate.human_starts and candidate.proxy_loss is None for candidate in visual)
    assert expanded_sizes(*args) == (16, 32, 64, 128, 256, 512)

    grown = expanded_pool_candidates(*args, human, incumbent=visual[-1], size=256, device="cpu", seen=visual)
    assert 1 <= len(grown) <= 6
    assert len({candidate.pools for candidate in grown}) == len(grown)
    for candidate in grown:
        assert candidate.human_starts == (256,) and not candidate.visual_starts
        assert candidate.proxy_loss is not None
        for label, n in enumerate((190, 220, 310)):
            assert abs(len(candidate.pools[label]) - min(n, 256)) <= 2
            assert set(candidate.pools[label]) <= set(prior[label][:n])
    first[-1] = 15
    human[-1] = 1 / 3
    assert expanded_pool_candidates(*args, human, incumbent=visual[-1], size=256, device="cpu", seen=visual) == grown
    assert expanded_pool_candidates(*args, human, incumbent=visual[-1], size=256, device="cpu", seen=grown) == []


def test_raw_and_normalized_arms_match_balanced_training_total_and_keep_silence():
    counts = np.zeros((5, 30, 3), dtype=np.uint16)
    counts[0, 0] = [6, 6, 3]
    counts[1, 0] = [6, 4, 3]
    counts[2, 0] = [2, 9, 3]
    counts[3, 0] = [4, 4, 9]
    reference = np.full(counts.shape, 51.)
    reference[4] = np.nan
    train, labels, noise = [0, 1, 2, 3], [0, 0, 1, 2, -1], [.68] * 4 + [np.nan]
    calibration = fit_pool_calibration(counts, reference, labels, noise, train)
    raw_hz = apply_pool_calibration(counts, calibration, normalized=False)
    scaled_hz = apply_pool_calibration(counts, calibration, normalized=True)
    weights = np.array([1/6, 1/6, 1/3, 1/3])
    np.testing.assert_allclose(weights @ scaled_hz[train].mean(axis=1), [51.] * 3)
    np.testing.assert_allclose(weights @ raw_hz[train].mean(axis=1).sum(axis=1), 3 * 51.)
    assert not raw_hz[4].any() and not scaled_hz[4].any()
    assert not raw_hz[:, 1:].any() and not scaled_hz[:, 1:].any()

    counts[4, 0] = [80, 0, 0]
    assert fit_pool_calibration(counts, reference, labels, noise, train) == calibration
    # Held peaks are checked only when the native evaluator receives those rows.
    assert apply_pool_calibration(counts, calibration, normalized=True)[4, 0, 0] > 10_000
