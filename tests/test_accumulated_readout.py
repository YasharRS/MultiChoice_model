import numpy as np

from behavioral.research.accumulated_readout import accumulate, background_boundary, decide


def test_sustained_causal_decision_ignores_future_counts_and_respects_exposure():
    counts = np.zeros((1, 3, 12000), dtype=np.int16)
    counts[0, 1, 500:6000:3] = 4
    clock = np.arange(counts.shape[-1]) * .1
    base = decide(accumulate(counts, clock), 250, 2.)
    assert base[0, :4].tolist() == [1., 0., 0., .3]
    counts[0, 0, 3501:] = 200
    np.testing.assert_array_equal(decide(accumulate(counts, clock), 250, 2.), base)
    after = decide(accumulate(counts, clock), 500, 2.)
    assert after[0, 0] == 0 and after[0, 3] == .55


def test_unresolved_ties_and_silent_paths_remain_separate():
    counts = np.zeros((2, 3, 11000), dtype=np.int16)
    counts[1, :2, 500::20] = 7
    clock = np.arange(counts.shape[-1]) * .1
    result = decide(accumulate(counts, clock), 250, 1.)
    assert result[:, :3].tolist() == [[-1, 0, 1], [-1, 1, 0]]
    assert np.isnan(result[:, 3:]).all()


def test_registered_background_bound_admits_at_most_one_physical_stream():
    counts = np.zeros((20, 3, 11000), dtype=np.int16)
    for i in range(len(counts)):
        counts[i, 0, 500::15] = i + 1
        counts[i, 1, 500::15] = 1
    data = accumulate(counts, np.arange(counts.shape[-1]) * .1)
    threshold = background_boundary(data, 500)
    assert np.count_nonzero(decide(data, 500, threshold)[:, 0] >= 0) == 1
