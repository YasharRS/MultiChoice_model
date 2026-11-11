import numpy as np

from decision.readout import causal_rates
from tools.compare_goal38_fixed_clock_wang import fixed_clock_features
from tools.compare_goal38_sensory_reporting import sensory_features
from tools.fit_goal38_noise_conditioned_observer import predict


def test_causal_rates_integrate_partial_bins_and_decay_past_sensory_offset():
    edges = np.array([0., 100.])
    clock = np.array([0., 25., 50., 75., 100., 150.])
    rates = np.broadcast_to([100., 20.], (len(clock), 1, 2))
    features, leaders, tie, silent = sensory_features(rates, edges, clock)
    expected = [[0., 0., 0.], [50., 0., 25.], [100., 0., 50.],
                [100., 50., 200. / 3], [100., 100., 75.], [0., 100., 200. / 3]]
    np.testing.assert_allclose(np.expm1(features[:, 1:, 0]), expected, atol=1e-12)
    np.testing.assert_allclose(np.expm1(features[:, 1:, 1]), np.array(expected) / 5., atol=1e-12)
    assert leaders.tolist() == [-1, 0, 0, 0, 0, 0]
    assert silent.tolist() == [True, False, False, False, False, False]
    assert not tie.any()


def test_future_rate_and_pool_order_do_not_turn_a_tie_into_a_winner():
    edges = np.array([0., 33.3, 66.7, 100.])
    rates = np.array([[[5., 5., 2.], [100., 1., 2.], [200., 1., 1.]]])
    altered = rates.copy()
    altered[:, 1:] *= 99.
    cutoff = [25.]
    original = sensory_features(rates, edges, cutoff)
    change = sensory_features(altered, edges, cutoff)
    for old, new in zip(original, change, strict=True):
        np.testing.assert_array_equal(old, new)
    features, leader, tie, silent = original
    assert not features[:, 0].any()
    assert leader.tolist() == [-1] and tie.tolist() == [True] and silent.tolist() == [False]


def test_full_wang_fixed_cutoff_uses_real_causal_rates_and_retains_ties():
    counts = np.zeros((3, 3, 11000), dtype=np.int16)
    counts[0, 1, 900:10200:19] = 3
    counts[0, 2, 499:10600:31] = 1
    counts[1, :2, 600:10000:11] = 2
    clock = np.arange(counts.shape[-1]) * .1
    features, leader, tie, silent = fixed_clock_features(counts, clock)
    rate = causal_rates(counts)
    np.testing.assert_allclose(np.expm1(features[0, 1:]),
        np.stack((rate[0, :, 10500], rate[0, :, 10000], rate[0, :, 500:10501].mean(axis=-1))), atol=1e-12)
    assert leader.tolist() == [1, -1, -1]
    assert tie.tolist() == [False, True, False]
    assert silent.tolist() == [False, False, True]
    counts[:, :, 10501:] = 240
    for before, after in zip((features, leader, tie, silent), fixed_clock_features(counts, clock), strict=True):
        np.testing.assert_array_equal(before, after)


def test_matched_observer_nests_the_noise_anchor_and_preserves_report_domains():
    x = np.array([[-2., 3.], [1., -.2], [8., -4.]])
    anchor = np.array([[.45, 1.2, 86.], [.51, 1.31, 72.], [.82, 1.57, 51.]])
    np.testing.assert_allclose(predict(np.zeros(6), x, anchor), anchor, atol=1e-13, rtol=0)
    reports = predict(np.array([.7, -.7, .7, -.7, 2., -2.]), x, anchor)
    assert np.all(reports[:, 0] > 0) and np.all(reports[:, 1] >= reports[:, 0])
    assert np.all((reports[:, 2] >= 0) & (reports[:, 2] <= 100))
