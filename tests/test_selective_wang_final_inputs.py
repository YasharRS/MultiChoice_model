import numpy as np

from behavioral.research import selective_wang_final_inputs as protocol


def test_visual_memberships_are_bounded_and_refinements_keep_sizes():
    prior = tuple(tuple(range(k * 675, (k + 1) * 675)) for k in range(3))
    units = np.concatenate(prior)
    labels = np.repeat(np.arange(3), 3)
    exposures = np.full((9, 2), 20)
    fired = np.full((9, 2, len(units)), 2)
    for label, neurons in enumerate(prior):
        fired[labels == label, :, neurons[0]:neurons[-1]+1] = 9
        fired[labels == label, :, neurons[0]:neurons[0]+225] = 14
    ranks = protocol.visual_ranks(fired, exposures, labels, units, prior)
    initial = protocol.initial_memberships(ranks)
    assert [len(support[0]) for support in initial] == [16, 32, 64, 128]
    assert all(len({n // 225 for n in support[0]}) == 1 for support in initial)
    refinements = protocol.visual_refinements(ranks, list(initial)[-2:], initial)
    assert len(initial) + len(refinements) <= 8
    assert len(refinements) == 2 and set(refinements.values()) == {"visual-diversity"}
    assert {len(support[0]) for support in refinements} == {64, 128}
    assert all(len({n // 225 for n in support[0]}) == 3 for support in refinements)
    assert protocol.expansion_sizes(ranks)[-1] == 1024


def test_tuning_designs_provide_normalization_gain_and_paired_noise():
    labels = np.repeat(np.arange(3), 2)
    levels = np.tile([.68, .92], 3)
    first = np.zeros((6, 90_000), dtype=np.uint8)
    first[:, [0, 10, 20]] = [[1, 2, 3]] * 6
    membership = ((0,), (10,), (20,))
    _, calibration, raw, normalized = protocol.normalized_inputs(first, membership, labels, levels,
                                                                list(range(6)))
    assert np.isclose(calibration.reference_total_hz, 240.)
    assert {item[0] for item in protocol.INPUT_DESIGNS} == {.5, 1.}
    assert {item[1] for item in protocol.INPUT_DESIGNS} == {.8, 1., 1.2}
    assert {item[2] for item in protocol.INPUT_DESIGNS} == {2., 4., 8.}
    fitted = protocol.rate_schedule(raw, normalized, (1., 1., 4.), 12, [0, 1, 2])
    no_noise = protocol.rate_schedule(raw, normalized, (1., 1., 0.), 12, [0, 1, 2])
    assert fitted.max() < 10_000 and not np.array_equal(fitted, no_noise)
    np.testing.assert_array_equal(fitted[3:], 0.)
    np.testing.assert_array_equal(fitted == 0., no_noise == 0.)
