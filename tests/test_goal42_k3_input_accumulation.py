import numpy as np

from tools.audit_goal42_k3_input_accumulation import accumulate


def test_exact_half_open_overlap_of_partial_bin_and_input_end():
    rates = np.array([[100, 20, 0], [0, 300, 0], [1.e6, 0, 0]])
    bounds = np.array([500, 833, 1167, 1500])
    before_next_bin = accumulate(rates, 833, bounds)
    np.testing.assert_allclose(before_next_bin["expected_events_per_neuron"], [3.33, .666, 0.])
    assert before_next_bin["choice"] == 0
    with_partial_second = accumulate(rates, 933, bounds)
    np.testing.assert_allclose(with_partial_second["expected_events_per_neuron"], [3.33, 3.666, 0.])
    assert with_partial_second["choice"] == 1
    assert accumulate(rates, 10000, bounds) == accumulate(rates, 1500, bounds)


def test_equal_positives_tie_but_zero_dose_is_no_evidence():
    rates = np.array([[30, 30, 10]])
    bounds = np.array([500, 700])
    assert accumulate(rates, 500, bounds)["choice"] == 4
    assert accumulate(rates, 700, bounds)["choice"] == 3
    assert accumulate(rates, 700, bounds)["ranks"] == [1, 1, 3]


def test_future_rates_do_not_enter_current_clock_or_break_class_permutation():
    rates = np.array([[300, 120, 30], [0, 0, 1.e6]])
    bounds = np.array([500, 833, 1167])
    original = accumulate(rates, 700, bounds)
    assert original["choice"] == 0
    order = [2, 1, 0]
    permuted = accumulate(rates[:, order], 700, bounds)
    assert order[permuted["choice"]] == original["choice"]
    assert permuted["ranks"] == [original["ranks"][i] for i in order]
