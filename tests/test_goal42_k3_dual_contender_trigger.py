import numpy as np

from tools.audit_goal42_k3_dual_contender_trigger import first_trigger, rolling_counts


def test_fixed_trigger_waits_for_complete_dwell_and_strict_rank():
    rolling = np.array([[8, 6, 7, 7, 8, 7, 8], [8, 7, 7, 7, 7, 8, 9], [1, 1, 1, 7, 1, 1, 1]])
    assert first_trigger(rolling[:, :6], gate=1, dwell=2, threshold=6) is None
    assert first_trigger(rolling, gate=1, dwell=2, threshold=6) == (6, 1, 0)


def test_permutation_and_future_extension_do_not_change_existing_trigger():
    rolling = np.array([[2, 8, 8, 9, 7], [1, 8, 8, 7, 9], [4, 2, 4, 5, 6]])
    first = first_trigger(rolling[:, :4], gate=1, dwell=2, threshold=6)
    assert first == (3, 0, 1)
    assert first_trigger(rolling, gate=1, dwell=2, threshold=6) == first
    permutation = [2, 0, 1]
    tick, leader, rival = first_trigger(rolling[permutation], gate=1, dwell=2, threshold=6)
    assert (tick, permutation[leader], permutation[rival]) == first


def test_rolling_counts_drop_tick_outside_trailing_500():
    spikes = np.zeros((3, 501), dtype=np.uint8)
    spikes[0, [0, 499, 500]] = [12, 3, 7]
    rolling = rolling_counts(spikes)
    assert rolling[0, [0, 499, 500]].tolist() == [12, 15, 10]
