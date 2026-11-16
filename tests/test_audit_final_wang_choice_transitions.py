import numpy as np

from tools.audit_final_wang_choice_transitions import cell_result, longest_dwell, transitions


def trial(answer, *, tie=False, timeout=False):
    return dict(choice=answer, tie=tie, timeout=timeout, label=0, noise_level=.92)


def test_pair_counts_keep_tie_timeout_in_denominator_and_reconcile_inflow():
    before = {(0, 0): trial(0), (1, 0): trial(-1, tie=True),
              (2, 0): trial(1), (3, 0): trial(-1, timeout=True)}
    after = {(0, 0): trial(-1, timeout=True), (1, 0): trial(0),
             (2, 0): trial(1), (3, 0): trial(0)}
    cells = transitions(before, after, k=2)
    summary = cell_result(cells[.92, 0], 0, [.5, .5, 0., 0.])
    assert summary["paired_paths"] == 4
    assert summary["reference_counts"] == [1, 1, 1, 1]
    assert summary["challenger_counts"] == [2, 1, 0, 1]
    assert summary["signed_outcome_inflow"] == [2, 0, 0, 1]
    assert summary["signed_outcome_outflow"] == [-1, 0, -1, -1]
    assert summary["correct_count_change"] == 1 and summary["accuracy_MAE_change"] == -.25
    assert summary["tie_count_change"] == -1 and summary["timeout_count_change"] == 0


def test_precommit_dwell_restarts_on_interruption():
    clock = np.arange(8, dtype=float) * 10
    assert longest_dwell([False] * 8, clock) == 0.
    assert longest_dwell([True, True, False, True, True, True, False, True], clock) == 20.
