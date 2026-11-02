import numpy as np
import pytest
from tools.audit_current_R10_transfer import input_features, matrix_for, choice


def test_input_means_are_physical_time_weighted_and_causal():
    row = dict(choice=0, tie=False, L_s=.15, gap_hz=12.)
    # Prefix list is the actual production 30 bins, with unequal rounded widths.
    bounds = np.rint(np.linspace(0, 1000, 31) / .1) * .0001
    rates = np.zeros((30, 3)); rates[:3, 0] = 8; rates[3:12, 1] = 2; rates[12:, 2] = 9
    row['input_mean_hz'] = (np.diff(bounds) @ rates).tolist()
    actual = input_features(rates, bounds, [row])
    assert actual['full_input_choice'] == 2 and actual['causal_input_choices'] == [0]
    future = rates.copy(); future[12:, 2] = 30
    row2 = dict(row, input_mean_hz=(np.diff(bounds) @ future).tolist())
    assert input_features(future, bounds, [row2])['causal_input_choices'] == [0]
    with pytest.raises(ValueError, match='input means'):
        input_features(rates, bounds, [dict(row, input_mean_hz=[0, 0, 0])])


def test_rank_ties_zero_and_missing_decisions_remain_distinct():
    assert choice([0, 0, 0]) == 4
    assert choice([1, 1, 0]) == 3
    rows = [dict(label=0, decisions=[0, 4]), dict(label=1, decisions=[1, 1]), dict(label=2, decisions=[3, 2])]
    s = matrix_for(rows, 3, 'decisions')
    assert s['accuracy'] == pytest.approx(2 / 3)
    assert np.array(s['confusion']).sum(1).tolist() == [1, 1, 1]
    assert s['response_frequencies'][3:] == pytest.approx([1 / 6, 1 / 6])
