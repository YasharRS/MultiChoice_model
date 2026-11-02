import numpy as np
import pytest
from tools.audit_human_contrast_result import align_response_matrix


def test_raw_trial_insertion_order_is_not_condition_order():
    raw={(0.92,1):[.1,.8,.1,0,0],(0.68,0):[.9,.05,.05,0,0]}
    actual=align_response_matrix(raw,[[.68,0],[.92,1]])
    np.testing.assert_array_equal(actual[0],raw[.68,0])
    np.testing.assert_array_equal(actual[1],raw[.92,1])


def test_ordering_repair_never_hides_missing_or_duplicated_conditions():
    raw={(0.68,0):[1,0,0,0,0]}
    with pytest.raises(ValueError):align_response_matrix(raw,[[.68,0],[.68,0]])
    with pytest.raises(ValueError):align_response_matrix(raw,[[.92,0]])
