import numpy as np
import pytest
from tools.audit_current_confidence_constraints import dominance_constraints


def test_empirical_dominance_constrains_any_increasing_score_not_just_sigmoid():
    mass = np.array([[.5, .5, 0., 0.], [0., 0., .25, .75]])
    result = dominance_constraints(mass, [80., 50.], [('weak', 0), ('strong', 1)])
    assert len(result) == 1 and result[0]['pair_absolute_error_sum_lower_bound'] == pytest.approx(30.)
    for f in ([0, 0, 100, 100], [20, 21, 40, 50], [70, 70, 70, 70]):
        means = mass @ f
        assert means[0] <= means[1]
        assert sum(abs(np.array([80, 50]) - means)) >= result[0]['pair_absolute_error_sum_lower_bound']


def test_crossing_distributions_and_missing_neural_groups_do_not_create_proofs():
    mass = np.array([[.5, 0, .5], [0, 1, 0], [0, 0, 0]])
    assert dominance_constraints(mass, [90, 10, 100], ['a', 'b', 'missing']) == []
    with pytest.raises(ValueError, match='sum to one'):
        dominance_constraints([[.1, .2], [0, 1]], [80, 20], ['a', 'b'])
