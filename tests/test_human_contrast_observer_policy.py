import math
import pytest
from tools.review_human_contrast_observers import select_contrast


def test_near_equal_fit_keeps_existing_neural_identity():
    assert select_contrast({1.:.2,.5:.2-5e-13,.25:.2})==1.
    assert select_contrast({1.:.4,.5:.2,.25:.2})==.5


def test_invalid_or_absent_reference_cannot_promote_a_candidate():
    with pytest.raises(ValueError):select_contrast({.5:.2})
    with pytest.raises(ValueError):select_contrast({1.:.2,.5:math.nan})


def test_a_registered_candidate_must_have_actual_better_TRAIN_score():
    assert select_contrast({1.:.2,.5:.21,.25:.3})==1.
    assert select_contrast({1.:.2,.5:.19,.25:.18})==.25
    with pytest.raises(ValueError):select_contrast({1.:.2,.1:.1})
