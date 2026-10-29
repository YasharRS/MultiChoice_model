import importlib.util
from pathlib import Path
import pytest

SPEC = importlib.util.spec_from_file_location("summarize_wang",Path(__file__).resolve().parents[1]/"tools"/"summarize_wang_pilot.py")
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_exact_tail_uses_conditional_sample_and_inclusive_ties():
    assert MODULE.exact_uniform_test([0,0,0])["exact_p"] is None
    assert MODULE.exact_uniform_test([1,1,1])["exact_p"] == pytest.approx(1.)
    result = MODULE.exact_uniform_test([20,0,0])
    assert result["n_unique"] == 20
    assert result["exact_p"] == pytest.approx(3**-19)
    assert MODULE.exact_uniform_test([3,2,8]) == MODULE.exact_uniform_test([8,3,2])


def test_wilson_keeps_uncertainty_at_all_successes():
    lo,hi = MODULE.wilson(20,20)
    assert .83 < lo < .84
    assert hi == pytest.approx(1.)
    assert MODULE.wilson(0,20)[1] > .16


@pytest.mark.parametrize("counts",[[1,-1],[1.5,2],[True,1],[20]])
def test_invalid_multinomial_counts_rejected(counts):
    with pytest.raises(ValueError):
        MODULE.exact_uniform_test(counts)
