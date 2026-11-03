import numpy as np
import pytest
from tools.diagnose_class_mix_native_link import prefix_integral, fractions


def test_actual_dwell_end_uses_only_available_physical_input_ticks():
    e=np.arange(120,dtype=float).reshape(30,4)
    got,bins,fraction=prefix_integral(e,.2)
    changed=e.copy();changed[7:]+=100000.
    np.testing.assert_array_equal(prefix_integral(changed,.2)[0],got)
    assert bins==7 and fraction==.2001
    edges=np.rint(np.linspace(50,1050,31)/.1).astype(int)
    np.testing.assert_array_equal(prefix_integral(e,1.)[0],np.diff(edges)@e)
    with pytest.raises(ValueError):prefix_integral(e,float('nan'))


def test_zero_evidence_has_zero_diagnostic_fraction_without_filling():
    e=np.array([[0.,0.,0.,0.],[0.,2.,0.,2.]])
    np.testing.assert_array_equal(fractions(e),[[0.,0.,0.,0.],[0.,.5,0.,.5]])
