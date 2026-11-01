import numpy as np
import pytest
from tools.audit_locked_full_evidence import decisions,tally


def test_silent_and_tied_evidence_never_invents_a_class_choice():
    result=decisions([[0,0,0],[1,1,0],[0,2,1]])
    assert result.tolist()==[-1,-2,1]
    scores=tally(np.array([0,1,1]),result,3)
    assert scores['accuracy']==pytest.approx(1/3)
    assert scores['response_fractions']==pytest.approx([0,1/3,0,1/3,1/3])


def test_diagnostic_temporal_prefix_does_not_include_later_evidence():
    e=np.array([[[2.,0],[0,1],[0,100]]])
    assert decisions(e[:,:2].sum(axis=1)).item()==0
    assert decisions(e.sum(axis=1)).item()==1
    with pytest.raises(ValueError):decisions([[0,-1]])
