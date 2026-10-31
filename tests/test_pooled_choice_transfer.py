import numpy as np
from tools.audit_pooled_choice_transfer import jsd


def test_choice_only_divergence_is_normalized_and_keeps_unanswered_mass():
    human=np.array([[1.,0,0,0],[0,1.,0,0]])
    assert jsd(human,human)==0
    unanswered=np.array([[0,0,0,1.],[0,0,0,1.]])
    assert np.isclose(jsd(human,unanswered),1.)
    assert np.isclose(jsd(human,unanswered),jsd(unanswered,human))
