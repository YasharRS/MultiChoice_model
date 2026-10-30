"""Exact input collisions constrain an input-only decoder, not the whole SNN."""
import numpy as np
from tools.audit_evidence_ceiling import collision_bound


def test_identical_vectors_with_different_labels_cannot_both_be_identified():
    x=np.array([[1,0],[1,0],[0,1],[0,1]],dtype=np.uint8)
    r=collision_bound(x,[0,1,1,1],2)
    assert r['unique_vectors']==2 and r['optimistic_observed_accuracy_bound']==.75


def test_separate_noise_oracles_can_overstate_a_single_shared_decoder():
    x=np.array([[1,0],[1,0]],dtype=np.uint8)
    assert collision_bound(x[:1],[0],2)['optimistic_observed_accuracy_bound']==1.
    assert collision_bound(x[1:],[1],2)['optimistic_observed_accuracy_bound']==1.
    assert collision_bound(x,[0,1],2)['optimistic_observed_accuracy_bound']==.5
