import numpy as np
import pytest
from tools.audit_population_mc_precision import brier_parts


def test_diagonal_removal_on_three_independent_binary_trajectories():
    z=np.array([[1.,0.],[0.,1.],[1.,0.]])
    result=brier_parts(z,np.array([.5,.5]))
    assert result['naive']==pytest.approx(-4/9)
    assert result['off_diagonal']==pytest.approx(-2/3)
    assert np.mean(result['per_repeat_pair'])==pytest.approx(result['off_diagonal'])


def test_stratified_component_vectors_are_moments_not_new_neural_repetitions():
    z=np.array([[.6,.4],[.2,.8],[.4,.6]])
    a=brier_parts(z,[.3,.7]);b=brier_parts(z[[2,0,1]],[.3,.7])
    assert a['off_diagonal']==pytest.approx(b['off_diagonal'])
    with pytest.raises(ValueError):brier_parts(np.vstack([z,z]),[.3,.7])
