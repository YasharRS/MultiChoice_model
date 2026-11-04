import numpy as np
import pytest
from tools.audit_protected_temporal_transfer import integrate,winner,evidence_matrix,native_transfer
from bridge.schedule import construct_schedule


def test_integral_matches_actual_rounded_clock_and_is_causal():
    rng=np.random.default_rng(7);e=rng.uniform(size=(2,30,3))
    schedule=construct_schedule(e,1.,offset_ms=1050.)
    for ms in (0.,166.7,300.,500.,833.3,1000.,2000.):
        np.testing.assert_allclose(integrate(e,ms),schedule[500:500+min(round(ms/.1),10000)].sum(0)*.1,atol=1e-9,rtol=0)
    changed=e.copy();changed[:,10:]=1000.
    np.testing.assert_array_equal(integrate(e,300.),integrate(changed,300.))
    np.testing.assert_array_equal(integrate(e*0,1000),np.zeros((2,3)))


def test_zero_and_tie_diagnostic_mass_is_explicit_and_not_a_fitted_decoder():
    a=np.array([[0.,0.,0.],[1.,1.,0.],[0.,3.,0.]])
    samples=[dict(noise_level=.68,label=0) for _ in range(3)]
    _,hard=evidence_matrix(a,samples,False)
    np.testing.assert_allclose(hard,[[0,1/3,0,1/3,1/3]])
    _,soft=evidence_matrix(a,samples,True)
    np.testing.assert_allclose(soft,[[1/6,1/2,0,0,1/3]])
    with pytest.raises(ValueError):integrate(-np.ones((1,30,3)),300.)


def test_actual_decision_floor_uses_elapsed_neural_clock_and_end_of_dwell():
    e=np.ones((1,30,3));e[:,:,0]=2.;e[:,15:,1]=8.
    sample=dict(noise_level=.68,label=0,source_id='a')
    rows=[dict(index=7,repeat=i,slot=i,choice=0,L_s=.3,gap_hz=5.,**sample) for i in range(3)]
    summary,paths=native_transfer(rows,e,[sample],[7])
    assert summary['floor_fraction']==1.
    assert summary['cumulative_input_winner_change_fraction']==1.
    assert summary['native_disagrees_with_full_input_fraction']==1.
    assert all(p['input_winner_at_decision']==0 and p['input_winner_full']==1 for p in paths)


def test_unequal_class_counts_are_not_pooled():
    samples=[dict(noise_level=.68,label=0)]*3+[dict(noise_level=.68,label=1)]
    _,matrix=evidence_matrix(np.array([[2.,0.,0.]]*3+[[0.,0.,2.]]),samples,False)
    assert matrix.shape==(2,5)
    np.testing.assert_array_equal(matrix,[[1,0,0,0,0],[0,0,1,0,0]])
