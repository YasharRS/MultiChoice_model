import numpy as np
import pytest
from scipy import sparse
from bridge.cumulative_kernel import frequencies, anchored_features, project_prefixes
from bridge.representation_ablation import (nested_frequencies, design, ridge,
    fractional_loss_gradient)
from behavioral.research.human_spike_likelihood import loss_gradient


def fixture():
    rng = np.random.default_rng(41)
    a = rng.poisson(.15, (8, 30, 12)).astype(float)
    return a, sparse.csr_matrix(a.reshape(-1, 12)), np.linspace(.5, 1.5, 12)


def test_exact_reference_basis_and_nested_subsets():
    old = frequencies(12, 128, 0)
    np.testing.assert_array_equal(nested_frequencies(12, 256), old)
    np.testing.assert_array_equal(nested_frequencies(12, 128), old[:, :64])
    np.testing.assert_array_equal(nested_frequencies(12, 512)[:, :128], old)
    with pytest.raises(ValueError): nested_frequencies(12, 129)


def test_linear_control_preserves_order_zero_and_causality():
    a, times, inverse = fixture()
    prefixes = (1, 5, 30)
    x = design(times, np.arange(8), inverse, 0, .1, prefixes).toarray()
    expected = (np.cumsum(a, axis=1)*inverse)[:, np.array(prefixes)-1].reshape(-1, 12)
    np.testing.assert_allclose(x, expected)
    changed = a.copy(); changed[:, 10:] += 20
    other = design(sparse.csr_matrix(changed.reshape(-1, 12)), np.arange(8), inverse, 0, .1, prefixes)
    np.testing.assert_allclose(x.reshape(8, 3, 12)[:, :2], other.toarray().reshape(8, 3, 12)[:, :2])
    zero = design(times*0, np.arange(8), inverse, 0, .1)
    assert zero.nnz == 0


def test_256_reproduces_original_features_exactly():
    _, times, inverse = fixture()
    ids = np.array([5, 1, 7])
    p = project_prefixes(times, ids, inverse, frequencies(12), range(1, 31))
    expected = anchored_features(p, .01).reshape(-1, 256)
    np.testing.assert_array_equal(design(times, ids, inverse, 256, .01), expected)


def test_RFF_zero_and_future_events_cannot_change_earlier_bins():
    a, times, inverse = fixture()
    for d in (128,256,512):
        zero=design(times*0,np.arange(8),inverse,d,.01)
        np.testing.assert_array_equal(zero,np.zeros_like(zero))
        x=design(times,np.arange(8),inverse,d,.01,(1,5))
        changed=a.copy();changed[:,10:]+=20
        y=design(sparse.csr_matrix(changed.reshape(-1,12)),np.arange(8),inverse,d,.01,(1,5))
        np.testing.assert_array_equal(x,y)


def test_streamed_visual_equations_match_whole_design(monkeypatch):
    from types import SimpleNamespace
    import tools.run_conv3_rff_ablation as runner
    a,times,inverse=fixture();labels=np.arange(8)%3
    rows=[dict(label=int(c)) for c in labels]
    target=np.repeat(np.where(labels[:,None]==np.arange(3),1.,-.5),6,axis=0)
    reference=design(times,np.arange(8),inverse,256,.01,(5,10,15,20,25,30))
    old,_=ridge(reference,target,.0001)
    model=SimpleNamespace(classes=('a','b','c'),inverse_rms=inverse,gamma=.01,weights=old)
    def pieces(cache):
        for start in (0,3,6):
            stop=min(start+3,8)
            yield sparse.csr_matrix(a[start:stop].reshape(-1,12)),rows[start:stop]
    monkeypatch.setattr(runner,'visual_chunks',pieces)
    fitted=runner.visual_heads(None,model,lambda **kw:None)
    for d,(w,record) in fitted.items():
        x=design(times,np.arange(8),inverse,d,.01,(5,10,15,20,25,30))
        expected,_=ridge(x.toarray() if sparse.issparse(x) else x,target,.0001)
        np.testing.assert_allclose(w,expected,atol=2e-9,rtol=2e-9)
        assert record['relative_residual']<=1e-8


def test_independent_reconstruction_matches_all_representations():
    from tools.review_conv3_rff_ablation import reconstruct
    a,times,inverse=fixture();prefixes=(5,10,15,20,25,30)
    for d in (0,128,256,512):
        x=design(times,np.arange(8),inverse,d,.01,prefixes)
        if sparse.issparse(x):x=x.toarray()
        omega=nested_frequencies(12,d) if d else None
        other=reconstruct(times,8,inverse,omega,.01,set(prefixes)).reshape(x.shape)
        np.testing.assert_allclose(other,x,atol=1e-13,rtol=1e-13)


def test_replication_gate_cannot_hide_choice_or_bias_regression():
    from tools.extend_rff512_TRAIN_check import improved
    old=dict(choice_jsd=.03,accuracy_mae=.12,max_response_bias=.06,argmax_balanced_accuracy=.6)
    new=dict(choice_jsd=.02,accuracy_mae=.11,max_response_bias=.05,argmax_balanced_accuracy=.6)
    assert improved(new,old,3)
    assert not improved(dict(new,accuracy_mae=.13),old,3)
    assert not improved(dict(new,max_response_bias=.07),old,3)
    assert not improved(dict(new,argmax_balanced_accuracy=1/3),old,3)


def test_sparse_and_dense_ridge_have_identical_objective_and_prior():
    rng = np.random.default_rng(12)
    x = rng.normal(size=(36, 11)); target = rng.normal(size=(36, 3))
    prior = rng.normal(size=(11, 3)); mass = rng.uniform(size=36); mass /= mass.sum()
    dense, rd = ridge(x, target, .01, prior=prior, row_weights=mass)
    sp, rs = ridge(sparse.csr_matrix(x), target, .01, prior=prior, row_weights=mass)
    assert rd['status'] == rs['status'] == 'converged'
    np.testing.assert_allclose(sp, dense, atol=1e-8, rtol=1e-8)


def test_sparse_and_dense_CE_match_incumbent_and_finite_difference():
    rng = np.random.default_rng(6)
    phi = rng.normal(size=(7, 30, 9)); prior = rng.normal(size=(9, 3))
    w = prior+.1; counts = rng.uniform(size=(7, 3)); counts /= counts.sum()
    lengths = np.ones(30)/30
    expected, eg = loss_gradient(w, phi, counts, prior, .001, lengths)
    x = sparse.csr_matrix(phi.reshape(-1, 9))
    value, grad = fractional_loss_gradient(w, x, counts, prior, .001, lengths)
    assert value == pytest.approx(expected, abs=1e-13)
    np.testing.assert_allclose(grad, eg, atol=1e-13)
    delta = np.zeros_like(w); delta[2, 1] = 1e-6
    numeric = (fractional_loss_gradient(w+delta, x, counts, prior, .001, lengths)[0]
               -fractional_loss_gradient(w-delta, x, counts, prior, .001, lengths)[0])/2e-6
    assert numeric == pytest.approx(grad[2, 1], abs=1e-8)
