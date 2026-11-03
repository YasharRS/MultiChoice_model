import numpy as np
import pytest
from behavioral.research.native_residual_rank1 import rank1_ridge, residual_target, transport_head, select_alpha


def test_rank1_solution_attains_independent_whitened_svd_global_minimum():
    rng = np.random.default_rng(11)
    z = rng.normal(size=(35, 9)); y = rng.normal(size=(35, 4)); y -= y.mean(axis=1, keepdims=True)
    a = rng.uniform(.1, 1., len(z)); a /= a.sum()
    d, proof = rank1_ridge(z, y, a, .1)
    # Augmented least-squares whitening gives an independent rank-one target.
    x = np.vstack((np.sqrt(a[:, None]) * z, np.sqrt(.1) * np.eye(9)))
    yy = np.vstack((np.sqrt(a[:, None]) * y, np.zeros((9, 4))))
    q, r = np.linalg.qr(x, mode='reduced')
    b = q.T @ yy
    u, s, vh = np.linalg.svd(b, full_matrices=False)
    check = np.linalg.solve(r, s[0] * np.outer(u[:, 0], vh[0]))
    np.testing.assert_allclose(d, check, atol=1e-11, rtol=1e-10)
    assert proof['status'] == 'algebraically_valid' and proof['direction_rank'] == 1
    np.testing.assert_allclose(d.sum(axis=1), 0., atol=1e-12)


def test_no_intercept_zero_and_runtime_future_causality():
    rng = np.random.default_rng(12)
    w = rng.normal(size=(6, 3)); d = .001 * np.outer(rng.normal(size=6), [1., -1., 0.])
    new, domain = transport_head(w, d, .8)
    assert domain['status'] == 'within_registered_update_domain'
    np.testing.assert_allclose(np.linalg.norm(new), np.linalg.norm(w), atol=1e-12)
    assert not np.maximum(np.zeros((2, 30, 6)) @ new, 0.).any()
    phi = rng.normal(size=(2, 30, 6)); changed = phi.copy(); changed[:, 10:] += 7.
    np.testing.assert_array_equal(np.maximum(phi @ new, 0.)[:, :10], np.maximum(changed @ new, 0.)[:, :10])
    assert transport_head(w, d * 1e6, .8)[0] is None


def test_residual_does_not_invent_choices_for_timeouts_or_missing_humans():
    counts = np.array([[3., 1., 0.], [0., 0., 0.]])
    p = np.array([[0., 0., 0., 0., 1.], [0., 0., 0., 0., 0.]])
    y, a = residual_target(counts, p)
    np.testing.assert_allclose(y[0], [5/12, -1/12, -1/3])
    assert not y[1].any() and a.tolist() == [1., 0.]
    bad = p.copy(); bad[0, -1] = .5
    with pytest.raises(ValueError):residual_target(counts, bad)


def test_complete_inner_selection_stronger_regularizer_tie_and_invalid_excluded():
    selected, scores = select_alpha({.01:[.1,.1,None], .1:[.2,.2,.2], 1.:[.2,.2,.2]})
    assert selected == 1. and .01 not in scores
    assert select_alpha({.01:[None,None,None]}) == (None,{})


def test_reference_q95_keeps_original_all_positive_bins_and_original_replay_guard():
    from tools.prepare_native_residual_rank1 import original_clean_q95,reference_replay
    e=np.array([[[0.,1.],[10.,2.]],[[0.,3.],[4.,0.]]])
    assert original_clean_q95(e)==np.quantile([1.,10.,2.,3.,4.],.95)
    assert original_clean_q95(e)!=np.quantile(e.mean(axis=1)[e.mean(axis=1)>0],.95)
    proof=reference_replay(e,e+4e-15)
    assert not proof['byte_exact'] and proof['maximum_absolute_error']<1e-14
    with pytest.raises(AssertionError):reference_replay(e,e+1e-5)
