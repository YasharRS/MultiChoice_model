import copy
import numpy as np
import pytest
from scipy import sparse
from behavioral.research.human_spike_bridge import (human_counts, inner_assignment, ridge_grid,
    prediction_mse, choose_alpha, evidence, diagnostic_probabilities, choice_summary, qualify)
from bridge.cumulative_kernel import project_prefixes, frequencies, anchored_features


def observations(k=3):
    samples = [dict(source_id=f'{c}/{i}', noise_level=n, label=c)
        for c in range(k) for i in range(5) for n in (.68, .92)]
    rows = [dict(trial_id=f'{s}-{i}', subject_id=f's{s}', source_id=r['source_id'], noise_level=r['noise_level'],
        true_label_vision=r['label'], choice_vision=(r['label'] + (s == 1)) % k,
        decision_time_s=.5, reaction_time_s=1., confidence_0_100=70.,
        valid_choice=True, valid_DT=True, valid_RT=True, valid_C=True)
        for s in range(5) for i, r in enumerate(samples)]
    return samples, rows


@pytest.mark.parametrize('k', [3, 4])
def test_targets_balance_people_sources_and_do_not_use_held_responses(k):
    samples, rows = observations(k)
    train = [r for r in rows if not r['source_id'].endswith('/4')]
    counts = human_counts(train, samples, k)
    assert counts.sum() == pytest.approx(1.)
    assert np.all(counts[[i for i, s in enumerate(samples) if s['source_id'].endswith('/4')]] == 0)
    changed = [dict(r, choice_vision=(r['choice_vision']+1) % k) if r['source_id'].endswith('/4') else r for r in rows]
    np.testing.assert_array_equal(counts, human_counts([r for r in changed if not r['source_id'].endswith('/4')], samples, k))
    original = copy.deepcopy(train)
    human_counts(train, samples, k)
    assert train == original
    invalid = [dict(r, valid_choice=False, choice_vision=-1) for r in train]
    with pytest.raises(ValueError, match='Observed TRAIN'):
        human_counts(invalid, samples, k)


@pytest.mark.parametrize('grouping', ['source', 'subject'])
def test_grouped_inner_splits_ignore_responses_and_keep_source_derivatives(grouping):
    _, rows = observations()
    a = inner_assignment(rows, grouping, 3)
    b = inner_assignment([dict(r, choice_vision=2, confidence_0_100=0.) for r in reversed(rows)], grouping, 3)
    assert a == b and set(a.values()) == {0, 1, 2}
    if grouping == 'source':
        assert len(a) == 15
        for c in range(3):
            assert set(a[f'{c}/{i}'] for i in range(5)) == {0, 1, 2}


def test_weighted_ridge_solves_independent_normal_equations_and_is_permutation_equivariant():
    rng = np.random.default_rng(9)
    phi = rng.normal(size=(12, 6, 8))
    p = rng.random((12, 4)); p /= p.sum(axis=1, keepdims=True)
    mass = np.arange(1, 13, dtype=float); mass /= mass.sum()
    counts = p * mass[:, None]
    prior = rng.normal(size=(8, 4))
    out = ridge_grid(phi, counts, prior)
    for item in out:
        w, a = item['weights'], item['alpha']
        grad = np.zeros_like(w)
        for i in range(12):
            for t in range(6):
                grad += mass[i]/6 * np.outer(phi[i, t], phi[i, t] @ w - p[i])
        grad += a*(w-prior)
        assert np.linalg.norm(grad) < 1e-12
        assert item['residual'] < 1e-8 and prediction_mse(phi, counts, w) >= 0
    order = [2, 0, 3, 1]
    other = ridge_grid(phi, counts[:, order], prior[:, order])
    for a, b in zip(out, other):
        np.testing.assert_allclose(a['weights'][:, order], b['weights'], rtol=1e-12, atol=1e-12)


def test_zero_anchor_future_invariance_and_time_order_survive_new_head():
    rng = np.random.default_rng(0)
    x = np.zeros((2, 30, 4)); x[:, :6] = rng.integers(0, 3, size=(2, 6, 4))
    y = x.copy(); y[:, 6:] = 7
    omega = frequencies(4, 5)
    def phi(a):
        return anchored_features(project_prefixes(sparse.csr_matrix(a.reshape(-1, 4)),
            [0, 1], np.ones(4), omega, range(1, 31)), .1)
    w = rng.normal(size=(10, 3))
    np.testing.assert_array_equal(evidence(phi(x), w)[:, :6], evidence(phi(y), w)[:, :6])
    np.testing.assert_array_equal(evidence(phi(np.zeros_like(x)), w), np.zeros((2, 30, 3)))
    assert not np.array_equal(evidence(phi(x), w), evidence(phi(y), w))


def test_diagnostic_probabilities_preserve_ties_and_omissions_without_changing_rates():
    e = np.array([[[0., 0., 0.]], [[2., 2., 0.]], [[2., 1., 0.]]])
    old = e.copy()
    p = diagnostic_probabilities(e, [1.])
    np.testing.assert_array_equal(e, old)
    np.testing.assert_allclose(p, [[0, 0, 0, 0, 1], [0, 0, 0, 1, 0], [2/3, 1/3, 0, 0, 0]])
    with pytest.raises(ValueError):
        diagnostic_probabilities(-e, [1.])


def test_alpha_tie_break_and_choice_gate_are_protected():
    assert choose_alpha({.0001: 1., .001: 1., .01: 1.}) == .01
    assert choose_alpha({.0001: .5, .001: 1., .01: 1.}) == .0001
    good = dict(choice_jsd=.01, accuracy_mae=.02, argmax_balanced_accuracy=.6, recall=[.4, .6, .8])
    old = dict(choice_jsd=.02, accuracy_mae=.03)
    assert qualify(good, old, positive_scale=1., maximum_step_probability=.5, k=3)
    assert not qualify(dict(good, accuracy_mae=.04), old, positive_scale=1., maximum_step_probability=.5, k=3)
    assert not qualify(good, old, positive_scale=1., maximum_step_probability=1.01, k=3)
    assert not qualify(dict(good, recall=[0., .8, 1.]), old, positive_scale=1., maximum_step_probability=.5, k=3)


def test_choice_summary_matches_known_human_matrix_and_tracks_no_choice():
    samples, rows = observations()
    counts = human_counts(rows, samples, 3)
    p = np.pad(counts/counts.sum(axis=1, keepdims=True), ((0, 0), (0, 2)))
    labels = np.array([r['label'] for r in samples]); noise = np.array([r['noise_level'] for r in samples])
    same = choice_summary(counts, p, labels, noise)
    assert same['choice_jsd'] == pytest.approx(0., abs=1e-15)
    assert same['accuracy_mae'] == pytest.approx(0., abs=1e-15)
    absent = np.zeros_like(p); absent[:, -1] = 1.
    missing = choice_summary(counts, absent, labels, noise)
    assert missing['choice_jsd'] == pytest.approx(1.)
    assert missing['argmax_balanced_accuracy'] == 0.
