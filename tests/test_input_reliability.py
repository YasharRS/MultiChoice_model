import numpy as np
import pytest
from bridge.input_reliability_capsule import transform
from behavioral.research.input_reliability_validation import evidence as independent
from behavioral.research.sensory_variability import validate_rates
from tools.input_reliability_source import PARENTS, derive
from pathlib import Path

CLASSES = ('car', 'cow', 'cup', 'pear')
ITEM = dict(source_id='car/synthetic.jpg', noise_level=.8, repeat=0)


@pytest.mark.parametrize('condition', ['unchanged', 'cumulative', 'ramp', 'absolute_trial', 'absolute_mean'])
def test_independent_input_reconstruction_zero_future_scale_and_symmetry(condition):
    rng = np.random.default_rng(6); e = rng.uniform(0, .7, (30, 4)); e[4:7] = 0
    spec = dict(condition=condition, absolute_sigma=1. if condition.startswith('absolute') else 0.)
    out, audit = transform(e, spec, ITEM, '4class', CLASSES, .37)
    np.testing.assert_allclose(out, independent(e, spec, ITEM, '4class', CLASSES, .37), rtol=1e-11, atol=1e-12)
    np.testing.assert_array_equal(transform(e*0, spec, ITEM, '4class', CLASSES, .37)[0], e*0)
    changed = e.copy(); changed[15:] *= 6
    np.testing.assert_array_equal(out[:15], transform(changed, spec, ITEM, '4class', CLASSES, .37)[0][:15])
    np.testing.assert_allclose(5*out, transform(5*e, spec, ITEM, '4class', CLASSES, 5*.37)[0], rtol=1e-12, atol=1e-12)
    order = [3, 0, 2, 1]
    np.testing.assert_allclose(out[:, order], transform(e[:, order], spec, ITEM, '4class', tuple(CLASSES[i] for i in order), .37)[0])
    assert not audit['image_total_normalization'] and not audit['neural_equations_changed']
    if condition != 'cumulative':
        np.testing.assert_array_equal(out[4:7], e[4:7])


def test_cumulative_and_ramp_have_exact_same_constant_input_and_native_grid():
    e = np.full((30, 4), .7)
    a = transform(e, dict(condition='cumulative', absolute_sigma=0.), ITEM, '4class', CLASSES, .37)[0]
    b = transform(e, dict(condition='ramp', absolute_sigma=0.), ITEM, '4class', CLASSES, .37)[0]
    np.testing.assert_allclose(a, b, rtol=0, atol=5e-16)
    np.testing.assert_allclose(a[-1], e[-1], rtol=0, atol=5e-16)
    assert a[0, 0] == pytest.approx(.7*333/10000)


def test_absolute_noise_differs_from_rejected_relative_family_and_rejects_invalid_rate():
    e = np.full((30, 4), .02)
    spec = dict(condition='absolute_trial', absolute_sigma=1.)
    a = transform(e, spec, ITEM, '4class', CLASSES, 1.)[0]
    b = transform(e*2, spec, ITEM, '4class', CLASSES, 1.)[0]
    assert not np.allclose(b, 2*a)
    with pytest.raises(ValueError, match='probability'):
        validate_rates(np.full((30, 4), 100.), 1000.)


def test_generated_source_only_changes_scoped_sensory_hooks():
    root = Path(__file__).resolve().parents[1]
    for kind, (name, _) in PARENTS.items():
        assert (root/name.replace('input_compression', 'input_reliability')).read_bytes() == derive((root/name).read_bytes(), kind)
