import numpy as np
import pytest

from tools.audit_archived_operating_controls import expected_rates, bound
from tools.review_archived_operating_controls import scalar_preference


@pytest.mark.parametrize('k', [3, 4])
def test_nominal_control_hz_are_class_symmetric_and_background_stays_zero(k):
    items = [dict(control='preferred', preferred=i % k) for i in range(20)]
    rates = expected_rates(items, k)
    np.testing.assert_allclose(rates.mean(axis=2), 40., rtol=0, atol=1e-12)
    for i in range(20):
        assert np.argmax(rates[i, 0]) == i % k
        np.testing.assert_allclose(rates[i], rates[i, :1].repeat(30, axis=0), rtol=0, atol=0)
    assert not expected_rates([dict(control='background')] * 20, k).any()
    with pytest.raises(ValueError, match='nominal controls'):
        expected_rates([dict(index=0)] * 20, k)


def test_control_response_cannot_qualify_with_a_missing_class():
    items = [dict(control='preferred', preferred=i % 3) for i in range(15)]
    predictions = np.array([i % 3 if i % 3 != 2 else -1 for i in range(15)])
    result = scalar_preference(items, predictions, 3)
    assert result['unique_fraction'] > .5
    assert result['preferred_accuracy'] > 1/3
    assert result['recall'] == [1., 1., 0.]
    assert result['eligible'] is False


def test_archive_hash_is_not_silently_updated(tmp_path):
    from tools.audit_archived_operating_controls import bind
    path = tmp_path / 'source.json'
    path.write_text('{}')
    frozen = bind(path)
    path.write_text('{"changed":true}')
    with pytest.raises(ValueError, match='changed'):
        bound(frozen)
