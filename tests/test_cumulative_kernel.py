import numpy as np
import pytest
from scipy.sparse import csr_matrix

from bridge.cumulative_kernel import (training_scale, frequencies, project_prefixes,
    ridge_grid, CumulativeKernelEvidenceModel)


def xor_data():
    arrays, rows = [], []
    for source in range(24):
        a, b = ((1, 1), (1, 3), (3, 1), (3, 3))[source % 4]
        label = int((a == 3) != (b == 3))
        x = np.zeros((30, 400), dtype=np.uint16)
        x[0, :2] = (a, b)
        arrays.append(x)
        rows.append(dict(source_id=f's{source}', label=label, noise_level=0., split='train_augmented'))
    x = np.stack(arrays)
    return dict(rows=rows, classes=['a', 'b'], matrices=dict(times=csr_matrix(x.reshape(-1, 400)),
        totals=csr_matrix(x.sum(axis=1)))), x


def fit(d, ids):
    inverse, median = training_scale(d, ids)
    projection = project_prefixes(d['matrices']['times'], ids, inverse, frequencies(400))
    labels = np.array([d['rows'][i]['label'] for i in ids])
    result = ridge_grid(projection, labels, 2, 1 / median, (.0001,))[0]
    return CumulativeKernelEvidenceModel(('a', 'b'), 'global_sum', inverse, result['weights'], 1 / median, 1., {})


def test_nonlinear_connector_learns_xor_without_intercept_or_synthetic_zero_activity(tmp_path):
    d, x = xor_data()
    model = fit(d, np.arange(16))
    e = model.transform(x[16:])
    assert np.array_equal(e.sum(axis=1).argmax(axis=1), [r['label'] for r in d['rows'][16:]])
    assert not model.transform(np.zeros((2, 30, 400), dtype=np.uint16)).any()
    assert not model.inverse_rms[2:].any()
    path = tmp_path / 'model.npz'
    model.save(path)
    np.testing.assert_array_equal(CumulativeKernelEvidenceModel.load(path).transform(x[16:]), e)
    with pytest.raises(FileExistsError):
        model.save(path)
    path.write_bytes(b'changed')
    with pytest.raises(ValueError, match='hash'):
        CumulativeKernelEvidenceModel.load(path)


def test_future_spikes_and_other_images_do_not_change_past_or_individual_evidence():
    d, x = xor_data()
    model = fit(d, np.arange(16))
    base = model.transform(x[16:])
    later = x[16:].copy()
    later[:, 20, 0] += 10
    np.testing.assert_array_equal(model.transform(later)[:, :20], base[:, :20])
    np.testing.assert_allclose(model.transform(x[16:17])[0], base[0], rtol=0, atol=1e-14)
    empty = x[16:17].copy()
    empty[:, :10] = 0
    empty[:, 10, :2] = (1, 3)
    assert not model.transform(empty)[:, :10].any()


def test_heldout_features_and_labels_cannot_change_train_statistics_or_weights():
    d, x = xor_data()
    ids = np.arange(16)
    model = fit(d, ids)
    x[16:, :, :2] = 200
    d['matrices'] = dict(times=csr_matrix(x.reshape(-1, 400)), totals=csr_matrix(x.sum(axis=1)))
    for row in d['rows'][16:]:
        row['label'] = 1 - row['label']
    other = fit(d, ids)
    np.testing.assert_array_equal(other.inverse_rms, model.inverse_rms)
    np.testing.assert_array_equal(other.weights, model.weights)
    assert other.gamma == model.gamma
    d['rows'][0]['split'] = 'test_clean'
    with pytest.raises(ValueError, match='TRAIN'):
        fit(d, ids)
