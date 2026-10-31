import numpy as np
import pytest
from scipy.sparse import csr_matrix, save_npz
from behavioral.pilot.common import write, read, sha
from tools import fit_kernel_connectors as module


def proof(tmp_path, representation, arrays, rows):
    directory = tmp_path / representation
    directory.mkdir()
    samples = directory / 'samples.json'
    write(samples, rows)
    designs = {}
    for name, values in (('times', arrays.reshape(-1, arrays.shape[-1])), ('totals', arrays.sum(axis=1))):
        path = directory / (name + '.npz')
        matrix = csr_matrix(values)
        save_npz(path, matrix)
        designs[name] = dict(path=str(path), sha256=sha(path), shape=list(matrix.shape), nnz=matrix.nnz)
    path = directory / 'proof.json'
    write(path, dict(schema='verified_augmented_train_csr_v1', tasks={'3class': dict(
        status='verified', representation=representation, classes=['cow', 'dog', 'horse'],
        samples_path=str(samples), samples_sha256=sha(samples), designs={'10.0': designs},
        checkpoint_sha256='fixed', parameter_sha256='fixed', source_origin='visualTRAIN',
        profile='gray_background', activation_settings=dict(conv1_t=5, conv2_t=5))}))
    return path


def test_nested_cv_groups_sources_and_exports_frozen_causal_model(tmp_path, monkeypatch):
    rows, arrays = [], []
    for c in range(3):
        for source in range(5):
            for level in module.LEVELS:
                x = np.zeros((30, 400), dtype=np.uint16)
                x[2 + c, c] = 3
                arrays.append(x)
                rows.append(dict(source_id=f'{c}/{source}', label=c, noise_level=level, split='train_augmented'))
    x = np.stack(arrays)
    regions = np.zeros((len(x), 30, 400, 9), dtype=x.dtype)
    regions[:, :, :, 0] = x
    global_proof = proof(tmp_path, 'global_sum', x, rows)
    regional_proof = proof(tmp_path, 'regional_sum', regions.reshape(len(x), 30, 3600), rows)
    monkeypatch.setattr(module, 'FREQUENCIES', 8)
    monkeypatch.setattr(module, 'BANDWIDTH_FACTORS', (1.,))
    monkeypatch.setattr(module, 'LAMBDAS', (.0001,))
    output = tmp_path / 'study'
    result = module.run(global_proof, regional_proof, '3class', output, 120)
    assert result['status'] == 'complete'
    assert len(result['outer_folds']) == 5
    assert result['nested_metrics']['selected']['noisy_balanced_accuracy'] == 1.
    assert result['exact_regional_sum_identity']
    assert not result['snn_training'] and not result['human_fit_acceptance'] and not result['wang_simulated']
    for path in output.glob('outer*/inner*/*/context.npz'):
        with np.load(path) as a:
            train = {rows[i]['source_id'] for i in a['training_indices']}
            valid = {rows[i]['source_id'] for i in a['validation_indices']}
        assert not train & valid
    from bridge.cumulative_kernel import CumulativeKernelEvidenceModel
    model = CumulativeKernelEvidenceModel.load(output / 'model.npz')
    assert not model.transform(np.zeros((1, 30, 400), dtype=x.dtype)).any()
    protocol = read(output / 'protocol.json')
    assert not protocol['test_features_or_labels_used'] and not protocol['human_data_used']
    with pytest.raises(FileExistsError):
        module.run(global_proof, regional_proof, '3class', output, 120)


def test_selection_protects_weakest_class_within_registered_accuracy_floor():
    records = [dict(id='a', status='converged', representation='global_sum', noisy_balanced_accuracy=.6,
        noisy_recall=[.3, .6, .9], lambda_value=.001, bandwidth_factor=1.),
        dict(id='b', status='converged', representation='regional_sum', noisy_balanced_accuracy=.591,
        noisy_recall=[.5, .55, .723], lambda_value=.001, bandwidth_factor=1.),
        dict(id='c', status='converged', representation='global_sum', noisy_balanced_accuracy=.58,
        noisy_recall=[.58, .58, .58], lambda_value=.001, bandwidth_factor=1.)]
    assert module.choose(records)['id'] == 'b'
