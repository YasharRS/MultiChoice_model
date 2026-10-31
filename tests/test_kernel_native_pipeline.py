import copy
import numpy as np
import pytest

from bridge.cumulative_kernel import CumulativeKernelEvidenceModel
from tools.build_kernel_wang_jobs import candidates
from tools.collect_kernel_wang import controlled_coupling_scope, dense_kernel_transform, dense_temporal_transform, verify_portable_cases
from tools.fit_kernel_humans import best_record, physical_shortlist


def job():
    return dict(controlled_coupling=True, kernel_comparison=True,
                controlled_coupling_design='kernel_train_v1', recurrent_fitting=False,
                new_unique_intrinsic_parameter_points=0,
                native_plan=dict(candidates=candidates()))


def test_portable_weight_omission_keeps_exact_model_and_activation_identity():
    from types import SimpleNamespace
    entry = dict(mapping_sha256='a'*64, positive_scale95=2., threshold=10.,
                 activation_settings=dict(conv1_t=5, conv2_t=5))
    local = SimpleNamespace(cases={'causal-kernel': entry})
    portable = SimpleNamespace(cases={'causal-kernel': dict(entry, mapping_bytes_embedded=False)})
    verify_portable_cases(local, portable)
    for key, value in [('mapping_sha256', 'b'*64), ('positive_scale95', 3.),
                       ('threshold', 2.), ('unregistered_field', True)]:
        changed = copy.deepcopy(portable)
        changed.cases['causal-kernel'][key] = value
        with pytest.raises(ValueError):
            verify_portable_cases(local, changed)


@pytest.mark.parametrize('mode', ['instant', 'signed_integrated'])
def test_linear_reference_reconstructs_its_locked_signed_temporal_mode(mode):
    from bridge.temporal_evidence import TemporalEvidenceModel
    x = np.zeros((1, 30, 400))
    x[0, :3, 0] = 1.
    weights = np.zeros((30, 3, 400))
    weights[:3, 0, 0] = [2., -3., 2.]
    model = TemporalEvidenceModel(('cow', 'dog', 'horse'), 'global_sum', weights,
        np.ones((30, 400)), 1., dict(drive_mode=mode), 1.)
    values = dense_temporal_transform(model, x)
    np.testing.assert_array_equal(values, model.transform(x))
    np.testing.assert_array_equal(values[0, :3, 0], [2., 0., 1.] if mode == 'signed_integrated' else [2., 0., 2.])


def test_native_scope_rejects_changed_neurons_input_and_unregistered_candidates():
    assert controlled_coupling_scope(job())['original_recurrent_parameters_fixed']
    for field, value in [('gain', 32.), ('contrast', 2.), ('window_ms', 500.),
                         ('evidence_case', 'unregistered')]:
        altered = job()
        altered['native_plan']['candidates'][1][field] = value
        with pytest.raises(ValueError):
            controlled_coupling_scope(altered)
    altered = job()
    altered['native_plan']['candidates'][2]['circuit']['w_plus'] = 1.7
    with pytest.raises(ValueError):
        controlled_coupling_scope(altered)
    altered = job()
    altered['native_plan']['candidates'].append(copy.deepcopy(candidates()[0]))
    with pytest.raises(ValueError):
        controlled_coupling_scope(altered)


@pytest.mark.parametrize('representation', ['global_sum', 'regional_sum'])
def test_dense_native_reconstruction_matches_sparse_mapper_without_future_leakage(representation):
    rng = np.random.default_rng(8)
    f = 400 if representation == 'global_sum' else 3600
    x = np.zeros((2, 30, f))
    x[:, [3, 11, 21], :8] = rng.integers(0, 3, (2, 3, 8))
    array = x if f == 400 else x.reshape(2, 30, 400, 3, 3)
    model = CumulativeKernelEvidenceModel(('cow', 'dog', 'horse'), representation,
        rng.uniform(.1, 1., f), rng.normal(0, .1, (256, 3)), .1, 1., {}, seed=0)
    actual = dense_kernel_transform(model, array)
    np.testing.assert_allclose(actual, model.transform(array), rtol=1e-11, atol=1e-11)
    np.testing.assert_array_equal(dense_kernel_transform(model, np.zeros_like(array)), np.zeros_like(actual))
    future = array.copy()
    future[:, 22:] = 1.
    np.testing.assert_array_equal(dense_kernel_transform(model, future)[:, :22], actual[:, :22])


def record(name, case, total, gain=8., status='converged'):
    view = dict(physical_candidate=name, dwell_ms=50., margin_hz=0., threshold_hz=25.,
                setting=dict(evidence_case=case, gain=gain, window_ms=1000.))
    return dict(id=name, view_spec=view, confidence='parametric', status=status,
                aggregate=dict(total=total))


def test_nested_selection_keeps_failed_models_invalid_and_compares_distinct_physical_paths():
    linear = record('linear', 'reference-global-temporal', .1)
    kernel = record('kernel8', 'causal-kernel', .1005)
    high = record('kernel16', 'causal-kernel', .1004, gain=16.)
    invalid = record('invalid', 'causal-kernel', 0., status='no_converged_fit')
    assert best_record([linear, kernel, high, invalid]) == kernel
    same_path = dict(kernel, id='kernel8-second-readout')
    assert [r['id'] for r in physical_shortlist([kernel, same_path, linear, invalid])] == ['kernel8', 'linear']
    with pytest.raises(ValueError):
        best_record([invalid])
