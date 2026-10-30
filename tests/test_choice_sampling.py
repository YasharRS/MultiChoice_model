"""Finite-path diagnostics must not manufacture neural responses or relax bands."""
import numpy as np
from behavioral.research.choice_sampling import conditional_choice_reference


def rows(probabilistic):
    return [dict(subject_id=str(person),source_id=f'{label}/{image}',noise_level=.8,true_label_vision=label,
        choice_vision=(label if person<12 or not probabilistic else 1-label))
        for label in range(2) for image in range(3) for person in range(20)]


def test_deterministic_human_reference_has_no_sampling_error():
    result=conditional_choice_reference(rows(False),2,1,draws=200)
    assert result['choice_jsd_mean']==0 and result['max_expected_matrix_difference']<1e-14
    assert result['human_observations_per_image']==dict(min=20,max=20)


def test_many_conditional_draws_reduce_sampling_error_without_changing_targets():
    data=rows(True);snapshot=[dict(row) for row in data]
    one=conditional_choice_reference(data,2,1,draws=1000);many=conditional_choice_reference(data,2,20,draws=1000)
    assert many['choice_jsd_mean']<one['choice_jsd_mean']/5
    assert data==snapshot and 'not a lower bound' in one['interpretation']
    assert np.isfinite(one['choice_jsd_samples']).all()
