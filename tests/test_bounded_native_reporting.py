import numpy as np
import pytest

from behavioral.pilot.observation import make_native
from behavioral.research.pooled_observation import make_target,score
from behavioral.research.mean_confidence_transfer import scales
from behavioral.research.bounded_native_reporting import combined_details


def test_new_confidence_keeps_actual_choices_and_time_means_unchanged():
    human=[];rows=[]
    for noise in (.68,.74,.8,.86,.92):
        for label in range(3):
            human.append(dict(task='3class',subject_id='a',source_id=str(label),noise_level=noise,
                true_label_vision=label,choice_vision=label,valid_choice=True,valid_DT=True,valid_RT=True,valid_C=True,
                decision_time_s=1.,reaction_time_s=2.,confidence_0_100=60.))
            rows.append(dict(source_id=str(label),noise_level=noise,label=label,choice=label,
                L_s=.5+label*.1,gap_hz=10.+label,tie=False,timeout=False))
    target=make_target(human,3,norms=dict(choice_jsd=1.,DT=1.,RT=1.,C=1.));native=make_native(rows,3)
    time_fit=dict(status='converged',theta=[0.,0.,0.,0.,0.,0.,0.],confidence=dict(kind='histogram',x=[0.,20.],y=[30.,70.]))
    baseline=score(target,native,time_fit)
    model=dict(status='converged',family='M1',theta=[0.,0.,0.,0.],scales=scales(native))
    combined=combined_details(target,native,time_fit,model)
    for key in ('choice_jsd','accuracy_mae','DT_mean_mae_s','RT_mean_mae_s','native_response_matrix','native_paths'):
        assert combined[key]==baseline[key]
    np.testing.assert_allclose(combined['C_mean_mae'],10.,atol=1e-12,rtol=0)
    assert all(np.isclose(c['model']['C'],50.) and c['model']['RT']>=c['model']['DT']>0 for c in combined['curves'])
    assert 'total' not in combined
    assert combined['observation_integration_points']==64
    assert combined['native_paths']==15
    with pytest.raises(ValueError,match='Invalid fits'):
        combined_details(target,native,time_fit,dict(model,status='no_valid_converged_fit'))
