import copy
import numpy as np
import pytest
from behavioral.pilot.observation import make_target,make_native,moments
from behavioral.research.fast_observation import score
from tools.review_coupling_humans import check_calibration,source_predictions


def example():
    human=[];native=[]
    for label in range(3):
        for index in range(3):
            source=f'{label}/{index}';native.append(dict(source_id=source,noise_level=.8,label=label,
                choice=label,tie=False,timeout=False,L_s=.4+.1*index,gap_hz=5.+index,repeat=0,slot=index,
                physical_native_path=dict(ref='a/run',version=1,batch=label,slot=index,seed=1729)))
            for subject in range(4):human.append(dict(source_id=source,noise_level=.8,true_label_vision=label,
                choice_vision=label,correct=True,subject_id=str(subject),decision_time_s=.8+.2*index,
                reaction_time_s=1.2+.2*index,confidence_0_100=60.+index))
    target=make_target(human,3);n=make_native(native,3)
    calibration=dict(status='converged',theta=moments(target,n).tolist(),confidence=dict(kind='parametric'))
    value=score(target,n,calibration)
    calibration.update(training=value,attempts=[dict(status='converged',accepted=True,theta=calibration['theta'],
        start_objective=value['total']+.01,diagnostic_objective=value['total'])])
    return target,n,calibration


def test_review_rejects_a_nonconverged_or_regressing_attempt_even_if_heldout_score_looks_good():
    target,native,calibration=example();check_calibration(target,native,calibration,'parametric')
    broken=copy.deepcopy(calibration);broken['attempts'][0]['start_objective']-=.02
    with pytest.raises(ValueError):check_calibration(target,native,broken,'parametric')
    broken=copy.deepcopy(calibration);broken['status']='no_converged_fit'
    with pytest.raises(ValueError):check_calibration(target,native,broken,'parametric')


def test_predictions_keep_unanswered_neural_paths_but_never_fabricate_time_or_confidence():
    _,native,calibration=example();rows=native.rows+[dict(native.rows[0],source_id='absent',choice=-1,tie=False,timeout=True,L_s=None,gap_hz=None)]
    view=dict(id='physical__rule',physical_candidate='physical')
    predicted=source_predictions(rows,3,calibration,0,view)
    assert len(predicted)==len(rows) and predicted[-1]['choice']==-1
    assert all(predicted[-1][key] is None for key in ('DT','RT','C','neural_latency_s'))
    assert all(r['RT']>=r['DT']>0 and 0<=r['C']<=100 for r in predicted[:-1])
    assert len({tuple(sorted(r['physical_native_path'].items())) for r in predicted[:-1]})==len(native.rows)
