from copy import deepcopy
import time
import numpy as np
import pytest
from behavioral.pilot.observation import make_native,make_target
from behavioral.research import incoming_confidence as model
from tools.review_incoming_confidence_humans import explicit_predictions,explicit_score,check


def example():
    rows=[dict(source_id=str(label),noise_level=noise,label=label,repeat=repeat,choice=(label+(repeat==4))%3,
        tie=False,timeout=False,L_s=.25+.08*repeat+.1*noise,gap_hz=4.+repeat+label,
        incoming_chosen_margin_hzs=(repeat-2.)*.4+label*.3+noise)
        for label in range(3) for noise in (.68,.92) for repeat in range(5)]
    native=make_native(rows,3);theta=np.array([0.,.1,np.log(.5),.1,-1.,.8,.1,1.25])
    cal=dict(theta=theta.tolist(),confidence=dict(kind=model.KIND),feature=dict(scale_hzs=model.training_scale(native)))
    predicted=explicit_predictions(native,cal);human=[]
    for i,row in enumerate(rows):
        for q in range(64):
            human.append(dict(source_id=row['source_id'],subject_id=f'{row["repeat"]}-{q}',noise_level=row['noise_level'],
                true_label_vision=row['label'],choice_vision=row['choice'],correct=row['choice']==row['label'],
                decision_time_s=float(np.exp(predicted['DT'][i,q])),reaction_time_s=float(np.exp(predicted['RT'][i,q])),
                confidence_0_100=float(predicted['C'][i,q])))
    return make_target(human,3),native,theta,cal


def test_explicit_equation_reproduces_H2_scores_and_limits_without_optimizer():
    target,native,theta,cal=example()
    first=model.score(target,native,cal);second=explicit_score(target,native,cal)
    for key in ('choice_jsd','DT_quantile','RT_quantile','time_quantile','confidence_quantile','total'):
        assert first[key]==pytest.approx(second[key],abs=1e-12)
    assert second['confidence_quantile']<1e-12


def test_review_rejects_changed_train_scale_time_or_invalid_fit():
    target,native,theta,cal=example()
    fitted=model.fit(target,native,theta[:7],deadline=time.monotonic()+30)
    assert fitted['status']=='converged'
    check(target,native,fitted,theta[:7])
    bad=deepcopy(fitted);bad['feature']['scale_hzs']*=2
    with pytest.raises(ValueError):check(target,native,bad,theta[:7])
    bad=deepcopy(fitted);bad['theta'][0]+=.1
    with pytest.raises(ValueError):check(target,native,bad,theta[:7])
    bad=deepcopy(fitted);bad['status']='timed_out'
    with pytest.raises(ValueError):check(target,native,bad,theta[:7])
