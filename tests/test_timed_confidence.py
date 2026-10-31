from copy import deepcopy
import numpy as np
import pytest
from behavioral.pilot.observation import make_native,make_target
from behavioral.research import fast_observation
from behavioral.research import timed_confidence as model


def example():
    rows=[]
    for label in range(3):
        for noise in (.68,.92):
            for repeat in range(10):
                rows.append(dict(source_id=str(label),noise_level=noise,label=label,repeat=repeat,
                    choice=(label+(repeat==9))%3,tie=False,timeout=False,
                    L_s=.25+.05*repeat+.1*noise,gap_hz=5.+repeat+label*2))
    native=make_native(rows,3);theta=np.array([0.,.1,np.log(.5),.1,-1.,.8,.1,1.25])
    predicted=model.predict(theta,native,{'kind':'gap_time'});human=[]
    for i,row in enumerate(rows):
        for q in range(64):
            human.append(dict(source_id=row['source_id'],subject_id=f'{row["repeat"]}-{q}',noise_level=row['noise_level'],
                true_label_vision=row['label'],choice_vision=row['choice'],correct=row['choice']==row['label'],
                decision_time_s=float(np.exp(predicted['DT'][i,q])),reaction_time_s=float(np.exp(predicted['RT'][i,q])),
                confidence_0_100=float(predicted['C'][i,q])))
    return make_target(human,3),native,theta


def test_zero_time_penalty_is_exact_legacy_and_time_reports_do_not_change():
    target,native,theta=example();theta[7]=0
    legacy=dict(theta=theta[:7].tolist(),confidence={'kind':'parametric'})
    extended=dict(theta=theta.tolist(),confidence={'kind':'gap_time'})
    expected=fast_observation.score(target,native,legacy);actual=model.score(target,native,extended)
    for key in ('total','choice_jsd','DT_quantile','RT_quantile','confidence_quantile'):
        assert actual[key]==pytest.approx(expected[key],abs=1e-12)
    before=model.predict(theta,native,extended['confidence']);theta[7]=3
    after=model.predict(theta,native,extended['confidence'])
    np.testing.assert_array_equal(before['DT'],after['DT']);np.testing.assert_array_equal(before['RT'],after['RT'])
    assert np.all((after['C']>=0)&(after['C']<=100))


def test_constant_latency_rejects_an_unidentifiable_time_coefficient():
    target,native,theta=example();constant=make_native([dict(r,L_s=.75) for r in native.rows],3)
    assert not model.identifiability(constant)['eligible']
    result=model.fit(target,constant,'gap_time',theta[:7])
    assert result['status']=='ineligible_nonidentifiable_time' and 'training' not in result


def test_limited_synthetic_time_penalty_recovery_with_other_parameters_fixed():
    target,native,truth=example();losses=[]
    for value in np.linspace(0,2.5,21):
        theta=truth.copy();theta[7]=value
        losses.append(model.score(target,native,dict(theta=theta,confidence={'kind':'gap_time'}))['confidence_quantile'])
    estimate=np.linspace(0,2.5,21)[np.argmin(losses)]
    assert estimate==truth[7] and min(losses)<1e-10


def test_confidence_coordinate_optimizer_cannot_alter_time_parameters():
    target,native,theta=example();engine=model.Engine(target,native,theta[:7],{'kind':'gap_time'})
    changed=theta.copy();changed[0]+=.1
    with pytest.raises(ValueError,match='cannot change report-time'):engine.score(changed)


def test_real_bounded_fit_preserves_time_and_does_not_regress_from_parent():
    import time
    target,native,theta=example()
    fitted=model.fit(target,native,'gap_time',theta[:7],deadline=time.monotonic()+30)
    assert fitted['status']=='converged'
    np.testing.assert_array_equal(fitted['theta'][:4],theta[:4])
    assert fitted['training']['confidence_quantile']<=fitted['parent_confidence_objective']+1e-10
