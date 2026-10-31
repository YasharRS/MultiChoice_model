from dataclasses import replace
import numpy as np
import pytest
from behavioral.pilot.observation import make_native,predict as legacy_predict
from behavioral.research import incoming_confidence as model,timed_confidence
from tools.fit_incoming_confidence_humans import pick


def native():
    rows=[]
    for label in range(3):
        for repeat in range(6):
            rows.append(dict(source_id=str(label),noise_level=.68,label=label,repeat=repeat,
                choice=label,tie=False,timeout=False,L_s=.2+.1*repeat,gap_hz=2.+label+repeat,
                incoming_chosen_margin_hzs=(-1)**repeat*(repeat+1.)+label*.3))
    return make_native(rows,3)


def test_incoming_margin_is_causal_signed_and_independent_of_true_category():
    rates=np.array([[4.,0.,0.],[0.,8.,0.],[0.,0.,16.]])
    bounds=np.array([0.,.0333,.0667,.1])
    before=model.chosen_margin(rates,bounds,.05,1)
    changed=rates.copy();changed[2]*=1000
    assert before==model.chosen_margin(changed,bounds,.05,1)
    assert before==pytest.approx(.0004)
    assert model.chosen_margin(rates,bounds,.05,0)==pytest.approx(-before)
    assert model.chosen_margin(np.zeros_like(rates),bounds,2.,1)==0
    assert model.chosen_margin(rates,bounds,0.,2)==0
    # Full-window mean must respect unequal actual bin durations.
    assert model.chosen_margin(np.array([[0.,0.],[10.,0.]]),np.array([0.,.01,.04]),.04,0)/.04==pytest.approx(7.5)
    with pytest.raises(ValueError):model.chosen_margin(rates,bounds,.05,-1)


def test_train_scale_is_fixed_for_validation_and_does_not_normalize_each_image():
    n=native();scale=model.training_scale(n)
    expected=np.quantile([abs(r['incoming_chosen_margin_hzs']) for r in n.rows],.95)
    assert scale==expected
    altered=replace(n,rows=[dict(r,incoming_chosen_margin_hzs=100*r['incoming_chosen_margin_hzs']) for r in n.rows])
    np.testing.assert_allclose(model.transformed(altered,scale).log_gap,model.transformed(n,scale).log_gap*100)
    assert model.training_scale(n)==scale
    zero=replace(n,rows=[dict(r,incoming_chosen_margin_hzs=0.) for r in n.rows])
    with pytest.raises(ValueError,match='ineligible'):model.training_scale(zero)


def test_H2_prediction_preserves_time_and_choices_and_requires_its_explicit_loader():
    n=native();theta=np.array([0.,.1,np.log(.5),.1,-1.,.8,.1,1.25])
    cal=dict(theta=theta.tolist(),confidence=dict(kind=model.KIND),feature=dict(scale_hzs=model.training_scale(n)))
    result=model.predict(theta,n,cal);legacy=legacy_predict(theta[:7],n)
    for key in ('DT','RT'):np.testing.assert_array_equal(result[key],legacy[key])
    assert np.all((result['C']>=0)&(result['C']<=100))
    assert n.rows is model.transformed(n,cal['feature']['scale_hzs']).rows
    with pytest.raises(ValueError,match='Unknown confidence'):timed_confidence.predict(theta,n,cal['confidence'])


def test_new_family_loses_registered_simplicity_ties_and_invalid_fits_have_no_selection():
    candidates=[dict(kind='gap_time',status='valid',aggregate=dict(total=.2)),
        dict(kind=model.KIND,status='valid',aggregate=dict(total=.1995))]
    assert pick(candidates)['kind']=='gap_time'
    candidates[1]['aggregate']['total']=.19
    assert pick(candidates)['kind']==model.KIND
    candidates[1]['status']='ineligible_or_failed'
    assert pick(candidates)['kind']=='gap_time'
