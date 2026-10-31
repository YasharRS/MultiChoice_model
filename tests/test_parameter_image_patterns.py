from copy import deepcopy
import numpy as np
import pytest
from tools.audit_parameter_screen_patterns import fold_images,check_r3,relationships,model_cv
from behavioral.pilot.common import write,sha


def inputs():
    def humans(source):
        return [dict(source_id=source,subject_id=str(s),noise_level=n,true_label_vision=0,choice_vision=0,
                     correct=True,decision_time_s=.3+n,reaction_time_s=.6+n,confidence_0_100=80.-n*20)
                for s in range(20) for n in (.3,.4,.5,.6,.7)]
    rows=[]
    for batch,noise in enumerate((.3,.4,.5,.6,.7)):
        for rep in range(3):
            rows.append(dict(source_id='held',noise_level=noise,label=0,choice=0,L_s=.2+noise,gap_hz=10-noise,
                tie=False,timeout=False,phase='intrinsic_r3_search',slot=rep,expected_slot=rep,repeat=rep,
                physical_native_path=dict(ref='owner/job',version=1,batch=batch,slot=rep,seed=1729)))
    return humans('train'),humans('held'),rows,dict(status='converged',theta=[0.,.2,-1.,.2,-2.,1.,.3],confidence={'kind':'parametric'})


def test_validation_human_confidence_cannot_change_native_image_predictions():
    train,held,rows,calibration=inputs()
    images,loss=fold_images(train,held,rows,calibration,3)
    changed=[dict(r,confidence_0_100=5.) for r in held]
    other,new_loss=fold_images(train,changed,rows,calibration,3)
    assert [r['model'] for r in images]==[r['model'] for r in other]
    assert new_loss['confidence_quantile']!=loss['confidence_quantile']
    for image in images:
        assert image['model']['RT']>=image['model']['DT']>0
        assert 0<=image['model']['C']<=100


def test_missing_neural_choices_have_no_imputed_time_or_confidence():
    train,held,rows,calibration=inputs()
    for r in rows:
        if r['noise_level']==.7:r.update(choice=-1,timeout=True,L_s=None,gap_hz=None)
    images,_=fold_images(train,held,rows,calibration,3)
    missing=next(r for r in images if r['noise_level']==.7)
    assert missing['model']['accuracy']==0 and missing['model']['unique']==0
    assert all(missing['model'][key] is None for key in ('DT','RT','C'))
    summary=relationships([dict(r,fold=0) for r in images])
    assert summary['C']['missing_images']==1 and summary['accuracy']['missing_images']==0


def test_readout_views_cannot_masquerade_as_more_neural_repetitions():
    _,_,rows,_=inputs();check_r3(rows)
    with pytest.raises(ValueError,match='distinct actual'):check_r3(rows+deepcopy(rows))
    bad=deepcopy(rows);bad[0]['expected_slot']=19
    with pytest.raises(ValueError,match='distinct actual'):check_r3(bad)


def test_profiled_models_retain_their_own_actual_conditional_fit_binding(tmp_path):
    case=dict(setting={'id':'model'},threshold_hz=30.,confidence='parametric',aggregate={'total':.2},folds=[])
    path=tmp_path/'actual/comparison.json';write(path,dict(schema='pooled_neural_bank_cv_v1',status='complete',cases=[case],binding={'coarse_shortlist_sha256':'actual-selection'}))
    model=dict(case,source_cv=dict(path=str(path),sha256=sha(path)))
    actual,value=model_cv({'schema':'profiled_intrinsic_R3_predictive_fit_v1'},tmp_path,model)
    assert actual==path and value['binding']['coarse_shortlist_sha256']=='actual-selection'
    changed=dict(model,threshold_hz=10.)
    with pytest.raises(ValueError,match='retained actual CV case'):model_cv({'schema':'profiled_intrinsic_R3_predictive_fit_v1'},tmp_path,changed)
