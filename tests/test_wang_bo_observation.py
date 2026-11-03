from copy import deepcopy
import pytest
from behavioral.research.wang_bo_observation import own_pilot_rows,revision29_objective
from behavioral.research.pooled_protocol import training_signature
import numpy as np
from scipy.special import expit

def rows():
    return [dict(trial_id=str(i),subject_id='p'+str(i%2),source_id='s'+str(i),true_label_vision=i%3,choice_vision=i%3,
        noise_level=.68,decision_time_s=.3,reaction_time_s=.5,confidence_0_100=60.,valid_choice=True,valid_DT=True,valid_RT=True,valid_C=True) for i in range(9)]

def test_held_response_changes_do_not_change_training_subset():
    r=rows();full=r[:6];fold=dict(train_ids=[x['source_id'] for x in full],validation_ids=[x['source_id'] for x in r[6:]],train_signature=training_signature(full))
    a,proof=own_pilot_rows(r,fold,'source',{'s0','s2','s5','s8'})
    other=deepcopy(r)
    for x in other[6:]:x.update(choice_vision=2,decision_time_s=900.,reaction_time_s=1000.,confidence_0_100=0.)
    b,p=own_pilot_rows(other,fold,'source',{'s0','s2','s5','s8'})
    assert a==b and proof==p and len(a)==3 and proof['original_ownTRAIN_signature']!=proof['pilot_TRAIN_signature']

def test_revision29_weights_include_accuracy_and_never_reuse_legacy_total():
    f=dict(human_human_margins=dict(choice_jsd=.1,accuracy=.2,DT=.3,RT=.4,C=10.))
    d=dict(choice_jsd=.2,accuracy_mae=.8,DT_mean_mae_s=.9,RT_mean_mae_s=1.6,C_mean_mae=50.,total=-100.,
        endpoint_errors={n:dict(missing_model_groups=0,observed_groups=15) for n in ('DT','RT','C')})
    r=revision29_objective(d,f)
    assert r['choice_component']==pytest.approx(3.) and r['time_component']==pytest.approx(3.5)
    assert r['confidence_component']==5. and r['total']==pytest.approx(11.5/3)
    d['endpoint_errors']['C']['missing_model_groups']=1
    assert revision29_objective(d,f)['total'] is None

def test_synthetic_empirical_observer_fit_is_positive_bounded_and_valid(tmp_path):
    from behavioral.research.wang_bo_observation import calibrate
    human=[];native=[]
    for c in range(3):
        for image in range(2):
            source=f'c{c}s{image}'
            for n,noise in enumerate((.68,.74,.8,.86,.92)):
                latency=.3+.04*n+.01*c+.005*image;gap=20.-3*n-c
                confidence=float(100*expit(-2.+1.3*np.log1p(gap)))
                for person in range(2):
                    human.append(dict(task='3class',trial_id=f'{source}_{n}_{person}',subject_id=f'p{person}',source_id=source,
                        true_label_vision=c,choice_vision=c,noise_level=noise,decision_time_s=1.2*latency,reaction_time_s=1.2*latency+.3,
                        confidence_0_100=confidence,valid_choice=True,valid_DT=True,valid_RT=True,valid_C=True))
                for r in range(3):native.append(dict(source_id=source,label=c,choice=c,noise_level=noise,L_s=latency,gap_hz=gap,tie=False,timeout=False,repeat=r))
    margins=dict(choice_jsd=.1,accuracy=.1,DT=.1,RT=.1,C=10.)
    fold=dict(norms={n:margins[n] for n in ('choice_jsd','DT','RT','C')},human_human_margins=margins)
    result=calibrate(human,native,3,fold,tmp_path/'fit',limits={'histogram':5.,'parametric':10.},max_nfev=2000)
    assert result['status']=='TRAIN_calibration_locked'
    model=result['calibrations']['parametric'];assert model['fitted_free_parameters']==5
    assert model['training']['DT_mean_mae_s']<1e-8 and model['training']['RT_mean_mae_s']<1e-8
    assert result['v29_objective']['total'] is not None and len(model['attempts'])==3
    assert result['held_evaluation_performed'] is False and model['neural_repetitions_added']==0
    from tools.review_wang_bo_observers import check_calibration
    for c in result['calibrations'].values():
        check=check_calibration(human,native,3,fold,c)
        assert check['status']=='verified' and check['time_optimality']['optimality_gap']==pytest.approx(0.,abs=1e-8)
    altered=deepcopy(model);altered['theta'][1]=min(2.,altered['theta'][1]+.1)
    with pytest.raises(AssertionError):check_calibration(human,native,3,fold,altered)
