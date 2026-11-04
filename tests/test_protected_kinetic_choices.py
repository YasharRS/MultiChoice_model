from copy import deepcopy
import numpy as np
import pytest
from tools.screen_protected_kinetic_choices import readiness
from behavioral.research.population_gain_fit import metrics,GUARDS
from behavioral.research.pooled_observation import make_target
from behavioral.pilot.observation import make_native
from tools.review_native_aware_choices_repair01 import response_counts,scalar_metrics


def test_unchanged_choices_can_qualify_a_timing_parameter_but_not_bad_controls():
    old={n:.1 for n in GUARDS}
    assert readiness(old,old,True)['eligible_for_matched_observers']
    assert not readiness(old,old,False)['eligible_for_matched_observers']


@pytest.mark.parametrize('guard',GUARDS)
def test_any_worse_separate_choice_guard_prevents_observer_rescue(guard):
    old={n:.1 for n in GUARDS};new=deepcopy(old);new[guard]+=.001
    result=readiness(new,old,True)
    assert result['guards'][guard] is False and result['eligible_for_matched_observers'] is False


def test_unequal_image_counts_missing_human_choice_and_native_omissions_are_balanced():
    human=[];native=[]
    for noise in (.68,.74,.8,.86,.92):
        for label in range(3):
            for image in range(label+1):
                source=f'class{label}/source{image}'
                for subject in ('p1','p2'):
                    human.append(dict(noise_level=noise,true_label_vision=label,choice_vision=label,
                        subject_id=subject,source_id=source,valid_choice=not(image==0 and subject=='p2'),
                        valid_DT=True,valid_RT=True,valid_C=True,decision_time_s=.4,reaction_time_s=1.3,confidence_0_100=80))
                for repeat in range(3):
                    native.append(dict(noise_level=noise,label=label,source_id=source,
                        choice=label if repeat==0 else -1,tie=repeat==1,timeout=repeat==2,
                        L_s=.3 if repeat==0 else None,gap_hz=25 if repeat==0 else None,repeat=repeat))
    target=make_target(human,3,norms=dict(choice_jsd=.1,DT=.1,RT=.1,C=1.))
    prediction=make_native(native,3).matrix
    h=response_counts(human,True,3);m=response_counts(native,False,3)
    np.testing.assert_allclose(target.matrix,[h[g] for g in sorted(h)],rtol=0,atol=1e-14)
    np.testing.assert_allclose(prediction,[m[g] for g in sorted(m)],rtol=0,atol=1e-14)
    actual=metrics(target.matrix,prediction,3);independent=scalar_metrics(h,m,3)
    for n in GUARDS:assert actual[n]==pytest.approx(independent[n],abs=1e-13)
    assert actual['tie_fraction']==pytest.approx(1/3) and actual['timeout_fraction']==pytest.approx(1/3)


def test_invalid_or_missing_choice_guard_cannot_be_scored():
    old={n:.1 for n in GUARDS};new=deepcopy(old);new['accuracy_mae']=float('nan')
    with pytest.raises(ValueError,match='Invalid'):readiness(new,old,True)
    del new['accuracy_mae']
    with pytest.raises(ValueError,match='five'):readiness(new,old,True)
