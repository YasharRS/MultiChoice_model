import pytest
from behavioral.research.pooled_observation import make_target
from tools.propose_wang_bo_contexts import metrics
from tools.review_native_aware_choices_repair01 import response_counts,scalar_metrics


@pytest.mark.parametrize('k',[3,4])
def test_vector_and_independent_scalar_balance_missing_decisions_the_same_way(k):
    human=[];native=[]
    for label in range(k):
        for n,noise in enumerate((.5,.6,.7,.8,.9)):
            for subject in ('A','B'):
                human.append(dict(task=f'{k}class',subject_id=subject,source_id=f'source{label}',
                    noise_level=noise,true_label_vision=label,choice_vision=label,valid_choice=True,
                    valid_DT=True,valid_RT=True,valid_C=True,decision_time_s=.2,reaction_time_s=.5,confidence_0_100=70.))
            for repeat in range(3):
                missing=label==0 and n==0 and repeat==0
                native.append(dict(task=f'{k}class',source_id=f'source{label}',noise_level=noise,label=label,
                    index=label*5+n,repeat=repeat,choice=-1 if missing else label,tie=missing,timeout=False,
                    L_s=None if missing else .1,gap_hz=None if missing else 2.))
    target=make_target(human,k,norms=dict(choice_jsd=1.,DT=1.,RT=1.,C=100.))
    left=metrics(native,k,target.matrix)
    right=scalar_metrics(response_counts(human,True,k),response_counts(native,False,k),k)
    assert left.keys()==right.keys()
    for name in left:assert left[name]==pytest.approx(right[name],abs=1e-12)
    assert left['tie_fraction']>0 and left['timeout_fraction']==0
