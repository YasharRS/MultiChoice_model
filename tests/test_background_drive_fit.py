import numpy as np
import pytest
from behavioral.pilot.observation import make_native
from behavioral.research.pooled_observation import make_target,score as original_score
from behavioral.research.background_drive_fit import target_summary,score,select
from tools.review_background_drive import independently_select,same_number


def synthetic(k):
    human=[];native=[]
    for label in range(k):
        for source in range(8):
            for noise in (.68,.74,.8,.86,.92):
                sid=f'{label}/s{source}';index=len(native)
                for subject in range(3):
                    human.append(dict(subject_id=str(subject),source_id=sid,noise_level=noise,true_label_vision=label,
                        choice_vision=(label+(subject==0))%k,decision_time_s=.4+.3*noise,reaction_time_s=1.+.3*noise,
                        confidence_0_100=80-20*noise))
                c=-1 if source==0 else label
                native.append(dict(index=index,source_id=sid,noise_level=noise,label=label,choice=c,tie=False,timeout=c<0,
                    L_s=None if c<0 else .3+.3*noise,gap_hz=None if c<0 else 20.+source))
    return human,native


@pytest.mark.parametrize('k',[3,4])
@pytest.mark.parametrize('kind',['histogram','parametric'])
def test_summary_scores_match_original_protocol_including_omissions(k,kind):
    human,rows=synthetic(k);t=make_target(human,k,norms=dict(choice_jsd=.02,DT=.1,RT=.2,C=10.))
    n=make_native(rows,k);c=dict(status='converged',theta=[0.,.4,-.2,.3,0.,.8,.5],
        confidence={'kind':kind,'x':[0,100],'y':[20,90]} if kind=='histogram' else {'kind':kind})
    left=original_score(t,n,c);right=score(target_summary(t),n,c)
    for key in ('total','choice_jsd','accuracy_mae','DT_mean_mae_s','RT_mean_mae_s','C_mean_mae'):
        assert right[key]==pytest.approx(left[key],abs=1e-12)
    assert right['native_response_matrix']==left['native_response_matrix']
    assert right['human_valid_counts']==left['human_valid_counts']


def test_failed_cached_observer_cannot_make_a_valid_score():
    h,n=synthetic(3);t=make_target(h,3,norms=dict(choice_jsd=.02,DT=.1,RT=.2,C=10.))
    with pytest.raises(ValueError):score(target_summary(t),make_native(n,3),{'status':'failed'})


def test_independent_choice_retains_reference_on_ties_and_excludes_failed_controls():
    m={name:{'parametric':{'total':value}} for name,value in [('unchanged',1.),('bg0975',1.),('bg1025',.5)]}
    assert independently_select(m,{'unchanged':True,'bg0975':True,'bg1025':False})=='unchanged'
    assert independently_select(m,{'unchanged':True,'bg0975':True,'bg1025':True})=='bg1025'
    assert same_number(None,None) and not same_number(None,.5)
