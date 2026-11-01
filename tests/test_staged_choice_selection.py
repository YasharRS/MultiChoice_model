from types import SimpleNamespace
import numpy as np
import pytest
from behavioral.research.staged_choice_selection import choice_metrics,choose_point


def test_no_decisions_and_ties_remain_in_choice_denominators():
    target=SimpleNamespace(groups=[(.68,0)],matrix=np.array([[.5,.25,.25,0.,0.]]),norms={'choice_jsd':.1})
    rows=[dict(noise_level=.68,label=0,choice=c,tie=t,timeout=o) for c,t,o in [(0,False,False),(1,False,False),(-1,True,False),(-1,False,True)]]
    m=choice_metrics(target,rows,3)
    assert m['native_response_matrix']==[[.25,.25,0.,.25,.25]]
    assert m['ties']==m['no_decisions']==1 and m['accuracy_mae']==.25
    rows[-1]['timeout']=False
    with pytest.raises(ValueError,match='distinct'):choice_metrics(target,rows,3)


def test_inner_selection_protects_accuracy_and_never_calls_outer_calibration():
    points=['staged-reference','staged-wp155','staged-tau80']
    scores={'staged-reference':dict(choice_standardized=2.,accuracy_mae=.2),
            'staged-wp155':dict(choice_standardized=1.,accuracy_mae=.25),
            'staged-tau80':dict(choice_standardized=1.5,accuracy_mae=.18)}
    result=choose_point(scores,points)
    assert result['selected']=='staged-tau80' and result['relative_choice_improvement']==.25
    assert not result['selection_uses_outer_held_out_outcomes']
    scores['staged-tau80']['choice_standardized']=1.9995
    assert choose_point(scores,points)['selected']=='staged-reference'
