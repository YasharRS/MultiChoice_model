from copy import deepcopy
import pytest
from behavioral.research.shared_variability_fit import select_train,propose
from behavioral.research.shared_variability_proposals import context_settings,task_settings
from behavioral.research.shared_variability_plan import input_setting
from tests.test_shared_variability_fit import initial
from tests.test_shared_variability_native import inputs


def setup():
    cases=initial();_,base,_=inputs();allowed=list(cases);proposal=propose(cases,allowed)
    settings=[input_setting(base,dict(condition=s['condition'],relative_sigma=s['relative_sigma'],seed=20261102))
              for s in (proposal['proposal'],proposal['paired_control'])]
    c=dict(grouping='source',fold=0,train_signature='only-this-TRAIN',initial_selection=select_train(cases,allowed),
        GP_proposal=proposal,own_adaptive_candidates=settings,own_allowed_candidates=allowed+[s['id'] for s in settings],held_outcomes_used=False)
    return cases,base,c


def test_replay_requires_own_TRAIN_and_an_actual_paired_mean_control():
    cases,base,c=setup();assert context_settings(cases,c,base)==c['own_adaptive_candidates']
    bad=deepcopy(c);bad['own_allowed_candidates'].append('another-fold-winner')
    with pytest.raises(ValueError,match='foreign'):context_settings(cases,bad,base)
    bad=deepcopy(c);bad['own_adaptive_candidates']=bad['own_adaptive_candidates'][:1]
    with pytest.raises(ValueError):context_settings(cases,bad,base)
    bad=deepcopy(cases);bad['bin']['train_signature']='other-fold'
    with pytest.raises(ValueError,match='another TRAIN'):context_settings(bad,c,base)
    bad=deepcopy(cases);bad['bin']['specification']['relative_sigma']=1.5
    with pytest.raises(ValueError,match='preregistered initial'):context_settings(bad,c,base)


def test_all_ten_contexts_can_share_physics_without_sharing_candidate_selection():
    cases,base,context=setup();folds={};contexts=[]
    for grouping in ('source','subject'):
        folds[grouping]=[dict(fold=f,train_signature='only-this-TRAIN') for f in range(5)]
        contexts.extend(dict(deepcopy(context),grouping=grouping,fold=f) for f in range(5))
    result=dict(status='initial_TRAIN_screen_complete',held_outcomes_evaluated=False,contexts=contexts)
    actual=task_settings(result,folds,base,lambda context:cases)
    assert len(actual['settings'])==2 and len(actual['contexts'])==10
    assert actual['maximum_total_settings_including_four_initial']==6
    result['contexts']=contexts[:-1]
    with pytest.raises(ValueError,match='five source'):task_settings(result,folds,base,lambda context:cases)
