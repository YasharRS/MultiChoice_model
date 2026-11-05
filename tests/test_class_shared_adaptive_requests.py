from copy import deepcopy
import json
import pytest
from tools.review_class_shared_coupling_requests import observed_metrics
from tools.score_goal33_native_point import bind


def example(tmp_path):
    registration={'path':'synthetic_only','sha256':'a'*64}
    parent=dict(objective=.8,choice_guard_deltas={'choice_jsd':-1e-12})
    score=dict(**parent,registration=registration,held_human_outcomes_read=False,
               actual_native_objective=True,score_is_surrogate_prediction=False)
    a=tmp_path/'parent.json';a.write_text(json.dumps(parent))
    b=tmp_path/'score.json';b.write_text(json.dumps(score))
    baseline=dict(trial_index=0,status='valid',objective=.8,constraints=parent['choice_guard_deltas'],
                  data_SEM={'J':None,'choice_jsd':None},measurement=bind(a))
    candidate=dict(**deepcopy(baseline),parameter_key='new',parameters={'mix':.2})
    candidate.update(trial_index=1,measurement=bind(b))
    state=dict(registration=registration,records=[baseline,candidate])
    reg=dict(families={'3class':dict(parent_measurement=bind(a))})
    review=dict(schema='independently_replayed_shared_coupling_native_wave_v33',status='verified',
                registration=registration,held_human_outcomes_read=False,new_fits=0,
                records=[dict(task='3class',trial_index=1,parameter_key='new',result=bind(b),
                    parameters={'mix':.2},status='valid',J=.8,choice_deltas=parent['choice_guard_deltas'],
                    native_controls_eligible=True)])
    p=tmp_path/'review.json';p.write_text(json.dumps(review))
    return state,reg,p,review


def test_adaptive_measurements_require_exact_independent_proof_and_unknown_SEM(tmp_path):
    state,reg,path,_=example(tmp_path)
    expected=observed_metrics(state,state['records'][0],reg,'3class',[bind(path)])
    assert expected=={(0,'J'):.8,(0,'choice_jsd'):-1e-12,(1,'J'):.8,(1,'choice_jsd'):-1e-12}
    with pytest.raises(ValueError):observed_metrics(state,state['records'][0],reg,'3class',[])
    state['records'][1]['data_SEM']['J']=0.
    with pytest.raises(ValueError):observed_metrics(state,state['records'][0],reg,'3class',[bind(path)])


@pytest.mark.parametrize('change',[
    lambda r:r['records'][0].update(J=.1),
    lambda r:r['records'][0].update(native_controls_eligible=False),
    lambda r:r.update(held_human_outcomes_read=True),
])
def test_foreign_or_invalid_native_review_cannot_seed_adaptive_GP(tmp_path,change):
    state,reg,path,report=example(tmp_path);change(report);path.write_text(json.dumps(report))
    with pytest.raises(ValueError):observed_metrics(state,state['records'][0],reg,'3class',[bind(path)])
