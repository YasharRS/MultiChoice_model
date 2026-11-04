"""Actual Ax persistence/constraint/noise contracts, with synthetic data only."""
import json
from copy import deepcopy

import numpy as np
import pytest

from behavioral.research import goal33_ax_search as engine
from behavioral.research.joint_intrinsic_domain import key


def state():
    return engine.new_state(dict(task='3class',context='source_0',head_sha256='a'*64,
        objective_sha256='b'*64,support_sha256='c'*64),'d'*64,{})


def score_file(tmp_path,unit,status='valid',variance=None):
    row=dict(status=status,task='3class',context='source_0',unit_point=unit,
        parameter_key=key('3class','source_0',unit),registration=dict(sha256='b'*64),
        actual_output_head_sha256='a'*64,actual_native_objective=True,
        score_is_surrogate_prediction=False,held_human_outcomes_read=False,
        independent_observer_replay_passed=True,all_required_mean_groups_predicted=True,
        native_controls_eligible=True,
        objective=1.25,choice_guard_deltas={n:(.1 if status=='measured_infeasible' else -.01) for n in engine.CONSTRAINTS},
        noise_variance=variance,constraint_noise_variances=None)
    path=tmp_path/(str(len(list(tmp_path.iterdir())))+'.json');path.write_text(json.dumps(row))
    return row,engine.bind(path)


def test_real_Ax_keeps_finite_infeasible_objective_and_unknown_SEM(tmp_path):
    original=state();score,binding=score_file(tmp_path,[.5]*6)
    first=engine.tell(original,score,binding)
    score,binding=score_file(tmp_path,[.6]*6,'measured_infeasible')
    second=engine.tell(first,score,binding)
    assert original['records']==[] and len(second['records'])==2
    assert second['records'][1]['status']=='measured_infeasible'
    assert second['records'][1]['objective']==1.25
    client=engine._restore(second);data=client.experiment.lookup_data().df
    assert len(data)==12 and data['sem'].isna().all()
    assert (data[data.metric_name=='J']['mean']==1.25).all()
    assert second['records'][0]['data_SEM']['J'] is None
    json.dumps(second,allow_nan=False)


def test_measured_variance_converts_to_SEM_and_invalid_objective_has_no_fake_label(tmp_path):
    current=state();score,binding=score_file(tmp_path,[.5]*6,variance=.01)
    current=engine.tell(current,score,binding)
    assert current['records'][0]['data_SEM']['J']==.1
    score,binding=score_file(tmp_path,[.4]*6)
    score.update(status='invalid',objective=None,error='synthetic numerical nonconvergence')
    from pathlib import Path
    Path(binding['path']).write_text(json.dumps(score));binding=engine.bind(binding['path'])
    current=engine.tell(current,score,binding)
    assert current['records'][1]['status']=='invalid_objective'
    assert current['records'][1]['objective'] is None and current['records'][1]['constraints'] is None
    assert len(engine._restore(current).experiment.lookup_data().df)==6


def test_foreign_or_unverified_objectives_are_not_imported(tmp_path):
    current=state();score,binding=score_file(tmp_path,[.5]*6)
    score['registration']['sha256']='e'*64
    with pytest.raises(ValueError,match='preserved byte-exact'):engine.tell(current,score,binding)
    score['registration']['sha256']='b'*64;score['independent_observer_replay_passed']=False
    from pathlib import Path
    Path(binding['path']).write_text(json.dumps(score));binding=engine.bind(binding['path'])
    with pytest.raises(ValueError,match='Invalid/nonconverged'):engine.tell(current,score,binding)
    changed=deepcopy(current);changed['identity']['support_sha256']='e'*64
    with pytest.raises(ValueError,match='contract changed'):engine.validate(changed)


def test_invalid_center_stops_ask_without_creating_measurements():
    with pytest.raises(ValueError,match='real calibration-valid feasible center'):engine.ask(state(),3)


def test_finite_objective_cannot_bypass_failed_native_controls(tmp_path):
    current=state();score,binding=score_file(tmp_path,[.5]*6)
    score['native_controls_eligible']=False
    from pathlib import Path
    Path(binding['path']).write_text(json.dumps(score));binding=engine.bind(binding['path'])
    with pytest.raises(ValueError,match='Failed native scientific controls'):engine.tell(current,score,binding)


def test_pending_parallel_cap_prevents_a_second_unsubmitted_batch():
    current=state()
    for i,unit in enumerate(([.3]*6,[.6]*6,[.8]*6)):
        current['records'].append(dict(trial_index=i,unit_point=unit,
            parameter_key=key('3class','source_0',unit),status='pending'))
    with pytest.raises(ValueError,match='Resolve pending Ax trials'):engine.ask(current,1)
