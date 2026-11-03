from pathlib import Path
import json
import pytest
from tools.fit_time_scale_observers import prepared_inputs,checked_cost_chain
from tools.screen_time_scale_choices import bind


def write(path,value):
    path.write_text(json.dumps(value),encoding='utf-8')
    return bind(path)


def test_unverified_choice_screen_cannot_start_any_calibration(tmp_path):
    reg=write(tmp_path/'registration.json',{})
    p=tmp_path/'policy.json';write(p,dict(source_sha256={},choice_registration=reg))
    c=tmp_path/'choices.json';write(c,dict(registration=reg))
    r=tmp_path/'review.json';write(r,dict(status='independent_review_pending',producer_report=bind(c),registration=reg))
    with pytest.raises(ValueError,match='choice gates must precede'):prepared_inputs(p,c,r)


def test_latest_cost_chain_must_include_unchanged_prior_costs(tmp_path):
    a=write(tmp_path/'old.json',dict(actual_process_seconds=17.))
    b=write(tmp_path/'new.json',dict(previous=a,actual_process_seconds=23.))
    assert checked_cost_chain(b['path'],a)==b
    write(tmp_path/'unrelated.json',dict(actual_process_seconds=1.))
    with pytest.raises(ValueError,match='retain'):checked_cost_chain(tmp_path/'unrelated.json',a)
    (tmp_path/'old.json').write_text('{}',encoding='utf-8')
    with pytest.raises(ValueError,match='changed'):checked_cost_chain(b['path'],dict(path='missing',sha256='wrong'))
