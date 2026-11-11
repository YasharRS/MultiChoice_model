"""Offline policy adapter checks: no simulation, fitting, network or old edits."""
from copy import deepcopy
import json
from pathlib import Path
import pytest
from tools import build_goal37_recurrence_feasibility_jobs as adapter


def test_continuous_nominal_margin_preserves_every_original_guard():
    row=dict(background_crossings=0,preferred_control=dict(unique_fraction=1.,preferred_accuracy=1.,recall=[1.,1.,1.]))
    assert adapter.nominal_margin(row,3)==-.05
    for change in (dict(background_crossings=2),dict(preferred_control=dict(unique_fraction=.49,preferred_accuracy=1.,recall=[1.,1.,1.])),
                   dict(preferred_control=dict(unique_fraction=1.,preferred_accuracy=1/3,recall=[1.,1.,1.])),
                   dict(preferred_control=dict(unique_fraction=1.,preferred_accuracy=1.,recall=[1.,0.,1.]))):
        broken=deepcopy(row);broken.update(change)
        assert adapter.nominal_margin(broken,3)>0


def test_bound_dependency_rejects_changed_bytes(tmp_path):
    path=tmp_path/'input.json';path.write_text('{"value":1}')
    binding=adapter.bind(path)
    assert adapter.bound(binding)=={'value':1}
    path.write_text('{"value":2}')
    with pytest.raises(ValueError,match='changed'):adapter.bound(binding)


def test_no_native_preparation_can_start_before_new_policy_validation(monkeypatch):
    calls=[]
    def reject(*args):raise ValueError('Policy mismatch')
    monkeypatch.setattr(adapter,'checked_policy',reject)
    monkeypatch.setattr(adapter.native,'prepare',lambda *args:calls.append(args))
    with pytest.raises(ValueError,match='Policy mismatch'):adapter.prepare('requests','registration','run')
    assert calls==[]


def test_adapter_passes_real_new_registration_without_substitution(tmp_path,monkeypatch):
    native_work=tmp_path/'native';native_work.mkdir()
    prep=native_work/'preparation.json';prep.write_text('{"status":"prepared_not_submitted"}')
    state=native_work/'state.json';state.write_text('{}')
    reg=tmp_path/'new_registration.json';reg.write_text('{}')
    req=tmp_path/'new_requests.json';req.write_text('{}')
    proof=dict(registration=adapter.bind(reg),requests=adapter.bind(req),pending_native_jobs=1)
    monkeypatch.setattr(adapter,'checked_policy',lambda *a:proof)
    calls=[]
    def frozen(requests,registration,run):
        calls.append((requests,registration,run));return dict(state=adapter.bind(state))
    monkeypatch.setattr(adapter.native,'prepare',frozen)
    result=adapter.prepare(req,reg,'fresh')
    assert calls==[(req,reg,'fresh')]
    assert result==dict(state=adapter.bind(state))
    receipt=json.loads((native_work/'proposal_policy_preparation_receipt.json').read_text())
    assert receipt['registration']==adapter.bind(reg) and receipt['preparation']==adapter.bind(prep)
    assert receipt['old_sources_modified'] is False and receipt['notebook_submissions']==0
    assert receipt['not_additive_to_CPU_fixture_costs'] is True
