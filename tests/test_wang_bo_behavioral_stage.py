from pathlib import Path
import json
import pytest
from tools import run_wang_bo_behavioral_stage as stage

def test_unverified_native_stage_cannot_start_any_fit(tmp_path,monkeypatch):
    p=tmp_path/'native_controller.json';p.write_text(json.dumps({'status':'running'}))
    def forbidden(*a,**k):raise AssertionError('Unverified bank started a child')
    monkeypatch.setattr(stage.subprocess,'Popen',forbidden)
    with pytest.raises(ValueError):stage.run(tmp_path/'deployment.json',Path('python.exe'))
    assert not (tmp_path/'behavioral_stage_controller.json').exists()

def test_existing_local_stage_is_not_duplicated(tmp_path,monkeypatch):
    (tmp_path/'native_controller.json').write_text(json.dumps({'status':'native_bank_verified'}))
    bank=tmp_path/'verified_01';bank.mkdir();(bank/'comparison.json').write_text(json.dumps({'status':'verified'}))
    record=tmp_path/'behavioral_stage_controller.json';record.write_text('{"pid":123,"status":"running"}')
    original=record.read_bytes()
    def forbidden(*a,**k):raise AssertionError('Duplicate stage started a child')
    monkeypatch.setattr(stage.subprocess,'Popen',forbidden)
    with pytest.raises(FileExistsError):stage.run(tmp_path/'deployment.json',Path('python.exe'))
    assert record.read_bytes()==original
