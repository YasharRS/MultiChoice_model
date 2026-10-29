"""Transient Windows sharing conflicts must not interrupt artifact inventories."""
import json
import time
from unittest.mock import Mock

import pytest

from tools import kaggle_parallel_vision as launcher


def test_atomic_replace_retries_permission_errors_without_rewriting_temp(tmp_path, monkeypatch):
    target = tmp_path / "inventory.json"
    target.write_text('{"before": 1}', encoding="utf-8")
    original = launcher.os.replace
    attempts = []
    def replace(source, destination):
        attempts.append(source)
        assert json.loads(target.read_text()) == {"before": 1}
        assert json.loads(open(source, encoding="utf-8").read()) == {"after": 2}
        if len(attempts) < 3:
            raise PermissionError(5, "Sharing conflict")
        original(source, destination)
    monkeypatch.setattr(launcher.os, "replace", replace)
    sleeps = Mock()
    monkeypatch.setattr(time, "sleep", sleeps)
    launcher.write_json(target, {"after": 2})
    assert len(attempts) == 3 and len(set(attempts)) == 1
    assert sleeps.call_count == 2
    assert json.loads(target.read_text()) == {"after": 2}
    assert list(tmp_path.iterdir()) == [target]


def test_persistent_permission_failure_is_bounded_and_preserves_old_file(tmp_path, monkeypatch):
    target = tmp_path / "inventory.json"
    target.write_text('{"before": 1}', encoding="utf-8")
    replace = Mock(side_effect=PermissionError(5, "Still held open"))
    monkeypatch.setattr(launcher.os, "replace", replace)
    sleeps = Mock()
    monkeypatch.setattr(time, "sleep", sleeps)
    with pytest.raises(PermissionError):
        launcher.write_json(target, {"after": 2})
    assert replace.call_count == 20 and sleeps.call_count == 19
    assert sum(call.args[0] for call in sleeps.call_args_list) < 1.01
    assert json.loads(target.read_text()) == {"before": 1}
    assert list(tmp_path.iterdir()) == [target]


def test_other_filesystem_errors_are_not_retried(tmp_path, monkeypatch):
    replace = Mock(side_effect=OSError("disk failure"))
    monkeypatch.setattr(launcher.os, "replace", replace)
    sleeps = Mock()
    monkeypatch.setattr(time, "sleep", sleeps)
    with pytest.raises(OSError, match="disk failure"):
        launcher.write_json(tmp_path / "inventory.json", {})
    replace.assert_called_once()
    sleeps.assert_not_called()
    assert not list(tmp_path.iterdir())


def test_serialization_failure_cleans_temp_without_touching_destination(tmp_path):
    target = tmp_path / "inventory.json"
    target.write_text('{"before": 1}', encoding="utf-8")
    with pytest.raises(TypeError):
        launcher.write_json(target, {"not_json": object()})
    assert json.loads(target.read_text()) == {"before": 1}
    assert list(tmp_path.iterdir()) == [target]
