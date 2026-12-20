"""Registry recovery checks use temporary metadata only; no credentials or API."""
import json
from pathlib import Path
import sys
from unittest.mock import Mock

import pytest

from tools import kaggle_parallel_vision as launcher


@pytest.fixture
def registry(monkeypatch, tmp_path):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setenv("APPDATA", str(tmp_path / "roaming"))
    base = tmp_path / ("roaming" if sys.platform == "win32" else ".config")
    path = base / "kagitch" / "accounts.json"
    path.parent.mkdir(parents=True)
    monkeypatch.setattr(launcher.time, "sleep", Mock())
    return path


def test_valid_registry_preserves_metadata_and_does_not_write(registry):
    accounts = {"1": {"name": "personal", "config_dir": "personal", "role": "compute"}}
    content = json.dumps({"accounts": accounts})
    registry.write_text(content, encoding="utf-8")
    assert launcher.registered_profiles() == {"personal": accounts["1"]}
    assert registry.read_text(encoding="utf-8") == content
    launcher.time.sleep.assert_not_called()


def test_utf8_bom_is_accepted(registry):
    registry.write_text(json.dumps({"accounts": {"1": {"name": "personal"}}}), encoding="utf-8-sig")
    assert list(launcher.registered_profiles()) == ["personal"]


@pytest.mark.parametrize("first", ["", "{", PermissionError("fixture-only")])
def test_temporary_empty_partial_or_unavailable_read_recovers(registry, monkeypatch, first):
    read = Mock(side_effect=[first, '{"accounts":{"1":{"name":"personal"}}}'])
    monkeypatch.setattr(Path, "read_text", read)
    assert list(launcher.registered_profiles()) == ["personal"]
    assert read.call_count == 2
    launcher.time.sleep.assert_called_once_with(.05)


@pytest.mark.parametrize("content,reason", [
    ("", "is empty"),
    (" \n\t", "is empty"),
    ('{"token":"fixture-secret",', "contains invalid JSON"),
    ("[]", "must contain an accounts object"),
    ("{}", "must contain an accounts object"),
    ('{"accounts":[]}', "must contain an accounts object"),
    ('{"accounts":{"1":null}}', "without a nonempty name"),
    ('{"accounts":{"1":{"name":" "}}}', "without a nonempty name"),
    ('{"accounts":{"1":{"name":42}}}', "without a nonempty name"),
    ('{"accounts":{"1":{"name":"same"},"2":{"name":"SAME"}}}', "duplicate account names"),
])
def test_persistent_invalid_registry_reports_safe_actionable_error(registry, content, reason):
    registry.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError) as caught:
        launcher.registered_profiles()
    message = str(caught.value)
    assert reason in message
    assert str(registry) in message
    assert "Restore accounts.json" in message
    assert "fixture-secret" not in message
    assert registry.read_text(encoding="utf-8") == content
    assert launcher.time.sleep.call_count == 4


def test_missing_registry_reports_path_and_does_not_create_file(registry):
    with pytest.raises(ValueError, match="was not found") as caught:
        launcher.registered_profiles()
    assert str(registry) in str(caught.value)
    assert not registry.exists()


def test_invalid_text_encoding_reports_safe_error(registry):
    registry.write_bytes(b"\xff\xfeinvalid")
    with pytest.raises(ValueError, match="is not valid UTF-8"):
        launcher.registered_profiles()


def test_explicit_empty_account_list_is_valid(registry):
    registry.write_text('{"accounts":{}}', encoding="utf-8")
    assert launcher.registered_profiles() == {}
