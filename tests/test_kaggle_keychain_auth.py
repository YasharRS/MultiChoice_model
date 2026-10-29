"""Account authentication regression checks with fake SDK, keychain and home.

All credentials below are test fixtures. No installed authentication provider or
network transport is imported, and no real account directory is inspected.
"""
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from tools import kaggle_parallel_vision as launcher


@pytest.fixture
def auth(monkeypatch, tmp_path):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    profiles = {
        "backup": {"name": "backup", "config_dir": "backup", "credential_store": "os_keychain"},
        "personal": {"name": "personal", "config_dir": "personal"},
        "legacy": {"name": "legacy", "config_dir": "legacy"},
    }
    monkeypatch.setattr(launcher, "registered_profiles", lambda: profiles)

    raw_send = Mock(return_value="fake-response")
    http = SimpleNamespace(_session=SimpleNamespace(send=raw_send))
    introspect = Mock(return_value=SimpleNamespace(active=True, username="backup_user"))
    connected = SimpleNamespace(
        http_client=Mock(return_value=http),
        security=SimpleNamespace(oauth_client=SimpleNamespace(introspect_token=introspect)),
    )
    context = MagicMock()
    context.__enter__.return_value = connected
    context.__exit__.return_value = False
    constructor = Mock(return_value=context)

    for name in ("kagglesdk", "kagglesdk.security", "kagglesdk.security.types", "kaggle_switch"):
        module = ModuleType(name)
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)
    sys.modules["kagglesdk"].KaggleClient = constructor

    http_module = ModuleType("kagglesdk.kaggle_http_client")
    http_module.get_access_token_from_env = Mock(side_effect=AssertionError("Ambient credentials must not be used"))
    monkeypatch.setitem(sys.modules, http_module.__name__, http_module)
    sys.modules["kagglesdk"].kaggle_http_client = http_module

    oauth_module = ModuleType("kagglesdk.security.types.oauth_service")
    oauth_module.IntrospectTokenRequest = type("IntrospectTokenRequest", (), {})
    monkeypatch.setitem(sys.modules, oauth_module.__name__, oauth_module)

    get_token = Mock(return_value="fixture-keychain-token")
    keychain_module = ModuleType("kaggle_switch.keychain")
    keychain_module.get_token = get_token
    monkeypatch.setitem(sys.modules, keychain_module.__name__, keychain_module)
    sys.modules["kaggle_switch"].keychain = keychain_module

    return SimpleNamespace(
        home=tmp_path, profiles=profiles,
        job={"profile": "backup", "account": "backup_user"},
        get_token=get_token, constructor=constructor, introspect=introspect,
        connected=connected, context=context, http=http, raw_send=raw_send,
        http_module=http_module,
    )


def legacy_file(home, suffix, username):
    directory = home / (".kaggle-" + suffix if suffix else ".kaggle")
    directory.mkdir()
    (directory / "kaggle.json").write_text(
        json.dumps({"username": username, "key": "fixture-legacy-key"}), encoding="utf-8"
    )


def test_marked_keychain_profile_uses_memory_token_without_plaintext_file(auth):
    before = list(auth.home.rglob("*"))
    with launcher.account_client(auth.job, timeout=(3, 8)) as client:
        assert client is auth.connected
        assert auth.http._session.send("fake-request") == "fake-response"
        auth.raw_send.assert_called_once_with("fake-request", timeout=(3, 8))
    auth.get_token.assert_called_once_with("backup")
    auth.constructor.assert_called_once_with(api_token="fixture-keychain-token")
    request = auth.introspect.call_args.args[0]
    assert request.token == "fixture-keychain-token"
    assert auth.http_module.get_access_token_from_env() == (None, None)
    assert list(auth.home.rglob("*")) == before == []
    auth.context.__exit__.assert_called_once()


@pytest.mark.parametrize("missing", [None, ""])
def test_missing_marked_keychain_credential_fails_without_legacy_fallback(auth, missing):
    # Even a stale legacy fixture must not hide a missing explicitly assigned key.
    legacy_file(auth.home, "backup", "backup_user")
    auth.get_token.return_value = missing
    with pytest.raises(RuntimeError, match="OS credential is unavailable"):
        with launcher.account_client(auth.job):
            pytest.fail("Missing keychain credential must not yield an authenticated client")
    auth.get_token.assert_called_once_with("backup")
    auth.constructor.assert_not_called()
    auth.introspect.assert_not_called()


def test_existing_token_file_precedes_keychain_lookup(auth):
    directory = auth.home / ".kaggle-backup"
    directory.mkdir()
    (directory / "access_token").write_text("  fixture-file-token\n", encoding="utf-8")
    auth.get_token.side_effect = AssertionError("Existing token file must take precedence")
    with launcher.account_client(auth.job):
        pass
    auth.constructor.assert_called_once_with(api_token="fixture-file-token")
    auth.get_token.assert_not_called()
    assert auth.introspect.call_args.args[0].token == "fixture-file-token"


def test_personal_legacy_default_directory_fallback_is_unchanged(auth):
    legacy_file(auth.home, "", "Personal_User")
    with launcher.account_client({"profile": "personal", "account": "personal_user"}):
        pass
    auth.constructor.assert_called_once_with(username="Personal_User", password="fixture-legacy-key")
    auth.get_token.assert_not_called()
    auth.introspect.assert_not_called()


def test_named_legacy_directory_authentication_is_unchanged(auth):
    legacy_file(auth.home, "legacy", "Legacy_User")
    with launcher.account_client({"profile": "legacy", "account": "legacy_user"}):
        auth.http._session.send("fake-request", timeout=4)
    auth.constructor.assert_called_once_with(username="Legacy_User", password="fixture-legacy-key")
    auth.get_token.assert_not_called()
    auth.introspect.assert_not_called()
    auth.raw_send.assert_called_once_with("fake-request", timeout=4)


@pytest.mark.parametrize("active,username", [(False, "backup_user"), (True, "other_user")])
def test_keychain_token_must_be_active_and_match_assigned_account(auth, active, username):
    auth.introspect.return_value = SimpleNamespace(active=active, username=username)
    with pytest.raises(RuntimeError, match="Token identity does not match"):
        with launcher.account_client(auth.job):
            pytest.fail("Wrong or inactive token must not yield an authenticated client")
    auth.context.__exit__.assert_called_once()


def test_unmarked_profile_does_not_query_keychain(auth):
    with pytest.raises(FileNotFoundError):
        with launcher.account_client({"profile": "legacy", "account": "legacy_user"}):
            pytest.fail("Missing legacy credential must not query an unrelated provider")
    auth.get_token.assert_not_called()
    auth.constructor.assert_not_called()
