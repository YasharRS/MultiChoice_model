from copy import deepcopy

import pytest

from tools.add_kaggle_compute_account import append_compute_profile


def test_existing_active_account_and_metadata_are_preserved_without_mutating_input():
    original = dict(active="2", future_option={"unchanged": [1, 2]}, accounts={
        "1": dict(name="first", credential_store="os_keychain", role="compute"),
        "2": dict(name="personal", config_dir="", role="personal"),
    })
    before = deepcopy(original)
    updated = append_compute_profile(original, "new_owner", "2026-11-18T00:00:00Z")
    assert original == before
    assert updated["active"] == before["active"]
    assert updated["future_option"] == before["future_option"]
    assert {k: updated["accounts"][k] for k in before["accounts"]} == before["accounts"]
    new = updated["accounts"]["3"]
    assert new["name"] == new["config_dir"] == "new_owner"
    assert new["credential_store"] == "os_keychain" and new["role"] == "compute"
    assert set(new) == {"name", "config_dir", "auth_type", "credential_store", "role", "verified_at"}


@pytest.mark.parametrize("owner", ["FIRST", "first", "First"])
def test_existing_owner_cannot_be_rotated_or_overwritten_by_registration(owner):
    original = {"accounts": {"1": {"name": "first", "role": "backup"}}}
    before = deepcopy(original)
    with pytest.raises(ValueError, match="already registered"):
        append_compute_profile(original, owner, "timestamp")
    assert original == before


@pytest.mark.parametrize("owner", [None, "", "../escape", "owner/name", "owner\\name", "name with space", "x"*65])
def test_invalid_identity_cannot_be_used_as_a_credential_profile_path(owner):
    with pytest.raises(ValueError, match="identifier"):
        append_compute_profile({"accounts": {}}, owner, "timestamp")


def test_sparse_registry_ids_are_appended_without_renumbering():
    original = {"accounts": {"2": {"name": "one"}, "8": {"name": "two"}}}
    updated = append_compute_profile(original, "third", "timestamp")
    assert list(updated["accounts"]) == ["2", "8", "9"]
    assert updated["accounts"]["2"] == original["accounts"]["2"]
