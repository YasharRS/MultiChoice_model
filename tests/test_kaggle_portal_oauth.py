from base64 import urlsafe_b64encode
from hashlib import sha256
from urllib.parse import parse_qs, urlsplit

import pytest

from tools.kaggle_portal_oauth import OAuthError, PortalOAuth, SCOPES
from tools.research_dashboard import GOAL36_ACCOUNTS


class Vault:
    def __init__(self):
        self.data = {}

    def get_password(self, service, owner):
        return self.data.get((service, owner))

    def set_password(self, service, owner, token):
        self.data[service, owner] = token

    def delete_password(self, service, owner):
        del self.data[service, owner]


class Provider:
    def __init__(self, scopes=SCOPES):
        self.calls = []
        self.scopes = scopes

    def __call__(self, endpoint, fields):
        self.calls.append((endpoint, fields))
        if endpoint == "introspect":
            return {"active": True, "username": fields["token"].split("/")[-1], "scope": " ".join(self.scopes)}
        if fields["grant_type"] == "refresh_token":
            owner = fields["refresh_token"].split("/")[-1]
            return dict(access_token=f"refreshed/{owner}", token_type="Bearer", expires_in=60)
        owner = fields["code"]
        return dict(access_token=f"access/{owner}", refresh_token=f"refresh/{owner}", token_type="Bearer", expires_in=60)


def manager(vault=None, provider=None, clock=lambda: 0):
    return PortalOAuth("registered-test-client", "http://localhost:8769/oauth/callback", GOAL36_ACCOUNTS,
                       vault=vault or Vault(), post=provider or Provider(), clock=clock)


def test_six_distinct_consents_use_pkce_and_persist_only_refresh_grants():
    vault, provider = Vault(), Provider()
    portal = manager(vault, provider)
    for owner in GOAL36_ACCOUNTS:
        url, state = portal.begin(owner)
        query = parse_qs(urlsplit(url).query)
        assert query["state"] == [state] and query["code_challenge_method"] == ["S256"]
        assert query["redirect_uri"] == [portal.redirect_uri]
        assert query["scope"] == [" ".join(SCOPES)]
        assert portal.finish(state, owner) == owner
        endpoint, exchange = provider.calls[-2]
        verifier = exchange["code_verifier"]
        challenge = urlsafe_b64encode(sha256(verifier.encode()).digest()).decode().rstrip("=")
        assert endpoint == "token" and query["code_challenge"] == [challenge]
        assert portal.access_token(owner) == f"access/{owner}"
        with pytest.raises(OAuthError):
            portal.finish(state, owner)
    assert len(vault.data) == 6 and all(secret.startswith("refresh/") for secret in vault.data.values())
    assert portal.accounts_snapshot() == [{"owner": owner, "connected": True} for owner in GOAL36_ACCOUNTS]
    restarted = manager(vault, provider)
    for owner in GOAL36_ACCOUNTS:
        assert restarted.access_token(owner) == f"refreshed/{owner}"
    restarted.disconnect(GOAL36_ACCOUNTS[0])
    with pytest.raises(OAuthError):
        restarted.access_token(GOAL36_ACCOUNTS[0])


def test_wrong_identity_missing_scope_and_expired_state_cannot_create_a_grant():
    vault, provider = Vault(), Provider(SCOPES[:1])
    time = [0]
    portal = manager(vault, provider, lambda: time[0])
    _, state = portal.begin("yasharrs")
    with pytest.raises(OAuthError, match="تطابق"):
        portal.finish(state, "yshahir")
    _, state = portal.begin("yasharrs")
    with pytest.raises(OAuthError, match="مجوز"):
        portal.finish(state, "yasharrs")
    _, state = portal.begin("yasharrs")
    time[0] = 601
    calls = len(provider.calls)
    with pytest.raises(OAuthError):
        portal.finish(state, "yasharrs")
    assert not vault.data and len(provider.calls) == calls
