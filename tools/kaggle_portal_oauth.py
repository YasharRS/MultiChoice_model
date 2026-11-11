"""Owner consent for the loopback research portal's public Kaggle OAuth client."""
from base64 import urlsafe_b64encode
from hashlib import sha256
import re
import secrets
from threading import Lock
from time import monotonic
from urllib.parse import urlencode


API = "https://www.kaggle.com/api/v1/oauth2"
SCOPES = ("kernels.get:*", "kernels.update:*", "kernels.execute:*")
STATE_LIFETIME = 600
CALLBACK = "/oauth/callback"


class OAuthError(ValueError):
    """An error safe to display without the upstream response or credentials."""


def _post(endpoint, fields):
    import requests

    try:
        response = requests.post(f"{API}/{endpoint}", json=fields, timeout=(4, 10), allow_redirects=False)
        if response.status_code == 200:
            value = response.json()
            if isinstance(value, dict):
                return value
    except (requests.RequestException, ValueError):
        pass
    raise OAuthError("Kaggle درخواست OAuth را تأیید نکرد.")


class PortalOAuth:
    def __init__(self, client_id, redirect_uri, accounts, *, vault=None, post=_post, clock=monotonic):
        if not re.fullmatch(r"[a-zA-Z0-9._-]{1,128}", client_id):
            raise ValueError("A registered public Kaggle OAuth client ID is required")
        if not re.fullmatch(r"http://localhost:[0-9]{1,5}/oauth/callback", redirect_uri):
            raise ValueError("Use the registered localhost OAuth callback")
        if vault is None:
            from keyring.backends.Windows import WinVaultKeyring

            vault = WinVaultKeyring()
        self.client_id = client_id
        self.redirect_uri = redirect_uri
        self.accounts = tuple(accounts)
        self._service = f"KaggleResearchPortal.OAuth.v1.{client_id}"
        self._vault = vault
        self._post = post
        self._clock = clock
        self._lock = Lock()
        self._pending = {}
        self._access = {}

    def _owner(self, owner):
        if owner not in self.accounts:
            raise OAuthError("صاحب حساب را از فهرست پروژه انتخاب کن.")
        return owner

    def _refresh_secret(self, owner):
        try:
            return self._vault.get_password(self._service, owner)
        except Exception as exc:
            raise OAuthError("دسترسی به Windows Credential Manager ممکن نشد.") from exc

    def accounts_snapshot(self):
        with self._lock:
            return [{"owner": owner, "connected": bool(self._refresh_secret(owner))} for owner in self.accounts]

    def begin(self, owner):
        owner = self._owner(owner)
        state, verifier = secrets.token_urlsafe(32), secrets.token_urlsafe(48)
        challenge = urlsafe_b64encode(sha256(verifier.encode("ascii")).digest()).decode("ascii").rstrip("=")
        with self._lock:
            now = self._clock()
            self._pending = {key: entry for key, entry in self._pending.items()
                             if entry[0] != owner and now < entry[2]}
            self._pending[state] = (owner, verifier, now + STATE_LIFETIME)
        query = urlencode(dict(client_id=self.client_id, redirect_uri=self.redirect_uri, scope=" ".join(SCOPES),
                               state=state, response_type="code", response_mode="query",
                               code_challenge=challenge, code_challenge_method="S256"))
        return f"{API}/authorize?{query}", state

    def finish(self, state, code):
        with self._lock:
            entry = self._pending.pop(state, None)
            if entry is None or self._clock() >= entry[2] or not isinstance(code, str) or not 1 <= len(code) <= 4096:
                raise OAuthError("درخواست اتصال معتبر نیست. دوباره از پرتال شروع کن.")
            owner, verifier, _ = entry
            grant = self._post("token", dict(grant_type="authorization_code", code=code, code_verifier=verifier,
                                             client_id=self.client_id, redirect_uri=self.redirect_uri))
            self._save_grant(owner, grant)
            return owner

    def _save_grant(self, owner, grant, previous_refresh=None):
        access = grant.get("access_token")
        refresh = grant.get("refresh_token", previous_refresh)
        lifetime = grant.get("expires_in")
        if (not isinstance(access, str) or not access or not isinstance(refresh, str) or not refresh
                or type(lifetime) is not int or lifetime <= 0 or str(grant.get("token_type", "")).lower() != "bearer"):
            raise OAuthError("پاسخ OAuth برای اتصال حساب کامل نبود.")
        identity = self._post("introspect", {"token": access})
        if identity.get("active") is not True or str(identity.get("username", "")).lower() != owner:
            raise OAuthError("حساب واردشده با حساب انتخاب‌شده در پرتال تطابق ندارد.")
        scope = identity.get("scope")
        if not isinstance(scope, str) or not set(SCOPES).issubset(scope.split()):
            raise OAuthError("مجوز مشاهده، ایجاد و اجرای نوت‌بوک کامل نیست.")
        try:
            self._vault.set_password(self._service, owner, refresh)
        except Exception as exc:
            raise OAuthError("ذخیرهٔ امن اتصال در Windows Credential Manager ممکن نشد.") from exc
        self._access[owner] = (access, self._clock() + lifetime - min(30, lifetime / 2))
        return access

    def access_token(self, owner):
        owner = self._owner(owner)
        with self._lock:
            refresh = self._refresh_secret(owner)
            if not refresh:
                raise OAuthError("ابتدا صاحب حساب اتصال را در Kaggle تأیید کند.")
            cached = self._access.get(owner)
            if cached is not None and self._clock() < cached[1]:
                return cached[0]
            grant = self._post("token", dict(grant_type="refresh_token", refresh_token=refresh))
            return self._save_grant(owner, grant, previous_refresh=refresh)

    def disconnect(self, owner):
        owner = self._owner(owner)
        with self._lock:
            try:
                if self._refresh_secret(owner):
                    self._vault.delete_password(self._service, owner)
            except Exception as exc:
                raise OAuthError("پاک‌کردن اتصال محلی ممکن نشد.") from exc
            self._access.pop(owner, None)
            self._pending = {key: entry for key, entry in self._pending.items() if entry[0] != owner}
