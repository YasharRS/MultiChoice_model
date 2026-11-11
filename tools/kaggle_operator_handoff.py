"""Track versions submitted by their owners with a single read-only viewer."""
from datetime import datetime
import json
import re
from threading import Lock

from tools.kaggle_parallel_vision import account_client, now, status_request, write_json


SCHEMA = "kaggle_operator_handoff_v1"
VIEWER = "yasharrs"
REF = re.compile(r"([a-z0-9_][a-z0-9_-]{0,63})/([a-z0-9][a-z0-9_-]{0,95})")
STATUS = re.compile(r"[A-Z][A-Z_]{0,47}")
OWNER_STATUSES = {"SUBMITTED", "QUEUED", "RUNNING", "COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED"}


def exact_status(ref, version):
    with account_client({"account": VIEWER, "profile": VIEWER}, timeout=(5, 15)) as client:
        result = status_request(client, {"kernel_slug": ref}, version)
    status = result["status"]
    if not STATUS.fullmatch(status):
        raise ValueError("Unexpected Kaggle status")
    return {"kaggle_status": status, "verified_at": result["checked_at"], "last_check": "verified"}


class ReceiptNotFound(ValueError):
    pass


class ReceiptCheckBusy(RuntimeError):
    pass


class OperatorReceipts:
    def __init__(self, path, accounts, check=exact_status):
        self.path = path
        self.accounts = frozenset(accounts)
        self.check = check
        self._lock = Lock()
        self._check_lock = Lock()

    def _target(self, payload):
        if not isinstance(payload, dict) or set(payload) != {"ref", "version"}:
            raise ValueError("فقط نام نوت‌بوک و شمارهٔ نسخه را وارد کن.")
        ref, version = payload["ref"], payload["version"]
        match = REF.fullmatch(ref) if isinstance(ref, str) else None
        if not match or match[1] not in self.accounts:
            raise ValueError("نام نوت‌بوک باید به شکل owner/slug و متعلق به یکی از حساب‌های پروژه باشد.")
        if type(version) is not int or not 1 <= version <= 2147483647:
            raise ValueError("شمارهٔ نسخه باید یک عدد صحیح مثبت باشد.")
        return ref, version

    def _load(self):
        if not self.path.exists():
            return {}
        value = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(value, dict) or value.get("schema") != SCHEMA or not isinstance(value.get("runs"), list):
            raise ValueError("پروندهٔ رسیدهای محلی معتبر نیست.")
        runs = {}
        for row in value["runs"]:
            ref, version = self._target({"ref": row["ref"], "version": row["version"]})
            status = row["kaggle_status"]
            last_check = row["last_check"]
            owner_status = row.get("owner_status")
            owner_reported_at = row.get("owner_reported_at")
            if ((status is not None and (not isinstance(status, str) or not STATUS.fullmatch(status)))
                    or last_check not in ("registered", "verified", "unavailable")
                    or (owner_status is None) != (owner_reported_at is None)
                    or (owner_status is not None and
                        (not isinstance(owner_status, str) or owner_status not in OWNER_STATUSES))):
                raise ValueError("وضعیت ذخیره‌شدهٔ رسید معتبر نیست.")
            stamps = {key: row[key] for key in ("registered_at", "verified_at", "last_attempt_at")}
            stamps["owner_reported_at"] = owner_reported_at
            for stamp in stamps.values():
                if stamp is not None:
                    datetime.fromisoformat(stamp)
            runs[ref, version] = dict(ref=ref, version=version, kaggle_status=status, last_check=last_check,
                                      owner_status=owner_status, **stamps)
        return runs

    def _save(self, runs):
        write_json(self.path, {"schema": SCHEMA, "runs": list(runs.values())})

    def snapshot(self):
        with self._lock:
            runs = sorted(self._load().values(), key=lambda row: row["registered_at"], reverse=True)
        return {"viewer": VIEWER, "accounts": sorted(self.accounts), "runs": runs}

    def register(self, payload):
        owner_status = None
        if isinstance(payload, dict) and "owner_status" in payload:
            payload = dict(payload)
            owner_status = payload.pop("owner_status")
            if not isinstance(owner_status, str) or owner_status not in OWNER_STATUSES:
                raise ValueError("وضعیت اعلام‌شدهٔ صاحب حساب معتبر نیست.")
        ref, version = target = self._target(payload)
        with self._lock:
            runs = self._load()
            created = target not in runs
            if created:
                runs[target] = dict(ref=ref, version=version, registered_at=now(), verified_at=None,
                                    last_attempt_at=None, kaggle_status=None, last_check="registered",
                                    owner_status=None, owner_reported_at=None)
            if owner_status is not None:
                runs[target].update(owner_status=owner_status, owner_reported_at=now())
            if created or owner_status is not None:
                self._save(runs)
        return self.snapshot()

    def forget(self, payload):
        target = self._target(payload)
        with self._lock:
            runs = self._load()
            if runs.pop(target, None) is not None:
                self._save(runs)
        return self.snapshot()

    def refresh(self, payload):
        ref, version = target = self._target(payload)
        with self._lock:
            existing = self._load().get(target)
        if existing is None:
            raise ReceiptNotFound("اول رسید همین نسخه را ثبت کن.")
        if not self._check_lock.acquire(blocking=False):
            raise ReceiptCheckBusy("یک استعلام در حال انجام است. پس از پایان دوباره بررسی کن.")
        try:
            try:
                update = self.check(ref, version)
            except Exception:
                update = {"last_check": "unavailable"}
            with self._lock:
                runs = self._load()
                row = runs.get(target)
                if row is not None and row["registered_at"] == existing["registered_at"]:
                    row.update(last_attempt_at=now(), **update)
                    self._save(runs)
        finally:
            self._check_lock.release()
        return self.snapshot()
