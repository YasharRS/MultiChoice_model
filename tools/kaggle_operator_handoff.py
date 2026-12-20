"""Track versions submitted by their owners with a single read-only viewer."""
from datetime import datetime, timedelta
from hashlib import sha256
import json
import re
from threading import Lock

from tools.kaggle_parallel_vision import account_client, now, status_request, write_json
from tools.kaggle_operator_probe import validate_report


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


class OperatorProbes:
    """Keep owner reports separate from direct Kaggle verification."""
    def __init__(self, path, accounts):
        self.path = path
        self.accounts = tuple(accounts)
        self._lock = Lock()

    def _load(self):
        if not self.path.exists():
            return {}
        reports = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(reports, list):
            raise ValueError("پروندهٔ گزارش‌های Kagitch معتبر نیست.")
        rows = [validate_report(row, self.accounts) for row in reports]
        return {row["account"]: row for row in rows}

    def _snapshot(self, rows):
        return {"accounts": list(self.accounts), "reports": [rows[account] for account in self.accounts if account in rows]}

    def snapshot(self):
        with self._lock:
            return self._snapshot(self._load())

    def register(self, payload):
        report = validate_report(payload, self.accounts)
        with self._lock:
            rows = self._load()
            account = report["account"]
            if account not in rows or datetime.fromisoformat(report["checked_at"]) >= datetime.fromisoformat(rows[account]["checked_at"]):
                rows[account] = report
                write_json(self.path, self._snapshot(rows)["reports"])
            return self._snapshot(rows)


def cuda_artifact(ref, version, manifest_path):
    """Verify the packaged notebook and its own exact, downloaded GPU output."""
    from tools.kaggle_oauth_smoke import download_summary, summary_bytes, verify_version

    if version != 1 or not manifest_path.is_file():
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not manifest.get("notebook_fingerprint") or not any(pack["ref"] == ref for pack in manifest["packages"]):
        return None
    with account_client({"account": VIEWER, "profile": VIEWER}, timeout=(5, 15)) as client:
        verify_version(client, ref, manifest["notebook_fingerprint"])
        raw = summary_bytes(client, ref, download_summary)
    return validate_cuda_artifact(raw)


def validate_cuda_artifact(raw):
    from tools.kaggle_oauth_smoke import summary_devices

    devices = summary_devices(raw)
    result = json.loads(raw)
    started = datetime.fromisoformat(result["started_at_utc"])
    finished = datetime.fromisoformat(result["measured_at_utc"])
    if started.tzinfo is None or not timedelta(seconds=19) <= finished - started <= timedelta(minutes=5):
        raise ValueError("Unexpected GPU test interval")
    samples = result["nvidia_smi"]
    if not isinstance(samples, list) or len(samples) != 2:
        raise ValueError("Two real nvidia-smi samples are required")
    for sample in samples:
        if not isinstance(sample, str) or len(sample) > 2048:
            raise ValueError("Unexpected nvidia-smi sample")
        names = []
        indices = set()
        for line in sample.splitlines():
            index, separator, name = line.partition(",")
            if not separator or not index.strip().isdigit() or not name.strip() or index.strip() in indices:
                raise ValueError("Malformed nvidia-smi device row")
            indices.add(index.strip())
            names.append(name.strip().removeprefix("NVIDIA "))
        available = names.copy()
        for device in devices:
            normalized = device.strip().removeprefix("NVIDIA ")
            if normalized not in available:
                raise ValueError("nvidia-smi does not corroborate all CUDA devices")
            available.remove(normalized)
    return dict(sha256=sha256(raw).hexdigest(), devices=devices,
                started_at=started.isoformat(), finished_at=finished.isoformat())


def gpu_overlap(rows):
    """Report the largest overlap between distinct verified notebook owners."""
    windows = [(row["ref"].split("/")[0], datetime.fromisoformat(row["cuda_proof"]["started_at"]),
                datetime.fromisoformat(row["cuda_proof"]["finished_at"]))
               for row in rows if row.get("cuda_proof")]
    best = None
    for _, start, _ in windows:
        participants = {}
        for owner, beginning, end in windows:
            if beginning <= start < end:
                participants[owner] = max(participants.get(owner, end), end)
        if len(participants) < 2:
            continue
        end = min(participants.values())
        candidate = dict(accounts=sorted(participants), seconds=(end - start).total_seconds(),
                         started_at=start.isoformat(), finished_at=end.isoformat())
        if best is None or (len(candidate["accounts"]), candidate["seconds"]) > (len(best["accounts"]), best["seconds"]):
            best = candidate
    return best


class OperatorReceipts:
    def __init__(self, path, accounts, check=exact_status, cuda=None):
        self.path = path
        self.accounts = frozenset(accounts)
        self.check = check
        self.cuda = cuda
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
            if row.get("cuda_proof") is not None:
                runs[ref, version]["cuda_proof"] = row["cuda_proof"]
        return runs

    def _save(self, runs):
        write_json(self.path, {"schema": SCHEMA, "runs": list(runs.values())})

    def snapshot(self):
        with self._lock:
            runs = sorted(self._load().values(), key=lambda row: row["registered_at"], reverse=True)
        return {"viewer": VIEWER, "accounts": sorted(self.accounts), "runs": runs, "gpu_overlap": gpu_overlap(runs)}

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
            if self.cuda and update.get("kaggle_status") == "COMPLETE" and not existing.get("cuda_proof"):
                try:
                    proof = self.cuda(ref, version)
                except Exception:
                    proof = None
                if proof is not None:
                    update["cuda_proof"] = proof
            with self._lock:
                runs = self._load()
                row = runs.get(target)
                if row is not None and row["registered_at"] == existing["registered_at"]:
                    row.update(last_attempt_at=now(), **update)
                    self._save(runs)
        finally:
            self._check_lock.release()
        return self.snapshot()
