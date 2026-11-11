"""Independent bounded CLI reads; slow CLI calls never block exact-version polling."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import time

from tools.kaggle_parallel_vision import account_client, now, normalize_kernel_ref
from tools.kaggle_portal_cli import read_inventory, read_quota, read_status

ACTIVE = {"RUNNING", "QUEUED", "CANCEL_REQUESTED"}


def resolve_version(job):
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest
    request = ApiGetKernelRequest()
    request.user_name, request.kernel_slug = job["kernel_slug"].split("/", 1)
    with account_client(job, timeout=(3, 8)) as client:
        metadata = client.kernels.kernels_api_client.get_kernel(request).metadata
    normalize_kernel_ref(metadata.ref, job["kernel_slug"])
    if type(metadata.current_version_number) is not int or metadata.current_version_number < 1:
        raise ValueError("Remote notebook version is unavailable")
    return dict(status="available", ref=job["kernel_slug"], version_number=metadata.current_version_number,
                checked_at=now())


class OfficialSources:
    """One in-flight request per source/key, with independent retry intervals."""
    def __init__(self):
        self.pool = ThreadPoolExecutor(max_workers=16, thread_name_prefix="kaggle-cli-reader")
        self.pending, self.attempts = {}, {}
        self.values = {kind: {} for kind in ("inventory", "quota", "status", "version")}

    def _schedule(self, kind, key, seconds, function, *args):
        identity = kind, key
        if identity not in self.pending and time.monotonic() - self.attempts.get(identity, float("-inf")) >= seconds:
            self.attempts[identity] = time.monotonic()
            self.pending[identity] = self.pool.submit(function, *args)

    def snapshot(self, assignments, jobs):
        for identity, future in list(self.pending.items()):
            if not future.done():
                continue
            kind, key = identity
            try:
                value = future.result()
                if not isinstance(value, dict):
                    raise ValueError("Invalid official source response")
            except Exception as exc:
                value = dict(status="unavailable", checked_at=now(), error=type(exc).__name__)
            self.values[kind][key] = value
            del self.pending[identity]
        selected = {j["kernel_slug"]: j for j in jobs}
        pinned = set(selected)
        for account, profile in assignments.items():
            self._schedule("inventory", account, 60, read_inventory, account, profile)
            self._schedule("quota", account, 120, read_quota, account, profile)
            inventory = self.values["inventory"].get(account, {})
            if inventory.get("status") == "available":
                # Bound status discovery to the three newest owned notebooks.
                for row in inventory.get("kernels", [])[:3]:
                    ref = row["ref"]
                    selected.setdefault(ref, dict(account=account, profile=profile, kernel_slug=ref))
        for ref, job in selected.items():
            self._schedule("status", ref, 30, read_status, job)
            status = self.values["status"].get(ref, {})
            if (status.get("status") == "available" and status.get("latest_status") in ACTIVE
                    and (ref not in pinned or job.get("allow_new_version"))):
                self._schedule("version", ref, 120, resolve_version, job)
        result = deepcopy(self.values)
        result["pending"] = len(self.pending)
        return result

    def close(self):
        self.pool.shutdown(wait=False, cancel_futures=True)
