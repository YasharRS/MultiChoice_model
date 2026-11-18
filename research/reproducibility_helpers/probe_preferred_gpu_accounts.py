"""Bounded, read-only readiness check of the newly authorized compute owners.

Run with the isolated API interpreter and approved repository on PYTHONPATH.
No notebook is submitted, cancelled, or altered. Credentials are never emitted.
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import argparse
import json
from pathlib import Path

from tools.kaggle_parallel_vision import (
    account_client, registered_profiles, safe_message, status_request, write_json,
)


def now():
    return datetime.now(timezone.utc).isoformat()


def probe(owner):
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelsRequest, ApiGetKernelRequest
    from kagglesdk.kernels.types.kernels_enums import KernelsListViewType, KernelsListSortType

    result = dict(account=owner, profile=owner, started_at=now())
    try:
        with account_client(dict(account=owner, profile=owner), timeout=(6, 15)) as client:
            q = client.kernels.kernels_api_client.get_accelerator_quota_statistics().gpu_quota
            if q is None or q.total_time_allowed is None or q.time_used is None:
                raise ValueError("Official GPU quota is incomplete")
            total, used = q.total_time_allowed.total_seconds(), q.time_used.total_seconds()
            remaining = max(0.0, total - used)
            reserved = getattr(q, "time_reserved", None)
            result["quota"] = dict(source="official_kaggle_account_accelerator_quota",
                status="available", total_hours=total/3600, used_hours=used/3600,
                remaining_hours=remaining/3600,
                reserved_hours=None if reserved is None else reserved.total_seconds()/3600,
                checked_at=now())
            request = ApiListKernelsRequest()
            request.group, request.user = KernelsListViewType.PROFILE, owner
            request.language, request.kernel_type, request.output_type = "all", "all", "all"
            request.sort_by, request.page_size = KernelsListSortType.DATE_RUN, 25
            listing = client.kernels.kernels_api_client.list_kernels(request)
            kernels = list(listing.kernels or [])
            statuses = []
            for kernel in kernels[:2]:
                metadata = getattr(kernel, "metadata", kernel)
                ref = metadata.ref
                if not isinstance(ref, str) or ref.split("/", 1)[0].lower() != owner.lower():
                    raise ValueError("Owned notebook listing returned a different owner")
                try:
                    # List metadata can omit current_version_number (default zero).
                    # Resolve the owned notebook before requesting a real version.
                    latest_request = ApiGetKernelRequest()
                    latest_request.user_name, latest_request.kernel_slug = ref.split("/", 1)
                    latest = client.kernels.kernels_api_client.get_kernel(latest_request).metadata
                    version = int(latest.current_version_number)
                    if version < 1 or str(latest.ref).strip("/") != ref:
                        raise ValueError("Latest owned notebook identity/version is incomplete")
                    statuses.append(dict(ref=ref, version=version,
                        **status_request(client, dict(account=owner, profile=owner, kernel_slug=ref), version)))
                except Exception as exc:
                    statuses.append(dict(ref=ref, status="UNKNOWN", error=safe_message(exc)))
            result["occupancy"] = dict(scope="latest_version_of_first_two_of_at_most_25_owned_notebooks",
                returned_notebooks=len(kernels), next_page_advertised=bool(getattr(listing, "next_page_token", None)),
                statuses=statuses, checked_at=now(),
                caveat="A bounded listing and zero reserved quota do not prove global absence of other sessions.")
            result["status"] = "quota_available" if remaining > 0 else "exhausted"
    except Exception as exc:
        # A listing/probe problem is distinct from unavailable credentials/quota.
        result.update(status="quota_available_occupancy_unverified" if "quota" in result else "unavailable",
            error_type=type(exc).__name__, error=safe_message(exc))
    result["finished_at"] = now()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Preserve the existing probe; choose a new output path")
    policy = json.loads(args.policy.read_text(encoding="utf-8"))
    owners = list(policy["preferred_new_compute_owners"])
    if len(owners) != len(set(owners)) or not set(owners).issubset(registered_profiles()):
        raise ValueError("Dispatch owners must be unique registered isolated profiles")
    started = now()
    with ThreadPoolExecutor(max_workers=3) as pool:
        accounts = list(pool.map(probe, owners))
    report = dict(schema="preferred_native_GPU_readonly_readiness_v1", started_at=started,
        finished_at=now(), max_concurrent_account_workers=3, accounts=accounts,
        submissions_performed=0, cancellations_performed=0, credential_files_modified=0)
    write_json(args.output, report)
    for row in accounts:
        print(json.dumps(dict(account=row["account"], status=row["status"],
            remaining_hours=row.get("quota", {}).get("remaining_hours"),
            latest_statuses=row.get("occupancy", {}).get("statuses", [])), ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
