"""Run a read-only Kaggle CLI check from the notebook owner's Kagitch profile."""
from argparse import ArgumentParser
from datetime import datetime
import json
import math
from pathlib import Path
import re

from tools.kaggle_parallel_vision import now
from tools.kaggle_portal_cli import read_quota, read_status


SCHEMA = "kagitch_owner_probe_v1"
CONFIG = "kagitch-check.json"
REF = re.compile(r"([a-z0-9_][a-z0-9_-]{0,63})/([a-z0-9][a-z0-9_-]{0,95})")
STATUS = {"QUEUED", "RUNNING", "COMPLETE", "ERROR", "CANCEL_REQUESTED", "CANCEL_ACKNOWLEDGED"}
ERRORS = {"authentication", "forbidden", "not_found", "rate_limited", "local", "cli"}


def probe_profile(account):
    return "personal" if account == "yasharrshahir" else account


def valid_ref(account, ref):
    match = REF.fullmatch(ref) if isinstance(ref, str) else None
    return match is not None and match[1] == account


def validate_report(report, accounts):
    fields = {"schema", "account", "ref", "checked_at", "latest_status", "status_error",
              "remaining_gpu_hours", "quota_error"}
    if not isinstance(report, dict) or set(report) != fields or report["schema"] != SCHEMA:
        raise ValueError("قالب گزارش استعلام Kagitch معتبر نیست.")
    account, ref, stamp = report["account"], report["ref"], report["checked_at"]
    if not isinstance(account, str) or account not in accounts or not valid_ref(account, ref):
        raise ValueError("نام نوت‌بوک باید متعلق به همان حساب باشد.")
    if not isinstance(stamp, str) or len(stamp) > 40 or datetime.fromisoformat(stamp).tzinfo is None:
        raise ValueError("گزارش باید زمان استعلام را همراه منطقهٔ زمانی داشته باشد.")
    for result, error, valid in (
        (report["latest_status"], report["status_error"], lambda value: isinstance(value, str) and value in STATUS),
        (report["remaining_gpu_hours"], report["quota_error"],
         lambda value: type(value) in (int, float) and 0 <= value < 1_000_000 and math.isfinite(value)),
    ):
        if error is None and valid(result):
            continue
        if result is not None or not isinstance(error, str) or error not in ERRORS:
            raise ValueError("نتیجه یا نوع خطای استعلام معتبر نیست.")
    return dict(report)


def probe(account, profile, ref):
    if profile != probe_profile(account) or not valid_ref(account, ref):
        raise ValueError("The notebook and Kagitch profile must belong to the specified account.")
    status = read_status(dict(account=account, profile=profile, kernel_slug=ref), allow_default_legacy=False)
    quota = read_quota(account, profile, allow_default_legacy=False)
    report = dict(schema=SCHEMA, account=account, ref=ref, checked_at=now(),
                  latest_status=status["latest_status"], status_error=status.get("error_kind"),
                  remaining_gpu_hours=quota["remaining_hours"], quota_error=quota.get("error_kind"))
    return validate_report(report, {account})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--ref", help="Use a different existing notebook owned by this account (owner/slug)")
    args = parser.parse_args()
    try:
        config = json.loads(Path(CONFIG).read_text(encoding="utf-8"))
        report = probe(config["account"], config["profile"], args.ref or config["ref"])
    except (OSError, ValueError, KeyError, TypeError):
        parser.exit(2, "Invalid package configuration or notebook ref. Run from the extracted account package.\n")
    print(json.dumps(report, allow_nan=False))
    return int(report["status_error"] is not None or report["quota_error"] is not None)


if __name__ == "__main__":
    raise SystemExit(main())
