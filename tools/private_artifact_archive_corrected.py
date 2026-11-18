"""Correct the bounded dataset title without changing the live archive library.

Only upload is adapted. Planning, byte transfer, exact private-v1 inventory,
streamed verification and restoration stay in private_artifact_archive.py.
Every invocation requires a fresh journal. An earlier creation intent needs a
fresh, pinned read-only absence proof and a different immutable plan; it is
never automatically retried. This command does not reclaim local files.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import inspect
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools import private_artifact_archive as frozen
from tools.kaggle_parallel_vision import safe_message

FROZEN_SHA256 = "d61e5aec82dba000dbdc08bd373ff9eb9cff25161fd9d828a0b801bcc55e2640"
ABSENCE_SCHEMA = "private_archive_creation_read_only_reconciliation_v1"


def bounded_title(value):
    dataset = value.get("dataset", "")
    frozen.require(re.fullmatch(r"[a-z0-9_-]+/[a-z0-9][a-z0-9-]{5,99}", dataset) is not None,
                   "Exact own-account dataset identity required for its title")
    title = "Private neural archive " + hashlib.sha256(dataset.encode()).hexdigest()[:12]
    frozen.require(6 <= len(title) <= 50 and title.isascii(), "Dataset title must contain 6 to 50 ASCII characters")
    return title


def safe_creation_error(error):
    """Retain a useful, redacted server rejection, never a URL or token."""
    raw = str(error)
    return dict(type=type(error).__name__, message=safe_message(raw, max_length=700),
                content_sha256=hashlib.sha256(raw.encode()).hexdigest(), raw_error_saved=False)


def validate_recovery_record(value, new_plan_pin, old_plan, old_journal, old_journal_pin,
                             proof, *, clock=None):
    """Pure validation, also exercised with RAM-only fixtures."""
    frozen.require(old_journal.get("creation_requested") is True and old_journal.get("is_private") is True,
                   "An explicit prior private creation intent is required")
    frozen.require(old_journal.get("dataset") == value["dataset"]
                   and proof.get("schema") == ABSENCE_SCHEMA
                   and proof.get("dataset") == value["dataset"]
                   and proof.get("version_required") == 1
                   and proof.get("plan") == old_journal.get("plan")
                   and proof.get("journal") == old_journal_pin,
                   "Absence proof must bind the exact prior plan, journal and private dataset")
    frozen.require(new_plan_pin["path"] != old_journal["plan"]["path"],
                   "A corrective attempt requires a fresh immutable plan")
    for key in ("dataset", "account", "profile", "version", "is_private", "files"):
        frozen.require(value.get(key) == old_plan.get(key), "Corrective archive payload/owner/private identity changed")
    for key in ("remote_name", "sha256", "bytes"):
        frozen.require(value["remote_index"][key] == old_plan["remote_index"][key],
                       "Corrective archive index changed")
    observed = datetime.fromisoformat(proof.get("checked_at", ""))
    current = clock or datetime.now(timezone.utc)
    frozen.require(observed.tzinfo is not None and current.tzinfo is not None
                   and 0 <= (current - observed).total_seconds() <= 600,
                   "Fresh read-only absence reconciliation within 600 seconds is required")
    exact, listing = proof.get("exact_get", {}), proof.get("authenticated_MY_dataset_listing", {})
    frozen.require(exact.get("status") == "unavailable" and exact.get("http_status") in (403, 404)
                   and listing.get("fully_paginated") is True
                   and type(listing.get("pages")) is int and listing["pages"] >= 1
                   and listing.get("exact_target_matches") == []
                   and all(proof.get(key) == 0 for key in ("remote_mutations", "payload_uploads", "local_deletions")),
                   "A 403 alone is not absence; complete authenticated owner-list reconciliation is required")


def upload_callable(context):
    """Adapt three checked boundaries of the byte-exact live upload function."""
    frozen.require(frozen.sha(frozen.__file__) == FROZEN_SHA256,
                   "Frozen archive library changed; review a new adapter before use")
    source = inspect.getsource(frozen.upload)

    def replace(old, new):
        nonlocal source
        frozen.require(source.count(old) == 1, "Frozen upload boundary changed")
        source = source.replace(old, new)

    replace("    value, rows = validate_plan(plan_path)",
            "    value, rows = validate_plan(plan_path)\n    title = _bounded_title(value)")
    replace('        types = sdk_types()',
            '        record.update(correction=_CORRECTION_CONTEXT, dataset_title=title)\n'
            '        stamp("validated_bounded_title_before_remote_access")\n'
            '        types = sdk_types()')
    replace('title="Private neural archive " + Path(plan_path).stem[-35:]', 'title=title')
    replace('            require(not result.error, "Dataset creation reported an error")',
            '            if result.error:\n'
            '                stamp("creation_rejected", creation_result_received=True,\n'
            '                      creation_rejected=True, creation_error=_safe_creation_error(result.error))\n'
            '                raise ValueError("Dataset creation explicitly rejected; inspect sanitized journal")')
    namespace = dict(frozen.__dict__)
    namespace.update(_bounded_title=bounded_title, _safe_creation_error=safe_creation_error,
                     _CORRECTION_CONTEXT=context)
    exec(compile(source, __file__ + ":checked_frozen_upload", "exec"), namespace)
    return namespace["upload"]


def upload(plan_path, journal, *, prior_attempts=(), absence_proofs=()):
    plan_path, journal = Path(plan_path).resolve(), Path(journal).resolve()
    frozen.require(not journal.exists(), "Preserve old journals; use a fresh corrective attempt")
    frozen.require(len(prior_attempts) == len(absence_proofs), "Each prior creation intent needs its own exact absence proof")
    value, _ = frozen.validate_plan(plan_path)
    title = bounded_title(value)  # Validate before even opening a remote client.
    prior_paths = [Path(p).resolve() for p in prior_attempts]
    proof_paths = [Path(p).resolve() for p in absence_proofs]
    frozen.require(len(set(prior_paths)) == len(prior_paths)
                   and all(p != journal for p in prior_paths)
                   and journal.parent == plan_path.parent,
                   "Choose distinct prior journals and a fresh journal beside this plan")
    # A per-dataset mutex covers distinct attempt filenames in this archive folder.
    mutex = plan_path.parent / (".private-archive-" + hashlib.sha256(value["dataset"].encode()).hexdigest()[:24])
    with frozen.state_lock(mutex):
        frozen.require(not journal.exists(), "Another attempt created this journal")
        ambiguous = set()
        for path in plan_path.parent.glob("*.json"):
            doc = frozen.read(path)
            if (isinstance(doc, dict) and doc.get("dataset") == value["dataset"] and doc.get("creation_requested") is True
                    and isinstance(doc.get("plan"), dict)):
                ambiguous.add(path.resolve())
        frozen.require(ambiguous == set(prior_paths),
                       "Every prior creation intent must be explicitly reconciled; never automatically recreate")
        recoveries = []
        for old_path, proof_path in zip(prior_paths, proof_paths):
            old = frozen.read(old_path)
            old_plan_pin = old["plan"]
            frozen.require(frozen.bind(old_plan_pin["path"]) == old_plan_pin,
                           "Prior immutable plan changed")
            validate_recovery_record(value, frozen.bind(plan_path), frozen.read(old_plan_pin["path"]),
                                     old, frozen.bind(old_path), frozen.read(proof_path))
            recoveries.append(dict(prior_attempt=frozen.bind(old_path), absence_proof=frozen.bind(proof_path)))
        context = dict(schema="bounded_private_archive_upload_correction_v1", title=title,
                       source=frozen.bind(__file__), frozen_source=frozen.bind(frozen.__file__),
                       recoveries=recoveries, payload_copies_created=False,
                       reuse_old_creation_journal=False, automatic_creation_retry=False)
        return upload_callable(context)(plan_path, journal)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--prior-attempt", action="append", type=Path, default=[])
    parser.add_argument("--absence-proof", action="append", type=Path, default=[])
    args = parser.parse_args()
    try:
        result = upload(args.plan, args.output, prior_attempts=args.prior_attempt, absence_proofs=args.absence_proof)
        print(json.dumps(dict(status=result["status"], receipt=str(args.output.resolve()),
                              signed_urls_recorded=False, local_files_removed=False)))
    except Exception as exc:
        # The journal may contain a sanitized explicit server rejection. The CLI
        # itself never prints a raw SDK error or a signed transfer URL.
        print(json.dumps(dict(status="needs_archive_review", error_type=type(exc).__name__,
                              http_status=frozen.http_code(exc), signed_urls_recorded=False)), file=sys.stderr)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
