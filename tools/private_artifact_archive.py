"""Private, immutable direct-file archives with streamed SHA256 readback.

Planning is offline. Upload, verify and restore use isolated account_client;
signed URLs and tokens are never persisted. Local reclamation is a separate
explicit, non-recursive operation after a fresh verification/dependency review.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
from urllib.parse import urlsplit
import uuid
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.kaggle_parallel_vision import account_client, http_code, state_lock, write_json

SCHEMA = "private_direct_file_archive_plan_v1"
VERIFIED = "private_direct_file_archive_stream_verified_v1"
TEXT = {".py", ".json", ".ipynb", ".txt", ".md", ".csv", ".tsv"}
FORBIDDEN = ("kaggle.json", "credential", "access_token", "human_trials",
             "human_behavior", "subject_responses", "participant", "cohort")
SECRET = re.compile(rb"KGAT_[A-Za-z0-9]{24,}|\"(?:api_key|access_token|password)\"\s*:\s*\"[^\"]+\"", re.I)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def bind(path):
    return dict(path=str(Path(path).resolve()), sha256=sha(path))


def now():
    return datetime.now(timezone.utc).isoformat()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fresh_output(path, value):
    path = Path(path).resolve()
    require(not path.exists(), "Preserve the existing archive receipt")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, value)


def safe_path(path, roots):
    path = Path(path).absolute()
    require(not any(p.is_symlink() for p in (path, *path.parents)), "Symlink archive source is forbidden")
    resolved = path.resolve()
    require(any(resolved.is_relative_to(Path(root).resolve()) for root in roots), "Archive source escapes allowed roots")
    require(resolved.is_file(), "Archive source is missing")
    return resolved


def scan_text(stream):
    carry = b""
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        combined = carry + block
        require(SECRET.search(combined) is None, "Credential-like content is excluded")
        carry = combined[-512:]


def audit_payload(path):
    require(not any(term in path.name.lower() for term in FORBIDDEN), "Raw-human or credential-like payload name is excluded")
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            require(len(names) == len(set(names)), "Duplicate ZIP members are excluded")
            for member in names:
                parts = member.replace("\\", "/").split("/")
                require(not member.startswith(("/", "\\")) and ".." not in parts
                        and not re.match(r"^[A-Za-z]:", member), "Unsafe ZIP member")
                require(not any(term in member.lower() for term in FORBIDDEN), "Raw-human or credential ZIP member is excluded")
                if Path(member).suffix.lower() in TEXT:
                    with archive.open(member) as stream:
                        scan_text(stream)
            require(archive.testzip() is None, "ZIP CRC failed")
    elif path.suffix.lower() in TEXT:
        with path.open("rb") as stream:
            scan_text(stream)


def row_for(path):
    digest = sha(path)
    return dict(local_path=str(path), original_name=path.name, bytes=path.stat().st_size,
                sha256=digest, remote_name="payload-" + digest + ".bin")


def plan(output, *, index=None, files=(), allowed_roots=(), dependency_roots=(), account=None, profile=None,
         dataset=None, credential_store=None):
    output = Path(output).resolve()
    require(not output.exists(), "Never overwrite an archive plan")
    if index:
        legacy = read(index)
        require(legacy.get("schema") == "private_inactive_neural_exports_archive_v1"
                and legacy.get("is_private") is True and legacy.get("version") == 1,
                "Only the exact private legacy archive schema is supported")
        dataset = legacy["dataset"]
        account = dataset.split("/")[0]
        profile = profile or account
        files = [r["local_path"] for r in legacy["files"]]
        allowed_roots = allowed_roots or [Path.home() / "Downloads"]
    require(re.fullmatch(r"[a-z0-9_-]+/[a-z0-9][a-z0-9-]{5,99}", dataset or "") is not None
            and dataset.split("/")[0] == account, "Exact own-account dataset ref is required")
    require(credential_store is None or (credential_store in {"os_keychain", "isolated_account_config"}
                                        and (profile or account) == account),
            "The explicit credential must match the archive owner")
    require(allowed_roots and files, "Explicit files and allowed roots are required")
    rows = []
    for source in files:
        path = safe_path(source, allowed_roots)
        audit_payload(path)
        rows.append(row_for(path))
    require(len({r["local_path"].casefold() for r in rows}) == len(rows), "Duplicate local selection")
    require(len({r["remote_name"] for r in rows}) == len(rows), "Deduplicate identical selected payloads before archive planning")
    if index:
        require(rows == legacy["files"], "Legacy local bytes or identities changed")
        remote_index = dict(local_path=str(Path(index).resolve()), remote_name="archive_index.json",
                            sha256=sha(index), bytes=Path(index).stat().st_size)
    else:
        public = dict(schema="private_neural_export_index_v1", dataset=dataset, version=1,
                      files=[{k: r[k] for k in ("original_name", "remote_name", "sha256", "bytes")} for r in rows])
        public_path = output.with_name(output.stem + ".remote-index.json")
        fresh_output(public_path, public)
        remote_index = dict(local_path=str(public_path), remote_name="archive_index.json",
                            sha256=sha(public_path), bytes=public_path.stat().st_size)
    value = dict(schema=SCHEMA, created_at=now(), dataset=dataset, version=1, is_private=True,
                 account=account, profile=profile or account, files=rows, remote_index=remote_index,
                 allowed_roots=[str(Path(p).resolve()) for p in allowed_roots],
                 dependency_roots=[str(Path(p).resolve()) for p in dependency_roots],
                 total_payload_bytes=sum(r["bytes"] for r in rows), source_copy_created=False,
                 notebook_submissions=0, signed_urls_recorded=False)
    if credential_store is not None:
        value["credential_store"] = credential_store
    fresh_output(output, value)
    return value


def validate_plan(path, *, local=True):
    value = read(path)
    require(value.get("schema") == SCHEMA and value.get("is_private") is True and value.get("version") == 1
            and value["dataset"].split("/")[0] == value["account"], "Private exact-v1 archive plan required")
    rows = [value["remote_index"], *value["files"]]
    require(len({r["remote_name"] for r in rows}) == len(rows), "Duplicate remote names")
    for row in rows:
        require(re.fullmatch(r"archive_index\.json|payload-[0-9a-f]{64}\.bin", row["remote_name"]) is not None
                and re.fullmatch(r"[0-9a-f]{64}", row["sha256"]) is not None
                and type(row["bytes"]) is int and row["bytes"] >= 0, "Unsafe archive inventory")
        if local:
            roots = value["allowed_roots"] if row in value["files"] else [Path(row["local_path"]).parent]
            source = safe_path(row["local_path"], roots)
            require(source.stat().st_size == row["bytes"] and sha(source) == row["sha256"], "Local payload changed")
    return value, rows


def sdk_types():
    from kagglesdk.datasets.types.dataset_api_service import (
        ApiGetDatasetRequest, ApiListDatasetFilesRequest, ApiDownloadDatasetRequest,
        ApiListDatasetsRequest, ApiCreateDatasetRequest, ApiDatasetNewFile)
    return locals()


def request(types, name, **fields):
    value = types[name]()
    for key, item in fields.items():
        setattr(value, key, item)
    return value


def remote_inventory(api, value, rows, types):
    owner, slug = value["dataset"].split("/")
    info = api.get_dataset(request(types, "ApiGetDatasetRequest", owner_slug=owner, dataset_slug=slug))
    require(info.ref == value["dataset"] and info.is_private is True and info.current_version_number == 1,
            "Remote dataset privacy, exact version or identity changed")
    query = request(types, "ApiListDatasetFilesRequest", owner_slug=owner, dataset_slug=slug,
                    dataset_version_number=1, page_size=100)
    actual, tokens, pages = {}, set(), 0
    while True:
        response = api.list_dataset_files(query)
        pages += 1
        for row in response.dataset_files:
            require(row.name not in actual, "Duplicate remote file inventory")
            actual[row.name] = row.total_bytes
        token = getattr(response, "next_page_token", None)
        if not token:
            break
        require(token not in tokens, "Repeated remote inventory page token")
        tokens.add(token)
        query.page_token = token
    require(actual == {r["remote_name"]: r["bytes"] for r in rows}, "Exact remote all-files inventory differs")
    return dict(dataset=value["dataset"], version=1, is_private=True, pages=pages, files=len(actual))


def stream_hash(response, row, sink=None):
    require(response.status_code == 200, "Remote readback HTTP error")
    digest, size = hashlib.sha256(), 0
    for block in response.iter_content(1024 * 1024):
        size += len(block)
        require(size <= row["bytes"], "Remote readback exceeds expected size")
        digest.update(block)
        if sink:
            sink.write(block)
    require(size == row["bytes"] and digest.hexdigest() == row["sha256"], "Remote byte count or SHA256 mismatch")
    return dict(remote_name=row["remote_name"], bytes=size, sha256=digest.hexdigest())


def download(api, value, row, types, get, sink=None):
    owner, slug = value["dataset"].split("/")
    redirect = api.download_dataset(request(types, "ApiDownloadDatasetRequest", owner_slug=owner, dataset_slug=slug,
                                           dataset_version_number=1, file_name=row["remote_name"], raw=True))
    require(urlsplit(redirect.url).scheme == "https", "HTTPS download required")
    with get(redirect.url, stream=True, timeout=(30, 180)) as response:
        return stream_hash(response, row, sink)


def verify(plan_path, output):
    import requests
    value, rows = validate_plan(plan_path, local=False)
    require(not Path(output).exists(), "Preserve prior verification receipts")
    started = now()
    with account_client(value) as client:
        api = client.datasets.dataset_api_client
        metadata = remote_inventory(api, value, rows, sdk_types())
        verified = []
        for row in rows:
            verified.append(download(api, value, row, sdk_types(), requests.get))
            print(json.dumps(dict(status="remote_SHA256_verified", files=len(verified), total=len(rows))), flush=True)
        # A second metadata read prevents a version/privacy change during transfer.
        require(remote_inventory(api, value, rows, sdk_types()) == metadata, "Remote identity changed during verification")
    result = dict(schema=VERIFIED, plan=bind(plan_path), started_at=started, verified_at=now(),
                  remote=metadata, verified_files=verified, all_files_verified=True,
                  signed_urls_recorded=False, notebook_submissions=0, local_files_removed=False)
    fresh_output(output, result)
    return result


UPLOAD_CHUNK_BYTES = 8 * 1024 * 1024
UPLOAD_TIMEOUT = (30, 90)
UPLOAD_STALL_LIMIT = 3
UPLOAD_TRANSIENT = {408, 429, 500, 502, 503, 504}


def _put_blob_range(put, url, payload, content_range):
    headers = {"Content-Type": "application/octet-stream", "Content-Length": str(len(payload))}
    if content_range is not None:
        headers["Content-Range"] = content_range
    response = put(url, data=payload, headers=headers, timeout=UPLOAD_TIMEOUT, allow_redirects=False)
    return response.status_code, response.headers.get("Range")


def _probe_blob_range(put, url, size):
    from requests.exceptions import ConnectionError, RequestException, Timeout

    # Query the same in-memory session after uncertainty. No new blob is started.
    for _ in range(UPLOAD_STALL_LIMIT):
        try:
            status, response_range = _put_blob_range(put, url, b"", f"bytes */{size}")
        except (ConnectionError, Timeout):
            continue
        except RequestException:
            raise RuntimeError("Blob offset probe was rejected") from None
        if status not in UPLOAD_TRANSIENT:
            return status, response_range
    raise RuntimeError("Blob offset could not be reconciled in this upload session") from None


def _acknowledged_offset(response_range):
    if response_range is None:
        return 0
    bound = re.fullmatch(r"bytes=0-([0-9]{1,19})", response_range)
    if not bound:
        raise RuntimeError("Blob returned an invalid acknowledged byte range")
    return int(bound.group(1)) + 1


def transfer_resumable_blob(url, path, size, *, put, on_progress=None):
    """Upload exact source bytes in bounded ranges, without a resumable secret on disk."""
    from requests.exceptions import ConnectionError, RequestException, Timeout

    target = urlsplit(url)
    require(target.scheme == "https" and target.hostname and not target.username
            and not target.password and not target.fragment, "HTTPS upload required")
    require(type(size) is int and size >= 0, "Invalid local blob byte count")
    offset, stalled = 0, 0
    with Path(path).open("rb") as stream:
        require(os.fstat(stream.fileno()).st_size == size, "Local blob size changed")
        while True:
            end = min(size, offset + UPLOAD_CHUNK_BYTES)
            if offset == size and size:
                status, response_range = _probe_blob_range(put, url, size)
            else:
                stream.seek(offset)
                payload = stream.read(end - offset)
                require(len(payload) == end - offset, "Local blob ended before planned length")
                content_range = f"bytes {offset}-{end - 1}/{size}" if size else None
                try:
                    status, response_range = _put_blob_range(put, url, payload, content_range)
                except (ConnectionError, Timeout):
                    status, response_range = _probe_blob_range(put, url, size)
                except RequestException:
                    raise RuntimeError("Blob transfer request was rejected") from None
                else:
                    if status in UPLOAD_TRANSIENT:
                        status, response_range = _probe_blob_range(put, url, size)
                finally:
                    del payload
            if status in (200, 201):
                if end != size:
                    raise RuntimeError("Blob reported completion before its final byte was sent")
                if on_progress is not None:
                    on_progress(size)
                return size
            if status != 308:
                raise RuntimeError(f"Private blob upload failed with HTTP {status}")
            acknowledged = _acknowledged_offset(response_range)
            if not offset <= acknowledged <= end:
                raise RuntimeError("Blob acknowledged bytes outside the transmitted range")
            if acknowledged == offset:
                stalled += 1
                if stalled >= UPLOAD_STALL_LIMIT:
                    raise RuntimeError("Blob did not acknowledge progress")
            else:
                offset, stalled = acknowledged, 0
                if on_progress is not None:
                    on_progress(offset)


def upload(plan_path, journal):
    import requests
    from kagglesdk.blobs.types.blob_api_service import ApiStartBlobUploadRequest, ApiBlobType
    from kagglesdk.datasets.types.dataset_enums import DatasetSelectionGroup
    value, rows = validate_plan(plan_path)
    journal = Path(journal).resolve()
    with state_lock(journal):
        prior = read(journal) if journal.exists() else {}
        require(not prior or prior["plan"] == bind(plan_path), "Transfer journal belongs to another plan")
        record = dict(prior, plan=bind(plan_path), dataset=value["dataset"], is_private=True,
                      signed_urls_recorded=False, notebook_submissions=0)

        def stamp(status, **fields):
            record.update(status=status, updated_at=now(), **fields)
            write_json(journal, record)

        types = sdk_types()
        owner, slug = value["dataset"].split("/")
        with account_client(value) as client:
            api = client.datasets.dataset_api_client
            try:
                remote_inventory(api, value, rows, types)
                stamp("existing_private_v1_inventory_matches_needs_fresh_verify")
                return record
            except Exception as exc:
                if http_code(exc) not in (403, 404):
                    raise
            query = request(types, "ApiListDatasetsRequest", group=DatasetSelectionGroup.DATASET_SELECTION_GROUP_MY, page_size=100)
            tokens = set()
            while True:
                response = api.list_datasets(query)
                require(not any(d.ref == value["dataset"] for d in response.datasets), "Owned archive exists but cannot be read")
                token = response.next_page_token
                if not token:
                    break
                require(token not in tokens, "Repeated owner-list page token")
                tokens.add(token)
                query.page_token = token
            require(not prior.get("creation_requested"), "Ambiguous create must be reconciled before another upload")
            new_files = []
            for row in rows:
                require(sha(row["local_path"]) == row["sha256"], "Source changed before upload")
                req = ApiStartBlobUploadRequest()
                req.type, req.name, req.content_type = ApiBlobType.DATASET, row["remote_name"], "application/octet-stream"
                req.content_length, req.last_modified_epoch_seconds = row["bytes"], int(Path(row["local_path"]).stat().st_mtime)
                stamp("requesting_resumable_blob", current_file=row["remote_name"], acknowledged_bytes=0)
                # Direct data transfer can outlive the earlier Kaggle API
                # connection. Open a fresh authenticated client for each blob.
                with account_client(value) as publishing:
                    blob = publishing.blobs.blob_api_client.start_blob_upload(req)
                stamp("uploading_resumable_file", current_file=row["remote_name"], acknowledged_bytes=0)
                try:
                    transfer_resumable_blob(blob.create_url, row["local_path"], row["bytes"],
                        put=requests.put, on_progress=lambda offset: stamp(
                            "uploading_resumable_file", acknowledged_bytes=offset))
                except Exception as exc:
                    stamp("blob_transfer_stopped_before_create", error_type=type(exc).__name__,
                          http_status=http_code(exc))
                    raise
                require(sha(row["local_path"]) == row["sha256"], "Source changed during upload")
                item = types["ApiDatasetNewFile"]()
                item.token = blob.token
                new_files.append(item)
            create = request(types, "ApiCreateDatasetRequest", owner_slug=owner, slug=slug,
                             title="Private neural archive " + Path(plan_path).stem[-35:], license_name="other", is_private=True,
                             files=new_files, description="Immutable neural exports. Index SHA256 " + value["remote_index"]["sha256"])
            stamp("creating_private_dataset_once", creation_requested=True)
            with account_client(value) as publishing:
                result = publishing.datasets.dataset_api_client.create_dataset(create)
            require(not result.error, "Dataset creation reported an error")
            stamp("creation_returned_needs_fresh_verify")
    return record


def dependency_check(value):
    require(value["dependency_roots"], "Explicit active dependency roots are required for reclamation")
    needles = [r["original_name"].casefold().encode() for r in value["files"]]
    inspected, matches = [], []
    for root in map(Path, value["dependency_roots"]):
        require(root.exists(), "Active dependency root is missing")
        paths = [root] if root.is_file() else root.rglob("*")
        for path in paths:
            if not path.is_file() or path.suffix.lower() not in TEXT:
                continue
            require(not path.is_symlink(), "Symlink active dependency is ambiguous")
            carry, hit = b"", False
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    combined = (carry + block).lower()
                    hit = hit or any(needle in combined for needle in needles)
                    carry = combined[-512:]
            inspected.append(bind(path))
            if hit:
                matches.append(str(path.resolve()))
    require(inspected, "No active dependency metadata was inspected")
    require(not matches, "Selected export is referenced by active dependency metadata")
    return inspected


def reclamation_review(plan_path, verification_path, output, *, clock=None, dependency_roots=(), approved_work_exports=()):
    value, rows = validate_plan(plan_path)
    receipt = read(verification_path)
    current = clock or datetime.now(timezone.utc)
    age = (current - datetime.fromisoformat(receipt["verified_at"])).total_seconds()
    require(receipt.get("schema") == VERIFIED and receipt.get("plan") == bind(plan_path)
            and receipt.get("all_files_verified") is True and 0 <= age <= 600
            and receipt.get("remote", {}).get("is_private") is True
            and receipt["remote"]["dataset"] == value["dataset"] and receipt["remote"]["version"] == 1,
            "Fresh complete exact private-v1 streaming verification required")
    expected = [{k: r[k] for k in ("remote_name", "bytes", "sha256")} for r in rows]
    require(receipt["verified_files"] == expected, "Remote verification does not cover every planned byte")
    downloads = (Path.home() / "Downloads").resolve()
    approved = {Path(p).resolve() for p in approved_work_exports}
    require(all(p.is_relative_to((ROOT.parent / "work").resolve())
                and p != (ROOT.parent / "work").resolve() and p.suffix.lower() == ".zip" for p in approved),
            "Explicit work export approval must name a contained ZIP file")
    selected = {Path(r["local_path"]).resolve() for r in value["files"]}
    require(approved.issubset(selected), "Approved work export is not in this exact plan")
    require(all(p.parent == downloads or p in approved for p in selected),
            "Reclamation needs a direct Downloads file or an explicitly approved work export")
    # Active preparation may progress while a long streamed readback runs.
    # Additional current roots are recorded in this review without rewriting
    # the immutable remote-bound plan or an earlier verification receipt.
    value = dict(value, dependency_roots=list(dict.fromkeys(value["dependency_roots"]
                         + [str(Path(p).resolve()) for p in dependency_roots])))
    dependencies = dependency_check(value)
    result = dict(schema="fresh_private_archive_scoped_reclamation_review_v1", reviewed_at=now(),
                  plan=bind(plan_path), streaming_verification=bind(verification_path), dependency_metadata=dependencies,
                  active_dependency_matches=0, exact_targets=value["files"], allowed_root=str(downloads),
                  approved_work_exports=[str(p) for p in sorted(approved)],
                  target_bytes=sum(r["bytes"] for r in value["files"]), recursive_removal_allowed=False,
                  local_files_removed=False, restoration_plan=bind(plan_path))
    fresh_output(output, result)
    return result


def restore(plan_path, output_root, output):
    import requests
    value, rows = validate_plan(plan_path, local=False)
    destination = Path(output_root).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    require(not any(p.is_symlink() for p in (destination, *destination.parents)), "Symlink restore destination is forbidden")
    require(all(not (destination / r["original_name"]).exists() for r in value["files"]), "Restore never overwrites existing files")
    restored = []
    with account_client(value) as client:
        api = client.datasets.dataset_api_client
        metadata = remote_inventory(api, value, rows, sdk_types())
        for row in value["files"]:
            target = destination / row["original_name"]
            require(target.resolve().parent == destination, "Restore target escapes destination")
            temporary = destination / (".restore-" + uuid.uuid4().hex + ".partial")
            try:
                with temporary.open("xb") as sink:
                    proof = download(api, value, row, sdk_types(), requests.get, sink)
                require(not target.exists(), "Restore target appeared during download")
                # Hard link publishes without overwriting a concurrently created target.
                os.link(temporary, target)
                restored.append(dict(proof, local_path=str(target)))
            finally:
                if temporary.exists():
                    temporary.unlink()
    result = dict(schema="private_archive_restoration_v1", restored_at=now(), plan=bind(plan_path),
                  remote=metadata, files=restored, signed_urls_recorded=False)
    fresh_output(output, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--from-index", type=Path)
    p.add_argument("--files", nargs="*", type=Path, default=[])
    p.add_argument("--allowed-root", action="append", type=Path, default=[])
    p.add_argument("--dependency-root", action="append", type=Path, default=[])
    p.add_argument("--account"); p.add_argument("--profile"); p.add_argument("--dataset")
    p.add_argument("--credential-store", choices=("os_keychain", "isolated_account_config"))
    p.add_argument("--output", type=Path, required=True)
    for action in ("upload", "verify", "restore", "reclaim-review"):
        p = sub.add_parser(action)
        p.add_argument("--plan", type=Path, required=True)
        p.add_argument("--output", type=Path, required=True)
        if action == "restore": p.add_argument("--output-root", type=Path, required=True)
        if action == "reclaim-review":
            p.add_argument("--verification", type=Path, required=True)
            p.add_argument("--dependency-root", action="append", type=Path, default=[])
            p.add_argument("--approved-work-export", action="append", type=Path, default=[])
    args = parser.parse_args()
    try:
        if args.action == "plan":
            result = plan(args.output, index=args.from_index, files=args.files, allowed_roots=args.allowed_root,
                          dependency_roots=args.dependency_root, account=args.account, profile=args.profile,
                          dataset=args.dataset, credential_store=args.credential_store)
        elif args.action == "upload": result = upload(args.plan, args.output)
        elif args.action == "verify": result = verify(args.plan, args.output)
        elif args.action == "restore": result = restore(args.plan, args.output_root, args.output)
        else: result = reclamation_review(args.plan, args.verification, args.output, dependency_roots=args.dependency_root,
                                         approved_work_exports=args.approved_work_export)
        print(json.dumps(dict(status=args.action + "_complete", receipt=str(args.output.resolve()),
                              payload_bytes=result.get("total_payload_bytes", result.get("target_bytes")),
                              signed_urls_recorded=False)), flush=True)
    except Exception as exc:
        # SDK/request exception strings can contain signed URL or auth details.
        print(json.dumps(dict(status="needs_archive_review", error_type=type(exc).__name__,
                              http_status=http_code(exc), signed_urls_recorded=False)), file=sys.stderr)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
