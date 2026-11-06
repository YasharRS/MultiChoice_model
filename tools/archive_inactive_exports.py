"""Preserve explicitly selected inactive exports in a private Kaggle dataset.

Uploads existing bytes without a second local payload copy. Verification streams
every published payload back into SHA256 without consuming download disk space.
This tool does not delete files, change access grants, or submit notebooks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.kaggle_parallel_vision import account_client, http_code, write_json

EXPORTS = (
    "Vision_Conv_Weights_3_Notebooks_20261028t144921z.zip",
    "vision_conv_weights_20261028t144921z.zip",
    "vision_3class_reference_control_20261029t071400z.zip",
    "vision_4class_reference_control_20261029t064337z.zip",
    "wang_3choice_outputs_20261029t091030z.zip",
    "wang_4choice_outputs_20261029t091030z.zip",
    "wang_dynamics_visuals_20261029t091030z.zip",
    "wang_gpu_3_4_choice_code_20261029t091030z.zip",
    "wang_gpu_3_4_choice_results_20261029t091030z.zip",
)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(folder):
    folder = Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    index = folder / "archive_index.json"
    if index.exists():
        data = json.loads(index.read_text(encoding="utf-8"))
        if [r["original_name"] for r in data["files"]] != list(EXPORTS):
            raise ValueError("Existing archive has another explicit file selection")
        for row in data["files"]:
            if sha(row["local_path"]) != row["sha256"]:
                raise ValueError("Registered local payload changed")
        return data
    downloads = (Path.home() / "Downloads").resolve()
    records = []
    for name in EXPORTS:
        path = (downloads / name).resolve()
        if path.parent != downloads or path.is_symlink() or not path.is_file():
            raise ValueError("Explicit export is unavailable or has an unsafe path")
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            if len(names) != len(set(names)):
                raise ValueError("Duplicate archive members")
            for member in names:
                pure = Path(member)
                lower = member.lower()
                if pure.is_absolute() or ".." in pure.parts:
                    raise ValueError("Unsafe archive member")
                if any(term in lower for term in (
                    "kaggle.json", "access_token", "credential", "human_trials",
                    "human_behavior", "cohort", "participant", "subject_responses",
                )):
                    raise ValueError("Excluded private/raw-human member in export")
                if lower.endswith((".py", ".json", ".ipynb", ".txt")):
                    if re.search(rb"KGAT_[A-Za-z0-9]{24,}", archive.read(member)):
                        raise ValueError("Credential-like text in export")
            if archive.testzip() is not None:
                raise ValueError("Export ZIP CRC failed")
        value = sha(path)
        records.append(dict(original_name=name, local_path=str(path), bytes=path.stat().st_size,
                            sha256=value, remote_name="payload-" + value + ".bin"))
    data = dict(schema="private_inactive_neural_exports_archive_v1",
                created_at=datetime.now(timezone.utc).isoformat(),
                dataset="yasharrs/vision-wang-cold-storage-20261107", version=1,
                is_private=True, raw_human_data_included=False, credentials_included=False,
                files=records, total_payload_bytes=sum(r["bytes"] for r in records),
                restoration="Download the exact version and remote_name, verify SHA256, then restore original_name. Payloads retain their original ZIP bytes.")
    write_json(index, data)
    return data


def run(folder):
    import requests
    from kagglesdk.blobs.types.blob_api_service import ApiStartBlobUploadRequest, ApiBlobType
    from kagglesdk.datasets.types.dataset_api_service import (
        ApiGetDatasetRequest, ApiListDatasetFilesRequest, ApiListDatasetsRequest,
        ApiDatasetNewFile, ApiCreateDatasetRequest, ApiDownloadDatasetRequest,
    )
    from kagglesdk.datasets.types.dataset_enums import DatasetSelectionGroup

    folder = Path(folder).resolve()
    data = prepare(folder)
    index = folder / "archive_index.json"
    index_sha = sha(index)
    journal = folder / "transfer.json"
    state = json.loads(journal.read_text(encoding="utf-8-sig")) if journal.exists() else {}
    if state and state.get("index_sha256") != index_sha:
        raise ValueError("Journal belongs to a different archive")
    state.update(dataset=data["dataset"], index_sha256=index_sha, is_private=True,
                 notebook_submitted=False, local_payloads_removed=False)

    def stamp(status, **values):
        state.update(status=status, updated_at=datetime.now(timezone.utc).isoformat(), **values)
        write_json(journal, state)
        print(json.dumps(dict(status=status, files_verified=len(state.get("verified_files", [])))), flush=True)

    owner, slug = data["dataset"].split("/")
    payloads = [dict(remote_name="archive_index.json", local_path=str(index), sha256=index_sha,
                     bytes=index.stat().st_size), *data["files"]]
    query = ApiGetDatasetRequest(); query.owner_slug=owner; query.dataset_slug=slug
    job = dict(account="yasharrs", profile="yasharrs")
    stamp("checking_exact_private_dataset")
    with account_client(job) as client:
        api = client.datasets.dataset_api_client
        try:
            info = api.get_dataset(query)
        except Exception as exc:
            if http_code(exc) not in (403, 404):
                raise
            listing=ApiListDatasetsRequest(); listing.group=DatasetSelectionGroup.DATASET_SELECTION_GROUP_MY; listing.page_size=100
            seen=set()
            while True:
                response=api.list_datasets(listing)
                if any(d.ref==data["dataset"] for d in response.datasets):
                    raise ValueError("Owned archive exists but cannot be accessed")
                token=response.next_page_token
                if not token:break
                if token in seen:raise ValueError("Repeated dataset page token")
                seen.add(token); listing.page_token=token
            if state.get("creation_requested"):
                raise ValueError("Creation outcome requires exact reconciliation before another create")
            info=None
        if info is None:
            new_files=[]
            for row in payloads:
                path=Path(row["local_path"])
                if sha(path)!=row["sha256"]:raise ValueError("Source changed before upload")
                request=ApiStartBlobUploadRequest();request.type=ApiBlobType.DATASET
                request.name=row["remote_name"];request.content_type="application/octet-stream"
                request.content_length=row["bytes"];request.last_modified_epoch_seconds=int(path.stat().st_mtime)
                stamp("uploading_payload", current_file=row["remote_name"])
                blob=client.blobs.blob_api_client.start_blob_upload(request)
                if urlsplit(blob.create_url).scheme!="https":raise ValueError("HTTPS upload required")
                with path.open("rb") as stream:
                    response=requests.put(blob.create_url,data=stream,headers={"Content-Type":"application/octet-stream","Content-Length":str(row["bytes"])},timeout=(30,600))
                if response.status_code not in (200,201):raise RuntimeError("Blob HTTP "+str(response.status_code))
                new=ApiDatasetNewFile();new.token=blob.token;new_files.append(new)
            create=ApiCreateDatasetRequest();create.owner_slug=owner;create.slug=slug
            create.title="Private Vision Wang archival exports 20261107"
            create.license_name="other";create.is_private=True;create.files=new_files
            create.description="Private inactive neural-model exports; no raw human records or credentials. Archive index SHA256 "+index_sha
            stamp("creating_private_dataset_once",creation_requested=True)
            with account_client(job) as publishing:
                result=publishing.datasets.dataset_api_client.create_dataset(create)
            if result.error:raise ValueError("Dataset creation reported an error")
        deadline=time.monotonic()+240
        while True:
            try:
                info=api.get_dataset(query)
                if info.ref!=data["dataset"] or info.is_private is not True or info.current_version_number!=1 or index_sha not in info.description:
                    raise ValueError("Archive privacy/version/identity differs")
                listing=ApiListDatasetFilesRequest();listing.owner_slug=owner;listing.dataset_slug=slug;listing.dataset_version_number=1;listing.page_size=100
                response=api.list_dataset_files(listing)
                actual={f.name:f.total_bytes for f in response.dataset_files}
                expected={r["remote_name"]:r["bytes"] for r in payloads}
                if actual!=expected:raise RuntimeError("Dataset file inventory not yet exact")
                break
            except ValueError:
                raise
            except Exception:
                if time.monotonic()>deadline:raise
                stamp("waiting_for_exact_publication");time.sleep(5)
        stamp("stream_verifying_remote_bytes",version=1)
        verified=[]
        for row in payloads:
            request=ApiDownloadDatasetRequest();request.owner_slug=owner;request.dataset_slug=slug
            request.dataset_version_number=1;request.file_name=row["remote_name"];request.raw=True
            redirect=api.download_dataset(request)
            if urlsplit(redirect.url).scheme!="https":raise ValueError("HTTPS download required")
            h=hashlib.sha256();size=0
            with requests.get(redirect.url,stream=True,timeout=(30,180)) as response:
                if response.status_code!=200:raise RuntimeError("Readback HTTP "+str(response.status_code))
                for block in response.iter_content(1024*1024):
                    size+=len(block)
                    if size>row["bytes"]:raise ValueError("Readback exceeds expected size")
                    h.update(block)
            if size!=row["bytes"] or h.hexdigest()!=row["sha256"]:
                raise ValueError("Remote SHA256/size differs")
            verified.append(dict(remote_name=row["remote_name"],bytes=size,sha256=h.hexdigest()))
            stamp("remote_file_sha256_verified",verified_files=verified)
        stamp("all_private_payloads_independently_readback_verified",verified_files=verified,
              verified_payload_bytes=data["total_payload_bytes"],metadata_verified=True)
    return state


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    try:
        run(args.output)
    except Exception as exc:
        print(json.dumps(dict(status="needs_review",error_type=type(exc).__name__,http_status=http_code(exc),signed_urls_logged=False)),file=sys.stderr)
        raise SystemExit(1)
