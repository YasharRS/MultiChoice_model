"""Own-account private code capsules, with no human records or access grants.

Checks for an existing exact version before creating anything. Unknown creation
outcomes are recorded and must be queried before a later invocation; no second
version, publication or notebook submission is performed here.
"""
from __future__ import annotations
import argparse,json,sys,time,zipfile
from pathlib import Path
from urllib.parse import urlsplit
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha
from tools.kaggle_parallel_vision import account_client,error_info,http_code


def validate(job):
    spec=job['bundle_input'];path=Path(job['bundle_path'])
    if spec['is_private'] is not True or spec['version']!=1 or spec['ref'].split('/')[0]!=job['account'] or sha(path)!=spec['sha256'] or spec['sha256']!=job['bundle_sha256']:raise ValueError('Private source identity differs')
    with zipfile.ZipFile(path) as archive:
        source=json.loads(archive.read('source_manifest.json'))
        if source['contains_human_data'] or source['human_outcomes_included'] or source['contains_vision_weights']:raise ValueError('Code capsule contains forbidden data')
        import hashlib
        if set(archive.namelist())!=set(source['files'])|{'source_manifest.json'}:raise ValueError('Uninventoried source files')
        if any(hashlib.sha256(archive.read(n)).hexdigest()!=d for n,d in source['files'].items()):raise ValueError('Source file changed')
    return path,spec


def upload(job,journal):
    import requests
    from kagglesdk.blobs.types.blob_api_service import ApiStartBlobUploadRequest,ApiBlobType
    from kagglesdk.datasets.types.dataset_api_service import ApiGetDatasetRequest,ApiCreateDatasetRequest,ApiDatasetNewFile,ApiListDatasetFilesRequest,ApiListDatasetsRequest
    from kagglesdk.datasets.types.dataset_enums import DatasetSelectionGroup
    path,spec=validate(job);owner,slug=spec['ref'].split('/');journal=Path(journal)
    previous=read(journal) if journal.exists() else {}
    record=dict(ref=spec['ref'],bundle_sha256=spec['sha256'],is_private=True,status='checking_existing',notebook_submitted=False)
    def stamp(status,**values):
        record.update(status=status,**values);write(journal,record);print(json.dumps({k:record[k] for k in ('ref','status')}),flush=True)
    with account_client(job) as client:
        api=client.datasets.dataset_api_client;query=ApiGetDatasetRequest();query.owner_slug=owner;query.dataset_slug=slug
        try:info=api.get_dataset(query)
        except Exception as exc:
            if http_code(exc) not in (403,404):raise
            # Kaggle may conceal an absent ref with 403. Enumerate the
            # authenticated owner's complete list before treating it as absent.
            listing=ApiListDatasetsRequest();listing.group=DatasetSelectionGroup.DATASET_SELECTION_GROUP_MY;listing.page_size=100;seen=set()
            while True:
                response=api.list_datasets(listing)
                if any(d.ref==spec['ref'] for d in response.datasets):raise ValueError('An owned capsule exists but cannot be read; do not recreate')
                token=response.next_page_token
                if not token:break
                if token in seen:raise ValueError('Incomplete repeated own-dataset pagination')
                seen.add(token);listing.page_token=token
            if previous.get('creation_requested'):raise ValueError('Prior create outcome is unknown; no automatic duplicate creation')
            info=None
        if info is None:
            stamp('uploading_private_source_bytes')
            request=ApiStartBlobUploadRequest();request.type=ApiBlobType.DATASET;request.name=spec['file_name'];request.content_type='application/octet-stream'
            request.content_length=path.stat().st_size;request.last_modified_epoch_seconds=int(path.stat().st_mtime)
            blob=client.blobs.blob_api_client.start_blob_upload(request)
            if urlsplit(blob.create_url).scheme!='https':raise ValueError('Upload endpoint must use HTTPS')
            response=requests.put(blob.create_url,data=path.read_bytes(),headers={'Content-Type':'application/octet-stream'},timeout=(20,120))
            if response.status_code not in (200,201):raise RuntimeError('Private blob upload failed with HTTP '+str(response.status_code))
            new=ApiDatasetNewFile();new.token=blob.token
            create=ApiCreateDatasetRequest();create.owner_slug=owner;create.slug=slug;create.title='Private full Wang code '+spec['sha256'][:12]
            create.license_name='other';create.is_private=True;create.files=[new]
            create.description='Immutable private Wang source capsule. No human records and no SNN weights. SHA256 '+spec['sha256']
            stamp('creating_once_unknown_outcome_requires_query',creation_requested=True)
            result=api.create_dataset(create)
            if result.error:raise ValueError('Private dataset creation rejected: '+result.error)
            # The create response may use a provisional ref. Verify the exact
            # requested owner/ref, version and privacy through get_dataset.
        deadline=time.monotonic()+120
        while True:
            try:
                info=api.get_dataset(query)
                if info.ref!=spec['ref'] or info.is_private is not True or info.current_version_number!=1 or spec['sha256'] not in info.description:raise ValueError('Existing private capsule identity/version differs')
                listing=ApiListDatasetFilesRequest();listing.owner_slug=owner;listing.dataset_slug=slug;listing.dataset_version_number=1;listing.page_size=20
                files=api.list_dataset_files(listing)
                if len(files.dataset_files)!=1 or files.dataset_files[0].name!=spec['file_name'] or files.dataset_files[0].total_bytes!=path.stat().st_size:raise ValueError('Private capsule published file differs')
                break
            except Exception as exc:
                if isinstance(exc,ValueError) or time.monotonic()>deadline:raise
                stamp('waiting_for_private_dataset_publication');time.sleep(5)
        stamp('ready_private_v1',version=1,bytes=path.stat().st_size)
    return record


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--jobs',type=Path,required=True);p.add_argument('--state-root',type=Path,required=True);a=p.parse_args()
    for job in read(a.jobs)['jobs']:
        target=a.state_root/(job['job']+'.json')
        try:upload(job,target)
        except Exception as exc:
            value=read(target) if target.exists() else {};value.update(status='needs_review',error=error_info(exc));write(target,value);print(json.dumps(value));raise SystemExit(2)
