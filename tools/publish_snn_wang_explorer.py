"""Upload one private visualization capsule and prepare one CPU-only notebook.

Uses isolated account auth and durable single-creation/submission records. Does
not train models, publish data, change shared credentials, or grant access.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import time
from urllib.parse import urlsplit

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.kaggle_parallel_vision import account_client, http_code, write_json, error_info
from tools.export_best_fit_neural_figures import sha
from tools.upload_private_wang_bundles import transfer_source


def publish(folder):
    from kagglesdk.blobs.types.blob_api_service import ApiStartBlobUploadRequest,ApiBlobType
    from kagglesdk.datasets.types.dataset_api_service import ApiGetDatasetRequest,ApiCreateDatasetRequest,ApiDatasetNewFile,ApiListDatasetFilesRequest,ApiListDatasetsRequest
    from kagglesdk.datasets.types.dataset_enums import DatasetSelectionGroup
    folder=Path(folder).resolve()
    tested=json.loads((folder/'local_execution.json').read_text())
    assert tested['status']=='all_cells_passed'
    assert tested['notebook_sha256']==sha(folder/'SNN_Wang_Visual_Explorer.ipynb')
    archive=folder/'snn_wang_explorer_data.zip';checksum=sha(archive)
    assert checksum==tested['data_zip_sha256']
    proof=json.loads((folder/'local_provenance.json').read_text())
    assert proof['archive']['sha256']==checksum and proof['raw_human_records_included'] is False
    job=dict(account='yasharrs',profile='yasharrs')
    slug='snn-wang-explorer-'+checksum[:12];ref='yasharrs/'+slug
    journal=folder/'private_dataset_upload.json'
    previous=json.loads(journal.read_text()) if journal.exists() else {}
    record=dict(ref=ref,sha256=checksum,is_private=True,contains_weights=True,contains_raw_human_records=False)
    def save(**kwargs):
        record.update(**kwargs);write_json(journal,record)
        print(json.dumps(dict(ref=ref,status=record.get('status'))),flush=True)
    with account_client(job) as client:
        api=client.datasets.dataset_api_client
        query=ApiGetDatasetRequest();query.owner_slug='yasharrs';query.dataset_slug=slug
        try: info=api.get_dataset(query)
        except Exception as exc:
            if http_code(exc) not in (403,404):raise
            if previous.get('creation_requested'):
                # Creation visibility is asynchronous. Reconcile the exact ref;
                # never create a second dataset after an ambiguous response.
                for attempt in range(60):
                    try:
                        info=api.get_dataset(query)
                        break
                    except Exception as pending:
                        if http_code(pending) not in (403,404):raise
                        if attempt==59:raise RuntimeError('Prior private creation is not yet visible; no duplicate attempted') from None
                        time.sleep(2)
            else:
                info=None
        if info is None:
            listing=ApiListDatasetsRequest();listing.group=DatasetSelectionGroup.DATASET_SELECTION_GROUP_MY;listing.page_size=100
            seen=set()
            while True:
                response=api.list_datasets(listing)
                if any(d.ref==ref for d in response.datasets):raise ValueError('Existing dataset concealed; do not recreate')
                if not response.next_page_token:break
                assert response.next_page_token not in seen
                seen.add(response.next_page_token);listing.page_token=response.next_page_token
            if previous.get('creation_requested'):raise RuntimeError('Unknown prior creation must be reconciled first')
        if info is None:
            request=ApiStartBlobUploadRequest();request.type=ApiBlobType.DATASET
            request.name=archive.name;request.content_type='application/zip'
            request.content_length=archive.stat().st_size;request.last_modified_epoch_seconds=int(archive.stat().st_mtime)
            save(status='uploading_private_visualization_capsule')
            blob=client.blobs.blob_api_client.start_blob_upload(request)
            assert urlsplit(blob.create_url).scheme=='https'
            transfer_source(blob.create_url,archive)
            new=ApiDatasetNewFile();new.token=blob.token
            create=ApiCreateDatasetRequest();create.owner_slug='yasharrs';create.slug=slug
            create.title='Private SNN Wang visual explorer data'
            create.license_name='other';create.is_private=True;create.files=[new]
            create.description='Private read-only model visualization: exact frozen Conv weights, first-event summaries, learned connector, original example stimuli and saved native Wang population rates. No raw human data. Capsule SHA256 '+checksum
            save(status='creating_once',creation_requested=True)
            with account_client(job) as fresh:
                created=fresh.datasets.dataset_api_client.create_dataset(create)
            if created.error:raise RuntimeError('Dataset creation rejected')
        for attempt in range(25):
            try:info=api.get_dataset(query)
            except Exception as pending:
                if http_code(pending) not in (403,404) or attempt==24:raise
                time.sleep(2)
                continue
            assert info.ref==ref and info.is_private and info.current_version_number==1
            assert checksum in info.description
            listing=ApiListDatasetFilesRequest();listing.owner_slug='yasharrs';listing.dataset_slug=slug
            listing.dataset_version_number=1;listing.page_size=100
            published=api.list_dataset_files(listing);files=published.dataset_files
            # Both supported mounts are verified; Kaggle normally expands ZIPs.
            archived=(len(files)==1 and files[0].name==archive.name and files[0].total_bytes==archive.stat().st_size)
            expected={'explorer_data/'+p.relative_to(folder/'explorer_data').as_posix():p.stat().st_size
                      for p in (folder/'explorer_data').rglob('*') if p.is_file()}
            expanded=({f.name:f.total_bytes for f in files}==expected and not published.next_page_token)
            if archived or expanded:break
            if attempt==24:raise RuntimeError('Private dataset file publication differs')
            time.sleep(2)
        save(status='ready_private_v1',version=1,bytes=archive.stat().st_size,
             published_files=len(files),format='expanded' if expanded else 'zip')
    # New Kaggle notebooks canonicalize their slug from the title.
    kernel='yasharrs/snn-to-wang-weights-pca-and-neural-decisions'
    metadata=dict(id=kernel,title='SNN to Wang: Weights, PCA and Neural Decisions',
        code_file='SNN_Wang_Visual_Explorer.ipynb',language='python',kernel_type='notebook',
        is_private=True,enable_gpu=False,enable_internet=False,dataset_sources=[ref+'/1'],kernel_sources=[],competition_sources=[])
    write_json(folder/'kernel-metadata.json',metadata)
    entry=dict(job='snn-wang-explorer',account='yasharrs',profile='yasharrs',kernel_slug=kernel,
        directory=str(folder),notebook_sha256=sha(folder/metadata['code_file']),
        expected_input_versions={slug:dict(owner='yasharrs',version=1)})
    write_json(folder/'jobs_manifest.json',dict(schema='parallel_vision_jobs_v1',run_id='snn-wang-explorer-20261106',jobs=[entry]))
    print(json.dumps(dict(status='ready_for_CPU_submission',jobs=str(folder/'jobs_manifest.json'))),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--folder',type=Path,required=True)
    try:publish(p.parse_args().folder)
    except Exception as exc:
        print(json.dumps(dict(status='needs_review',error=error_info(exc))),flush=True)
        raise SystemExit(1)
