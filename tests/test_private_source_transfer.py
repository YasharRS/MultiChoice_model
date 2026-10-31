from types import SimpleNamespace,ModuleType
from contextlib import contextmanager
import json
import sys
import pytest
from tools.upload_private_wang_bundles import transfer_source
from tools import upload_private_wang_bundles as source_upload


def test_source_transfer_streams_the_file_with_exact_length_without_forwarding_account_auth(tmp_path,monkeypatch):
    path=tmp_path/'source.bin';path.write_bytes(b'exact source bytes');seen=[]
    def put(url,*,data,headers,timeout):
        assert not isinstance(data,(bytes,str)) and not data.closed
        seen.append(dict(url=url,payload=data.read(),headers=headers,timeout=timeout))
        return SimpleNamespace(status_code=200)
    monkeypatch.setitem(sys.modules,'requests',SimpleNamespace(put=put))
    transfer_source('https://signed-upload.invalid/object',path)
    assert len(seen)==1 and seen[0]['payload']==path.read_bytes()
    assert seen[0]['headers']=={'Content-Type':'application/octet-stream','Content-Length':str(path.stat().st_size)}


def test_transfer_rejection_has_no_automatic_retry_and_does_not_expose_the_signed_url(tmp_path,monkeypatch):
    path=tmp_path/'source.bin';path.write_bytes(b'x');seen=[]
    def put(*args,**kwargs):seen.append(1);return SimpleNamespace(status_code=403)
    monkeypatch.setitem(sys.modules,'requests',SimpleNamespace(put=put))
    with pytest.raises(RuntimeError,match='HTTP 403') as exc:transfer_source('https://signed.invalid/secret',path)
    assert len(seen)==1 and 'secret' not in str(exc.value)


def source_fixture(tmp_path,monkeypatch):
    files={
        'kagglesdk.blobs.types.blob_api_service':dict(ApiStartBlobUploadRequest=SimpleNamespace,ApiBlobType=SimpleNamespace(DATASET='dataset')),
        'kagglesdk.datasets.types.dataset_api_service':{key:SimpleNamespace for key in ('ApiGetDatasetRequest','ApiCreateDatasetRequest','ApiDatasetNewFile','ApiListDatasetFilesRequest','ApiListDatasetsRequest')},
        'kagglesdk.datasets.types.dataset_enums':dict(DatasetSelectionGroup=SimpleNamespace(DATASET_SELECTION_GROUP_MY='owned'))}
    for name,values in files.items():
        pieces=name.split('.')
        for i in range(1,len(pieces)+1):
            key='.'.join(pieces[:i]);module=ModuleType(key);module.__path__=[]
            if key not in sys.modules:monkeypatch.setitem(sys.modules,key,module)
        leaf=ModuleType(name);leaf.__dict__.update(values);monkeypatch.setitem(sys.modules,name,leaf)
    path=tmp_path/'bundle.bin';path.write_bytes(b'source');journal=tmp_path/'upload.json'
    spec=dict(ref='owner/source',sha256='abc',file_name='wang_source.bin')
    previous=dict(ref=spec['ref'],bundle_sha256='abc',creation_requested=True,status='needs_review')
    journal.write_text(json.dumps(previous));job=dict(account='owner')
    monkeypatch.setattr(source_upload,'validate',lambda _: (path,spec))
    actions=[];created=[False];contexts=[]
    class Denied(Exception):
        response=SimpleNamespace(status_code=403)
    def get(_):
        if not created[0]:raise Denied('absent')
        return SimpleNamespace(ref=spec['ref'],is_private=True,current_version_number=1,description='abc')
    outer=SimpleNamespace(get_dataset=get,list_datasets=lambda _:SimpleNamespace(datasets=[],next_page_token=None),
        list_dataset_files=lambda _:SimpleNamespace(dataset_files=[SimpleNamespace(name=spec['file_name'],total_bytes=6)]))
    def create(request):
        actions.append('create');created[0]=True
        assert request.is_private and request.slug=='source'
        return SimpleNamespace(error=None)
    @contextmanager
    def client(_):
        number=len(contexts);contexts.append(number)
        api=outer if number==0 else SimpleNamespace(create_dataset=create)
        yield SimpleNamespace(datasets=SimpleNamespace(dataset_api_client=api),blobs=SimpleNamespace(blob_api_client=SimpleNamespace(
            start_blob_upload=lambda _:SimpleNamespace(create_url='https://signed.invalid/object',token='test-only'))))
    monkeypatch.setattr(source_upload,'account_client',client)
    monkeypatch.setattr(source_upload,'transfer_source',lambda *args:actions.append('transfer'))
    return job,journal,actions,contexts,previous


def test_unknown_creation_is_not_automatically_retried_after_an_absent_listing(tmp_path,monkeypatch):
    job,journal,actions,contexts,_=source_fixture(tmp_path,monkeypatch)
    with pytest.raises(ValueError,match='no automatic duplicate'):source_upload.upload(job,journal)
    assert not actions and contexts==[0]


def test_explicit_absence_reconciliation_preserves_unknown_response_and_uses_fresh_publication_client(tmp_path,monkeypatch):
    job,journal,actions,contexts,previous=source_fixture(tmp_path,monkeypatch)
    record=source_upload.upload(job,journal,reconcile_absent_creation=True)
    assert actions==['transfer','create'] and contexts==[0,1]
    assert record['reconciled_absent_creation'] and record['complete_authenticated_owner_list_confirmed_absence']
    assert record['status']=='ready_private_v1' and record['is_private'] and not record['notebook_submitted']
    assert json.loads(journal.with_suffix('.unknown_creation.json').read_text())==previous
