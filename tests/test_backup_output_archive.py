import hashlib,io,json,zipfile
from types import SimpleNamespace
import pytest
from tools.backup_vision_outputs_zip import archive


class Response:
    def __init__(self,data):self.data=data;self.closed=False
    def raise_for_status(self):pass
    def iter_content(self,chunk_size):yield self.data
    def close(self):self.closed=True


def fixture():
    memory=io.BytesIO()
    with zipfile.ZipFile(memory,'w') as z:z.writestr('nested/model.net',b'model weights')
    response=Response(memory.getvalue());calls=[]
    def download(q):calls.append(q);return response
    client=SimpleNamespace(kernels=SimpleNamespace(kernels_api_client=SimpleNamespace(download_kernel_output=download)))
    return client,response,calls


def test_exact_archive_download_cache_and_identity_are_bound(tmp_path):
    client,response,calls=fixture();job=dict(kernel_slug='owner/run')
    factory=lambda job,version:(job['kernel_slug'],version)
    path,receipt=archive(client,job,1,tmp_path,request_factory=factory,reserve=0,max_bytes=1024**2)
    assert calls==[('owner/run',1)] and response.closed
    assert receipt['sha256']==hashlib.sha256(response.data).hexdigest()
    assert 'https://' not in json.dumps(receipt)
    assert archive(client,job,1,tmp_path,request_factory=factory,reserve=0,max_bytes=1024**2)==(path,receipt)
    assert len(calls)==1
    with pytest.raises(ValueError,match='identity or bytes'):archive(client,job,2,tmp_path,request_factory=factory,reserve=0)


def test_corrupt_or_oversized_response_kept_without_success_receipt(tmp_path):
    client,response,calls=fixture()
    with pytest.raises(OSError,match='exceeds registered'):
        archive(client,dict(kernel_slug='owner/run'),1,tmp_path,request_factory=lambda *a:None,reserve=0,max_bytes=1)
    assert response.closed and (tmp_path/'outputs.zip.part').exists()
    assert not (tmp_path/'archive.json').exists()
    with pytest.raises(FileExistsError,match='retained'):
        archive(client,dict(kernel_slug='owner/run'),1,tmp_path,request_factory=lambda *a:None,reserve=0)
    assert len(calls)==1
