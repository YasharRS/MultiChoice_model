import hashlib
from types import SimpleNamespace
from tools import vision_artifacts as artifacts


class Response:
    def __init__(self,chunks,status=200,headers=None):self.chunks,self.status_code,self.headers=chunks,status,headers or {}
    def __enter__(self):return self
    def __exit__(self,*args):return False
    def raise_for_status(self):pass
    def iter_content(self,_):
        for chunk in self.chunks:
            if isinstance(chunk,Exception):raise chunk
            yield chunk


def target(tmp_path,length):
    path=tmp_path/('p'*(length-len(str(tmp_path))-len('/anchor.json')-1))/'anchor.json'
    assert len(str(path))==length
    artifacts._io_path(path.parent).mkdir(parents=True)
    return path


def test_final_target_fits_but_download_suffix_crosses_windows_limit(tmp_path):
    path=target(tmp_path,255);data=b'preserved exact artifact';item=dict(size_bytes=len(data))
    get=lambda *a,**kw:Response([data],headers={'Content-Length':str(len(data))})
    result=artifacts._download(item,'https://opaque.example/blob',path,dict(ref='owner/exact',version_number=1),http_get=get,reserve_bytes=0,disk_usage=lambda _:SimpleNamespace(free=10**9))
    assert result['backup_status']=='downloaded' and result['local_path']==str(path)
    assert artifacts._io_path(path).read_bytes()==data and result['sha256']==hashlib.sha256(data).hexdigest()
    assert artifacts._verified_local(item,result,path)['backup_status']=='verified'


def test_long_target_partial_and_sidecar_resume_exact_binding(tmp_path):
    path=target(tmp_path,270);binding=dict(ref='owner/exact',version_number=1,name='anchor');item=dict(size_bytes=6)
    first=artifacts._download(item,'https://opaque.example/blob',path,binding,
        http_get=lambda *a,**kw:Response([b'abc',OSError('interrupted')],headers={'Content-Length':'6'}),reserve_bytes=0,disk_usage=lambda _:SimpleNamespace(free=10**9))
    assert first['backup_status']=='partial' and not artifacts._io_path(path).exists()
    def resume(*args,**kw):
        assert kw['headers']=={'Range':'bytes=3-'}
        return Response([b'def'],status=206,headers={'Content-Length':'3','Content-Range':'bytes 3-5/6'})
    final=artifacts._download(item,'https://opaque.example/blob',path,binding,http_get=resume,reserve_bytes=0,disk_usage=lambda _:SimpleNamespace(free=10**9))
    assert final['backup_status']=='downloaded' and final['local_path']==str(path)
    assert artifacts._io_path(path).read_bytes()==b'abcdef'
    assert artifacts._verified_local(item,final,path)['backup_status']=='verified'
