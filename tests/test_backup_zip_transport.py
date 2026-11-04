import hashlib
import json
import zipfile

import pytest

from tools.backup_zip_transport import ZipTransport, CachedListingAPI
from tools.vision_artifacts import _download


def make_zip(path, pairs):
    with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        for name, value in pairs:
            z.writestr(name, value)


def test_existing_downloader_preserves_bytes_and_inventory_receipt(tmp_path):
    archive = tmp_path/'a.zip'
    value = b'opaque model bytes\x00'*100
    make_zip(archive, [('nested/model.net', value)])
    path = tmp_path/'out'/'model.net'
    with ZipTransport(archive, {'nested/model.net':'https://storage.test/object?sig=old'}) as transport:
        result = _download({'size_bytes':None}, 'https://storage.test/object?sig=new', path,
                           {'ref':'owner/run','version_number':1,'name':'nested/model.net'},
                           http_get=transport.get, reserve_bytes=0)
        assert transport.member_requests == 1 and transport.fallback_requests == 0
    assert result['backup_status'] == 'downloaded'
    assert result['sha256'] == hashlib.sha256(value).hexdigest()
    assert result['downloaded_bytes'] == len(value) and path.read_bytes() == value


def test_existing_verified_partial_resumes_exact_remaining_member(tmp_path):
    value = b'0123456789'*500
    archive = tmp_path/'a.zip'; make_zip(archive, [('a',value)])
    path=tmp_path/'out.bin'; partial=tmp_path/'out.bin.part'
    partial.write_bytes(value[:700])
    binding={'ref':'owner/run','version_number':1,'name':'a','size_bytes':None}
    (tmp_path/'out.bin.part.json').write_text(json.dumps(dict(binding=binding,bytes=700,
        sha256=hashlib.sha256(value[:700]).hexdigest(),expected_size_bytes=len(value))))
    with ZipTransport(archive, {'a':'https://storage.test/a'}) as transport:
        result=_download({'size_bytes':None},'https://storage.test/a',path,binding,
                         http_get=transport.get,reserve_bytes=0)
    assert result['backup_status']=='downloaded' and path.read_bytes()==value
    assert not partial.exists() and not (tmp_path/'out.bin.part.json').exists()


@pytest.mark.parametrize('name', ['../escape','/absolute','C:/escape','a\\b'])
def test_unsafe_names_rejected_before_any_materialization(tmp_path,name):
    p=tmp_path/'a.zip';make_zip(p,[(name,b'x')])
    # Windows' ZIP writer normalizes backslashes. Restore the hostile wire
    # filename in both headers, as an archive produced elsewhere can contain it.
    if chr(92) in name:
        p.write_bytes(p.read_bytes().replace(name.replace(chr(92),'/').encode(),name.encode()))
    with pytest.raises(ValueError,match='Unsafe'):
        ZipTransport(p,{})


def test_route_collision_does_not_guess_by_basename(tmp_path):
    p=tmp_path/'a.zip';make_zip(p,[('a',b'a'),('b',b'b')])
    with pytest.raises(ValueError,match='ambiguous'):
        ZipTransport(p,{'a':'https://store.test/blob?name=a','b':'https://store.test/blob?name=b'})


def test_missing_member_uses_explicit_fallback_only(tmp_path):
    p=tmp_path/'a.zip';make_zip(p,[('a',b'a')]);calls=[]
    def fallback(*args,**kwargs):calls.append(args);return 'network-response'
    with ZipTransport(p,{'b':'https://store.test/b'},fallback=fallback) as transport:
        assert transport.get('https://store.test/b')=='network-response'
        assert transport.fallback_requests==1 and len(calls)==1
    with ZipTransport(p,{'b':'https://store.test/b'}) as transport:
        with pytest.raises(ValueError,match='missing'):
            transport.get('https://store.test/b')


def test_archive_size_guard_rejects_before_crc_decompression(tmp_path):
    p=tmp_path/'a.zip';make_zip(p,[('a',b'x'*1000)])
    with pytest.raises(ValueError,match='byte limit'):
        ZipTransport(p,{},max_member_bytes=100)


def test_duplicate_members_and_symlinks_rejected(tmp_path):
    p=tmp_path/'a.zip'
    with pytest.warns(UserWarning):make_zip(p,[('a',b'one'),('a',b'two')])
    with pytest.raises(ValueError,match='duplicate'):
        ZipTransport(p,{})
    with zipfile.ZipFile(p,'w') as z:
        i=zipfile.ZipInfo('link');i.create_system=3;i.external_attr=0o120777<<16;z.writestr(i,'target')
    with pytest.raises(ValueError,match='symlink'):
        ZipTransport(p,{})


def test_listing_cache_reuses_real_routes_but_status_is_always_fresh():
    class Request:
        def __init__(self, version): self.version=version
        @classmethod
        def to_dict(cls, value): return {'version':value.version}
    class API:
        def __init__(self): self.list_calls=self.status_calls=0
        def list_kernel_files(self, request):
            self.list_calls+=1
            return {'real_route_generation':self.list_calls}
        def get_kernel_session_status(self, request):
            self.status_calls+=1
            return self.status_calls
    actual=API();proxy=CachedListingAPI(actual)
    assert proxy.list_kernel_files(Request(1)) is proxy.list_kernel_files(Request(1))
    proxy.list_kernel_files(Request(2))
    assert actual.list_calls==2
    assert proxy.get_kernel_session_status(Request(1))==1
    assert proxy.get_kernel_session_status(Request(1))==2
