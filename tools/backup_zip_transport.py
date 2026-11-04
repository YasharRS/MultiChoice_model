"""Optional exact-version ZIP transport for the unchanged artifact inventory.

This module does not alter the active backup/controller. It serves authenticated
archive members through the existing downloader, retaining its canonical paths,
SHA256 receipts, partial-file validation, disk reserve and inventory locks.
"""
from __future__ import annotations

from pathlib import PurePosixPath
import json
import re
import stat
from types import SimpleNamespace
from urllib.parse import unquote, urlsplit
import zipfile


class CachedListingAPI:
    """Keep the same terminal listing and signed routes across both readers.

    Kaggle can issue different object routes on every listing, not just a new
    signature query. Only these two immutable-version listing methods are cached;
    status and all other API calls still pass through to the actual client.
    """
    def __init__(self, api):
        self.api, self.cache = api, {}

    def __getattr__(self, name):
        method = getattr(self.api, name)
        if name not in ('list_kernel_files', 'list_kernel_session_output'):
            return method
        def call(request):
            key = name, json.dumps(request.__class__.to_dict(request), sort_keys=True)
            if key not in self.cache:
                self.cache[key] = method(request)
            return self.cache[key]
        return call


class CachedListingClient:
    def __init__(self, client):
        self.client = client
        self.kernels = SimpleNamespace(kernels_api_client=CachedListingAPI(client.kernels.kernels_api_client))

    def __getattr__(self, name):
        return getattr(self.client, name)


def route(url):
    value = urlsplit(url)
    if value.scheme != 'https' or not value.hostname or value.username or value.password:
        raise ValueError('Only credential-free HTTPS artifact routes are allowed')
    # Signed query parameters expire; the storage object path identifies bytes.
    return value.hostname.lower(), unquote(value.path)


def validate_archive(archive, max_total_bytes, max_member_bytes):
    names = set()
    total = 0
    for item in archive.infolist():
        name = item.filename
        path = PurePosixPath(name)
        if (not name or item.orig_filename != name or path.is_absolute() or '..' in path.parts or '\\' in name
                or ':' in name or name in names
                or stat.S_ISLNK(item.external_attr >> 16)):
            raise ValueError('Unsafe, duplicate or symlink ZIP member')
        names.add(name)
        if item.is_dir():
            continue
        if item.file_size > max_member_bytes:
            raise ValueError('ZIP member exceeds the registered byte limit')
        total += item.file_size
        if total > max_total_bytes:
            raise ValueError('ZIP exceeds the registered total byte limit')
    if archive.testzip() is not None:
        raise ValueError('ZIP CRC verification failed')
    return {item.filename: item for item in archive.infolist() if not item.is_dir()}


class MemberResponse:
    def __init__(self, archive, item, headers):
        self.archive, self.item = archive, item
        self.offset = 0
        value = headers.get('Range')
        if value:
            match = re.fullmatch(r'bytes=(\d+)-', value)
            if not match or int(match[1]) >= item.file_size:
                raise ValueError('Unsupported or unsatisfiable member range')
            self.offset = int(match[1])
        self.status_code = 206 if value else 200
        self.headers = {'Content-Length': str(item.file_size-self.offset)}
        if value:
            self.headers['Content-Range'] = f'bytes {self.offset}-{item.file_size-1}/{item.file_size}'

    def __enter__(self):
        self.stream = self.archive.open(self.item)
        self.stream.seek(self.offset)
        return self

    def __exit__(self, *args):
        self.stream.close()

    def raise_for_status(self):
        pass

    def iter_content(self, chunk_size):
        while data := self.stream.read(chunk_size):
            yield data


class ZipTransport:
    """One job/version's freshly listed URLs mapped to its checked ZIP.

    The caller must bind the archive to the exact owner/slug/version before
    construction. A route collision is rejected, never guessed by basename.
    Unknown/missing members use the original signed-file downloader if provided.
    """
    def __init__(self, archive_path, urls, *, fallback=None,
                 max_total_bytes=1024**3, max_member_bytes=512*1024**2):
        self.archive = zipfile.ZipFile(archive_path)
        try:
            self.members = validate_archive(self.archive, max_total_bytes, max_member_bytes)
            self.routes = {}
            for name, url in urls.items():
                key = route(url)
                if key in self.routes and self.routes[key] != name:
                    raise ValueError('Two canonical artifacts share an ambiguous object route')
                self.routes[key] = name
        except Exception:
            self.archive.close()
            raise
        self.fallback = fallback
        self.member_requests = self.fallback_requests = 0

    def get(self, url, *, headers=None, **kwargs):
        name = self.routes.get(route(url))
        if name in self.members:
            self.member_requests += 1
            return MemberResponse(self.archive, self.members[name], headers or {})
        if self.fallback is None:
            raise ValueError('Canonical remote artifact is missing from the bound ZIP')
        self.fallback_requests += 1
        return self.fallback(url, headers=headers or {}, **kwargs)

    def close(self):
        self.archive.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
