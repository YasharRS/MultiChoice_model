"""Standard-library attestation of the entire mounted sized Wang checkpoint."""

import inspect
import json
from textwrap import indent


SCHEMA = "sized_wang_mount_sha256_v1"


def _sized_mount_fold(rows):
    """Hash sorted canonical relative names, byte lengths and file SHA-256s."""
    from hashlib import sha256
    import json
    import re

    digest = sha256(b"sized_wang_mount_sha256_v1\n")
    count, total, previous = 0, 0, None
    for name, length, fingerprint in sorted(rows):
        if (not isinstance(name, str) or "\\" in name or ":" in name or any(ord(c) < 32 for c in name)
                or any(part in ("", ".", "..") for part in name.split("/")) or name == previous
                or type(length) is not int or length < 0 or not isinstance(fingerprint, str)
                or re.fullmatch(r"[0-9a-f]{64}", fingerprint) is None):
            raise ValueError("Attestation has a noncanonical, duplicate or unverified checkpoint member")
        row = json.dumps([name, length, fingerprint], ensure_ascii=True, separators=(",", ":"))
        digest.update(row.encode("ascii") + b"\n")
        previous = name
        count += 1
        total += length
    if count == 0:
        raise ValueError("Cannot attest an empty Wang checkpoint")
    return dict(schema="sized_wang_mount_sha256_v1", manifest_sha256=digest.hexdigest(),
                file_count=count, total_bytes=total)


def _sized_verify_mount(root, expected, permitted_root):
    """Check immutable mounted bytes before any checkpoint is copied or executed."""
    from hashlib import sha256
    import os
    from pathlib import Path
    import stat

    root = Path(root)
    if root.is_symlink():
        raise ValueError("Sized Wang checkpoint mount root must not be a symlink")
    root = root.resolve(strict=True)
    allowed = Path(permitted_root).resolve(strict=True)
    if root == allowed or not root.is_relative_to(allowed) or not root.is_dir() or root.name != "wang_fit":
        raise ValueError("Sized Wang checkpoint mount is outside the approved input tree")

    def walk_failure(error):
        raise error

    members, total = [], 0
    for current, directories, files in os.walk(root, followlinks=False, onerror=walk_failure):
        folder = Path(current)
        for name in directories:
            if not stat.S_ISDIR((folder / name).lstat().st_mode):
                raise ValueError("Sized Wang checkpoint directories must not contain symlinks")
        for name in files:
            path = folder / name
            relative = path.relative_to(root).as_posix()
            before = path.lstat()
            total += before.st_size
            if len(members) >= expected["file_count"] or total > expected["total_bytes"]:
                raise ValueError("Mounted sized Wang checkpoint exceeds its verified manifest")
            if not stat.S_ISREG(before.st_mode):
                raise ValueError("Sized Wang checkpoint members must be regular files, without symlinks")
            flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
            with os.fdopen(os.open(path, flags), "rb") as handle:
                opened = os.fstat(handle.fileno())
                if (opened.st_mode, opened.st_dev, opened.st_ino, opened.st_size, opened.st_mtime_ns) != (
                        before.st_mode, before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns):
                    raise ValueError("Sized Wang checkpoint member changed before hashing")
                digest = sha256()
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
                after = os.fstat(handle.fileno())
                if (after.st_size, after.st_mtime_ns) != (opened.st_size, opened.st_mtime_ns):
                    raise ValueError("Sized Wang checkpoint member changed during hashing")
            members.append((relative, before.st_size, digest.hexdigest()))
    found = _sized_mount_fold(members)
    if found != expected:
        raise ValueError("Mounted sized Wang checkpoint does not match the exact terminal version's verified bytes")
    return found


def inventory_attestation(files):
    """Summarize the exact locally verified wang_fit files without copying them."""
    records = []
    for item in files:
        name = item["name"]
        if not name.startswith("wang_fit/"):
            continue
        if item["currently_published"] is not True or item["backup_status"] not in ("downloaded", "verified"):
            raise ValueError("All checkpoint members must be in the preserved exact terminal inventory")
        records.append((name.removeprefix("wang_fit/"), item["downloaded_bytes"], item["sha256"]))
    return _sized_mount_fold(records)


def patch_source(contents, mount, attestation=None):
    """Change only the mount path and optional approved guard in the sealed cell bytes."""
    def json_contents(source):
        return json.dumps(source, ensure_ascii=True)[1:-1].encode("ascii")

    original = json_contents('RESUME_FROM = ""')
    if contents.count(original) != 1:
        raise ValueError("The sealed sized notebook must have one empty resume mount")
    mounted = json_contents("RESUME_FROM = " + json.dumps(mount, ensure_ascii=True))
    patched = contents.replace(original, mounted, 1)
    if attestation is None:
        return patched

    keys = ("file_count", "manifest_sha256", "schema", "total_bytes")
    digest = attestation.get("manifest_sha256")
    import re

    if (set(attestation) != set(keys) or attestation["schema"] != SCHEMA
            or type(attestation["file_count"]) is not int or attestation["file_count"] <= 0
            or type(attestation["total_bytes"]) is not int or attestation["total_bytes"] <= 0
            or not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None):
        raise ValueError("Invalid expected exact sized mount attestation")
    trigger = "if RESUME_FROM and not output.exists():"
    marker = json_contents(trigger)
    if patched.count(marker) != 1:
        raise ValueError("The sealed notebook's exact resume/copy gate changed")
    fold = indent(inspect.getsource(_sized_mount_fold).rstrip(), "    ")
    verify = indent(inspect.getsource(_sized_verify_mount).rstrip(), "    ")
    expected = json.dumps(attestation, sort_keys=True, separators=(",", ":"))
    guarded = ("if RESUME_FROM:\n" + fold + "\n\n" + verify
               + f"\n\n    _sized_verify_mount(RESUME_FROM, {expected}, INPUT)\n" + trigger)
    return patched.replace(marker, json_contents(guarded), 1)
