"""Check mounted checkpoint bytes independently of notebook and API runtimes."""

from hashlib import sha256
import json
from pathlib import Path
import stat
from types import SimpleNamespace

import pytest

from tools import sized_wang_mount_attestation as mount


def manifest(pairs):
    return mount.inventory_attestation([
        dict(name=f"wang_fit/{name}", currently_published=True, backup_status="verified",
             downloaded_bytes=len(data), sha256=sha256(data).hexdigest())
        for name, data in pairs
    ])


def fixture(tmp_path):
    names = [("source_identity.json", b"first"), ("native/size.bin", b"second")]
    root = tmp_path/"owner"/"wang_fit"
    for name, data in names:
        item = root/name
        item.parent.mkdir(parents=True, exist_ok=True)
        item.write_bytes(data)
    return root, names


def test_exact_mount_reproduces_flattened_inventory_order_independently(tmp_path):
    root, names = fixture(tmp_path)
    expected = manifest(names)
    assert manifest(reversed(names)) == expected
    assert mount._sized_verify_mount(root, expected, tmp_path) == expected
    with pytest.raises(ValueError, match="outside the approved input tree"):
        mount._sized_verify_mount(root, expected, root)


@pytest.mark.parametrize("alteration", ["missing", "same_size_bytes", "extra"])
def test_mount_modification_fails_before_use(tmp_path, alteration):
    root, names = fixture(tmp_path)
    expected = manifest(names)
    item = root/"native"/"size.bin"
    if alteration == "missing":
        item.unlink()
    elif alteration == "same_size_bytes":
        item.write_bytes(b"cooked")
    else:
        (root/"something-more.txt").write_text("leftover")
    with pytest.raises(ValueError, match="checkpoint (does not match|exceeds)|empty"):
        mount._sized_verify_mount(root, expected, tmp_path)


@pytest.mark.parametrize("name", ["../outside", "/go", "dual//side", "folder\\file", "folder/./file"])
def test_archive_containment_paths_are_canonical(name):
    with pytest.raises(ValueError, match="noncanonical"):
        manifest([(name, b"exact bytes")])


def test_binding_rejects_symlink_member_before_open(tmp_path, monkeypatch):
    root, names = fixture(tmp_path)
    leaf = root/"native"/"size.bin"
    saved_lstat = Path.lstat

    def lstat(path):
        if path == leaf:
            return SimpleNamespace(st_mode=stat.S_IFLNK, st_size=len(names[-1][1]))
        return saved_lstat(path)

    # Windows environments may forbid creating real symlinks.
    monkeypatch.setattr(Path, "lstat", lstat)
    with pytest.raises(ValueError, match="without symlinks"):
        mount._sized_verify_mount(root, manifest(names), tmp_path)


def test_embedded_standard_library_guard_cannot_be_bypassed_by_existing_output(tmp_path):
    root, names = fixture(tmp_path)
    expected = manifest(names)
    source = [
        'RESUME_FROM = ""\n',
        'if RESUME_FROM and not output.exists():\n',
        '    copied.append(True)\n',
        'ran.append(True)\n',
    ]
    cell = json.dumps({"cells":[{"cell_type":"code","source":source}]}).encode()
    patched = mount.patch_source(cell, str(root), expected)
    executable = "".join(json.loads(patched)["cells"][0]["source"])
    ran, copied = [], []
    environment = dict(INPUT=tmp_path, output=root, copied=copied, ran=ran)
    exec(compile(executable, "sealed_fake_notebook", "exec"), environment)
    assert ran == [True] and not copied
    (root/"source_identity.json").write_bytes(b"false")
    with pytest.raises(ValueError, match="does not match"):
        exec(compile(executable, "sealed_fake_notebook", "exec"), environment)
    assert ran == [True] and not copied
