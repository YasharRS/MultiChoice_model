"""Original artifact identity/scope/size/hash checks with Windows long-path IO.

Canonical containment is checked before applying the OS path prefix. No
inventory, downloaded byte, source proof or scientific tolerance is changed.
"""
import ast,hashlib,re
from pathlib import Path
from tools.collect_kaggle_wang_results import (Inventory as OriginalInventory,
    MissingArtifact,_read,_require,sha256)
from tools.vision_artifacts import _io_path

ROOT=Path(__file__).resolve().parents[1]
ORIGINAL_SHA256='41e9481eae5e42d1ed2c0c1de2ead76a7c5550c91ee58a2619c765b4e0a82245'

class WindowsArtifactInventory(OriginalInventory):
    def __init__(self, path, job, deployment, run_root):
        self.path = Path(path)
        if not self.path.is_file():
            raise MissingArtifact("Artifact inventory is not available")
        self.value = _read(self.path)
        value = self.value
        _require(value.get("schema") == "vision_artifact_inventory_v1", "Unknown artifact inventory schema")
        for key, expected in (("job", job["job"]), ("account", job["account"]),
                              ("ref", job["kernel_slug"]), ("version_number", deployment["version_number"])):
            _require(value.get(key) == expected, "Inventory identity mismatch: " + key)
        identity = hashlib.sha256(job["kernel_slug"].encode()).hexdigest()[:12]
        expected_folder = (Path(run_root) / "artifact_backups" / job["job"] / identity /
                           f"v{deployment['version_number']}").resolve()
        _require(Path(value["local_directory"]).resolve() == expected_folder, "Unexpected inventory backup directory")
        self.files, self.verified, self.unavailable = {}, {}, []
        for item in value.get("files", []):
            name = item["name"]
            parts = name.split("/")
            _require(name and not name.startswith("/") and all(p not in ("", ".", "..") and ":" not in p and "\\" not in p for p in parts),
                     "Unsafe canonical artifact name")
            _require(name not in self.files, "Duplicate canonical artifact name: " + name)
            self.files[name] = item
            if item.get("backup_status") not in ("downloaded", "verified"):
                self.unavailable.append(name)
                continue
            local = Path(item.get("local_path", "")).resolve()
            _require(local.is_relative_to(expected_folder), "Artifact escaped its exact-version backup directory")
            local = _io_path(local)
            _require(local.is_file(), "Downloaded artifact is missing: " + name)
            _require(local.stat().st_size == item.get("downloaded_bytes"), "Inventory size mismatch: " + name)
            _require(bool(re.fullmatch(r"[0-9a-f]{64}", item.get("sha256", ""))) and sha256(local) == item["sha256"],
                     "Inventory SHA256 mismatch: " + name)
            self.verified[name] = local


def verify_source():
    path=ROOT/'tools/collect_kaggle_wang_results.py'
    if hashlib.sha256(path.read_bytes()).hexdigest()!=ORIGINAL_SHA256:
        raise ValueError('Original artifact verifier changed')
    original=ast.parse(path.read_text(encoding='utf-8'))
    old=next(n for n in original.body if isinstance(n,ast.ClassDef) and n.name=='Inventory')
    expected=next(n for n in old.body if isinstance(n,ast.FunctionDef) and n.name=='__init__')
    needle='            _require(local.is_relative_to(expected_folder), "Artifact escaped its exact-version backup directory")\n'
    source=ast.get_source_segment(path.read_text(encoding='utf-8'),expected)
    if source.count(needle)!=1:raise ValueError('Original containment check changed')
    expected=ast.parse(source.replace(needle,needle+'            local = _io_path(local)\n')).body[0]
    tree=ast.parse(Path(__file__).read_text(encoding='utf-8'))
    new=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='WindowsArtifactInventory')
    actual=next(n for n in new.body if isinstance(n,ast.FunctionDef) and n.name=='__init__')
    if ast.dump(expected)!=ast.dump(actual):raise ValueError('Undeclared verifier change')
    return dict(status='verified_one_OS_path_prefix_after_unchanged_containment',
        original_source_sha256=ORIGINAL_SHA256,
        corrected_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        all_identity_hash_size_scope_checks_preserved=True,scientific_tolerances_changed=False)
