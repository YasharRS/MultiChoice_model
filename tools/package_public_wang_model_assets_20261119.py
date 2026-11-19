"""Publish model-only assets; no unpickling, simulation, fitting or network calls."""
import ast
import base64
import hashlib
import io
import json
import re
import shutil
import zipfile
import zlib
from pathlib import Path, PurePosixPath

R = Path(__file__).resolve().parents[1]
FROZEN = R / "research/reproduction/four_wang_versions_20261119"
DEST = R / "research/reproduction/public_model_assets_20261119"
PRIVATE_MEMBERS = {"objective_summary.json", "hosted_study.json"}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def safe(name):
    p = PurePosixPath(name)
    assert not p.is_absolute() and ".." not in p.parts and "\\" not in name and ":" not in name


def write(name, data):
    safe(name)
    p = DEST / name
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        assert p.read_bytes() == data, "Existing published asset differs: " + name
    else:
        p.write_bytes(data)
    return {"path": name, "sha256": sha(data), "bytes": len(data)}


def copy_asset(source, name):
    p = Path(source["original_path"])
    assert p.is_file() and p.stat().st_size == source["bytes"] and file_sha(p) == source["sha256"]
    target = DEST / name
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        assert file_sha(target) == source["sha256"]
    else:
        shutil.copyfile(p, target)
    return {"path": name, "sha256": source["sha256"], "bytes": source["bytes"]}


def zip_bytes(members):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for name, data in sorted(members.items()):
            safe(name)
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            z.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    return out.getvalue()


def model_only_capsule(original, name):
    assert file_sha(original["original_path"]) == original["sha256"]
    with zipfile.ZipFile(original["original_path"]) as z:
        old = json.loads(z.read("hosted_manifest.json"))
        assert len(z.namelist()) == len(set(z.namelist()))
        assert set(z.namelist()) == set(old["files"]) | {"hosted_manifest.json"}
        kept = {}
        for member, expected in old["files"].items():
            data = z.read(member)
            assert sha(data) == expected
            if member not in PRIVATE_MEMBERS:
                kept[member] = data
    assert PRIVATE_MEMBERS <= set(old["files"])
    manifest = dict(old)
    manifest["files"] = {k: sha(v) for k, v in kept.items()}
    manifest["aggregate_human_targets_included"] = False
    manifest["raw_human_records_included"] = False
    manifest["image_level_human_outcomes_included"] = False
    manifest["model_only_public_packaging"] = True
    manifest["removed_members"] = sorted(PRIVATE_MEMBERS)
    manifest["historical_private_capsule_sha256"] = original["sha256"]
    kept["hosted_manifest.json"] = encoded(manifest)
    pin = write(name, zip_bytes(kept))
    proof = {"original_capsule_sha256": original["sha256"], "public_capsule_sha256": pin["sha256"],
             "removed_human_summary_members": sorted(PRIVATE_MEMBERS),
             "unchanged_model_members": manifest["files"],
             "all_retained_model_bytes_match_original": True,
             "only_container_manifest_and_removed_human_summaries_changed": True}
    return pin, proof


def literal_assignments(source):
    found = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                found[node.targets[0].id] = (node, ast.literal_eval(node.value))
            except (ValueError, TypeError):
                pass
    return found


def replace_assignments(source, replacements):
    nodes = literal_assignments(source)
    lines = source.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    edits = []
    for name, value in replacements.items():
        node, _ = nodes[name]
        # Changed assignments are single-line ASCII, so AST byte offsets == indices.
        assert node.lineno == node.end_lineno and lines[node.lineno - 1].isascii()
        start = offsets[node.lineno - 1] + node.col_offset
        end = offsets[node.end_lineno - 1] + node.end_col_offset
        edits.append((start, end, name + " = " + repr(value)))
    for start, end, text in sorted(edits, reverse=True):
        source = source[:start] + text + source[end:]
    return source


def parent_cache(frozen, version):
    dependencies = version.get("additional_external_inputs", [])
    if not dependencies:
        return None
    assert len(dependencies) == 1
    dep = dependencies[0]
    mapping = read(frozen / dep["local_path_map"]["bundle_path"])
    assert len(mapping["files"]) == 404
    members = {}
    files = []
    for item in mapping["files"]:
        name = item["logical_name"]
        data = Path(item["original_path"]).read_bytes()
        assert sha(data) == item["sha256"] and len(data) == item["bytes"]
        assert name not in members
        members[name] = data
        files.append({"name": name, "sha256": item["sha256"], "bytes": item["bytes"]})
    meta = {"schema": "model_only_native_cache_public_v1", "ref": mapping["ref"],
            "version": mapping["version"], "files": files, "human_outcomes_included": False}
    members["model_cache_manifest.json"] = encoded(meta)
    return write("inputs/K3_parent_model_cache.zip", zip_bytes(members))


def public_notebook(version, capsule, cache):
    original_pin = version["notebook"]
    original = (FROZEN / original_pin["bundle_path"]).read_bytes()
    assert sha(original) == original_pin["sha256"]
    nb = json.loads(original)
    changes = []
    for cell in nb["cells"]:
        assert not cell.get("outputs")
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]
        literals = literal_assignments(source)
        if "PAYLOAD_SHA256" not in literals:
            continue
        overlays = literals["OVERLAY_SHA256"][1]
        new_package = sha(json.dumps({"base_sha256": capsule["sha256"], "overlay_sha256": overlays},
                                    sort_keys=True, allow_nan=False).encode())
        source = replace_assignments(source, {"PAYLOAD": Path(capsule["path"]).name,
                     "PAYLOAD_SHA256": capsule["sha256"], "PACKAGE_SHA256": new_package})
        old_guard = 'or not manifest["aggregate_human_targets_included"]'
        assert source.count(old_guard) == 1
        source = source.replace(old_guard, 'or manifest["aggregate_human_targets_included"]')
        if cache is not None:
            marker = "from tools import accuracy_dt_wang_hosted_entry as hosted"
            assert source.count(marker) == 1
            cache_loader = '''# Packaging-only relocation of the exact attested model cache.
import zipfile, hashlib
PUBLIC_CACHE_NAME = {cache_name!r}
PUBLIC_CACHE_SHA256 = {cache_sha!r}
_cache_matches = [p for p in INPUT.rglob(PUBLIC_CACHE_NAME) if file_sha(p) == PUBLIC_CACHE_SHA256]
if len(_cache_matches) != 1:
    raise RuntimeError("Attach the public K3 parent model cache with the exact recorded SHA256")
_cache_input_root = ROOT / "public_model_cache_inputs"
with zipfile.ZipFile(_cache_matches[0]) as _cache_zip:
    _cache_meta = json.loads(_cache_zip.read("model_cache_manifest.json"))
    if _cache_meta["human_outcomes_included"] or len(_cache_meta["files"]) != 404:
        raise RuntimeError("Unexpected public model cache scope")
    _cache_parent = _cache_input_root / "notebooks" / _cache_meta["ref"] / "wang_fit"
    for _cache_item in _cache_meta["files"]:
        _cache_relative = Path(_cache_item["name"])
        if _cache_relative.is_absolute() or ".." in _cache_relative.parts:
            raise RuntimeError("Unsafe model cache path")
        _cache_data = _cache_zip.read(_cache_item["name"])
        if len(_cache_data) != _cache_item["bytes"] or hashlib.sha256(_cache_data).hexdigest() != _cache_item["sha256"]:
            raise RuntimeError("Public native cache content changed")
        _cache_dest = _cache_parent / _cache_relative
        _cache_dest.parent.mkdir(parents=True, exist_ok=True)
        if _cache_dest.exists() and file_sha(_cache_dest) != _cache_item["sha256"]:
            raise RuntimeError("Conflicting existing model cache")
        if not _cache_dest.exists():
            _cache_dest.write_bytes(_cache_data)
from tools import wang_staged_cache as _public_cache_module
_historical_cache_restore = _public_cache_module.restore
def _restore_public_model_cache(output, plan, permitted_root=_cache_input_root):
    return _historical_cache_restore(output, plan, permitted_root=permitted_root)
_public_cache_module.restore = _restore_public_model_cache
'''.format(cache_name=Path(cache["path"]).name, cache_sha=cache["sha256"])
            source = source.replace(marker, cache_loader + "\n" + marker)
        ast.parse(source)  # Syntax check only, never executes the runner.
        after = literal_assignments(source)
        for name in ("OVERLAY", "OVERLAY_SHA256", "TASK", "GEOMETRY_SHA256", "RESUME_FROM"):
            assert after[name][1] == literals[name][1], name
        assert after["RESUME_FROM"][1] == ""
        cell["source"] = source.splitlines(keepends=True)
        changes.append({"historical_notebook_sha256": original_pin["sha256"],
                        "historical_package_sha256": literals["PACKAGE_SHA256"][1],
                        "public_package_sha256": new_package, "overlay_bytes_changed": False,
                        "only_setup_container_and_cache_location_changed": True})
    assert len(changes) == 1
    nb["cells"].insert(0, {"cell_type": "markdown", "metadata": {}, "source": [
        "Public model-only replay of the recorded native Wang point.\n",
        "Human target summaries removed from input capsule. Physical model/inputs/overlay unchanged.\n",
        "This is a finite historical measurement, not an open-ended optimizer; never resume an old-package output.\n"]})
    pin = write(f"notebooks/{version['key']}.ipynb", encoded(nb))
    return {"key": version["key"], "task": version["task"], "notebook": pin,
            "capsule": capsule, "required_model_cache": cache, **changes[0]}


def main():
    old = read(FROZEN / "manifest.json")
    ext = old["external_assets"]
    assets = {}
    names = {"K3_frozen_SNN_weights": "weights/3class_SNN.net", "W0_frozen_SNN_weights": "weights/4class_SNN.net",
             "K3_features": "features/3class_phi.npy", "W0_features": "features/4class_phi.npy",
             "K3_half_evidence": "inputs/K3_half_evidence.npy", "K3_original_evidence": "inputs/K3_original_technical_evidence.npz"}
    for key, name in names.items():
        assets[key] = copy_asset(ext[key], name)
    capsules, proofs = {}, {}
    for task, key, name in [("3class", "t11_original_input_capsule", "t11_wang_model_only.bin"),
                             ("4class", "W0_original_input_capsule", "W0_wang_model_only.bin")]:
        capsules[task], proofs[task] = model_only_capsule(ext[key], "inputs/" + name)
    cache = parent_cache(FROZEN, old["versions"][0])
    notebooks = [public_notebook(v, capsules[v["task"]], cache if v["key"] == "supplied_K3" else None)
                 for v in old["versions"]]
    base = Path(ext["K3_features"]["original_path"]).parents[1]
    feature_metadata = {}
    for task in ("3class", "4class"):
        plan_path = base / task / "worker_plan.json"
        features = read(plan_path)["features"]
        allowed = ("phi", "samples", "classes", "lengths_s", "native_gain", "fixed_basis_manifest",
                   "fixed_visual_mapping", "case_identity", "baseline_scale95",
                   "original_visual_evidence_reproduced", "original_clean_scale_reproduced")
        metadata = {k: features[k] for k in allowed if k in features}
        metadata["private_contexts_omitted"] = True
        metadata["human_outcomes_included"] = False
        feature_metadata[task] = write(f"features/{task}_provenance.json", encoded(metadata))
    report = {"schema": "public_model_only_asset_set_v1", "date": "2026-11-19", "assets": assets,
              "model_only_capsules": capsules, "capsule_repack_proofs": proofs,
              "required_K3_model_cache": cache, "public_notebooks": notebooks,
              "feature_provenance": feature_metadata, "base_reproduction_bundle": "../four_wang_versions_20261119",
              "human_trial_rows_published": False, "human_per_image_targets_published": False,
              "human_aggregate_targets_in_new_capsules": False, "model_runs": 0,
              "model_parameters_or_numeric_input_values_changed": False,
              "new_packaging_identity_requires_new_output_folder": True,
              "clean_machine_GPU_replay_tested": False}
    write("manifest.json", encoded(report))
    print(json.dumps({"directory": str(DEST), "assets": len(assets), "capsules": len(capsules),
                      "notebooks": len(notebooks), "native_cache_zip_bytes": cache["bytes"], "new_model_runs": 0}))


if __name__ == "__main__":
    main()
