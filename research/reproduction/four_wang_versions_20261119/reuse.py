"""Inspect, verify or export frozen historical runs. Never submits or runs Wang."""
import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def bundle_path(name):
    p = PurePosixPath(name)
    if p.is_absolute() or ".." in p.parts or "\\" in name:
        raise ValueError("Unsafe bundle path")
    return ROOT.joinpath(*p.parts)


def pins(value):
    if isinstance(value, dict):
        if "bundle_path" in value and "sha256" in value:
            yield value
        for v in value.values():
            yield from pins(v)
    elif isinstance(value, list):
        for v in value:
            yield from pins(v)


def verify(manifest, external_map=None):
    checksums = ROOT / "checksums.json"
    if checksums.is_file():
        hashes = load(checksums)
        actual = {p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*") if p.is_file()}
        if actual != set(hashes) | {"checksums.json"}:
            raise ValueError("Bundle contains missing or unregistered files")
        for name, expected in hashes.items():
            if sha_file(bundle_path(name)) != expected:
                raise ValueError("Frozen bundle file changed: " + name)
    seen = {}
    for p in pins(manifest):
        name = p["bundle_path"]
        if name in seen and seen[name] != p["sha256"]:
            raise ValueError("Conflicting pin: " + name)
        seen[name] = p["sha256"]
    for name, expected in seen.items():
        if sha_file(bundle_path(name)) != expected:
            raise ValueError("Bundle hash mismatch: " + name)
    code = bundle_path(manifest["frozen_source_archive"]["bundle_path"])
    wanted = {h for v in manifest["versions"] for h in v["source_paths"].values()}
    with zipfile.ZipFile(code) as archive:
        expected_names = {"objects/" + h + ".py" for h in wanted}
        if set(archive.namelist()) != expected_names or len(archive.namelist()) != len(expected_names):
            raise ValueError("Incomplete or duplicated source objects")
        for h in wanted:
            if hashlib.sha256(archive.read("objects/" + h + ".py")).hexdigest() != h:
                raise ValueError("Source hash mismatch: " + h)
    for version in manifest["versions"]:
        params = load(bundle_path(version["parameters"]["bundle_path"]))
        if not params["raw_circuit_choices"] or params["choice_decoder_fitted"]:
            raise ValueError("Unexpected fitted choice decoder")
        if params["repeat_ids"] != [0]:
            raise ValueError("This index describes R1 displays, not a different repeat grid")
        plan = load(bundle_path(version["plan"]["bundle_path"]))
        if not isinstance(plan, dict):
            raise ValueError("Invalid seed/slot plan")
    checked_external = 0
    if external_map is not None:
        for key, entry in manifest["external_assets"].items():
            path = Path(external_map.get(key, entry["original_path"]))
            if sha_file(path) != entry["sha256"]:
                raise ValueError("External asset hash mismatch: " + key)
            checked_external += 1
        for version in manifest["versions"]:
            for dep in version.get("additional_external_inputs", []):
                cache = load(bundle_path(dep["local_path_map"]["bundle_path"]))
                for entry in cache["files"]:
                    key = version["key"] + ":parent:" + entry["logical_name"]
                    path = Path(external_map.get(key, entry["original_path"]))
                    if sha_file(path) != entry["sha256"]:
                        raise ValueError("Required parent cache hash mismatch: " + key)
                    checked_external += 1
    print(json.dumps({"status": "verified", "bundle_files": len(seen),
                      "source_objects": len(wanted), "external_assets_verified": checked_external,
                      "GPU_runs": 0, "clean_machine_native_reproduction_tested": False}))


def export(manifest, key, output, with_sources):
    versions = {v["key"]: v for v in manifest["versions"]}
    if key not in versions:
        raise ValueError("Choose: " + ", ".join(versions))
    out = Path(output).resolve()
    if out.exists():
        raise ValueError("Choose a new output directory to preserve existing files")
    # Validate all names before creating or copying anything.
    version = versions[key]
    for name in version["source_paths"]:
        p = PurePosixPath(name)
        if p.is_absolute() or ".." in p.parts or "\\" in name:
            raise ValueError("Unsafe source path")
    out.mkdir(parents=True)
    for field, name in [("notebook", "fit.ipynb"), ("parameters", "parameters.json"),
                        ("plan", "paired_plan.json"), ("request", "request.json")]:
        shutil.copyfile(bundle_path(version[field]["bundle_path"]), out / name)
    shutil.copyfile(bundle_path(manifest["common_conditions"]["bundle_path"]), out / "common_conditions.json")
    info = {"version": key, "task": version["task"], "package_sha256": version["package_sha256"],
            "required_original_capsule_sha256": version["capsule_sha256"],
            "historical_private_dataset": version["historical_private_dataset"],
            "additional_external_inputs": version.get("additional_external_inputs", []),
            "historical_registered_trials_only": True,
            "note": "Notebook needs the pinned v50 input capsule and compatible GPU environment. Export does not run or submit it. Source-only extraction omits external evidence/fixtures; use the notebook for the recorded setup."}
    (out / "input_requirements.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    for dep in version.get("additional_external_inputs", []):
        shutil.copyfile(bundle_path(dep["local_path_map"]["bundle_path"]), out / "parent_cache_paths.json")
    if with_sources:
        with zipfile.ZipFile(bundle_path(manifest["frozen_source_archive"]["bundle_path"])) as archive:
            for name, h in version["source_paths"].items():
                target = out / "source" / Path(*PurePosixPath(name).parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(archive.read("objects/" + h + ".py"))
    print(json.dumps({"exported_version": key, "directory": str(out), "GPU_runs": 0}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["verify", "show", "export"])
    parser.add_argument("version", nargs="?")
    parser.add_argument("--external", action="store_true", help="Also verify local external assets")
    parser.add_argument("--asset-map", help="Optional JSON mapping external asset keys to relocated paths")
    parser.add_argument("--output", help="New export directory")
    parser.add_argument("--with-sources", action="store_true")
    args = parser.parse_args()
    manifest = load(ROOT / "manifest.json")
    if args.command == "verify":
        mapping = load(args.asset_map) if args.asset_map else {}
        verify(manifest, mapping if args.external else None)
    elif args.command == "show":
        for v in manifest["versions"]:
            if args.version is None or v["key"] == args.version:
                print(json.dumps(load(bundle_path(v["parameters"]["bundle_path"])), ensure_ascii=False, indent=2))
    else:
        if not args.version or not args.output:
            parser.error("export requires VERSION --output NEW_DIRECTORY")
        verify(manifest)
        export(manifest, args.version, args.output, args.with_sources)


if __name__ == "__main__":
    main()
