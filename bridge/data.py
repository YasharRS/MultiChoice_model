"""Torch-free, hash-bound access to previously frozen vision event caches."""
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil

TASKS = {"3class": (("cow","dog","horse"), (1122,108,540), "3class-both"),
         "4class": (("car","cow","cup","pear"), (1496,144,720), "4class-reference")}
SPLITS = ("train_clean","test_clean","test_noisy")


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""):
            result.update(chunk)
    return result.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _safe(root, name):
    part = PurePosixPath(name)
    if part.is_absolute() or not part.parts or ".." in part.parts or "\\" in name or ":" in name:
        raise ValueError("Unsafe cache artifact path")
    path = (Path(root)/Path(*part.parts)).resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise ValueError("Artifact escaped cache root")
    return path


def _source(source_root, task):
    root = Path(source_root).resolve()
    if root.is_dir() and (root/(TASKS[task][2]+".json")).is_file():
        root = root/(TASKS[task][2]+".json")
    if root.is_file():
        inventory = _read(root)
        if inventory.get("schema") != "vision_artifact_inventory_v1" or inventory.get("job") != TASKS[task][2]:
            raise ValueError("Wrong frozen source inventory")
        entries = {f["name"]:f for f in inventory["files"]}
        def resolve(name):
            item = entries[name]
            path = Path(item["local_path"]).resolve()
            if (item.get("backup_status") not in ("downloaded","verified") or not path.is_file()
                    or sha256(path) != item["sha256"]):
                raise ValueError("Unverified/corrupt local artifact: "+name)
            return path
        proof = dict(inventory_sha256=sha256(root),ref=inventory["ref"],version=inventory["version_number"])
    else:
        if not (root/"fast_feature_manifest.json").is_file():
            raise ValueError("Source must be a canonical frozen-feature root or verified inventory")
        resolve = lambda name:_safe(root,name)
        proof = dict(canonical_root=True)
    manifest_path = resolve("fast_feature_manifest.json")
    feature = _read(manifest_path)
    if (feature.get("schema") != "vision_fast_features_v1" or feature.get("status") != "features_complete"
            or feature.get("stage") != "extract" or feature.get("run_id") != "20261028t213755z"
            or feature.get("job") != TASKS[task][2]):
        raise ValueError("Wrong/incomplete frozen feature publication")
    proof.update(feature_manifest_sha256=sha256(manifest_path),run_id=feature["run_id"],
                 kernel_slug=feature["kernel_slug"],bundle_sha256=feature["bundle_sha256"])
    return resolve,feature,proof


def _condition(feature,task,profile):
    found = [c for c in feature["conditions"] if (c["task"],c["profile"]) == (task,profile)]
    if len(found) != 1:
        raise ValueError("Expected exactly one matching frozen condition")
    return found[0]


def _verify_file(resolve,feature,name):
    spec = feature["files"][name]
    path = resolve(name)
    if not path.is_file() or path.stat().st_size != spec["bytes"] or sha256(path) != spec["sha256"]:
        raise ValueError("Feature-manifest file integrity failure: "+name)
    return path


def load_task_cache(source_root,task,profile="v31_reference"):
    import numpy as np
    if task not in TASKS or profile != "v31_reference":
        raise ValueError("Only the agreed frozen reference tasks are supported")
    resolve,feature,proof = _source(source_root,task)
    condition = _condition(feature,task,profile)
    verify = lambda name:_verify_file(resolve,feature,name)
    run = _read(verify(condition["run_manifest"]))
    marker = _read(verify(condition["cache_marker"]))
    identity = run["identity"]
    classes,counts,_ = TASKS[task]
    checkpoint = identity["checkpoint"]
    if (identity["task_id"] != task or identity["class_names"] != list(classes)
            or identity["preprocessing"]["profile"] != profile or identity["run_kind"] != "full"
            or condition["geometry"] != [30,400,15,15] or marker["geometry"] != [30,400,15,15]
            or marker["identity"] != identity or marker["schema_version"] != 2
            or condition["checkpoint_sha256"] != feature["expected_checkpoint_sha256"][task]
            or checkpoint["checkpoint_sha256"] != condition["checkpoint_sha256"]
            or checkpoint["parameter_sha256"] != condition["parameter_sha256"]
            or marker["parameter_sha256"] != condition["parameter_sha256"]):
        raise ValueError("Frozen checkpoint/cache geometry or identity mismatch")
    # The extraction uses ordinary json.dumps(sort_keys=True), including spaces.
    identity_sha = hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    if marker["identity_sha256"] != identity_sha:
        raise ValueError("Cache identity fingerprint changed")
    arrays,samples,hashes = {},{},{}
    for split,n in zip(SPLITS,counts):
        array_name = condition["cache_directory"]+f"/temporal_event_counts_{split}.npy"
        sample_name = condition["cache_directory"]+f"/samples_{split}.json"
        array_path,sample_path = verify(array_name),verify(sample_name)
        for name in (array_name,sample_name):
            if marker["file_sha256"].get(PurePosixPath(name).name) != feature["files"][name]["sha256"]:
                raise ValueError("Feature and completion manifests disagree")
            hashes[name] = feature["files"][name]["sha256"]
        array,rows = np.load(array_path,mmap_mode="r",allow_pickle=False),_read(sample_path)
        if array.shape != (n,30,400) or len(rows) != n or len(identity["manifest"][split]) != n:
            raise ValueError("Incomplete event tensor or row count")
        if (not np.isfinite(array).all() or np.any(array < 0) or np.any(array != np.floor(array))
                or np.any(array > 225) or np.any(array.sum(axis=1) > 225)):
            raise ValueError("Invalid one-event-per-spatial-neuron count cache")
        for row,original in zip(rows,identity["manifest"][split]):
            if any(row[key] != original[key] for key in ("relative_path","label","source_id","noise_level")):
                raise ValueError("Cached events and source rows are not aligned")
            if (isinstance(row["label"],bool) or row["label"] not in range(len(classes))
                    or row["class_name"] != classes[row["label"]] or row["split"] != split):
                raise ValueError("Cached class order changed")
        if len({(r["source_id"],r["noise_level"]) for r in rows}) != len(rows):
            raise ValueError("Duplicate source/noise rows")
        arrays[split],samples[split] = array,rows
    train_sources = {r["source_id"] for r in samples["train_clean"]}
    if train_sources & {r["source_id"] for r in samples["test_clean"]+samples["test_noisy"]}:
        raise ValueError("Frozen TRAIN and TEST sources overlap")
    proof.update(task=task,profile=profile,classes=list(classes),checkpoint_sha256=condition["checkpoint_sha256"],
                 parameter_sha256=condition["parameter_sha256"],files=hashes,counts=dict(zip(SPLITS,counts)),
                 representation="first-crossing event counts, preserving 30 ordinal bins")
    return dict(events=arrays,samples=samples,classes=list(classes),provenance=proof)


def materialize_task_cache(inventory_path,destination,task,profile="v31_reference"):
    """Copy only needed canonical event files; never copy potentials or human data."""
    destination = Path(destination).resolve()
    if destination.exists():
        raise ValueError("Refusing to overwrite a materialized source")
    resolve,feature,proof = _source(inventory_path,task)
    condition = _condition(feature,task,profile)
    names = ["fast_feature_manifest.json",condition["run_manifest"],condition["cache_marker"]]
    names += [condition["cache_directory"]+f"/{prefix}_{split}.{extension}"
              for split in SPLITS for prefix,extension in (("samples","json"),("temporal_event_counts","npy"))]
    sources = {name:(resolve(name) if name == "fast_feature_manifest.json" else _verify_file(resolve,feature,name)) for name in names}
    destination.mkdir(parents=True)
    for name,path in sources.items():
        target = _safe(destination,name)
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,target)
    (destination/"bridge_source.json").write_text(json.dumps(proof,indent=2)+"\n",encoding="utf-8")
    load_task_cache(destination,task,profile)
    return destination
