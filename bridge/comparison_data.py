"""Torch-free regional-cache validation and canonical materialization."""
import json
from pathlib import Path
import shutil
import numpy as np
from .data import TASKS,SPLITS,sha256

CHECKPOINTS={"3class":"464435a46972290e7a4692b1c23d99f43355c738846de4192ea80ddcdd5eb19e",
             "4class":"62d5b9ba66ed2aeee618247a32ed1d31f5d2fa3d7eb3e0b3a2e897d987178be7"}


def load_regional(source,task,expected_manifest_sha256=None):
    source=Path(source);proof={}
    if source.is_file():
        inv=json.loads(source.read_text());k=int(task[0])
        if inv.get("schema")!="vision_artifact_inventory_v1" or inv.get("job")!=f"regional-{k}choice" or inv.get("version_number")!=1 or not inv.get("backup_complete"):
            raise ValueError("Unverified regional publication")
        entries={item["name"]:item for item in inv["files"]}
        def get(name):
            item=entries["regional_features/"+name];path=Path(item["local_path"])
            if item.get("backup_status") not in ("verified","downloaded") or sha256(path)!=item["sha256"]:raise ValueError("Regional artifact hash failed")
            return path
        proof=dict(ref=inv["ref"],version=1,inventory_sha256=sha256(source))
    else:
        def get(name):
            if Path(name).name!=name:raise ValueError("Unsafe canonical name")
            return source/name
        proof=dict(canonical_root=True)
    path=get("regional_feature_manifest.json");manifest=json.loads(path.read_text())
    if expected_manifest_sha256 and sha256(path)!=expected_manifest_sha256:raise ValueError("Regional source differs")
    classes,counts,_=TASKS[task]
    if (manifest.get("schema")!="regional_event_cache_v1" or manifest.get("status")!="complete"
        or manifest.get("task")!=task or manifest.get("classes")!=list(classes) or manifest.get("geometry")!=[30,400,15,15]
        or manifest.get("snn_training") is not False or manifest["checkpoint"]["checkpoint_sha256"]!=CHECKPOINTS[task]
        or manifest.get("profile")!="v31_reference" or manifest["counts"]!=dict(zip(SPLITS,counts))):
        raise ValueError("Regional provenance/counts mismatch")
    for name,spec in manifest["files"].items():
        p=get(name)
        if not p.is_file() or p.stat().st_size!=spec["bytes"] or sha256(p)!=spec["sha256"]:raise ValueError("Regional file changed: "+name)
    arrays={"global_sum":{},"regional_sum":{}};samples={}
    for split,n in zip(SPLITS,counts):
        g=np.load(get("global_sum_"+split+".npy"),mmap_mode="r",allow_pickle=False)
        r=np.load(get("regional_sum_"+split+".npy"),mmap_mode="r",allow_pickle=False)
        rows=json.loads(get("samples_"+split+".json").read_text())
        if g.shape!=(n,30,400) or r.shape!=(n,30,400,3,3) or len(rows)!=n:raise ValueError("Regional array/row shape differs")
        for start in range(0,n,64):
            part=r[start:start+64]
            if np.any(part>25) or np.any(part.sum(axis=1)>25) or not np.array_equal(part.sum(axis=(-2,-1)),g[start:start+64]):
                raise ValueError("Spatial partition or one-event constraint failed")
        if any(row["split"]!=split or row["class_name"]!=classes[row["label"]] for row in rows):raise ValueError("Category labels differ")
        if len({(row["source_id"],row["noise_level"]) for row in rows})!=n:raise ValueError("Duplicate sample")
        if split!="test_noisy" and any(row["noise_level"]!=0 for row in rows):raise ValueError("Clean data contains noise")
        arrays["global_sum"][split]=g;arrays["regional_sum"][split]=r;samples[split]=rows
    if set(row["source_id"] for row in samples["train_clean"]) & set(row["source_id"] for row in samples["test_clean"]+samples["test_noisy"]):
        raise ValueError("TRAIN/TEST source leakage")
    proof.update(task=task,classes=list(classes),regional_manifest_sha256=sha256(path),checkpoint_sha256=CHECKPOINTS[task],
                 parameter_sha256=manifest["parameter_sha256"],profile="v31_reference")
    return dict(arrays=arrays,samples=samples,classes=list(classes),provenance=proof,manifest=manifest,resolve=get)


def materialize_regional(inventory,task,destination):
    data=load_regional(inventory,task);root=Path(destination)
    if root.exists():raise FileExistsError(root)
    root.mkdir(parents=True)
    for name in ["regional_feature_manifest.json",*data["manifest"]["files"]]:
        shutil.copyfile(data["resolve"](name),root/name)
    (root/"source_proof.json").write_text(json.dumps(data["provenance"],indent=2)+"\n")
    return load_regional(root,task)
