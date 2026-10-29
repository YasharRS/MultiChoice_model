"""Frozen regional first-event extraction, independently checked against v1 caches."""
from __future__ import annotations
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import time


def regional_counts(events):
    """[30,400,15,15] -> [30,400,3,3], disjoint 5x5 cells."""
    if tuple(events.shape) != (30, 400, 15, 15):
        raise ValueError("Expected reference Conv3 geometry")
    return events.reshape(30,400,3,5,3,5).sum(axis=(3,5))


def run_regional(task, input_root, output_root, *, reference, checkpoint_sha256, deadline):
    import numpy as np
    import torch
    from PIL import Image
    from .checkpoints import file_sha256, load_evaluation_checkpoint, state_sha256
    from .config import TASKS, resolve_roots
    from .data import task_manifests
    from .model import VisionModel
    from .preprocessing import S1Transform
    from .workflow import write_json
    from bridge.data import load_task_cache
    root=Path(output_root); root.mkdir(parents=True,exist_ok=True)
    if any(root.iterdir()): raise FileExistsError("Regional extraction needs a fresh folder")
    report=dict(schema="regional_event_cache_v1",task=task,status="starting",classes=list(TASKS[task].classes),
                geometry=[30,400,15,15],representations=["global_sum","global_presence","regional_sum"],
                snn_training=False,profile="v31_reference",started_at=datetime.now(timezone.utc).isoformat())
    try:
        if not torch.cuda.is_available(): raise RuntimeError("No CUDA; no CPU fallback")
        torch.set_num_threads(2)
        data,weights=resolve_roots(None,None)
        model=VisionModel(); info=load_evaluation_checkpoint(model,TASKS[task],weights,"cuda")
        if info["checkpoint_sha256"]!=checkpoint_sha256: raise ValueError("Checkpoint hash differs")
        before=state_sha256(model); report["checkpoint"]=info
        matches=[]
        for path in Path(input_root).rglob("fast_feature_manifest.json"):
            value=json.loads(path.read_text())
            if value.get("kernel_slug")==reference["ref"]:
                if file_sha256(path)!=reference["feature_manifest_sha256"]: raise ValueError("Reference manifest changed")
                matches.append(path.parent)
        if len(matches)!=1: raise ValueError("Expected one pinned reference source")
        old=load_task_cache(matches[0],task)
        report["reference_provenance"]=old["provenance"]
        if before!=old["provenance"]["parameter_sha256"]: raise ValueError("Network parameters differ")
        manifests=task_manifests(TASKS[task],data)
        transform=S1Transform(profile="v31_reference")
        names=[]; report["counts"]={}; report["completed_splits"]=[]
        for split,rows in manifests.items():
            expected=old["samples"][split]
            if len(rows)!=len(expected): raise ValueError("Row count mismatch")
            for row,ref in zip(rows,expected):
                if any(getattr(row,key)!=ref[key] for key in ("relative_path","label","source_id","noise_level")):
                    raise ValueError("Source ordering differs")
            name="regional_sum_"+split+".npy"
            regional=np.lib.format.open_memmap(root/name,mode="w+",dtype=np.uint8,shape=(len(rows),30,400,3,3))
            names.append(name)
            name="global_sum_"+split+".npy"
            global_array=np.lib.format.open_memmap(root/name,mode="w+",dtype=np.uint16,shape=(len(rows),30,400))
            names.append(name)
            hashes=[]
            for i,row in enumerate(rows):
                if time.monotonic()>=deadline-300: raise TimeoutError("Extraction output-reserve reached")
                with Image.open(row.path) as image:
                    if image.size!=(256,256): raise ValueError("Unexpected original image size")
                    activity=model.extract_conv3(transform(image).to("cuda"))
                events=activity.events.cpu().numpy()
                regions=regional_counts(events)
                total=regions.sum(axis=(-2,-1))
                if not np.array_equal(total,old["events"][split][i]):
                    raise ValueError(f"Regional/global reference mismatch: {split}/{i}")
                if np.any(regions.sum(axis=0)>25): raise ValueError("Repeated spatial events")
                regional[i]=regions; global_array[i]=total
                hashes.append(file_sha256(row.path))
                if (i+1)%100==0 or i+1==len(rows):
                    regional.flush(); global_array.flush()
                    print("WANG_PROGRESS "+json.dumps(dict(phase="extracting_regional",condition=split,
                        stage_samples_done=i+1,stage_samples_total=len(rows),task=task)),flush=True)
            regional.flush(); global_array.flush(); del regional,global_array
            name="samples_"+split+".json"; names.append(name)
            write_json(root/name,[asdict(row) for row in rows])
            name="image_hashes_"+split+".json"; names.append(name); write_json(root/name,hashes)
            report["counts"][split]=len(rows); report["completed_splits"].append(split)
            write_json(root/"regional_feature_manifest.json",report)
        if state_sha256(model)!=before: raise AssertionError("Frozen SNN changed")
        report.update(status="complete",parameter_sha256=before,
            files={name:dict(bytes=(root/name).stat().st_size,sha256=file_sha256(root/name)) for name in names})
    except Exception as exc:
        report.update(status="partial" if isinstance(exc,TimeoutError) else "failed",error=f"{type(exc).__name__}: {exc}")
    finally:
        report["ended_at"]=datetime.now(timezone.utc).isoformat()
        write_json(root/"regional_feature_manifest.json",report)
    return report
