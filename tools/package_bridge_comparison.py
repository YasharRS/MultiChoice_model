"""Certified recovery archive of the staged comparison, including superseded attempts."""
from __future__ import annotations
import argparse,hashlib,json,shutil,zipfile
from datetime import datetime,timezone
from pathlib import Path,PurePosixPath


def digest(path):
    with Path(path).open("rb") as stream:return hashlib.file_digest(stream,"sha256").hexdigest()


def package(run_root,prepared_root,output):
    root=Path(run_root).resolve();prepared=Path(prepared_root).resolve();output=Path(output).resolve()
    if output.exists():raise FileExistsError(output)
    entries={};inventories=[];budget={"3class":0.,"4class":0.}
    def add(name,path,expected=None):
        name=name.replace("\\","/")
        if name in entries or PurePosixPath(name).is_absolute() or ".." in PurePosixPath(name).parts:raise ValueError("Invalid archive identity")
        path=Path(path)
        if not path.is_file() or (expected and digest(path)!=expected):raise ValueError("Missing/changed delivery payload: "+name)
        entries[name]=path
    def tree(prefix,path):
        for p in sorted(Path(path).rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts and not p.name.endswith((".lock",".partial",".tmp")):
                add(prefix+"/"+p.relative_to(path).as_posix(),p)
    for stage in sorted(root.iterdir()):
        folder=stage/"artifact_inventory"
        if not folder.is_dir():continue
        for ip in sorted(folder.glob("*.json")):
            inv=json.loads(ip.read_text())
            if not inv.get("backup_complete"):raise ValueError("All published outputs must be backed up: "+str(ip))
            add("provenance/"+stage.name+"/artifact_inventory/"+ip.name,ip)
            for item in inv["files"]:
                if item.get("backup_status") not in ("downloaded","verified"):raise ValueError("Unverified remote file")
                add("published/"+stage.name+"/"+inv["job"]+"/v"+str(inv["version_number"])+"/"+item["name"],item["local_path"],item["sha256"])
                if item["name"]=="remote_job_manifest.json":
                    remote=json.loads(Path(item["local_path"]).read_text());k=remote.get("n_choices") or int(remote["tasks"][0][0])
                    budget[f"{k}class"]+=float(remote.get("notebook_wall_seconds",remote.get("wall_seconds",0)))
            for key in ("live_log_backup","log_backup"):
                value=inv.get(key) or {}
                for field in ("local_path","manifest_path"):
                    if value.get(field):
                        p=Path(value[field]);add("captured_logs/"+stage.name+"/"+inv["job"]+"/"+key+"/"+p.name,p)
            inventories.append(dict(stage=stage.name,job=inv["job"],ref=inv["ref"],version=inv["version_number"],
                session_status=inv["session_status"],files=inv["downloaded_files"],bytes=inv["downloaded_bytes"],inventory_sha256=digest(ip)))
        for name in ("deployment.json","submission_validation.json"):
            if (stage/name).is_file():add("provenance/"+stage.name+"/"+name,stage/name)
        if (stage/"verified_comparison").is_dir():tree("verified/"+stage.name,stage/"verified_comparison")
    if any(value>7200 for value in budget.values()):raise ValueError("Recorded account notebook budget exceeded")
    tree("cpu",root/"cpu");tree("figures",root/"figures");tree("cross_platform_audit",root/"cross_platform_audit")
    tree("prepared_jobs",prepared)
    for name in ("final_review.txt","final_summary.json","current_code_delivery.json"):
        if (root/name).exists():add(name,root/name)
    code=json.loads((root/"current_code_delivery.json").read_text());p=Path(code["archive"])
    add("current_code/"+p.name,p,code["sha256"])
    # Both complete original SNN checkpoints include Conv1/2/3; clearly frozen inputs.
    parent=root.parents[1]
    previous=parent/"kaggle_connected_wang/20261029t111828z/frozen_checkpoint_verification.json"
    if not previous.exists():raise FileNotFoundError("Frozen checkpoint provenance must be present")
    checks=json.loads(previous.read_text())
    for task,check in checks["tasks"].items():
        p=Path(check["path"]);add("frozen_input_checkpoints/"+task+"/"+p.name,p,check["expected_sha256"])
    manifest=dict(schema="frozen_bridge_comparison_delivery_v1",run_id=root.name,created_at=datetime.now(timezone.utc).isoformat(),
        includes_superseded_attempts=True,superseded_scientific_results_excluded=True,snn_training=False,human_fitting=False,
        account_notebook_wall_seconds=budget,inventory_summary=inventories,
        files={name:dict(bytes=p.stat().st_size,sha256=digest(p)) for name,p in entries.items()})
    size=sum(v["bytes"] for v in manifest["files"].values())
    if shutil.disk_usage(output.parent).free<size+300_000_000:raise OSError("Not enough free space to safely create the archive")
    temp=output.with_suffix(".zip.partial")
    with zipfile.ZipFile(temp,"x",zipfile.ZIP_DEFLATED,compresslevel=5) as archive:
        for name,path in entries.items():archive.write(path,name)
        archive.writestr("delivery_manifest.json",json.dumps(manifest,indent=2)+"\n")
    with zipfile.ZipFile(temp) as archive:
        if archive.testzip():raise ValueError("Archive CRC failed")
    temp.replace(output)
    report=dict(archive=str(output),bytes=output.stat().st_size,sha256=digest(output),files=len(entries),
                published_files=sum(i["files"] for i in inventories),account_notebook_wall_seconds=budget)
    (root/"final_delivery.json").write_text(json.dumps(report,indent=2)+"\n")
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("run-root","prepared-root","output"):p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args();print(json.dumps(package(a.run_root,a.prepared_root,a.output),indent=2))
