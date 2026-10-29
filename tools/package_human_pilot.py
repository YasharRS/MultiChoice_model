"""An independent hash-verified local snapshot; never uploads human data."""
from __future__ import annotations
import argparse,hashlib,json,sys,zipfile,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha

def readable(path):
    path=Path(path).resolve()
    if os.name=="nt" and not str(path).startswith("\\\\?\\"):path=Path("\\\\?\\"+str(path))
    return path

def package(root,output):
    root=Path(root).resolve();output=Path(output).resolve();files={}
    if output.exists() or output.with_suffix(".partial").exists():raise FileExistsError(output)
    def add(path,name):
        path=readable(path)
        if path.is_file():
            if name in files and files[name]!=path:raise ValueError("Archive path collision")
            files[name]=path
    def tree(path,prefix):
        path=readable(path)
        for p in path.rglob("*"):
            if p.is_file() and p.resolve().is_relative_to(path) and not any(n in {"__pycache__",".pytest_cache"} for n in p.parts) and not p.name.endswith((".tmp",".lock",".pyc")):
                add(p,prefix+"/"+p.relative_to(path).as_posix())
    tree(root,"run")
    tree(ROOT/"dist/kaggle_human_pilot"/root.name,"prepared")
    tree(ROOT/"behavioral/pilot","code/behavioral/pilot")
    for name in ("behavioral/__init__.py","behavioral/contract.py","requirements-human-pilot.txt","requirements-wang.txt","HUMAN_PILOT_README.md",
                 "tests/test_human_pilot.py","tests/test_wang_watcher.py"):
        add(ROOT/name,"code/"+name)
    for name in ("build_human_pilot.py","collect_human_pilot.py","check_human_pilot_local.py","report_human_pilot.py","package_human_pilot.py",
                 "kaggle_parallel_vision.py","vision_artifacts.py","monitor_bridge_comparison.py","watch_kaggle_wang.py","watch_kaggle_vision.py",
                 "deduplicate_project_archives.py","run_human_pilot_workflow.py"):
        add(ROOT/"tools"/name,"code/tools/"+name)
    # These certified nested dependencies retain all prior code, caches, models,
    # validation and neural reference outputs without making duplicate temp trees.
    downloads=Path.home()/"Downloads"
    dependencies={"bridge_comparison_results_20261029t130700z.zip":"90d8ea7916738928c0ebf42032baf8e7d564f928a7b769f631ccdf3b55cf29d7",
                  "bridge_comparison_code_20261029t130700z.zip":"bf7f41229f43e88196ec0c876029019ddfcb566b91212d6518144e6adfb06984"}
    for name,digest in dependencies.items():
        path=downloads/name
        if not path.exists() or sha(path)!=digest:raise ValueError("Required certified dependency missing/different: "+name)
        add(path,"dependencies/"+name)
    checkpoint_root=ROOT.parent/"work/dataset_directory_review_20261026/content/multi-choice"
    checkpoints={"W_4-class_V1/saved_l3.net":"62d5b9ba66ed2aeee618247a32ed1d31f5d2fa3d7eb3e0b3a2e897d987178be7",
        "gray_noise_robust_3-class/gray_noise_robust_3-class/gray_noise_robust_v9_fresh_aggressive/checkpoints/saved_l3_robust.net":"464435a46972290e7a4692b1c23d99f43355c738846de4192ea80ddcdd5eb19e"}
    for name,digest in checkpoints.items():
        path=(checkpoint_root/name).resolve()
        if os.name=="nt" and len(str(path))>=260:path=Path("\\\\?\\"+str(path))
        if sha(path)!=digest:raise ValueError("Frozen SNN checkpoint changed")
        add(path,"dependencies/checkpoints/"+name)
    records=[];temporary=output.with_suffix(".partial")
    output.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(temporary,"x",zipfile.ZIP_DEFLATED,compresslevel=5,allowZip64=True) as archive:
        for name,path in sorted(files.items()):
            record=dict(name=name,bytes=path.stat().st_size,sha256=sha(path));records.append(record)
            archive.write(path,name,compress_type=zipfile.ZIP_STORED if path.suffix==".zip" else zipfile.ZIP_DEFLATED)
        report=read(root/"report/status.json")
        manifest=dict(schema="human_pilot_preservation_v1",run_id=root.name,scientific_status=report,
                      payload_files=len(records),payload_bytes=sum(r["bytes"] for r in records),files=records)
        archive.writestr("manifest.json",json.dumps(manifest,indent=2)+"\n")
        archive.writestr("README.txt","Local human pilot snapshot. Read run/report/overview.md and code/HUMAN_PILOT_README.md.\n"
            "Scientific completion is stated in manifest.json; an archive does not imply GPU or fitting completion.\n"
            "Original absolute paths are provenance. Nested dependencies contain the previous validated pipeline.\n"
            "Human observations are private local data and must not be uploaded with GPU notebooks.\n")
    with zipfile.ZipFile(temporary) as archive:
        for record in records:
            with archive.open(record["name"]) as stream:
                if hashlib.file_digest(stream,"sha256").hexdigest()!=record["sha256"]:raise ValueError("Archive payload differs")
    temporary.replace(output)
    proof=dict(path=str(output),bytes=output.stat().st_size,sha256=sha(output),payload_files=len(records),all_payload_hashes_verified=True,
               scientific_complete=report["complete"])
    write(output.with_suffix(".preservation.json"),proof);return proof

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--run-root",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();print(json.dumps(package(a.run_root,a.output)))
