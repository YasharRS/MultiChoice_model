"""Create a self-contained current-code snapshot, separate from submitted bundles.

Includes source/tests/tools, prepared immutable notebooks/bundles, and synthetic
CPU gate reports. Does not include credentials, vision weights, feature arrays,
or raw human observations. An extracted CLI import smoke is required to finish.
"""
from __future__ import annotations
import argparse
import ast
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import zipfile


def digest(data):return hashlib.sha256(data).hexdigest()


def audit_imports(entries):
    """Check static local absolute and relative imports in the packaged tree."""
    root="Multichoice_model/"
    sources={name[len(root):]:value for name,value in entries.items() if name.startswith(root) and name.endswith(".py")}
    modules={path[:-3].replace("/",".") for path in sources}
    packages={name[:-9] for name in modules if name.endswith(".__init__")}
    namespaces={path.split("/")[0] for path in sources}
    checked=0;missing=[]
    def exists(module):
        return module in modules or module in packages or any(n.startswith(module+".") for n in modules)
    for path,raw in sources.items():
        package=path.rsplit("/",1)[0].replace("/",".") if "/" in path else ""
        for node in ast.walk(ast.parse(raw.decode("utf-8-sig"),filename=path)):
            if isinstance(node,ast.Import):targets=[a.name for a in node.names]
            elif isinstance(node,ast.ImportFrom):
                if node.level:
                    base=package.split(".")
                    base=base[:len(base)-node.level+1]
                    module=".".join(base+([node.module] if node.module else []))
                    # ``from . import name`` may reference an __init__ re-export,
                    # rather than a submodule named after that public function.
                    targets=[module]
                else:targets=[node.module or ""]
            else:continue
            for module in targets:
                # A bare fallback import can resolve beside its tools script.
                beside=package+"."+module if package else module
                if module.split(".")[0] in namespaces or exists(beside):
                    checked+=1
                    if not exists(module) and not exists(beside):missing.append(dict(file=path,module=module))
    if missing:raise ValueError("Missing transitive local imports: "+json.dumps(missing))
    return dict(local_imports_checked=checked,missing=[])


def build(repo,run_root,jobs_path,output,python_exe):
    repo,run_root,jobs_path,output=map(lambda p:Path(p).resolve(),(repo,run_root,jobs_path,output))
    if output.exists():raise ValueError("Never overwrite an existing code snapshot")
    delivery=run_root/"current_code_delivery.json"
    if delivery.exists():raise ValueError("Current code delivery already exists; choose a new explicit delivery before rebuilding")
    jobs=json.loads(jobs_path.read_text());run_id=jobs["run_id"]
    entries={}
    def add(name,raw):
        if name in entries:raise ValueError("Duplicate archive entry: "+name)
        entries[name]=raw
    # All current local tools are small source files. Including all avoids brittle
    # hand-maintained dependency lists for dashboard/collector/build fallbacks.
    for directory in ("bridge","decision","behavioral","vision","tools","tests"):
        for path in sorted((repo/directory).rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts and path.suffix.lower() in (".py",".ps1",".txt",".md",".html",".css",".js"):
                add("Multichoice_model/"+path.relative_to(repo).as_posix(),path.read_bytes())
    for filename in ("README.md","BRIDGE_README.txt","BRIDGE_COMPARISON_README.txt","VISION_README.md","FAST_VISION_JOBS.md", "requirements-vision.txt","requirements-wang.txt","requirements-bridge.txt","pytest.ini"):
        path=repo/filename
        if path.is_file():add("Multichoice_model/"+filename,path.read_bytes())
    comparison=jobs.get("stage","").startswith("vision_wang_compare")
    prepared=jobs_path.parent.parent if comparison else jobs_path.parent
    for path in sorted(prepared.rglob("*")):
        if path.is_file() and path.suffix.lower() in (".json",".ipynb",".zip") and not path.name.endswith(".lock"):
            add("prepared_run/"+path.relative_to(prepared).as_posix(),path.read_bytes())
    bundles=[]
    for job in jobs["jobs"]:
        bundle=Path(job["bundle_path"]);raw=bundle.read_bytes()
        if digest(raw)!=job["bundle_sha256"]:raise ValueError("Prepared immutable source bundle changed")
        with zipfile.ZipFile(bundle) as archive:
            source=json.loads(archive.read("source_manifest.json"))
            if source!=jobs["source_manifests"][str(job["n_choices"])]:raise ValueError("Prepared source manifest changed")
            for name,sha in source["files"].items():
                if digest(archive.read(name))!=sha:raise ValueError("Immutable source entry changed: "+name)
            for name in ("validation_evidence/original_report.json","validation_evidence/timed/report.json","validation_evidence/timed/reference_manifest.json"):
                add(f"local_validation/K{job['n_choices']}/"+name.rsplit("/",1)[-1] if "original" not in name else
                    f"local_validation/K{job['n_choices']}/original_report.json",archive.read(name))
        bundles.append(dict(n_choices=job["n_choices"],sha256=digest(raw),bytes=len(raw),unchanged=True))
    dependency=audit_imports(entries)
    # Exclude data by construction. Catch accidentally embedded long Kaggle tokens
    # in textual sources (regex definitions in source do not match this pattern).
    import re
    for name,raw in entries.items():
        if name.endswith((".py",".txt",".json",".ipynb",".ps1")) and re.search(rb"KGAT_[A-Za-z0-9_-]{20,}",raw):
            raise ValueError("Credential-like literal in selected source: "+name)
    readme=("CURRENT CONNECTED VISION/WANG CODE SNAPSHOT\n\n"
        "Current collector includes explicit JSON-list parsing and regression tests. The supplied immutable prepared_run bundles and notebooks "
        "remain the exact submitted source; current post-processing helpers are a separate snapshot.\n"
        "No credentials, raw human observations, vision weights, or image-feature arrays are included.\n"
        "Install Multichoice_model/requirements-wang.txt for the collector/plotter runtime. Rebuilding notebooks also needs nbformat; "
        "remote deployment tools need the user's separately configured Kaggle SDK/account credentials.\n"
        "Collector inputs (jobs/state, exact-version backups, frozen event caches, pooling audit) are in the separate results delivery.\n"
        "From Multichoice_model: python tools/collect_connected_wang_results.py --help; python tools/plot_connected_wang_results.py --help.\n")
    if comparison:
        readme += ("\nFROZEN CONNECTOR COMPARISON\n"
            "See Multichoice_model/BRIDGE_COMPARISON_README.txt for the executed protocol. "
            "CPU fitting additionally uses requirements-bridge.txt in a separate environment. "
            "The GPU source bundles are immutable snapshots; current collectors/plotters are separate post-processing code.\n"
            "Use tools/collect_bridge_comparison.py, tools/plot_bridge_comparison.py and tools/review_bridge_comparison.py. "
            "The separate results archive contains canonical published files, CPU fit caches, exact-version inventories and verified comparisons. "
            "Original absolute file paths are retained as provenance; a relocated workspace needs its paths resolved to the corresponding canonical archived files. "
            "Do not edit scientific values or hashes to relocate a run.\n")
    add("CURRENT_CODE_README.txt",readme.encode())
    manifest=dict(schema="current_connected_code_snapshot_v1",run_id=run_id,created_at=datetime.now(timezone.utc).isoformat(),
        dependency_audit=dependency,immutable_prepared_bundles=bundles,contains_credentials=False,contains_raw_human_data=False,
        files={name:dict(bytes=len(raw),sha256=digest(raw)) for name,raw in sorted(entries.items())})
    add("current_code_manifest.json",(json.dumps(manifest,indent=2)+"\n").encode())
    output.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(output,"x",zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for name,raw in sorted(entries.items()):archive.writestr(name,raw)
    with zipfile.ZipFile(output) as archive:
        if archive.testzip() is not None:raise ValueError("Code archive CRC check failed")
        for name,spec in manifest["files"].items():
            if digest(archive.read(name))!=spec["sha256"]:raise ValueError("Code archive content hash mismatch")
        extract=run_root/"current_code_smoke"
        if extract.exists():raise ValueError("Smoke extraction must be fresh")
        extract.mkdir(parents=True)
        archive.extractall(extract)
    wrapper='''import pathlib,runpy,sys
script=pathlib.Path(sys.argv[1]).resolve();original=pathlib.Path(sys.argv[2]).resolve()
sys.argv=[str(script),"--help"];sys.path.insert(0,str(script.parent))
assert all(not pathlib.Path(p).resolve().is_relative_to(original) for p in sys.path if p)
try: runpy.run_path(str(script),run_name="__main__")
except SystemExit as exc:
 if exc.code not in (0,None):raise
for module in list(sys.modules.values()):
 path=getattr(module,"__file__",None)
 if path and pathlib.Path(path).resolve().is_relative_to(original):raise RuntimeError("Original repository imported: "+path)
print("EXTRACTED_IMPORT_SMOKE_OK")
'''
    env=os.environ.copy();env["PYTHONPATH"]="";env["PYTHONNOUSERSITE"]="1"
    smoke={}
    for name in (("collect_bridge_comparison","plot_bridge_comparison","review_bridge_comparison") if comparison else ("collect_connected_wang_results","plot_connected_wang_results")):
        script=extract/"Multichoice_model/tools"/(name+".py")
        result=subprocess.run([str(python_exe),"-c",wrapper,str(script),str(repo)],cwd=extract,env=env,
                              capture_output=True,text=True,timeout=60)
        log=extract/(name+"_help.txt");log.write_text(result.stdout+result.stderr,encoding="utf-8")
        if result.returncode or "EXTRACTED_IMPORT_SMOKE_OK" not in result.stdout:
            raise RuntimeError("Extracted CLI smoke failed: "+name+"\n"+result.stderr)
        smoke[name]=dict(return_code=result.returncode,log=str(log),log_sha256=digest(log.read_bytes()),original_repository_imported=False)
    metadata=dict(schema="current_connected_code_delivery_v1",run_id=run_id,archive=str(output),sha256=digest(output.read_bytes()),
        bytes=output.stat().st_size,file_count=len(entries),crc_verified=True,content_sha256_verified=True,
        dependency_audit=dependency,immutable_prepared_bundles=bundles,smoke=smoke,
        excludes=["credentials","raw human observations","vision weights","feature arrays","compiled binaries","Python caches"],
        created_at=datetime.now(timezone.utc).isoformat(),previous_implementation_delivery_unchanged=True)
    delivery.write_text(json.dumps(metadata,indent=2)+"\n",encoding="utf-8")
    return metadata


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("repo","run-root","jobs","output","python"):parser.add_argument("--"+name,type=Path,required=True)
    args=parser.parse_args()
    result=build(args.repo,args.run_root,args.jobs,args.output,args.python)
    print(json.dumps(result,indent=2))
