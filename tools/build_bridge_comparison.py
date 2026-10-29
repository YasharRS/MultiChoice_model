"""Immutable notebooks for staged frozen-bridge comparisons; no remote mutations."""
from __future__ import annotations
import argparse, ast, base64, hashlib, io, json, math
from datetime import datetime, timezone
from pathlib import Path
import zipfile
import nbformat

if __package__:
    from .build_parallel_vision_jobs import BOOTSTRAP, INPUTS, EXPECTED_CHECKPOINTS, COUNTS, vendor_bundle, DEFAULT_VENDOR_ROOT
    from .prepare_t4_vision_retry import GPU_IMAGE
else:
    from build_parallel_vision_jobs import BOOTSTRAP, INPUTS, EXPECTED_CHECKPOINTS, COUNTS, vendor_bundle, DEFAULT_VENDOR_ROOT
    from prepare_t4_vision_retry import GPU_IMAGE
ROOT=Path(__file__).resolve().parents[1]


def sha(raw): return hashlib.sha256(raw).hexdigest()
def save(path,value): Path(path).write_text(json.dumps(value,indent=2)+"\n",encoding="utf-8")


def source_bundle():
    files={p.relative_to(ROOT).as_posix():p.read_bytes() for directory in ("vision","bridge","decision")
           for p in sorted((ROOT/directory).rglob("*.py")) if p.is_file() and not p.is_symlink()}
    manifest=dict(schema="bridge_comparison_source_v1",files={n:sha(b) for n,b in files.items()},
                  snn_training=False,human_fitting=False)
    stream=io.BytesIO()
    with zipfile.ZipFile(stream,"w",zipfile.ZIP_DEFLATED) as archive:
        for name,raw in files.items(): archive.writestr(name,raw)
        archive.writestr("bundle_manifest.json",json.dumps(manifest,sort_keys=True))
    return stream.getvalue(),manifest


EXTRACT=r'''import time, subprocess, threading, os
from vision.telemetry import GPUMonitor
monitor=GPUMonitor(JOB["kernel_slug"],1,WORKING/"gpu_telemetry").start()
worker=WORKING/"extract_worker.py"
worker.write_text('''+repr('''import json,sys
from pathlib import Path
from vision.regional import run_regional
p=json.loads(Path(sys.argv[1]).read_text())
r=run_regional(p["task"],"/kaggle/input",p["output"],reference=p["reference"],checkpoint_sha256=p["checkpoint_sha256"],deadline=p["deadline"])
raise SystemExit(0 if r["status"]=="complete" else 2)
''')+r''')
payload=WORKING/"extract_payload.json"
payload.write_text(json.dumps(dict(task=JOB["tasks"][0],output=str(WORKING/"regional_features"),
    reference=JOB["extraction_source"],checkpoint_sha256=JOB["expected_checkpoint_sha256"][JOB["tasks"][0]],deadline=DEADLINE)))
env=dict(os.environ,PYTHONPATH=os.pathsep.join([str(CODE_ROOT),str(VENDOR_ROOT)]),OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="1")
job_manifest["status"]="extracting_regional";save_job_manifest()
process=None
try:
    process=subprocess.Popen([sys.executable,"-u",str(worker),str(payload)],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,env=env,text=True)
    def relay():
        with (WORKING/"regional_extract.log").open("w") as stream:
            for line in process.stdout:
                stream.write(line);stream.flush();print(line.rstrip(),flush=True)
    thread=threading.Thread(target=relay,daemon=True);thread.start()
    while process.poll() is None:
        if time.monotonic()>=DEADLINE-300:
            process.terminate();process.wait(timeout=20);break
        time.sleep(2)
    thread.join(timeout=20)
    path=WORKING/"regional_features/regional_feature_manifest.json"
    result=json.loads(path.read_text()) if path.exists() else {}
    if process.returncode or result.get("status")!="complete":
        raise RuntimeError("Regional extraction incomplete: "+result.get("error",str(process.returncode)))
    job_manifest.update(status="complete",regional_manifest_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
except Exception as exc:
    job_manifest.update(status="failed",error=f"{type(exc).__name__}: {exc}")
    raise
finally:
    if process is not None and process.poll() is None:
        process.kill();process.wait()
    monitor.stop();job_manifest.update(ended_at=datetime.now(timezone.utc).isoformat(),wall_seconds=time.monotonic()-STARTED)
    save_job_manifest()
'''


def build_extract(audit_path,run_id=None):
    run_id=run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ").lower()
    out=ROOT/"dist/kaggle_bridge_comparison"/run_id/"extract"
    if out.exists(): raise FileExistsError(out)
    out.mkdir(parents=True)
    raw,source=source_bundle();vendor,vendor_manifest=vendor_bundle(DEFAULT_VENDOR_ROOT)
    (out/"source.zip").write_bytes(raw);(out/"vendor.zip").write_bytes(vendor)
    audit=json.loads(Path(audit_path).read_text());jobs=[]
    for k,account,profile in ((3,"yasharrs","yasharrs"),(4,"yasharrshahir","personal")):
        task=f"{k}class";name=f"regional-{k}choice";folder=out/name;folder.mkdir()
        old=audit["tasks"][task]["provenance"]
        reference=dict(ref=old["ref"],version=old["version"],feature_manifest_sha256=old["feature_manifest_sha256"])
        slug=f"{account}/bridge-x-{k}choice-{run_id}"
        job=dict(job=name,n_choices=k,account=account,profile=profile,tasks=[task],profiles=["v31_reference"],
            stage="vision_wang_compare_extract",run_id=run_id,directory=str(folder),kernel_slug=slug,expected_version_number=1,
            bundle_sha256=sha(raw),vendor_sha256=sha(vendor),expected_input_versions=INPUTS,expected_counts={task:COUNTS[task]},
            expected_checkpoint_sha256={task:EXPECTED_CHECKPOINTS[task]},extraction_source=reference,wall_seconds=900,
            gpu_required=True,requested_machine_shape="NvidiaTeslaP100",account_total_budget_seconds=7200)
        header="import time\nSTARTED=time.monotonic()\nDEADLINE=STARTED+900\nimport json\nJOB=json.loads("+repr(json.dumps(job))+")\nBUNDLE_BASE64="+repr(base64.b64encode(raw).decode())+"\nVENDOR_BASE64="+repr(base64.b64encode(vendor).decode())+"\n"
        cells=[nbformat.v4.new_markdown_cell(f"# Frozen {k}-choice regional first-event extraction\nNo SNN training; exact equality with prior reference events. 15-minute budget includes a five-minute output reserve."),
               nbformat.v4.new_code_cell(header+BOOTSTRAP),nbformat.v4.new_code_cell(EXTRACT)]
        for cell in cells:
            if cell.cell_type=="code": ast.parse(cell.source)
        nb=nbformat.v4.new_notebook(cells=cells,metadata={"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"}})
        path=folder/"regional.ipynb";nbformat.write(nb,path)
        if path.stat().st_size>=950000: raise ValueError("Notebook source too large")
        job["notebook_sha256"]=sha(path.read_bytes())
        metadata=dict(id=slug,title=slug.split("/")[1],code_file=path.name,language="python",kernel_type="notebook",
            is_private=True,enable_gpu=True,enable_tpu=False,enable_internet=True,
            dataset_sources=[f"{v['owner']}/{n}" for n,v in INPUTS.items()],competition_sources=[],
            kernel_sources=[reference["ref"]+"/"+str(reference["version"])],machine_shape="NvidiaTeslaP100",
            docker_image=GPU_IMAGE,docker_image_pinning_type="original")
        save(folder/"kernel-metadata.json",metadata);save(folder/"job-spec.json",job);jobs.append(job)
    manifest=dict(schema="parallel_vision_jobs_v1",stage="vision_wang_compare_extract",run_id=run_id,jobs=jobs,source_manifest=source)
    save(out/"jobs_manifest.json",manifest)
    state_root=ROOT.parent/"work/kaggle_bridge_comparison"/run_id/"extract";state_root.mkdir(parents=True)
    return out/"jobs_manifest.json",state_root/"deployment.json"


def _gpu_sources():
    if __package__:
        from .build_wang_jobs import BOOTSTRAP as boot, EXECUTE as execute
    else:
        from build_wang_jobs import BOOTSTRAP as boot, EXECUTE as execute
    boot=boot.replace('WORKING / "wang_outputs"','WORKING / "comparison_outputs"').replace('vision_connected=False','vision_connected=True')
    start=execute.index("    worker.write_text('''");end=execute.index('    job_manifest["status"]',start)
    worker='''import json,sys
from pathlib import Path
from bridge.compare_runner import run_stage
r=json.loads(Path(sys.argv[1]).read_text());j=r["job"]
result=run_stage(j,"/kaggle/input",r["output_dir"],r["deadline"],Path(r["code_root"])/"validation_evidence/timed")
raise SystemExit(0 if result.get("status")=="complete" else 2)
'''
    execute=execute[:start]+"    worker.write_text("+repr(worker)+")\n"+execute[end:]
    execute=execute.replace("wang_pilot_outputs.zip","bridge_comparison_outputs.zip")
    ast.parse(boot);ast.parse(execute)
    return boot,execute


def build_gpu(run_id,stage,*,eligible_tasks=None,attempt=None,calibration_stage="calibrate"):
    """Prepare only scientifically eligible calibration/TEST jobs, never submit."""
    if stage not in ("calibrate","test"):raise ValueError(stage)
    if __package__:
        from .build_connected_wang_jobs import payload_bundle
        from .build_wang_jobs import PACKAGES,REFERENCE_SHA256
    else:
        from build_connected_wang_jobs import payload_bundle
        from build_wang_jobs import PACKAGES,REFERENCE_SHA256
    base=ROOT.parent/"work/kaggle_bridge_comparison"/run_id
    ext=json.loads((ROOT/"dist/kaggle_bridge_comparison"/run_id/"extract/jobs_manifest.json").read_text())
    ext_state=json.loads((base/"extract/deployment.json").read_text())
    stage_directory=stage+("-"+attempt if attempt else "")
    out=ROOT/"dist/kaggle_bridge_comparison"/run_id/stage_directory
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True);boot,execute=_gpu_sources();jobs=[];blocked=[];source_manifests={}
    for old_job in ext["jobs"]:
        k=old_job["n_choices"];task=f"{k}class";account=old_job["account"];profile=old_job["profile"]
        if eligible_tasks and task not in eligible_tasks:continue
        cpu_path=base/"cpu"/task/"report.json";cpu=json.loads(cpu_path.read_text())
        if not cpu.get("nominees"):
            blocked.append(dict(task=task,reason="No CPU-eligible family"));continue
        inv=json.loads((base/"extract/artifact_inventory"/(old_job["job"]+".json")).read_text())
        if not inv.get("backup_complete") or ext_state["jobs"][old_job["job"]]["status"]!="COMPLETE":raise ValueError("Regional source not certified complete")
        entries={f["name"]:f for f in inv["files"]}
        remote_extract=json.loads(Path(entries["remote_job_manifest.json"]["local_path"]).read_text())
        prior_seconds=float(remote_extract["wall_seconds"])
        prior_attempts=[]
        for previous in (ROOT/"dist/kaggle_bridge_comparison"/run_id).glob("calibrate*/jobs_manifest.json"):
            for prior in json.loads(previous.read_text())["jobs"]:
                if prior["n_choices"]!=k:continue
                inventory_path=base/previous.parent.name/"artifact_inventory"/(prior["job"]+".json")
                if not inventory_path.exists():continue
                prior_inventory=json.loads(inventory_path.read_text())
                if not prior_inventory.get("backup_complete"):raise ValueError("Prior GPU attempt is not terminal and fully preserved")
                remote=next(f for f in prior_inventory["files"] if f["name"]=="remote_job_manifest.json")
                used=float(json.loads(Path(remote["local_path"]).read_text())["notebook_wall_seconds"])
                prior_seconds+=used;prior_attempts.append(dict(ref=prior["kernel_slug"],version=1,wall_seconds=used,status=prior_inventory["session_status"]))
        regional=entries["regional_features/regional_feature_manifest.json"]
        regional_source=dict(ref=old_job["kernel_slug"],version=1,manifest_sha256=regional["sha256"])
        selection_source=None
        if stage=="calibrate":
            raw,source,_=payload_bundle(ROOT.parent/"work/wang_local_validation_timed_inputs",ROOT.parent/"work/wang_timed_input_validation",k)
            with zipfile.ZipFile(io.BytesIO(raw)) as archive:files={n:archive.read(n) for n in archive.namelist() if n!="source_manifest.json"}
            for nominee in cpu["nominees"]:
                reference=Path(nominee["cpu_reference_path"])
                if sha(reference.read_bytes())!=nominee["cpu_reference_sha256"]:raise ValueError("CPU reference changed")
                files["validation_evidence/cpu_reference/"+reference.name]=reference.read_bytes()
                model_path=Path(nominee["model_path"])
                if sha(model_path.read_bytes())!=nominee["model_sha256"]:raise ValueError("Nominated CPU model changed")
                files["validation_evidence/cpu_models/"+nominee["id"]+".npz"]=model_path.read_bytes()
                files["validation_evidence/cpu_models/"+nominee["id"]+".json"]=model_path.with_suffix(".json").read_bytes()
            source["files"]={n:sha(b) for n,b in sorted(files.items())}
            stream=io.BytesIO()
            with zipfile.ZipFile(stream,"w",zipfile.ZIP_DEFLATED) as archive:
                for n,b in sorted(files.items()):archive.writestr(n,b)
                archive.writestr("source_manifest.json",json.dumps(source,sort_keys=True))
            raw=stream.getvalue()
        else:
            cal_jobs=json.loads((ROOT/"dist/kaggle_bridge_comparison"/run_id/calibration_stage/"jobs_manifest.json").read_text())
            cal=next(j for j in cal_jobs["jobs"] if j["n_choices"]==k)
            state=json.loads((base/calibration_stage/"deployment.json").read_text())["jobs"][cal["job"]]
            inventory=json.loads((base/calibration_stage/"artifact_inventory"/(cal["job"]+".json")).read_text())
            if state["status"]!="COMPLETE" or not inventory.get("backup_complete"):raise ValueError("Calibration not fully backed up")
            proof_path=base/calibration_stage/"verified_comparison/comparison.json"
            if not proof_path.exists():raise ValueError("Independent raw-output verification is required before TEST preparation")
            proof=json.loads(proof_path.read_text())
            if proof.get("status")!="verified" or proof["deployment_sha256"]!=sha((base/calibration_stage/"deployment.json").read_bytes()):
                raise ValueError("Independent calibration verification is missing or stale")
            verified=next(j for j in proof["jobs"] if j["task"]==task)
            if verified["status"]!="verified" or verified["inventory_sha256"]!=sha((base/calibration_stage/"artifact_inventory"/(cal["job"]+".json")).read_bytes()):
                raise ValueError("Verified calibration inventory changed")
            sel_entry=next(f for f in inventory["files"] if f["name"]=="comparison_outputs/selection.json")
            selection=json.loads(Path(sel_entry["local_path"]).read_text())
            if not selection["technical_gate_passed"]:
                blocked.append(dict(task=task,reason="TRAIN technical gate failed",selection=selection));continue
            raw=Path(cal["bundle_path"]).read_bytes()
            if sha(raw)!=cal["bundle_sha256"]:raise ValueError("Immutable calibration code changed")
            with zipfile.ZipFile(io.BytesIO(raw)) as archive:source=json.loads(archive.read("source_manifest.json"))
            selection_source=dict(ref=cal["kernel_slug"],version=1,selection_sha256=sel_entry["sha256"])
            if 7200-prior_seconds<=600:
                blocked.append(dict(task=task,reason="Insufficient remaining account budget"));continue
        bundle=out/f"source_K{k}.zip";bundle.write_bytes(raw);source_manifests[str(k)]=source
        name=f"{stage_directory}-{k}choice";folder=out/name;folder.mkdir();slug=f"{account}/bridge-{'c' if stage=='calibrate' else 't'}{'2' if attempt else ''}-{k}choice-{run_id}"
        nominees=[dict({key:n.get(key) for key in ("id","family","representation","temporal","alpha","parameters","cpu_reference_sha256")},cpu_model_sha256=n["model_sha256"]) for n in cpu["nominees"]]
        job=dict(job=name,n_choices=k,account=account,profile=profile,tasks=[task],profiles=["v31_reference"],
            stage="vision_wang_compare_"+stage,comparison_stage=stage,run_id=run_id,directory=str(folder),kernel_slug=slug,
            expected_version_number=1,expected_input_versions={},expected_checkpoint_sha256={task:EXPECTED_CHECKPOINTS[task]},
            expected_counts={task:COUNTS[task]},regional_source=regional_source,selection_source=selection_source,
            bundle_path=str(bundle),bundle_sha256=sha(raw),original_reference_sha256=REFERENCE_SHA256,seed=1729,
            packages=[*PACKAGES,*( ["scipy==1.15.3"] if stage=="calibrate" else [])],
            wall_seconds=min(3600,math.floor(7200-prior_seconds-(2700 if stage=="calibrate" else 0))),prior_gpu_wall_seconds=prior_seconds,
            prior_gpu_attempts=prior_attempts,
            cpu_selection=dict(split=cpu["split"],nominees=nominees,cpu_report_sha256=sha(cpu_path.read_bytes())),
            gpu_required=True,requested_machine_shape="NvidiaTeslaP100",scientific_preflight=dict(eligible=True))
        header="import json\nJOB=json.loads("+repr(json.dumps(job))+")\nBUNDLE_BASE64="+repr(base64.b64encode(raw).decode())+"\n"
        nb=nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell(f"# Frozen {k}-choice connector {stage}\nClean TRAIN only for selection. Full 2,000-neuron circuits. No SNN training or human fitting."),
             nbformat.v4.new_code_cell(header+boot),nbformat.v4.new_code_cell(execute)],metadata={"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"}})
        for cell in nb.cells:
            if cell.cell_type=="code":ast.parse(cell.source)
        path=folder/"comparison.ipynb";nbformat.write(nb,path)
        if path.stat().st_size>=950000:raise ValueError("Notebook exceeds safe Kaggle source cap")
        job["notebook_sha256"]=sha(path.read_bytes())
        sources=[regional_source["ref"]+"/1"]
        if selection_source:sources.append(selection_source["ref"]+"/1")
        metadata=dict(id=slug,title=slug.split("/")[1],code_file=path.name,language="python",kernel_type="notebook",is_private=True,
            enable_gpu=True,enable_tpu=False,enable_internet=True,dataset_sources=[],competition_sources=[],kernel_sources=sources,
            machine_shape="NvidiaTeslaP100",docker_image=GPU_IMAGE,docker_image_pinning_type="original")
        save(folder/"job-spec.json",job);save(folder/"kernel-metadata.json",metadata);jobs.append(job)
    manifest=dict(schema="parallel_vision_jobs_v1",stage="vision_wang_compare_"+stage,run_id=run_id,jobs=jobs,blocked=blocked,source_manifests=source_manifests)
    save(out/"jobs_manifest.json",manifest);(base/stage_directory).mkdir(parents=True,exist_ok=True)
    return out/"jobs_manifest.json",base/stage_directory/"deployment.json"


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--stage",choices=("extract","calibrate","test"),default="extract")
    p.add_argument("--audit",type=Path);p.add_argument("--run-id");p.add_argument("--attempt");p.add_argument("--calibration-stage",default="calibrate")
    a=p.parse_args()
    if a.stage=="extract":
        if a.audit is None:p.error("--audit is required for extraction")
        paths=build_extract(a.audit,a.run_id)
    else:
        if not a.run_id:p.error("--run-id is required for an existing comparison")
        paths=build_gpu(a.run_id,a.stage,attempt=a.attempt,calibration_stage=a.calibration_stage)
    print(json.dumps(dict(zip(("jobs","state"),map(str,paths))),indent=2))
