"""Prepare private frozen Vision→Wang jobs after actual pooling preflight."""
from __future__ import annotations
import argparse
import ast
import base64
import copy
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import zipfile

import nbformat as nbf

if __package__:
    from .build_wang_jobs import BOOTSTRAP, EXECUTE, PACKAGES, REFERENCE_SHA256
    from .prepare_t4_vision_retry import GPU_IMAGE
else:
    from build_wang_jobs import BOOTSTRAP, EXECUTE, PACKAGES, REFERENCE_SHA256
    from prepare_t4_vision_retry import GPU_IMAGE

ROOT=Path(__file__).resolve().parents[1]


def digest(raw):return hashlib.sha256(raw).hexdigest()


def payload_bundle(original_evidence,timed_evidence,k):
    original_evidence,timed_evidence=Path(original_evidence),Path(timed_evidence)
    original=json.loads((original_evidence/"report.json").read_text())
    timed=json.loads((timed_evidence/"report.json").read_text())
    reference=json.loads((timed_evidence/"reference_manifest.json").read_text())
    if not original.get("passed") or not original["cases"]["2"]["supplied_script_vs_dense"]["passed"]:
        raise ValueError("Full literal-source CPU fidelity gate must pass before deployment")
    if not timed.get("passed") or not timed.get("cases",{}).get(str(k),{}).get("passed"):
        raise ValueError("The assigned timed-input CPU gate must pass")
    files={path.relative_to(ROOT).as_posix():path.read_bytes() for directory in ("decision","bridge")
           for path in sorted((ROOT/directory).rglob("*.py")) if path.is_file() and not path.is_symlink()}
    if digest(files["decision/reference/wang-2002.py"])!=REFERENCE_SHA256:raise ValueError("Preserved reference changed")
    for report in (original,timed):
        for name,sha in report["source_hashes"].items():
            if digest(files.get("decision/"+name,b""))!=sha:raise ValueError("Numerical evidence belongs to another source: "+name)
    if (reference["source_hashes"]!=timed["source_hashes"] or
        reference["local_report_sha256"]!=digest((timed_evidence/"report.json").read_bytes())):
        raise ValueError("Timed reference manifest/report binding failed")
    files["validation_evidence/original_report.json"]=(original_evidence/"report.json").read_bytes()
    files["validation_evidence/timed/report.json"]=(timed_evidence/"report.json").read_bytes()
    scoped=copy.deepcopy(reference);scoped["cases"]={str(k):reference["cases"][str(k)]}
    files["validation_evidence/timed/reference_manifest.json"]=json.dumps(scoped,sort_keys=True).encode()
    for entry in scoped["cases"][str(k)]["files"].values():
        path=(timed_evidence/entry["path"]).resolve()
        if not path.is_relative_to(timed_evidence.resolve()) or digest(path.read_bytes())!=entry["sha256"]:
            raise ValueError("Timed fixture bytes changed")
        files["validation_evidence/timed/"+entry["path"]]=path.read_bytes()
    manifest=dict(schema="connected_wang_source_v1",source_reference_sha256=REFERENCE_SHA256,
        contains_human_data=False,contains_vision_weights=False,
        files={name:digest(data) for name,data in sorted(files.items())})
    shared=digest(json.dumps({name:sha for name,sha in manifest["files"].items()
                            if name.startswith(("decision/","bridge/"))},sort_keys=True).encode())
    stream=io.BytesIO()
    with zipfile.ZipFile(stream,"w",zipfile.ZIP_DEFLATED) as archive:
        for name,data in sorted(files.items()):
            info=zipfile.ZipInfo(name,(1980,1,1,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED;archive.writestr(info,data)
        archive.writestr("source_manifest.json",json.dumps(manifest,sort_keys=True))
    return stream.getvalue(),manifest,shared


def notebook_sources():
    bootstrap=(BOOTSTRAP.replace('WORKING / "wang_outputs"','WORKING / "connected_outputs"')
        .replace('schema="wang_gpu_job_v1"','schema="connected_wang_job_v1"')
        .replace('vision_connected=False','vision_connected=True'))
    execute=EXECUTE
    start=execute.index("    worker.write_text('''")
    end=execute.index("    job_manifest[\"status\"]",start)
    worker='''    worker.write_text(\'''import json, sys
from pathlib import Path
from decision.config import WangConfig
from bridge.runner import run_connected
r=json.loads(Path(sys.argv[1]).read_text());j=r["job"]
config=WangConfig(n_choices=j["n_choices"],batch_size=20,seed=j["seed"],stim_on_ms=50,stim_off_ms=550)
result=run_connected(config,"/kaggle/input",r["output_dir"],deadline=r["deadline"],
    provenance={"run_id":j["run_id"],"ref":j["kernel_slug"],"version":1,
        "bundle_sha256":j["bundle_sha256"],"shared_code_sha256":j["shared_code_sha256"],
        "source_reference_sha256":j["original_reference_sha256"],"extraction_source":j["extraction_source"]},
    validation_evidence={"reference_dir":str(Path(r["code_root"])/"validation_evidence/timed")})
raise SystemExit(0 if result.get("status")=="complete" else 2)
\''')
'''
    execute=execute[:start]+worker+execute[end:]
    execute=execute.replace('result.get("config", {}).get("n_choices")','result.get("config", {}).get("n_choices")')
    execute=execute.replace('len(result.get("conditions", []))','len(result.get("stages_complete", []))')
    execute=execute.replace('result.get("condition_total")','result.get("stage_total")')
    execute=execute.replace('wang_pilot_outputs.zip','connected_wang_outputs.zip')
    ast.parse(bootstrap);ast.parse(execute)
    if "run_pilot" in execute or "run_connected" not in execute:raise ValueError("Incorrect connected worker bootstrap")
    return bootstrap,execute


def build(original_evidence,timed_evidence,pooling_audit,run_id=None,output_root=None):
    run_id=run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ").lower()
    destination=Path(output_root or ROOT/"dist/kaggle_connected_wang"/run_id).resolve()
    if destination.exists():raise FileExistsError("Never replace a prepared/submitted baseline")
    audit=json.loads(Path(pooling_audit).read_text())
    bootstrap,execute=notebook_sources();jobs=[];manifests={}
    destination.mkdir(parents=True)
    for k,account,profile in ((3,"yasharrs","yasharrs"),(4,"yasharrshahir","personal")):
        task=f"{k}class";info=audit["tasks"][task]
        valid_methods=[method for method in ("sum","globalmax") if all(
            next(case for case in info["cases"] if case["role"]==role and case["method"]==method)["eligible"]
            for role in ("calibration_fit","all_clean_train"))]
        eligible=bool(valid_methods)
        raw,source,shared=payload_bundle(original_evidence,timed_evidence,k)
        bundle=destination/f"connected_source_K{k}.zip";bundle.write_bytes(raw)
        manifests[str(k)]=source
        name=f"connected-{k}choice-gpu";folder=destination/name;folder.mkdir()
        slug=f"{account}/vision-wang-{k}choice-{run_id}"
        extraction=dict(ref=info["provenance"]["ref"],version=info["provenance"]["version"],
            feature_manifest_sha256=info["provenance"]["feature_manifest_sha256"])
        job=dict(job=name,account=account,profile=profile,n_choices=k,tasks=[task],profiles=["v31_reference"],
            stage="vision_wang_bridge",run_id=run_id,directory=str(folder),kernel_slug=slug,expected_version_number=1,
            expected_input_versions={},expected_checkpoint_sha256={task:info["provenance"]["checkpoint_sha256"]},
            expected_parameter_sha256={task:info["provenance"]["parameter_sha256"]},
            expected_counts={task:info["provenance"]["counts"]},classes=info["classes"],
            extraction_source=extraction,bundle_path=str(bundle),bundle_sha256=digest(raw),shared_code_sha256=shared,
            original_reference_sha256=REFERENCE_SHA256,packages=PACKAGES,seed=1729,wall_seconds=3600,batch_size=20,
            conditions_expected=3,gpu_required=True,requested_machine_shape="NvidiaTeslaP100",
            scientific_preflight=dict(eligible=eligible,valid_methods=valid_methods,status=info["status"],
                pooling_audit_sha256=digest(Path(pooling_audit).read_bytes()),
                missing_classes=sorted({missing for case in info["cases"] for missing in case["missing_classes"]})),
            execution=dict(vision_connected=True,snn_training=False,human_fitting=False,n_neurons_per_trial=2000,
                           dt_ms=.1,duration_ms=3000,stimulus_window_ms=[50,550],float_dtype="float64"))
        metadata=dict(id=slug,title=slug.split("/")[1],code_file="connected_wang.ipynb",language="python",kernel_type="notebook",
            is_private=True,enable_gpu=True,enable_tpu=False,enable_internet=True,dataset_sources=[],competition_sources=[],
            kernel_sources=[extraction["ref"]+"/"+str(extraction["version"])],machine_shape="NvidiaTeslaP100",
            docker_image=GPU_IMAGE,docker_image_pinning_type="original")
        notebook=nbf.v4.new_notebook(metadata={"kernelspec":dict(display_name="Python 3",language="python",name="python3")})
        notebook.cells=[nbf.v4.new_markdown_cell(f"# Frozen Vision → {k}-choice full-spiking Wang\n\n"
            "Verified first-event features; TRAIN-only selective pooling/gain; 500 ms assumed evidence embedding. "
            "No SNN training, classifier evidence or human fitting. One-hour CUDA-only budget. "
            "An empty class population is a scientific preflight stop, never silently replaced."),
            nbf.v4.new_code_cell("import json\nJOB=json.loads("+repr(json.dumps(job))+")\nBUNDLE_BASE64="+repr(base64.b64encode(raw).decode())+"\n"+bootstrap),
            nbf.v4.new_code_cell(execute)]
        for cell in notebook.cells:
            if cell.cell_type=="code":ast.parse(cell.source)
        nbf.validate(notebook);path=folder/"connected_wang.ipynb";nbf.write(notebook,path)
        if path.stat().st_size>=950000:raise ValueError("Notebook would exceed Kaggle's 1 MB source limit")
        job["notebook_sha256"]=digest(path.read_bytes())
        for file,value in ((folder/"kernel-metadata.json",metadata),(folder/"job-spec.json",job)):
            file.write_text(json.dumps(value,indent=2)+"\n")
        jobs.append(job)
    if len({j["shared_code_sha256"] for j in jobs})!=1:raise ValueError("Tasks do not share identical model/bridge code")
    manifest=dict(schema="parallel_vision_jobs_v1",stage="vision_wang_bridge",run_id=run_id,
                  jobs=jobs,source_manifests=manifests,shared_code_sha256=jobs[0]["shared_code_sha256"])
    path=destination/"jobs_manifest.json";path.write_text(json.dumps(manifest,indent=2)+"\n")
    runnable={**manifest,"jobs":[j for j in jobs if j["scientific_preflight"]["eligible"]],
              "parent_manifest_sha256":digest(path.read_bytes())}
    (destination/"runnable_jobs_manifest.json").write_text(json.dumps(runnable,indent=2)+"\n")
    return path


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-evidence",type=Path,required=True)
    parser.add_argument("--timed-evidence",type=Path,required=True)
    parser.add_argument("--pooling-audit",type=Path,required=True)
    parser.add_argument("--run-id")
    args=parser.parse_args()
    print(build(args.original_evidence,args.timed_evidence,args.pooling_audit,args.run_id))
