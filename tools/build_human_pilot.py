"""Immutable, private full-Wang banks; no human outcomes are uploaded."""
from __future__ import annotations
import argparse,ast,base64,hashlib,io,json,math,sys,zipfile,zlib,subprocess
from pathlib import Path
import nbformat
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha,artifact,BASE_RUN
from behavioral.pilot.protocol import make_plan,contrast
from behavioral.pilot.diagnostics import frozen_inputs
if __package__:
    from .build_connected_wang_jobs import payload_bundle
    from .build_wang_jobs import BOOTSTRAP,EXECUTE,PACKAGES,REFERENCE_SHA256
    from .prepare_t4_vision_retry import GPU_IMAGE
else:
    from build_connected_wang_jobs import payload_bundle
    from build_wang_jobs import BOOTSTRAP,EXECUTE,PACKAGES,REFERENCE_SHA256
    from prepare_t4_vision_retry import GPU_IMAGE

def source_bundle(k):
    raw,source,_=payload_bundle(ROOT.parent/"work/wang_local_validation_timed_inputs",ROOT.parent/"work/wang_timed_input_validation",k)
    with zipfile.ZipFile(io.BytesIO(raw)) as a:files={n:a.read(n) for n in a.namelist() if n!="source_manifest.json"}
    for name in ("behavioral/__init__.py","behavioral/contract.py","behavioral/pilot/__init__.py","behavioral/pilot/common.py","behavioral/pilot/protocol.py","behavioral/pilot/gpu.py"):files[name]=(ROOT/name).read_bytes()
    source.update(contains_human_data=False,human_outcomes_included=False,files={n:hashlib.sha256(b).hexdigest() for n,b in sorted(files.items())})
    stream=io.BytesIO()
    with zipfile.ZipFile(stream,"w",zipfile.ZIP_DEFLATED) as a:
        for n,b in sorted(files.items()):a.writestr(n,b)
        a.writestr("source_manifest.json",json.dumps(source,sort_keys=True))
    return stream.getvalue(),source

def notebook_code():
    boot=BOOTSTRAP.replace('WORKING / "wang_outputs"','WORKING / "human_outputs"').replace('vision_connected=False','vision_connected=True')
    start=EXECUTE.index("    worker.write_text('''");end=EXECUTE.index('    job_manifest["status"]',start)
    worker='''import json,sys
from pathlib import Path
from behavioral.pilot.gpu import run_stage
r=json.loads(Path(sys.argv[1]).read_text())
result=run_stage(r["job"],"/kaggle/input",r["output_dir"],r["deadline"],Path(r["code_root"])/"validation_evidence/timed")
raise SystemExit(0 if result.get("status")=="complete" else 2)
'''
    execute=(EXECUTE[:start]+"    worker.write_text("+repr(worker)+")\n"+EXECUTE[end:]).replace("wang_pilot_outputs.zip","human_pilot_outputs.zip")
    ast.parse(boot);ast.parse(execute);return boot,execute

def isolated_import_check(raw,directory,extra_modules=()):
    directory=Path(directory).resolve();directory.mkdir(parents=True,exist_ok=False)
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        for name in archive.namelist():
            if not (directory/name).resolve().is_relative_to(directory):raise ValueError("Unsafe source entry")
        archive.extractall(directory)
    command='''import sys,pathlib,importlib,json
p=pathlib.Path(sys.argv[1]).resolve(); repo=pathlib.Path(sys.argv[2]).resolve()
sys.path.insert(0,str(p))
import behavioral.pilot.gpu, bridge.compare_runner, decision.model
for name in json.loads(sys.argv[3]):importlib.import_module(name)
for name,module in list(sys.modules.items()):
    filename=getattr(module,"__file__",None)
    if not filename:continue
    origin=pathlib.Path(filename).resolve()
    if name.split(".")[0] in {"behavioral","bridge","decision"}:
        assert origin.is_relative_to(p), f"Project import escaped extracted bundle: {name}"
    assert not (origin.is_relative_to(repo) and not origin.is_relative_to(p)), f"Original repository import: {name}"
print("ISOLATED_GPU_IMPORTS_PASS")
'''
    checked=subprocess.run([sys.executable,"-I","-c",command,str(directory),str(ROOT),json.dumps(list(extra_modules))],cwd=directory,capture_output=True,text=True,timeout=60)
    (directory/"import_check.log").write_text(checked.stdout+checked.stderr,encoding="utf-8")
    if checked.returncode or "ISOLATED_GPU_IMPORTS_PASS" not in checked.stdout:raise RuntimeError("Extracted GPU source dependency check failed: "+checked.stderr)

def build(run_id,stage,attempt=None,screen_stage="screen"):
    if stage not in ("screen","confirm","evaluate"):raise ValueError(stage)
    root=ROOT.parent/"work/kaggle_human_pilot"/run_id;cohort=read(root/"human/cohort.json")
    directory=stage+("-"+attempt if attempt else "")
    base=ROOT.parent/"work/kaggle_bridge_comparison"/BASE_RUN;prepared=ROOT/"dist/kaggle_human_pilot"/run_id/directory
    if prepared.exists():raise FileExistsError(prepared)
    previous={"confirm":screen_stage,"evaluate":"confirm"}.get(stage)
    if previous:
        proof=read(root/previous/"verified/comparison.json")
        if proof["status"]!="verified" or proof["deployment_sha256"]!=sha(root/previous/"deployment.json"):raise ValueError("Previous exact-version bank is incomplete/stale")
    jobs=[];manifests={};boot,execute=notebook_code();prepared.mkdir(parents=True)
    for k,account,profile in ((3,"yasharrs","yasharrs"),(4,"yasharrshahir","personal")):
        task=f"{k}class";data,model,frozen=frozen_inputs(base,task);used=0.;parents=[]
        for oldpath in (ROOT/"dist/kaggle_human_pilot"/run_id).glob("*/jobs_manifest.json"):
            oldstage=oldpath.parent.name
            if oldstage==directory:continue
            old=next(j for j in read(oldpath)["jobs"] if j["n_choices"]==k)
            inv=read(root/oldstage/"artifact_inventory"/(old["job"]+".json"))
            if not inv["backup_complete"] or inv["session_status"] not in ("COMPLETE","ERROR","CANCEL_ACKNOWLEDGED"):raise ValueError("Previous attempt must be terminal and preserved")
            elapsed=float(read(artifact(inv,"remote_job_manifest.json"))["notebook_wall_seconds"]);used+=elapsed
            parents.append(dict(ref=old["kernel_slug"],version=1,wall_seconds=elapsed,status=inv["session_status"]))
        selection=None;selection_sha=None
        if previous:
            path=root/previous/"cpu"/task/"selection.json";selection=read(path)
            if selection["status"]!="complete" or selection["cohort_sha256"]!=sha(root/"human/cohort.json"):raise ValueError("Human selection/cohort invalid")
            selection_sha=sha(path)
        selected=selection["nominees"] if stage=="confirm" else [selection["selected"]["setting"]] if stage=="evaluate" else None
        plan=make_plan(cohort,data,task,stage,selected)
        key="regional_sum" if model.representation=="regional_sum" else "global_sum"
        e=model.transform(data["arrays"][key]["train_clean"])
        settings={b["setting"]["id"]:b["setting"] for b in plan["batches"]}
        bounds={n:float(contrast(e,s["contrast"]).max()*model.gain_hz(s["gain"])*.0001) for n,s in settings.items()}
        if max(bounds.values())>1:raise ValueError("Native source bound exceeded on clean TRAIN")
        if stage=="screen":raw,source=source_bundle(k)
        else:
            first=next(j for j in read(ROOT/"dist/kaggle_human_pilot"/run_id/screen_stage/"jobs_manifest.json")["jobs"] if j["n_choices"]==k)
            raw=Path(first["bundle_path"]).read_bytes()
            if sha(first["bundle_path"])!=first["bundle_sha256"]:raise ValueError("Immutable GPU source changed")
            with zipfile.ZipFile(io.BytesIO(raw)) as a:source=json.loads(a.read("source_manifest.json"))
        bundle=prepared/f"source_K{k}.zip";bundle.write_bytes(raw);manifests[str(k)]=source
        isolated_import_check(raw,prepared/f"isolated_import_K{k}")
        name=f"human-{directory}-{k}choice";folder=prepared/name;folder.mkdir();later={"screen":2,"confirm":1,"evaluate":0}[stage]
        budget=min(3600,math.floor(7200-used-2400*later))
        if budget<900:raise ValueError("Insufficient account runtime")
        slug=f"{account}/human-{directory}-{k}choice-{run_id}"
        job=dict(job=name,n_choices=k,account=account,profile=profile,tasks=[task],profiles=["v31_reference"],run_id=run_id,
            stage="vision_wang_compare_human_"+stage,comparison_stage="human_"+stage,human_pilot=True,pilot_stage=stage,
            directory=str(folder),kernel_slug=slug,expected_version_number=1,expected_input_versions={},
            expected_checkpoint_sha256={task:frozen["checkpoint_sha256"]},regional_source=frozen["regional_source"],model_source=frozen["model_source"],
            bundle_path=str(bundle),bundle_sha256=hashlib.sha256(raw).hexdigest(),original_reference_sha256=REFERENCE_SHA256,
            seed=1729,packages=PACKAGES,wall_seconds=budget,prior_gpu_wall_seconds=used,prior_gpu_attempts=parents,
            gpu_required=True,requested_machine_shape="NvidiaTeslaP100",scientific_preflight=dict(eligible=True),
            cohort_sha256=sha(root/"human/cohort.json"),selection_sha256=selection_sha,clean_train_probability_bounds=bounds,native_plan=plan)
        compressed=base64.b64encode(zlib.compress(json.dumps(job).encode(),9)).decode()
        header="import json,zlib,base64\nJOB=json.loads(zlib.decompress(base64.b64decode("+repr(compressed)+")))\nBUNDLE_BASE64="+repr(base64.b64encode(raw).decode())+"\n"
        nb=nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell(f"# Human pilot: {k} choices / {stage}\nFrozen SNN/connector; full 20x2000 Wang circuits. No human observations uploaded. Fidelity gate and explicit budget."),
            nbformat.v4.new_code_cell(header+boot),nbformat.v4.new_code_cell(execute)],metadata={"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"}})
        for cell in nb.cells:
            if cell.cell_type=="code":ast.parse(cell.source)
        path=folder/"human_pilot.ipynb";nbformat.write(nb,path)
        if path.stat().st_size>=950000:raise ValueError("Notebook exceeds safe source cap")
        job["notebook_sha256"]=sha(path)
        meta=dict(id=slug,title=slug.split("/")[1],code_file=path.name,language="python",kernel_type="notebook",is_private=True,
            enable_gpu=True,enable_tpu=False,enable_internet=True,dataset_sources=[],competition_sources=[],
            kernel_sources=[frozen["regional_source"]["ref"]+"/1",frozen["model_source"]["ref"]+"/1"],machine_shape="NvidiaTeslaP100",
            docker_image=GPU_IMAGE,docker_image_pinning_type="original")
        write(folder/"job-spec.json",job);write(folder/"kernel-metadata.json",meta);jobs.append(job)
    write(prepared/"jobs_manifest.json",dict(schema="parallel_vision_jobs_v1",stage="vision_wang_compare_human_"+stage,run_id=run_id,jobs=jobs,
        source_manifests=manifests,human_pilot=True,base_run=BASE_RUN,human_outcomes_uploaded=False))
    (root/directory).mkdir(parents=True,exist_ok=True)
    return prepared/"jobs_manifest.json",root/directory/"deployment.json"

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--run-id",required=True);p.add_argument("--stage",choices=("screen","confirm","evaluate"),required=True)
    p.add_argument("--attempt");p.add_argument("--screen-stage",default="screen")
    a=p.parse_args();print(json.dumps(dict(zip(("jobs","state"),map(str,build(a.run_id,a.stage,a.attempt,a.screen_stage)))),indent=2))
