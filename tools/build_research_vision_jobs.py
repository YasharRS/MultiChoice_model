"""Private four-account feasibility checks for the iterative human-fit study."""
from __future__ import annotations
import argparse,ast,base64,hashlib,io,json,sys,zipfile
from pathlib import Path
import nbformat
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import write,sha
from tools.build_parallel_vision_jobs import vendor_bundle,DEFAULT_VENDOR_ROOT,INPUTS,EXPECTED_CHECKPOINTS
from tools.prepare_t4_vision_retry import GPU_IMAGE
from vision.training_settings import normalize_initial_settings

ACCOUNTS=(("yasharrs","yasharrs","3class","wang_3class"),
          ("yasharrshahir","personal","4class","wang_4class"),
          ("yshahir","yshahir","3class","noisy_stdp"),
          ("thisisyrs","thisisyrs","4class","noisy_rstdp"))

SMOKE=r'''
from pathlib import Path
import base64,hashlib,io,json,os,subprocess,sys,threading,time,traceback,zipfile
from datetime import datetime,timezone
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS"):os.environ[key]="1"
started=time.monotonic();working=Path('/kaggle/working');code=working/'research_code';out=working/'research_outputs';out.mkdir(exist_ok=True)
def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(path,value):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False));tmp.replace(path)
report=dict(schema='iterative_research_smoke_v1',job=JOB,ref=JOB['kernel_slug'],version_number=1,status='starting',snn_training=False,human_data_uploaded=False)
save(working/'remote_job_manifest.json',report)
stop=threading.Event()
def telemetry():
    import csv
    while not stop.is_set():
        sample=dict(ref=JOB['kernel_slug'],version_number=1,measured_at=datetime.now(timezone.utc).isoformat(),source='notebook_nvidia_smi')
        try:
            raw=subprocess.run(['nvidia-smi','--query-gpu=index,name,utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True,timeout=5)
            sample['gpus']=[dict(index=int(r[0]),name=r[1].strip(),utilization_percent=int(r[2]),memory_used_bytes=int(r[3])*1024**2,memory_total_bytes=int(r[4])*1024**2) for r in csv.reader(raw.stdout.splitlines())]
        except Exception as exc:sample.update(gpus=[],error=type(exc).__name__)
        with (out/'gpu_samples.jsonl').open('a') as f:f.write(json.dumps(sample)+'\n')
        print('VISION_GPU '+json.dumps(sample,separators=(',',':')),flush=True);stop.wait(10)
thread=threading.Thread(target=telemetry,daemon=True);thread.start()
try:
    for encoded,expected,destination in ((SOURCE,JOB['bundle_sha256'],code),(VENDOR,JOB['vendor_sha256'],code/'_vendor')):
        raw=base64.b64decode(encoded)
        if hashlib.sha256(raw).hexdigest()!=expected:raise ValueError('Immutable source differs')
        with zipfile.ZipFile(io.BytesIO(raw)) as a:
            for name in a.namelist():
                if not (destination/name).resolve().is_relative_to(destination.resolve()):raise ValueError('Unsafe source entry')
            a.extractall(destination)
    sys.path[:0]=[str(code/'_vendor'),str(code)]
    import numpy as np,torch
    from PIL import Image
    from vision.model import VisionModel
    from vision.config import get_task,resolve_roots
    from vision.data import task_manifests
    from vision.checkpoints import load_evaluation_checkpoint,state_sha256
    report['torch']=dict(version=torch.__version__,cuda_runtime=torch.version.cuda,cuda_available=torch.cuda.is_available(),devices=torch.cuda.device_count())
    if not torch.cuda.is_available():raise RuntimeError('CPU-only Torch/environment: no GPU training or silent CPU fallback')
    data,weights=resolve_roots();spec=get_task(JOB['tasks'][0]);manifest=task_manifests(spec,data)
    masks={}
    for p in (data/'maps').rglob('*-map.png'):masks.setdefault(p.name,[]).append(p)
    rows=[];missing=[];ambiguous=[]
    for item in manifest['train_clean']:
        if time.monotonic()-started>JOB['wall_seconds']-300:raise TimeoutError('GPU smoke work budget exhausted; saving diagnostics')
        name=item.source_id.split('/',1)[1]+'-map.png';matches=masks.get(name,[])
        if not matches:missing.append(item.source_id);continue
        if len(matches)>1 and len({digest(p) for p in matches})>1:ambiguous.append(item.source_id);continue
        mask=matches[0]
        with Image.open(item.path) as image,Image.open(mask) as m:
            if image.size!=m.size or np.asarray(m).max()==0:raise ValueError('Mask shape/content mismatch: '+item.source_id)
        rows.append(dict(source_id=item.source_id,label=item.label,path=item.relative_path,mask_path=mask.relative_to(data).as_posix(),image_sha256=digest(item.path),mask_sha256=digest(mask)))
    save(out/'train_source_masks.json',rows)
    report['training_data']=dict(expected=len(manifest['train_clean']),matched=len(rows),missing=missing,ambiguous=ambiguous,ready=not missing and not ambiguous,mask_files=len(masks))
    model=VisionModel();binding=load_evaluation_checkpoint(model,spec,weights,'cuda');before=state_sha256(model)
    x=torch.zeros(30,2,262,262,device='cuda',dtype=torch.uint8)
    begin=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True);begin.record()
    activity=model.extract_conv3(x);end.record();torch.cuda.synchronize()
    if activity.events.shape!=(30,400,15,15) or activity.events.any():raise ValueError('Invalid zero-input event geometry')
    if before!=state_sha256(model):raise ValueError('Smoke changed SNN weights')
    report.update(status='complete',checkpoint=binding,geometry=list(activity.events.shape),zero_spikes_preserved=True,
                  cuda_forward_ms=begin.elapsed_time(end),gpu_name=torch.cuda.get_device_name(0))
except Exception as exc:
    report.update(status='failed',error=type(exc).__name__+': '+str(exc));(out/'failure.txt').write_text(traceback.format_exc())
finally:
    stop.set();thread.join(timeout=6);report.update(notebook_wall_seconds=time.monotonic()-started,ended_at=datetime.now(timezone.utc).isoformat())
    save(out/'report.json',report);save(working/'remote_job_manifest.json',report)
    print('RESEARCH_SMOKE '+json.dumps({k:report.get(k) for k in ('ref','status','gpu_name','error')},separators=(',',':')),flush=True)
if report['status']!='complete':raise RuntimeError(report.get('error','GPU smoke failed'))
'''

def supervised_body(operation):
    function='run' if operation=='train' else 'audit_sources'
    child="""import json,sys,traceback
from pathlib import Path
from vision.research_training import FUNCTION
r=json.loads(Path(sys.argv[1]).read_text())
try:
    result=FUNCTION(r['job'],r['output'],r['started'])
except Exception as exc:
    result=dict(status='failed',error=type(exc).__name__+': '+str(exc))
    Path(r['output']).mkdir(parents=True,exist_ok=True)
    (Path(r['output'])/'child_failure.txt').write_text(traceback.format_exc())
Path(r['result']).write_text(json.dumps(result,allow_nan=False))
raise SystemExit(0 if result['status'] in ('complete','partial') else 2)
""".replace('FUNCTION',function)
    return "    child_source="+repr(child)+r'''
    worker=working/'run_research_worker.py';worker.write_text(child_source)
    result_path=working/'research_child_result.json';request=working/'research_request.json'
    save(request,dict(job=JOB,output=str(out/'learning'),started=started,result=str(result_path)))
    environment=dict(os.environ,PYTHONPATH=str(code/'_vendor')+os.pathsep+str(code)+os.pathsep+os.environ.get('PYTHONPATH',''))
    terminated=False;last_progress=0
    with (out/'worker.log').open('w') as log:
        process=subprocess.Popen([sys.executable,'-u',str(worker),str(request)],stdout=log,stderr=subprocess.STDOUT,env=environment,start_new_session=True)
        try:
            while process.poll() is None:
                now=time.monotonic()
                if now>=started+JOB['wall_seconds']-295:
                    import signal
                    os.killpg(process.pid,signal.SIGTERM)
                    try:process.wait(timeout=5)
                    except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait(timeout=5)
                    terminated=True;break
                if now-last_progress>=10:
                    p=out/'learning/progress.json'
                    if p.exists():
                        try:print('VISION_TRAIN '+json.dumps(json.loads(p.read_text()),separators=(',',':')),flush=True)
                        except (OSError,ValueError):pass
                    last_progress=now
                time.sleep(.5)
        finally:
            if process.poll() is None:
                import signal
                os.killpg(process.pid,signal.SIGKILL);process.wait(timeout=5)
    result=json.loads(result_path.read_text()) if result_path.exists() else dict(status='partial' if terminated else 'failed',reason='outer watchdog deadline' if terminated else 'worker result unavailable')
    if terminated:result.update(status='partial',reason='outer watchdog deadline; intermediate files retained')
    report.update(status=result['status'],training_result=result,error=result.get('reason',result.get('error')),worker_exit_code=process.returncode,
                  snn_training=JOB['operation']=='train',worker_sha256=digest(worker))
'''

def build(round_id,operation='smoke',task='3class',seed=0,only_account=None,initial_model_settings=None):
    if operation not in ('smoke','train','audit'):raise ValueError(operation)
    initial_model_settings=normalize_initial_settings(initial_model_settings)
    if initial_model_settings is not None and operation!='train':raise ValueError('Explicit training activation only applies to a new training branch')
    suffix='smoke' if operation=='smoke' else f'train-{task}-s{seed}' if operation=='train' else 'source-audit'
    run_id=round_id+'-'+suffix+('-'+only_account if only_account else '');prepared=ROOT/'dist/kaggle_parallel_vision'/run_id
    if prepared.exists():raise FileExistsError(prepared)
    prepared.mkdir(parents=True);vendor,provenance=vendor_bundle(DEFAULT_VENDOR_ROOT)
    source=io.BytesIO();source_files={}
    with zipfile.ZipFile(source,'w',zipfile.ZIP_DEFLATED) as a:
        for path in sorted((ROOT/'vision').glob('*.py')):
            name='vision/'+path.name;raw=path.read_bytes();a.writestr(name,raw);source_files[name]=hashlib.sha256(raw).hexdigest()
        a.writestr('source_manifest.json',json.dumps(dict(files=source_files,human_data_included=False)))
    bundle=source.getvalue();bundle_path=prepared/'source.zip';bundle_path.write_bytes(bundle);(prepared/'vendor.zip').write_bytes(vendor)
    assignments=ACCOUNTS if operation=='smoke' else (("yshahir","yshahir",task,"stdp"),("yasharrshahir","personal",task,"rstdp")) if operation=='train' else (("thisisyrs","thisisyrs",task,"source_audit"),)
    if only_account:assignments=tuple(a for a in assignments if a[0]==only_account)
    if not assignments:raise ValueError('No registered role for the requested account')
    jobs=[]
    for account,profile,task,role in assignments:
        tasks=['3class','4class'] if operation=='audit' else [task]
        name=(f'r-t-{task[0]}c-{role}-s{seed}-{account}' if operation=='train' else 'research-'+suffix+'-'+account)
        directory=prepared/name;directory.mkdir();slug=account+'/'+name+'-'+round_id
        if len(slug.split('/')[1])>50:raise ValueError('Kaggle notebook title exceeds 50 characters')
        job=dict(job=name,account=account,profile=profile,tasks=tasks,profiles=['gray_background' if operation=='train' else 'v31_reference'],round_id=round_id,run_id=run_id,
                 stage='research_'+operation,role=role,directory=str(directory.resolve()),kernel_slug=slug,expected_version_number=1,
                 expected_input_versions=INPUTS,expected_checkpoint_sha256={t:EXPECTED_CHECKPOINTS[t] for t in tasks},
                 bundle_path=str(bundle_path.resolve()),bundle_sha256=hashlib.sha256(bundle).hexdigest(),vendor_sha256=hashlib.sha256(vendor).hexdigest(),
                 requested_machine_shape='NvidiaTeslaP100',gpu_required=operation!='audit',wall_seconds=600 if operation=='smoke' else 3600,round_account_budget_seconds=14400,
                 human_data_uploaded=False,snn_training=operation=='train',operation=operation,family=role,seed=seed,preprocessing='gray_background',max_epochs=30,learning_rate=.004)
        if initial_model_settings is not None:job['training_initial_model_settings']=dict(initial_model_settings)
        execution=SMOKE
        if operation in ('train','audit'):
            start=execution.index('    data,weights=resolve_roots()');end=execution.index('\nexcept Exception as exc:',start)
            body=supervised_body(operation)
            execution=execution[:start]+body+execution[end:]
            if operation=='audit':execution=execution.replace("    if not torch.cuda.is_available():raise RuntimeError('CPU-only Torch/environment: no GPU training or silent CPU fallback')",'    # CPU-only source auditing does not request or require CUDA.')
        header='JOB='+repr(job)+'\nSOURCE='+repr(base64.b64encode(bundle).decode())+'\nVENDOR='+repr(base64.b64encode(vendor).decode())+'\n'
        ast.parse(header+execution)
        notebook=nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell('# Iterative human fit: '+operation+'\nNo human data upload. TRAIN-only model selection.'),nbformat.v4.new_code_cell(header+execution)],metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
        path=directory/'research.ipynb';nbformat.write(notebook,path);job['notebook_sha256']=sha(path)
        if path.stat().st_size>950000:raise ValueError('Notebook exceeds source limit')
        write(directory/'job-spec.json',job)
        write(directory/'kernel-metadata.json',dict(id=slug,title=slug.split('/')[1],code_file=path.name,language='python',kernel_type='notebook',is_private=True,
              enable_gpu=operation!='audit',enable_tpu=False,enable_internet=True,**({'machine_shape':'NvidiaTeslaP100'} if operation!='audit' else {}),dataset_sources=[f"{p['owner']}/{n}" for n,p in INPUTS.items()],
              kernel_sources=[],competition_sources=[],docker_image=GPU_IMAGE,docker_image_pinning_type='original'))
        jobs.append(job)
    write(prepared/'jobs_manifest.json',dict(schema='parallel_vision_jobs_v1',stage='research_'+operation,run_id=run_id,round_id=round_id,jobs=jobs,vendor_provenance=provenance))
    state=ROOT.parent/'work/kaggle_parallel_vision'/run_id/'deployment.json'
    return dict(jobs=str((prepared/'jobs_manifest.json').resolve()),state=str(state.resolve()))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--round-id',required=True);p.add_argument('--operation',choices=('smoke','train','audit'),default='smoke');p.add_argument('--task',choices=('3class','4class'),default='3class');p.add_argument('--seed',type=int,default=0);p.add_argument('--only-account')
    p.add_argument('--initial-model-settings',type=json.loads,help='Explicit JSON with positive conv1_t, conv2_t and conv3_t for a separate new training branch; defaults preserve the original training protocol')
    a=p.parse_args();print(json.dumps(build(a.round_id,a.operation,a.task,a.seed,a.only_account,a.initial_model_settings)))
