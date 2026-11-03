"""Offline Brian2CUDA source-generation regression, without CUDA/GPU claims.

The official retained1.0b1 wheel is extracted into a fresh workspace directory.
Brian's manual target preferences render CUDA source with
compile=False/run=False/detect_cuda=False/detect_gpus=False. The official
Windows-unsupported makefile error is retained after source generation.
No nvcc, GPU kernel,
human observation or fitted parameter is used. Actual CUDA parity is separate.
"""
from pathlib import Path
import argparse,hashlib,importlib.machinery,importlib.util,json,os,re,subprocess,sys,time,zipfile
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))


def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def worker(mode,output,vendor,legacy_source):
    start,cpu=time.monotonic(),time.process_time();sys.path.insert(0,str(Path(vendor).resolve()))
    import brian2 as br
    import brian2cuda
    from decision.config import WangConfig
    if mode=='legacy':
        name='decision.bgvar_legacy_queued_01';loader=importlib.machinery.SourceFileLoader(name,str(legacy_source))
        spec=importlib.util.spec_from_loader(name,loader);module=importlib.util.module_from_spec(spec)
        sys.modules[name]=module;loader.exec_module(module)
    else:
        from decision import background_variance as module
    root=Path(output).resolve();root.mkdir()
    # Use the actual host compiler family, without calling a compiler. The
    # official CUDA backend raises its Windows support error at makefile time,
    # after generating all objects/codeobjects, which are the regression target.
    br.prefs.codegen.cpp.compiler='msvc' if os.name=='nt' else 'unix'
    br.prefs.codegen.cpp.extra_compile_args=[]
    pref=br.prefs.devices.cuda_standalone.cuda_backend
    pref.detect_gpus=False;pref.gpu_id=0;pref.compute_capability=7.5
    pref.detect_cuda=False;pref.cuda_path=str(root/'offline_no_toolkit');pref.cuda_runtime_version=12.8
    cfg=WangConfig(3,batch_size=2,duration_ms=.2)
    model=module.build_background_variance_network(cfg,backend='cuda_standalone',build_directory=root/'source')
    model.run();host_limitation=None
    try:
        br.device.build(directory=str(root/'source'),compile=False,run=False)
    except RuntimeError as error:
        if os.name!='nt' or not str(error).startswith('Windows is currently not supported.'):
            raise
        host_limitation=str(error)
        if not (root/'source'/'objects.cu').is_file() or not (root/'source'/'objects.h').is_file():
            raise RuntimeError('Expected generated CUDA object sources are missing') from error
    references=set();declarations=set();files={}
    for p in sorted((root/'source').rglob('*')):
        if not p.is_file():continue
        files[p.relative_to(root).as_posix()]=digest(p)
        if p.suffix not in ('.cu','.h','.cpp'):continue
        text=p.read_text(encoding='utf-8',errors='replace')
        references.update(re.findall(r'\b(\w+_multiple_pre_post)\b',text))
        declarations.update(re.findall(r'\bbool\s+(\w+_multiple_pre_post)\s*[;=]',text))
    missing=sorted(references-declarations)
    value=dict(schema='offline_brian2cuda_synapse_declaration_regression_v1',mode=mode,
        generated_source_files=len(files),referenced_multiple_pre_post=sorted(references),
        declared_multiple_pre_post=sorted(declarations),undeclared_multiple_pre_post=missing,
        historical_NVCC_failure_reproduced_in_source=bool(missing),
        no_compilation=True,no_kernel_execution=True,actual_GPU_access_verified=False,
        manual_target='CUDA12.8, compute7.5 only for offline source generation',
        host_makefile_limitation=host_limitation,
        full_neurons_per_replica=2000,replicas=2,brian_version=br.__version__,
        source_files=files,process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-start)
    (root/'report.json').write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:value[k] for k in ('mode','undeclared_multiple_pre_post','generated_source_files','no_compilation')}))
    return value


def run(output,wheel,legacy_source):
    output,wheel,legacy_source=map(lambda p:Path(p).resolve(),(output,wheel,legacy_source))
    if output.exists():raise FileExistsError('Preserve every code-generation attempt')
    output.mkdir();vendor=output/'official_wheel';vendor.mkdir()
    with zipfile.ZipFile(wheel) as z:
        for name in z.namelist():
            p=(vendor/name).resolve()
            if not p.is_relative_to(vendor) or '..' in Path(name).parts:raise ValueError('Unsafe wheel member')
            if name.endswith('/'):p.mkdir(parents=True,exist_ok=True);continue
            p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(z.read(name))
    reports=[]
    for mode in ('legacy','fresh'):
        log=output/(mode+'.log')
        env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
        with log.open('x',encoding='utf-8') as stream:
            result=subprocess.run([sys.executable,'-X','utf8','-u',__file__,'--worker-mode',mode,
                '--output',str(output/mode),'--vendor',str(vendor),'--legacy-source',str(legacy_source)],
                cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,timeout=180)
        if result.returncode:raise RuntimeError('Offline source generation failed; inspect preserved '+str(log))
        reports.append(json.loads((output/mode/'report.json').read_text()))
    valid=bool(reports[0]['undeclared_multiple_pre_post']) and not reports[1]['undeclared_multiple_pre_post']
    value=dict(schema='paired_offline_CUDA_source_regression_v1',status='verified' if valid else 'failed',
        official_wheel=dict(path=str(wheel),sha256=digest(wheel)),legacy_source=dict(path=str(legacy_source),sha256=digest(legacy_source)),
        fresh_source=dict(path=str(ROOT/'decision/background_variance.py'),sha256=digest(ROOT/'decision/background_variance.py')),
        reports=reports,actual_GPU_access_verified=False,compilation_or_kernel_execution=False,
        actual_CUDA_CPU_parity_still_required=True,new_neural_data_paths=0,new_human_fits=0,
        measured_process_seconds=sum(v['process_seconds'] for v in reports),human_fit_accepted=False,goal_complete=False)
    (output/'review.json').write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')
    return value


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--wheel',type=Path);p.add_argument('--legacy-source',type=Path,required=True)
    p.add_argument('--vendor',type=Path);p.add_argument('--worker-mode',choices=('legacy','fresh'));a=p.parse_args()
    r=worker(a.worker_mode,a.output,a.vendor,a.legacy_source) if a.worker_mode else run(a.output,a.wheel,a.legacy_source)
    if not a.worker_mode:print(json.dumps(dict(status=r['status'],GPU_executed=False)))
    raise SystemExit(0 if a.worker_mode or r['status']=='verified' else 2)
