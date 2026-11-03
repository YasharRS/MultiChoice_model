"""Prepare immutable paired image tests and a matched K3 four-cell decomposition."""
from pathlib import Path
from datetime import datetime, timezone
from copy import deepcopy
import argparse
import ast
import hashlib
import json
import lzma
import base64
import shutil
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import nbformat
from behavioral.research.nmda_charge_image_plan import make_plan, load_capsule, BACKEND
from behavioral.research.wang_bo_plan import selected_indices
from tools.nmda_charge_image_source import derive
from tools.prepare_t4_vision_retry import GPU_IMAGE
from tools.kaggle_parallel_vision import write_json

BASE = ROOT.parent/'work/pooled_human_fit_20261103_v29'
DESIGN = ROOT/'research/NMDA_CHARGE_IMAGE_DESIGN_20261103_v29.json'
OLD3 = ROOT/'dist/kaggle_parallel_vision/20261031t201300z-wang-time-scale-20261103t140957z/jobs_manifest.json'
OLD4 = ROOT/'dist/kaggle_parallel_vision/20261031t201300z-current-r10-20261101t213001z/jobs_manifest.json'
PROTOCOL = ROOT.parent/'work/pooled_human_fit_20261101/protocol_01.json'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def bind(path):
    return dict(path=str(Path(path).resolve()), sha256=sha(path))


BOOT = '''import base64,hashlib,json,lzma,os,subprocess,sys,threading,time,zipfile
from pathlib import Path
from datetime import datetime,timezone
JOB=json.loads(lzma.decompress(base64.b64decode(JOB_LITERAL)))
root=Path('/kaggle/working');output=root/'human_outputs'
(root/'remote_job_manifest.json').write_text(json.dumps(JOB,indent=2))
telemetry=root/'gpu_samples.jsonl'
def samples():
    while True:
        try:
            answer=subprocess.run(['nvidia-smi','--query-gpu=index,name,utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True,timeout=8)
            rows=[]
            for line in answer.stdout.strip().splitlines():
                index,name,use,used,total=[v.strip() for v in line.split(',')]
                rows.append(dict(index=int(index),name=name,utilization_percent=float(use),memory_used_bytes=int(used)*1024**2,memory_total_bytes=int(total)*1024**2))
            value=dict(schema='vision_gpu_telemetry_v1',ref=JOB['kernel_slug'],version_number=1,measured_at=datetime.now(timezone.utc).isoformat(),source='notebook_nvidia_smi',gpus=rows)
            with telemetry.open('a') as stream:stream.write(json.dumps(value)+'\\n')
            print('VISION_GPU '+json.dumps(value),flush=True)
        except Exception as exc:print('WANG_GPU_SAMPLE_UNAVAILABLE '+type(exc).__name__,flush=True)
        time.sleep(10)
threading.Thread(target=samples,daemon=True).start()
inputs=[p for p in Path('/kaggle/input').rglob(JOB['bundle_input']['file_name']) if hashlib.sha256(p.read_bytes()).hexdigest()==JOB['bundle_sha256']]
if len(inputs)!=1:raise ValueError('One exact private source version required')
code=root/'wang_code'/JOB['bundle_sha256'][:16];code.mkdir(parents=True)
with zipfile.ZipFile(inputs[0]) as archive:
    source=json.loads(archive.read('source_manifest.json'))
    if any(source[n] for n in ('contains_human_data','human_outcomes_included','contains_vision_weights','human_response_targets_included')):raise ValueError('Forbidden private payload')
    if set(archive.namelist())!=set(source['files'])|{'source_manifest.json'}:raise ValueError('Uninventoried capsule')
    for name,digest in source['files'].items():
        path=(code/name).resolve()
        if not path.is_relative_to(code.resolve()):raise ValueError('Unsafe source path')
        with archive.open(name) as stream:
            if hashlib.file_digest(stream,'sha256').hexdigest()!=digest:raise ValueError('Source member hash differs')
        if not name.startswith('wheelhouse/'):
            path.parent.mkdir(parents=True,exist_ok=True)
            with archive.open(name) as src,path.open('xb') as dst:
                import shutil
                shutil.copyfileobj(src,dst,1024*1024)
    (code/'source_manifest.json').write_bytes(archive.read('source_manifest.json'))
with (root/'dependency_install.log').open('w') as stream:
    subprocess.run([sys.executable,'-m','pip','install','--no-input','--disable-pip-version-check','brian2==2.10.1','brian2cuda==1.0b1'],stdout=stream,stderr=subprocess.STDOUT,check=True,timeout=900)
sys.path.insert(0,str(code));os.environ['PYTHONPATH']=str(code)
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import behavioral.research.nmda_charge_image_gpu as worker
if not Path(worker.__file__).resolve().is_relative_to(code.resolve()):raise ValueError('Worker outside immutable capsule')
result=worker.run_stage(JOB,'/kaggle/input',output,time.monotonic()+43200,code/'validation_evidence/nmda_charge')
print('WANG_FINISHED '+json.dumps(dict(status=result['status'],new_human_fits=0,human_fit_accepted=False)),flush=True)
if result['status']!='complete':raise RuntimeError('Preserved incomplete native stage; inspect exact cause')
'''


def payload(parent, destination, portable, anchor):
    if sha(parent['bundle_path']) != parent['bundle_sha256']:
        raise ValueError('Original immutable source changed')
    current = {}
    for folder in ('decision', 'bridge', 'behavioral'):
        current.update({p.relative_to(ROOT).as_posix(): p
                        for p in (ROOT/folder).rglob('*.py')})
    cpu = BASE/'nmda_charge_CPU_reference_01'
    current.update({'validation_evidence/nmda_charge/'+p.relative_to(cpu).as_posix(): p
                    for p in cpu.rglob('*') if p.is_file()})
    current['input_anchor/activity.npz'] = Path(anchor['local_path'])
    with zipfile.ZipFile(parent['bundle_path']) as original:
        previous = json.loads(original.read('source_manifest.json'))
        if set(original.namelist()) != set(previous['files'])|{'source_manifest.json'}:
            raise ValueError('Original source inventory differs')
        final = dict(previous['files'])
        final.update({n: sha(p) for n, p in current.items()})
        manifest = dict(schema='explicit_NMDA_frozen_image_source_v29', files=final,
            retained_parent_bundle_sha256=parent['bundle_sha256'],
            parent_source_files=previous['files'], contains_human_data=False,
            human_outcomes_included=False, human_response_targets_included=False,
            raw_human_records_included=False, contains_vision_weights=False,
            contains_frozen_human_trained_heads=parent['tasks']==['3class'],
            actual_training_scope_declared_per_job_and_input=True,
            fixed_SNN_and_connector=True, explicit_circuit_extension='NMDA decay and isolated-gate-area conductance',
            wheelhouse_verified_from_source_not_republished=True)
        with zipfile.ZipFile(destination, 'x', zipfile.ZIP_STORED) as target:
            for name in sorted(final):
                info = zipfile.ZipInfo(name, (1980,1,1,0,0,0))
                info.create_system=3;info.external_attr=0o600<<16
                if name in current:
                    src = current[name].open('rb')
                else:
                    src = original.open(name)
                with src, target.open(info, 'w') as dst:
                    state=hashlib.sha256()
                    for block in iter(lambda:src.read(1024*1024),b''):
                        state.update(block);dst.write(block)
                    if state.hexdigest()!=final[name]:raise ValueError('Assembled source member differs')
                if name in previous['files']:
                    with original.open(name) as src:
                        if hashlib.file_digest(src,'sha256').hexdigest()!=previous['files'][name]:
                            raise ValueError('Original member changed, including superseded code')
            target.writestr('source_manifest.json',json.dumps(manifest,sort_keys=True,separators=(',',':')).encode())
    portable.mkdir()
    with zipfile.ZipFile(destination) as source:
        for name in [*final,'source_manifest.json']:
            if name.startswith('wheelhouse/'):continue
            path=(portable/name).resolve()
            if not path.is_relative_to(portable.resolve()):raise ValueError('Unsafe portable source member')
            path.parent.mkdir(parents=True,exist_ok=True)
            with source.open(name) as src,path.open('xb') as dst:shutil.copyfileobj(src,dst,1024*1024)
    return manifest


def build(stamp):
    tick,cpu=time.monotonic(),time.process_time()
    if DESIGN.exists():raise FileExistsError('Never overwrite a prospective native design')
    nominal=read(ROOT/'research/NMDA_CHARGE_NOMINAL_RESULT_20261103_v29.json')
    if not all(any(c['task']==t and c['tau_nmda_ms']==75. and c['eligible'] for c in nominal['cases'])
               for t in ('3class','4class')):raise ValueError('Both independently qualified nominal points required')
    if (ROOT/'behavioral/research/nmda_charge_image_gpu.py').read_bytes()!=derive(ROOT):
        raise ValueError('Retained executor derivation changed')
    protocol=read(PROTOCOL);old3=read(OLD3)['jobs'][0]
    old4=next(j for j in read(OLD4)['jobs'] if j['job']=='wang-r10-4c-s0')
    cap3=load_capsule(Path(old3['evidence_origin_manifest']).parent,
        old3['evidence_capsule']['manifest_sha256'],'3class',old3['expected_checkpoint_sha256']['3class'])
    cap4root=ROOT.parent/'work/kaggle_parallel_vision/20261031t201300z-current-r10-20261101t213001z/4class_portable/evidence_inputs'
    cap4=load_capsule(cap4root,old4['evidence_capsule']['manifest_sha256'],'4class',old4['expected_checkpoint_sha256']['4class'])
    fold4=next(f for f in protocol['tasks']['4class']['folds']['source'] if f['fold']==0)
    ids4=[i for i in selected_indices(cap4) if cap4.samples['test_noisy'][i]['source_id'] in set(fold4['train_ids'])]
    owner4=dict(context='source_0',original_ownTRAIN_signature=fold4['train_signature'])
    prior3=old3['time_scale_design'];reference3=old3['native_plan']['reference_candidate']
    if 'nmda_conductance_scale' in reference3['circuit']:raise ValueError('Retained parent circuit changed')
    visual3=deepcopy(reference3);visual3['contrast']=.25
    specs=[dict(name='h3-75',task='3class',account='yasharrs',profile='yasharrs',base=prior3['fixed_link_candidate'],point='75'),
           dict(name='v3-100',task='3class',account='yshahir',profile='yshahir',base=visual3,point='100'),
           dict(name='v3-75',task='3class',account='aahm18766',profile='aahm18766',base=visual3,point='75'),
           dict(name='v4-75',task='4class',account='yasharrshahir',profile='personal',base=old4['native_plan']['candidates'][0],point='75')]
    for s in specs:
        if s['task']=='3class':s.update(reference=reference3,owner=prior3['owner'],image_indices=prior3['image_indices'])
        else:s.update(reference=old4['native_plan']['candidates'][0],owner=owner4,image_indices=ids4)
        capsule=cap3 if s['task']=='3class' else cap4
        s['plan']=make_plan(capsule,s['task'],s['reference'],s['base'],s['owner'],s['image_indices'],s['point'])
        fold=next(f for f in protocol['tasks'][s['task']]['folds']['source'] if f['fold']==0)
        if any(capsule.samples['test_noisy'][i]['source_id'] not in set(fold['train_ids']) for i in s['image_indices']):
            raise ValueError('No source-context held stimulus may enter selection pilot')
    run='20261031t201300z-nmda-images-'+stamp
    target=ROOT/'dist/kaggle_parallel_vision'/run;work=ROOT.parent/'work/kaggle_parallel_vision'/run
    if target.exists() or work.exists():raise FileExistsError('Preserve every prepared or ambiguous stage')
    # Whole-source, portable inputs, scientific outputs, collector arrays and save reserve.
    required=2*(Path(old3['bundle_path']).stat().st_size+Path(old4['bundle_path']).stat().st_size)+sum(len(s['plan']['batches'])*3*1024**2 for s in specs)+512*1024**2+200*1024**2
    free=shutil.disk_usage(ROOT.anchor).free
    if required>free:raise OSError('Source/output/collector/save forecast exceeds actual free storage')
    target.mkdir(parents=True);work.mkdir(parents=True)
    parents={'3class':old3,'4class':old4};sources={};anchors={}
    for task,parent in parents.items():
        if task=='3class':
            origin=Path(parent['evidence_origin_manifest']).parent.parent
            entry=dict(local_path=str(origin/parent['baseline_anchor']['relative_path']))
            anchor=deepcopy(parent['baseline_anchor'])
            if sha(entry['local_path'])!=anchor['sha256']:raise ValueError('Retained actual-image anchor changed')
        else:
            invpath=Path(PROTOCOL).parent.parent/'kaggle_parallel_vision/20261031t201300z-current-r10-20261101t213001z/artifact_inventory/wang-r10-4c-s0.json'
            inv=read(invpath);entry=next(f for f in inv['files'] if f['name']=='human_outputs/batches/batch_0002/activity.npz')
            anchor=dict(relative_path='input_anchor/activity.npz',sha256=entry['sha256'],ref=parent['kernel_slug'],version=1,batch=2,source_inventory_sha256=sha(invpath))
        bundle=target/('source_'+task+'.zip');portable=work/(task+'_portable')
        source=payload(parent,bundle,portable,entry)
        sources[task]=dict(bundle=bundle,portable=portable,manifest=source)
        anchors[task]=anchor
    design=dict(schema='prospective_fixed_input_NMDA_image_and_K3_factorial_v29',registered_at=datetime.now(timezone.utc).isoformat(),
        status='registered_before_source_upload_and_native_images',protocol=bind(PROTOCOL),nominal_result=bind(ROOT/'research/NMDA_CHARGE_NOMINAL_RESULT_20261103_v29.json'),
        input_adapter_proof=bind(ROOT/'research/NMDA_CHARGE_INPUT_TRANSPORT_RESULT_20261103_v29.json'),
        parent_jobs={'3class':bind(OLD3),'4class':bind(OLD4)},jobs={},
        cached_K3_positive_R3_bank=bind(ROOT.parent/'work/kaggle_parallel_vision/20261031t201300z-bounded-coupling-20261103t123456z/verified_02/comparison.json'),
        cached_K4_reference_R10_bank=bind(ROOT.parent/'work/kaggle_parallel_vision/20261031t201300z-current-r10-20261101t213001z/verified_01/comparison.json'),
        formula='Onlytau_NMDA75ms andglobalgamma1.3294215237444917; matched K3 visualbaseline100ms/gamma1 fills the missing same-gain16/contrast.25/window1000ms factorial cell.',
        primary_context='source_0 ownTRAIN only; original5source+5subject protocol remains mandatory for later acceptance',
        selection_policy='No held scoring; actual nominal controls and five unchanged nonworse choice/bias/tie/timeout guards precede same-freedom reporting/J. LowerJalone is insufficient.',
        primary_confidence='Registered current M1 observer; histogramsecondary only; same original human-human margins and noimage/reference comparisons.',
        factorial_scope='K3 W0/Hpositive x Wang100/area75 at identicalgain16,c.25,1000ms and exact pairedR3 support; Hpositive100 cached. This is not true recurrence ablation or proof of Wang necessity.',
        new_human_training=False,new_SNN_training=False,new_neural_paths=sum(s['plan']['coverage']['native_data_paths'] for s in specs),
        prior_GPU_costs=bind(BASE/'account_costs_after_nmda_charge_nominal_01.json'),prior_local_costs=bind(BASE/'nmda_charge_image_input_preflight_costs_01.json'),
        source_sha256={n:sha(ROOT/n) for n in ('behavioral/research/nmda_charge_image_plan.py','behavioral/research/nmda_charge_image_gpu.py',
            'bridge/nmda_charge_capsule.py','tools/nmda_charge_image_source.py','tools/build_nmda_charge_image_jobs.py')},
        no_best_promotion=True,human_fit_accepted=False,Wang_added_value_established=False,goal_complete=False)
    jobs=[]
    for s in specs:
        task=s['task'];parent=parents[task];pack=sources[task];account=s['account'];name='wang-nmda-'+s['name'];directory=target/name;directory.mkdir()
        bundle=pack['bundle'];digest=sha(bundle);spec={k:deepcopy(v) for k,v in s.items() if k!='plan'}
        design['jobs'][name]=spec
        job=deepcopy(parent)
        for n in ('notebook_sha256','private_patch_input','private_patch_path','bundle_assembly','pilot_base_bundle_path','pilot_base_bundle_sha256','prior_gpu_attempts'):
            job.pop(n,None)
        job.update(job=name,account=account,profile=s['profile'],directory=str(directory),kernel_slug=account+'/'+name+'-'+stamp,run_id=run,
            stage='research_NMDA_area_fixed_images',family='Frozen current task inputs / full2000-neuron NMDA area control',operation='paired_ownTRAIN_R3_and_K3_factorial',
            bundle_path=str(bundle),bundle_sha256=digest,bundle_input=dict(ref=account+'/wang-nmda-img-'+task[0]+'c-'+digest[:12],file_name='wang_nmda_images.bin',version=1,sha256=digest,is_private=True),
            source_manifest_sha256=hashlib.sha256(json.dumps(pack['manifest'],sort_keys=True,separators=(',',':')).encode()).hexdigest(),
            source_publication_policy=dict(skip_only_wheelhouse=True,canonical_complete_source_retained_locally=True),
            evidence_origin_manifest=str(pack['portable']/parent['evidence_capsule']['relative_directory']/'manifest.json'),
            native_plan=s['plan'],native_execution=BACKEND,required_GPU_workers=2,current_NMDA_area_image_v29=True,
            current_Wang_time_scale_v29=False,current_native_aware_coupling_v29=False,current_Wang_BO_initial_v29=False,current_Wang_BO_adaptive_v29=False,
            recurrent_fitting=True,human_supervised_connector=s['base']['evidence_case']!='causal-kernel',
            snn_training=False,human_data_uploaded=False,human_fitting=False,baseline_anchor=anchors[task],
            circuit_variant='nmda_conductance_runtime_v29',nmda_image_design=spec,
            changed_parameters=['tau_nmda_ms','nmda_conductance_scale'] if s['point']=='75' else [],
            nmda_CPU_reference=dict(relative_directory='validation_evidence/nmda_charge',manifest_sha256=sha(BASE/'nmda_charge_CPU_reference_01/report.json')),
            wall_seconds=43200,software_notebook_cap_seconds=None,no_automatic_retry=False,no_automatic_next_stage=True)
        job['expected_input_versions']={job['bundle_input']['ref'].split('/')[1]:dict(owner=account,version=1)}
        encoded=base64.b64encode(lzma.compress(json.dumps(job,sort_keys=True,separators=(',',':')).encode())).decode()
        code=BOOT.replace('JOB_LITERAL',repr(encoded));ast.parse(code)
        nb=nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell('# Frozen-input full Wang NMDA comparison\nPaired actual R3 and two physical GPUs; no SNN/connector training or raw human upload. Fixed nominal gates and locked20Hz readout. This pilot is not a final human fit.'),nbformat.v4.new_code_cell(code)],metadata={'kernelspec':dict(display_name='Python 3',language='python',name='python3')})
        path=directory/'nmda_images.ipynb';nbformat.write(nb,path)
        if path.stat().st_size>950000:raise ValueError('Notebook source too large')
        job['notebook_sha256']=sha(path);write_json(directory/'job-spec.json',job)
        write_json(directory/'kernel-metadata.json',dict(id=job['kernel_slug'],title=job['kernel_slug'].split('/')[1],code_file=path.name,language='python',kernel_type='notebook',
            is_private=True,enable_gpu=True,enable_tpu=False,enable_internet=True,dataset_sources=[job['bundle_input']['ref']],kernel_sources=[],competition_sources=[],
            machine_shape='NvidiaTeslaT4',docker_image=GPU_IMAGE,docker_image_pinning_type='original'))
        jobs.append(job)
    write_json(DESIGN,design)
    manifest=target/'jobs_manifest.json';write_json(manifest,dict(schema='parallel_vision_jobs_v1',run_id=run,stage='research_NMDA_area_fixed_images',jobs=jobs))
    result=dict(status='prepared_not_submitted',jobs_manifest=bind(manifest),state=str(work/'deployment.json'),registration=bind(DESIGN),
        canonical_batches=[len(s['plan']['batches']) for s in specs],new_native_image_paths=design['new_neural_paths'],required_bytes=required,free_before_bytes=free,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,new_human_fits=0,goal_complete=False)
    write_json(work/'preparation.json',result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--stamp',required=True)
    args=parser.parse_args();print(json.dumps(build(args.stamp)))
