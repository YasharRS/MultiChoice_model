"""Prepare two private nominal-only GPU probes after independent full CPU review."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
import zipfile
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.kaggle_parallel_vision import write_json
from tools.nmda_charge_graph_source import verify
from tools.nmda_charge_nominal_source import derive


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def bind(path):return dict(path=str(Path(path).resolve()),sha256=sha(path))


BOOT = '''import json,hashlib,zipfile,sys,subprocess,time,threading
from pathlib import Path
from datetime import datetime,timezone
JOB=json.loads(JOB_JSON)
root=Path('/kaggle/working');output=root/'human_outputs';output.mkdir(exist_ok=False)
(root/'remote_job_manifest.json').write_text(json.dumps(JOB,indent=2))
def samples():
    while True:
        try:
            answer=subprocess.run(['nvidia-smi','--query-gpu=index,name,utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True,timeout=8)
            rows=[]
            for line in answer.stdout.strip().splitlines():
                index,name,use,used,total=[v.strip() for v in line.split(',')]
                rows.append(dict(index=int(index),name=name,utilization_percent=float(use),memory_used_bytes=int(used)*1024**2,memory_total_bytes=int(total)*1024**2))
            value=dict(schema='vision_gpu_telemetry_v1',ref=JOB['kernel_slug'],version_number=1,measured_at=datetime.now(timezone.utc).isoformat(),source='notebook_nvidia_smi',gpus=rows)
            with (output/'gpu_samples.jsonl').open('a') as stream:stream.write(json.dumps(value)+'\\n')
            print('VISION_GPU '+json.dumps(value),flush=True)
        except Exception as exc:print('WANG_GPU_SAMPLE_UNAVAILABLE '+type(exc).__name__,flush=True)
        time.sleep(10)
threading.Thread(target=samples,daemon=True).start()
inputs=list(Path('/kaggle/input').rglob(JOB['bundle_input']['file_name']))
inputs=[p for p in inputs if hashlib.sha256(p.read_bytes()).hexdigest()==JOB['bundle_sha256']]
if len(inputs)!=1:raise ValueError('One exact private source version is required')
code=root/'wang_code'/JOB['bundle_sha256'][:16];code.mkdir(parents=True)
with zipfile.ZipFile(inputs[0]) as archive:
    source=json.loads(archive.read('source_manifest.json'))
    if any(source[n] for n in ('contains_human_data','human_outcomes_included','contains_vision_weights')):raise ValueError('Forbidden source payload')
    if set(archive.namelist())!=set(source['files'])|{'source_manifest.json'}:raise ValueError('Uninventoried code capsule')
    for name,digest in source['files'].items():
        path=(code/name).resolve()
        if not path.is_relative_to(code.resolve()) or hashlib.sha256(archive.read(name)).hexdigest()!=digest:raise ValueError('Source path/hash differs')
    archive.extractall(code)
with (output/'dependency_install.log').open('w') as stream:
    subprocess.run([sys.executable,'-m','pip','install','--no-input','--disable-pip-version-check','brian2==2.10.1','brian2cuda==1.0b1'],stdout=stream,stderr=subprocess.STDOUT,check=True,timeout=900)
sys.path.insert(0,str(code))
import behavioral.research.nmda_charge_nominal as worker
if not Path(worker.__file__).resolve().is_relative_to(code.resolve()):raise ValueError('Worker imported outside immutable capsule')
result=worker.run_stage(JOB,'/kaggle/input',output,time.monotonic()+43200,code/'validation_evidence/nmda_charge')
print('WANG_FINISHED '+json.dumps(dict(status=result['status'],new_image_paths=0,human_fit_accepted=False)),flush=True)
if result['status']!='complete':raise RuntimeError('Preserved technical probe failure; inspect exact cause')
'''


def build(stamp,quota_path):
    tick,cpu=time.monotonic(),time.process_time();base=ROOT.parent/'work/pooled_human_fit_20261103_v29'
    registration=ROOT/'research/NMDA_CHARGE_MATCHED_CONTROL_20261103_v29.json'
    reg=read(registration);review_path=base/'nmda_charge_CPU_TRAIN_review_01/review.json';review=read(review_path)
    cpu_path=base/'nmda_charge_CPU_reference_01/report.json';reference=read(cpu_path)
    if (review['status']!='verified' or review['CPU_reference']!=bind(cpu_path)
            or review['model_registration']!=bind(registration) or not reference['passed']):
        raise ValueError('Independent both-task full-neuron CPU verification must precede source preparation')
    for name,digest in reg['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Frozen physical source changed')
    verify(ROOT)
    if (ROOT/'behavioral/research/nmda_charge_nominal.py').read_bytes()!=derive(ROOT):
        raise ValueError('Undeclared two-device probe modification')
    run='20261031t201300z-nmda-charge-'+stamp
    target=ROOT/'dist/kaggle_parallel_vision'/run;work=ROOT.parent/'work/kaggle_parallel_vision'/run
    if target.exists() or work.exists():raise FileExistsError('Never overwrite a scientific preparation')
    specs=[('yasharrs','yasharrs',3),('yasharrshahir','personal',4)]
    quota_path=Path(quota_path).resolve();quota=read(quota_path);now=datetime.now(timezone.utc)
    for account,profile,k in specs:
        q=quota[account]
        if (q['status']!='available' or q['profile']!=profile or q.get('remaining_hours',0)<.75
                or not 0<=(now-datetime.fromisoformat(q['checked_at'])).total_seconds()<600):
            raise ValueError('Fresh exact-account quota with a conservative45minute allowance required')
    target.mkdir(parents=True);work.mkdir(parents=True)
    source=work/'source_portable';source.mkdir()
    for folder in ('decision','bridge','behavioral'):
        for path in (ROOT/folder).rglob('*.py'):
            destination=source/path.relative_to(ROOT);destination.parent.mkdir(parents=True,exist_ok=True)
            destination.write_bytes(path.read_bytes())
    validation=source/'validation_evidence/nmda_charge'
    shutil.copytree(cpu_path.parent,validation)
    old_run='20261030t184500z-dual-gpu-check';old_work=ROOT.parent/'work/kaggle_parallel_vision'/old_run
    old_jobs=ROOT/'dist/kaggle_parallel_vision'/old_run/'jobs_manifest.json';old=read(old_jobs)['jobs'][0]
    inv_path=old_work/'artifact_inventory'/('wang-dual-check.json');inventory=read(inv_path)
    if not inventory['backup_complete'] or read(old_work/'verified/comparison.json')['status']!='verified':
        raise ValueError('Exact original full-native default replay must be preserved')
    anchors={}
    for k in (3,4):
        name=f'human_outputs/K{k}/gpu0/sequential.npz'
        item=next(v for v in inventory['files'] if v['name']==name);oldpath=Path(item['local_path'])
        if sha(oldpath)!=item['sha256']:raise ValueError('Old raw nominal anchor changed')
        relative=f'validation_evidence/old_nominal_anchor_K{k}.npz';shutil.copyfile(oldpath,source/relative)
        anchors[k]=dict(relative_path=relative,sha256=item['sha256'],ref=old['kernel_slug'],version=1,
                        role='old_full20replica_default_preferred_constant_input;noimageorhuman',native_seed=1729)
    files={p.relative_to(source).as_posix():sha(p) for p in source.rglob('*') if p.is_file()}
    # This allowlist contains Python code, simulated-neural fixtures and original
    # simulated-neural anchors only. No visual data, weights or subject records.
    if any(not(n.endswith('.py') or n.endswith('.npz') or n=='validation_evidence/nmda_charge/report.json') for n in files):
        raise ValueError('Unapproved physical-code payload')
    content=dict(schema='private_NMDA_charge_source_capsule_v29',contains_human_data=False,
                 human_outcomes_included=False,contains_vision_weights=False,files=files)
    write_json(source/'source_manifest.json',content)
    bundle=target/'source.zip'
    with zipfile.ZipFile(bundle,'x',zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for path in sorted(source.rglob('*')):
            if path.is_file():archive.write(path,path.relative_to(source).as_posix())
    required=bundle.stat().st_size*4+2*256*1024**2+512*1024**2
    free=shutil.disk_usage(work).free
    if free<required:raise OSError('Insufficient source/output/save-reserve storage; no submission attempted')
    check="import sys;from pathlib import Path;sys.path.insert(0,sys.argv[1]);import decision.nmda_charge_validation as v;import behavioral.research.nmda_charge_nominal as n;assert Path(v.__file__).is_relative_to(Path(sys.argv[1]));assert Path(n.__file__).is_relative_to(Path(sys.argv[1]));print('IMMUTABLE_PHYSICAL_IMPORTS_PASS')"
    answer=subprocess.run([str(ROOT.parent/'work/vision_runtime/Scripts/python.exe'),'-I','-c',check,str(source.resolve())],capture_output=True,text=True,timeout=90,cwd=source)
    (work/'isolated_import.log').write_text(answer.stdout+answer.stderr,encoding='utf-8')
    if answer.returncode or 'IMMUTABLE_PHYSICAL_IMPORTS_PASS' not in answer.stdout:
        raise RuntimeError('Independent capsule import failed; no upload/submission')
    old_metadata=read(Path(read(ROOT/'dist/kaggle_parallel_vision/20261031t201300z-wang-time-scale-20261103t140957z/jobs_manifest.json')['jobs'][0]['directory'])/'kernel-metadata.json')
    jobs=[]
    for account,profile,k in specs:
        name=f'wang-nmda-{k}c';directory=target/name;directory.mkdir()
        source_spec=dict(ref=account+'/wang-nmda-source-'+sha(bundle)[:12]+'-b1',file_name='nmda_charge_source.bin',
                         sha256=sha(bundle),is_private=True,version=1)
        job=dict(job=name,account=account,profile=profile,n_choices=k,tasks=[f'{k}class'],profiles=['reference'],
            directory=str(directory),kernel_slug=account+'/'+name+'-'+stamp,run_id=run,round_id='20261031t201300z',
            stage='research_NMDA_area_matched_nominal_control',operation='nominal_only_NMDA_area_control',
            family=f'{k}choice full2000-neuron NMDA decay/amplitude nominal control; no human fit',
            bundle_path=str(bundle),bundle_sha256=sha(bundle),bundle_input=source_spec,expected_version_number=1,
            expected_input_versions={source_spec['ref'].split('/')[1]:dict(owner=account,version=1)},
            gpu_required=True,requested_machine_shape='NvidiaTeslaT4',required_GPU_workers=2,
            current_NMDA_charge_v29=True,wall_seconds=43200,software_notebook_cap_seconds=None,
            nominal_anchor=anchors[k],CPU_reference_sha256=sha(cpu_path),CPU_independent_review=bind(review_path),
            nmda_area_points=reference['parameter_cases']['charge_ab'],native_seed=1729,
            decision_readout=dict(rule='gated_sustained_same_winner',threshold_hz=20.,margin_hz=0.,dwell_ms=50.,gate_fraction=.25 if k==3 else 0.),
            snn_training=False,human_fitting=False,human_data_uploaded=False,new_native_image_paths=0,
            native_control_paths=80,scientific_preflight=dict(eligible=True,scope='nominal technical probe only'),
            hardware_quota=bind(quota_path),prior_GPU_costs=bind(base/'account_costs_after_time_scale_01.json'),
            nominal_control_hypothesis=bind(registration),independent_review_required=True,
            no_automatic_retry=False,no_automatic_next_stage=True)
        body='JOB_JSON = '+repr(json.dumps(job,separators=(',',':')))+'\n'+BOOT
        compile(body,'nominal_notebook','exec')
        notebook=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3')),
            cells=[dict(cell_type='markdown',metadata={},source='# Full Wang: NMDA isolated-area control\nPrivate nominal-only physical probe. No image/human fitting or SNN training.'),
                   dict(cell_type='code',metadata={},source=body,execution_count=None,outputs=[])])
        nb=directory/'nmda_charge.ipynb';write_json(nb,notebook);job['notebook_sha256']=sha(nb)
        metadata={n:old_metadata[n] for n in ('docker_image','docker_image_pinning_type') if n in old_metadata}
        metadata.update(id=job['kernel_slug'],title=job['kernel_slug'].split('/')[1],code_file=nb.name,
            language='python',kernel_type='notebook',is_private=True,enable_gpu=True,enable_tpu=False,
            enable_internet=True,dataset_sources=[source_spec['ref']],kernel_sources=[],competition_sources=[],machine_shape='NvidiaTeslaT4')
        write_json(directory/'kernel-metadata.json',metadata);write_json(directory/'job-spec.json',job);jobs.append(job)
    manifest=target/'jobs_manifest.json';write_json(manifest,dict(schema='parallel_vision_jobs_v1',run_id=run,
        round_id='20261031t201300z',stage='research_NMDA_area_matched_nominal_control',jobs=jobs))
    result=dict(status='prepared_not_submitted',run_id=run,jobs=bind(manifest),state=str(work/'deployment.json'),
        model_registration=bind(registration),CPU_independent_review=bind(review_path),source_bundle=bind(bundle),
        original_nominal_anchors=anchors,source_allowlist=files,contains_raw_humans=False,contains_SNN_weights=False,
        private_own_account_sources_only=True,nominal_control_paths_planned=160,new_image_paths=0,
        required_bytes=required,free_before_bytes=free,save_reserve_bytes=512*1024**2,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
        source_sha256={n:sha(ROOT/n) for n in ['tools/build_nmda_charge_nominal_jobs_bin01.py','tools/nmda_charge_nominal_source.py','behavioral/research/nmda_charge_nominal.py']},
        human_fit_accepted=False,goal_complete=False)
    write_json(work/'preparation.json',result);return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--stamp',required=True)
    parser.add_argument('--quota',type=Path,required=True);args=parser.parse_args()
    print(json.dumps(build(args.stamp,args.quota)))
