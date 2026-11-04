"""Prepare two private, nominal-only physical probes; never submit here."""
from datetime import datetime,timezone
from pathlib import Path
import argparse
import ast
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
from tools.build_nmda_charge_nominal_jobs import BOOT as PARENT_BOOT
from tools.synaptic_precision_graph_source import verify
from tools.synaptic_precision_canary_source import derive
from decision.synaptic_precision import SynapticCircuit


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def bind(path):return dict(path=str(Path(path).resolve()),sha256=sha(path))


def build(stamp,quota_path):
    tick,cpu=time.monotonic(),time.process_time();base=ROOT.parent/'work/pooled_human_fit_20261104_v30'
    registration=ROOT/'research/WANG_SYNAPTIC_PRECISION_CONTROL_20261104_v30.json'
    review_path=base/'synaptic_CPU_independent_review_01/review.json';review=read(review_path)
    cpu_path=base/'synaptic_cpu_validation_01/report.json';reference=read(cpu_path)
    if review['status']!='verified' or review['CPU_reference']!=bind(cpu_path) or not reference['passed']:
        raise ValueError('Independent both-task full-neuron CPU review required')
    for name,digest in reference['source_hashes'].items():
        if sha(ROOT/'decision'/name)!=digest:raise ValueError('Validated physical source changed')
    verify(ROOT)
    if (ROOT/'behavioral/research/synaptic_precision_nominal.py').read_bytes()!=derive(ROOT):
        raise ValueError('Retained native physical probe derivation differs')
    run='goal30-synapse-'+stamp;target=ROOT/'dist/kaggle_parallel_vision'/run
    work=ROOT.parent/'work/kaggle_parallel_vision'/run
    if target.exists() or work.exists():raise FileExistsError('Preserve prior scientific preparation')
    specs=[('aahm18766','aahm18766',3),('barekati77','barekati77',4)]
    quota_path=Path(quota_path).resolve();quotas=read(quota_path)
    for account,profile,k in specs:
        q=quotas[account];age=(datetime.now(timezone.utc)-datetime.fromisoformat(q['checked_at'])).total_seconds()
        if q['status']!='available' or q['profile']!=profile or q['remaining_hours']<.75 or not 0<=age<600:
            raise ValueError('Fresh exact-account quota and conservative45minute resource allowance required')
    target.mkdir(parents=True);work.mkdir(parents=True);source=work/'source_portable';source.mkdir()
    for folder in ('decision','bridge','behavioral'):
        for path in (ROOT/folder).rglob('*.py'):
            dest=source/path.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(path.read_bytes())
    validation=source/'validation_evidence/synaptic_precision'
    validation.mkdir(parents=True)
    for path in cpu_path.parent.rglob('*'):
        if path.is_file() and (path.suffix=='.npz' or path.name=='report.json'):
            dest=validation/path.relative_to(cpu_path.parent);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,dest)
    old_work=ROOT.parent/'work/kaggle_parallel_vision/20261030t184500z-dual-gpu-check'
    old_jobs=read(ROOT/'dist/kaggle_parallel_vision/20261030t184500z-dual-gpu-check/jobs_manifest.json')
    inventory=read(old_work/'artifact_inventory/wang-dual-check.json');old=old_jobs['jobs'][0]
    if not inventory['backup_complete'] or read(old_work/'verified/comparison.json')['status']!='verified':
        raise ValueError('Preserved original actual20replica native anchor required')
    anchors={}
    for k in (3,4):
        item=next(v for v in inventory['files'] if v['name']==f'human_outputs/K{k}/gpu0/sequential.npz')
        oldpath=Path(item['local_path'])
        if sha(oldpath)!=item['sha256']:raise ValueError('Historical actual native anchor changed')
        relative=f'validation_evidence/old_nominal_anchor_K{k}.npz';shutil.copyfile(oldpath,source/relative)
        anchors[k]=dict(relative_path=relative,sha256=item['sha256'],ref=old['kernel_slug'],version=1,
            native_seed=1729,role='unchanged_full20replica_native_default_preferred_control_not_a_new_datum')
    files={p.relative_to(source).as_posix():sha(p) for p in source.rglob('*') if p.is_file()}
    if any(not(n.endswith('.py') or n.endswith('.npz') or n=='validation_evidence/synaptic_precision/report.json') for n in files):
        raise ValueError('Code/physical-neural-fixture-only capsule required')
    write_json(source/'source_manifest.json',dict(schema='private_synaptic_precision_source_v30',
        contains_human_data=False,human_outcomes_included=False,contains_vision_weights=False,files=files))
    bundle=target/'source.zip'
    with zipfile.ZipFile(bundle,'x',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for path in sorted(source.rglob('*')):
            if path.is_file():z.write(path,path.relative_to(source).as_posix())
    required=bundle.stat().st_size*4+2*256*1024**2+512*1024**2;free=shutil.disk_usage(work).free
    if free<required:raise OSError('Insufficient physical-output/save-reserve storage; no submission')
    code="import sys;from pathlib import Path;sys.path.insert(0,sys.argv[1]);import decision.synaptic_precision_validation as v;import behavioral.research.synaptic_precision_nominal as n;assert Path(v.__file__).is_relative_to(Path(sys.argv[1]));assert Path(n.__file__).is_relative_to(Path(sys.argv[1]));print('IMMUTABLE_PHYSICS_IMPORTS_PASS')"
    answer=subprocess.run([str(ROOT.parent/'work/vision_runtime/Scripts/python.exe'),'-I','-c',code,str(source)],
        capture_output=True,text=True,timeout=90,cwd=source)
    (work/'isolated_import.log').write_text(answer.stdout+answer.stderr,encoding='utf-8')
    if answer.returncode or 'IMMUTABLE_PHYSICS_IMPORTS_PASS' not in answer.stdout:
        raise RuntimeError('Isolated physical source import failed')
    boot=PARENT_BOOT.replace('behavioral.research.nmda_charge_nominal','behavioral.research.synaptic_precision_nominal').replace("validation_evidence/nmda_charge","validation_evidence/synaptic_precision")
    ast.parse(boot)
    jobs=[];points=[SynapticCircuit(sensory_event_scale=2.5).to_dict(),
        SynapticCircuit(inhibitory_tau_ms=16.,gaba_decay_ms=8.).to_dict()]
    old_metadata=read(Path(old['directory'])/'kernel-metadata.json')
    for account,profile,k in specs:
        name=f'wang-synapse-{k}c';directory=target/name;directory.mkdir()
        spec=dict(ref=account+'/wang-synapse-src-'+sha(bundle)[:12],file_name='synaptic_source.bin',
            sha256=sha(bundle),is_private=True,version=1)
        job=dict(job=name,account=account,profile=profile,n_choices=k,tasks=[f'{k}class'],profiles=['reference'],
            directory=str(directory),kernel_slug=account+'/'+name+'-'+stamp,run_id=run,round_id='20261031t201300z',
            stage='research_synaptic_precision_nominal_v30',operation='nominal_physics_only',
            family=f'{k}choice full2000-neuron synaptic/sensory-event physics probe; no human fit',
            bundle_path=str(bundle),bundle_sha256=sha(bundle),bundle_input=spec,expected_version_number=1,
            expected_input_versions={spec['ref'].split('/')[1]:dict(owner=account,version=1)},
            gpu_required=True,requested_machine_shape='NvidiaTeslaT4',required_GPU_workers=2,
            current_synaptic_precision_v30=True,wall_seconds=43200,software_notebook_cap_seconds=None,
            nominal_anchor=anchors[k],CPU_reference_sha256=sha(cpu_path),CPU_independent_review=bind(review_path),
            nominal_points=points,native_seed=1729,decision_readout=dict(rule='gated_sustained_same_winner',
                threshold_hz=20.,margin_hz=0.,dwell_ms=50.,gate_fraction=.25 if k==3 else 0.),
            snn_training=False,human_fitting=False,human_data_uploaded=False,new_native_image_paths=0,
            native_control_paths=80,scientific_preflight=dict(eligible=True,scope='nominal physics only'),
            hardware_quota=bind(quota_path),nominal_control_hypothesis=bind(registration),
            independent_review_required=True,no_automatic_retry=False,no_automatic_next_stage=True)
        body='JOB_JSON = '+repr(json.dumps(job,separators=(',',':')))+'\n'+boot;ast.parse(body)
        notebook=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3')),
            cells=[dict(cell_type='markdown',metadata={},source='# Full Wang: new synaptic and sensory-event parameters\nPrivate physical probe, independent CPU/CUDA and real argument readback. No human fitting or SNN training.'),
                dict(cell_type='code',metadata={},source=body,execution_count=None,outputs=[])])
        nb=directory/'synaptic_precision.ipynb';write_json(nb,notebook);job['notebook_sha256']=sha(nb)
        meta={n:old_metadata[n] for n in ('docker_image','docker_image_pinning_type') if n in old_metadata}
        meta.update(id=job['kernel_slug'],title=job['kernel_slug'].split('/')[1],code_file=nb.name,language='python',
            kernel_type='notebook',is_private=True,enable_gpu=True,enable_tpu=False,enable_internet=True,
            dataset_sources=[spec['ref']],kernel_sources=[],competition_sources=[],machine_shape='NvidiaTeslaT4')
        write_json(directory/'kernel-metadata.json',meta);write_json(directory/'job-spec.json',job);jobs.append(job)
    manifest=target/'jobs_manifest.json';write_json(manifest,dict(schema='parallel_vision_jobs_v1',run_id=run,
        round_id='20261031t201300z',stage='research_synaptic_precision_nominal_v30',jobs=jobs))
    result=dict(status='prepared_not_submitted',run_id=run,jobs_manifest=bind(manifest),state=str(work/'deployment.json'),
        registration=bind(registration),CPU_independent_review=bind(review_path),source_bundle=bind(bundle),
        storage=dict(required_bytes=required,free_before_bytes=free,save_reserve_bytes=512*1024**2),
        native_control_paths_planned=160,new_native_image_paths=0,new_human_fits=0,
        all_previous_costs_retained=True,actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
        human_fit_accepted=False,protected_best_changed=False,goal_complete=False)
    write_json(work/'preparation.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stamp',required=True);p.add_argument('--quota',type=Path,required=True)
    a=p.parse_args();print(json.dumps(build(a.stamp,a.quota)))
