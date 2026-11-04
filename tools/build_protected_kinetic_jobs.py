"""Prepare, never submit, four registered kinetic controls on two private GPUs jobs."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import ast
import hashlib
import json
import shutil
import subprocess
import sys
import time
import zipfile
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0, str(ROOT))
from tools.kaggle_parallel_vision import write_json
from tools.build_nmda_charge_nominal_jobs import BOOT
from tools.protected_kinetic_nominal_source import derive
from decision.synaptic_precision import SynapticCircuit
from decision.synaptic_precision_validation import source_hashes

BASE = ROOT.parent/'work/pooled_human_fit_20261104_v30'
REG = ROOT/'research/PROTECTED_KINETIC_SENSITIVITY_20261104_v30.json'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def bind(path):return dict(path=str(Path(path).resolve()),sha256=sha(path))


def portable_fixtures(destination):
    cpu_path = BASE/'protected_kinetic_CPU_01/report.json'
    review_path = BASE/'protected_kinetic_CPU_review_01.json'
    saved, review = read(cpu_path), read(review_path)
    if (review['status'] != 'verified_CPU_only_CUDA_and_native_images_pending'
        or review['fixture'] != bind(cpu_path) or saved['registration'] != bind(REG)
        or saved['source_hashes'] != source_hashes()):
        raise ValueError('Independent registered new-value CPU proof required')
    destination.mkdir(parents=True)
    def copy(spec):
        path = Path(spec['path'])
        if bind(path) != spec or not path.is_relative_to(cpu_path.parent):
            raise ValueError('Only exact saved physical fixtures may enter the capsule')
        rel = path.relative_to(cpu_path.parent).as_posix()
        dest = destination/rel;dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,dest)
        return dict(relative_path=rel,sha256=spec['sha256'])
    report = copy(bind(cpu_path))
    index = dict(schema='relocated_protected_kinetic_CPU_fixture_index_v30',
                 original_report=report,source_hashes=saved['source_hashes'],tasks={})
    for task, value in saved['tasks'].items():
        cases = {'default':dict(parameters=[SynapticCircuit().to_dict()]*2,snapshot=copy(value['default']))}
        for case in saved['cases']:
            if case['task'] == task:
                cases[case['id']] = dict(parameters=case['parameters'],snapshot=copy(case['snapshot']))
        index['tasks'][task[0]] = dict(config=value['config'],fixture=copy(value['fixture']),cases=cases)
        copy(value['original'])
    write_json(destination/'index.json',index)
    return cpu_path,review_path,destination/'index.json'


def build(stamp,quota_path):
    tick,cpu = time.monotonic(),time.process_time()
    reg = read(REG)
    if (ROOT/'behavioral/research/protected_kinetic_nominal.py').read_bytes()!=derive(ROOT):
        raise ValueError('Retained full-Wang probe derivation differs')
    run = 'goal30-protected-kinetics-'+stamp
    target,work = ROOT/'dist/kaggle_parallel_vision'/run,ROOT.parent/'work/kaggle_parallel_vision'/run
    if target.exists() or work.exists():raise FileExistsError('Preserve each scientific preparation')
    specs = [('yasharrs','yasharrs',3),('yasharrshahir','personal',4)]
    quota_path = Path(quota_path).resolve();quotas = read(quota_path)
    for account,profile,k in specs:
        q=quotas[account];age=(datetime.now(timezone.utc)-datetime.fromisoformat(q['checked_at'])).total_seconds()
        if q['status']!='available' or q['profile']!=profile or q['remaining_hours']<.75 or not 0<=age<600:
            raise ValueError('Fresh account quota and conservative45minute allowance required')
    target.mkdir(parents=True);work.mkdir(parents=True);source=work/'source_portable';source.mkdir()
    for folder in ('decision','bridge','behavioral'):
        for path in (ROOT/folder).rglob('*.py'):
            dest=source/path.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,dest)
    cpu_path,review_path,index_path=portable_fixtures(source/'validation_evidence/protected_kinetics')
    old_work=ROOT.parent/'work/kaggle_parallel_vision/20261030t184500z-dual-gpu-check'
    old=read(ROOT/'dist/kaggle_parallel_vision/20261030t184500z-dual-gpu-check/jobs_manifest.json')['jobs'][0]
    inventory=read(old_work/'artifact_inventory/wang-dual-check.json')
    if not inventory['backup_complete'] or read(old_work/'verified/comparison.json')['status']!='verified':
        raise ValueError('Original actual20replica default anchor required')
    anchors={}
    for k in (3,4):
        item=next(v for v in inventory['files'] if v['name']==f'human_outputs/K{k}/gpu0/sequential.npz')
        path=Path(item['local_path'])
        if sha(path)!=item['sha256']:raise ValueError('Original default anchor changed')
        relative=f'validation_evidence/old_nominal_anchor_K{k}.npz';shutil.copyfile(path,source/relative)
        anchors[k]=dict(relative_path=relative,sha256=item['sha256'],ref=old['kernel_slug'],version=1,
                        native_seed=1729,role='original_full20_default_replay_not_new_data')
    files={p.relative_to(source).as_posix():sha(p) for p in source.rglob('*') if p.is_file()}
    if any(not(n.endswith(('.py','.npz')) or n in ('validation_evidence/protected_kinetics/report.json','validation_evidence/protected_kinetics/index.json')) for n in files):
        raise ValueError('Only code and deterministic physical fixtures may upload')
    write_json(source/'source_manifest.json',dict(schema='private_protected_kinetic_source_v30',
        contains_human_data=False,human_outcomes_included=False,contains_vision_weights=False,files=files))
    bundle=target/'source.zip'
    with zipfile.ZipFile(bundle,'x',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(source.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(source).as_posix())
    # The completed identical-size nominal jobs published <13MB each. Reserve
    # at least ten times the largest independently preserved per-job output,
    # plus all local/server code copies and a separate512MiB save reserve.
    previous=ROOT.parent/'work/kaggle_parallel_vision/goal30-synapse-path-20261104t103100z/artifact_inventory'
    past=[read(p) for p in previous.glob('*.json')]
    if len(past)!=2 or not all(p['backup_complete'] for p in past):raise ValueError('Preserved full nominal output history required for storage forecast')
    observed=max(sum(v.get('downloaded_bytes',0) for v in p['files']) for p in past)
    per_job_output=max(128*1024**2,10*observed)
    required=bundle.stat().st_size*4+2*per_job_output+512*1024**2
    free=shutil.disk_usage(work).free
    if free<required:raise OSError('Complete nominal-output forecast and512MiB save reserve do not fit')
    code="import sys;from pathlib import Path;sys.path.insert(0,sys.argv[1]);import decision.protected_kinetic_validation as v;import behavioral.research.protected_kinetic_nominal as n;assert Path(v.__file__).is_relative_to(Path(sys.argv[1]));assert Path(n.__file__).is_relative_to(Path(sys.argv[1]));[v.load_index(Path(sys.argv[1])/'validation_evidence/protected_kinetics',k) for k in (3,4)];print('IMMUTABLE_NEW_KINETIC_IMPORTS_PASS')"
    answer=subprocess.run([str(ROOT.parent/'work/vision_runtime/Scripts/python.exe'),'-I','-c',code,str(source)],
                          capture_output=True,text=True,timeout=90,cwd=source)
    (work/'isolated_import.log').write_text(answer.stdout+answer.stderr,encoding='utf-8')
    if answer.returncode or 'IMMUTABLE_NEW_KINETIC_IMPORTS_PASS' not in answer.stdout:raise RuntimeError('Cold immutable fixture/worker import failed')
    boot=BOOT.replace('behavioral.research.nmda_charge_nominal','behavioral.research.protected_kinetic_nominal').replace('validation_evidence/nmda_charge','validation_evidence/protected_kinetics')
    ast.parse(boot);jobs=[];oldmeta=read(Path(old['directory'])/'kernel-metadata.json')
    for account,profile,k in specs:
        name=f'wang-kinetics-{k}c';directory=target/name;directory.mkdir()
        spec=dict(ref=account+'/wang-kinetic-src-'+sha(bundle)[:12],file_name='kinetic_source.bin',sha256=sha(bundle),is_private=True,version=1)
        points=[p for p in reg['points'] if p['task']==f'{k}class']
        job=dict(job=name,account=account,profile=profile,n_choices=k,tasks=[f'{k}class'],profiles=['reference'],
            directory=str(directory),kernel_slug=account+'/'+name+'-'+stamp,run_id=run,round_id='20261031t201300z',
            stage='research_protected_kinetic_nominal_v30',operation='nominal_physics_only',
            family=f'{k}choice full2000-neuron one-at-a-time kinetic controls; no human fit',
            bundle_path=str(bundle),bundle_sha256=sha(bundle),bundle_input=spec,expected_version_number=1,
            expected_input_versions={spec['ref'].split('/')[1]:dict(owner=account,version=1)},
            gpu_required=True,requested_machine_shape='NvidiaTeslaT4',required_GPU_workers=2,
            current_protected_kinetic_v30=True,wall_seconds=43200,software_notebook_cap_seconds=None,
            nominal_anchor=anchors[k],CPU_reference_sha256=sha(cpu_path),CPU_independent_review=bind(review_path),
            CPU_portable_index_sha256=sha(index_path),nominal_point_ids=[p['id'] for p in points],
            nominal_points=[SynapticCircuit(**p['changed']).to_dict() for p in points],
            native_seed=1729,decision_readout=dict(rule='gated_sustained_same_winner',threshold_hz=20.,margin_hz=0.,dwell_ms=50.,gate_fraction=.25 if k==3 else 0.),
            snn_training=False,human_fitting=False,human_data_uploaded=False,new_native_image_paths=0,native_control_paths=80,
            scientific_preflight=dict(eligible=True,scope='new-value physical validation and nominal controls only'),
            hardware_quota=bind(quota_path),nominal_control_hypothesis=bind(REG),independent_review_required=True,
            no_automatic_retry=False,no_automatic_next_stage=True)
        body='JOB_JSON = '+repr(json.dumps(job,separators=(',',':')))+'\n'+boot;ast.parse(body)
        nb=directory/'protected_kinetic.ipynb'
        write_json(nb,dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3')),
            cells=[dict(cell_type='markdown',metadata={},source='# Full Wang: four prospective kinetic controls\nPrivate full-neuron CPU/CUDA, runtime readback, original default replay and nominal operating-point checks. No human fit or SNN training.'),
                   dict(cell_type='code',metadata={},source=body,execution_count=None,outputs=[])]))
        job['notebook_sha256']=sha(nb)
        meta={n:oldmeta[n] for n in ('docker_image','docker_image_pinning_type') if n in oldmeta}
        meta.update(id=job['kernel_slug'],title=job['kernel_slug'].split('/')[1],code_file=nb.name,language='python',kernel_type='notebook',
                    is_private=True,enable_gpu=True,enable_tpu=False,enable_internet=True,dataset_sources=[spec['ref']],kernel_sources=[],competition_sources=[],machine_shape='NvidiaTeslaT4')
        write_json(directory/'kernel-metadata.json',meta);write_json(directory/'job-spec.json',job);jobs.append(job)
    manifest=target/'jobs_manifest.json';write_json(manifest,dict(schema='parallel_vision_jobs_v1',run_id=run,round_id='20261031t201300z',stage='research_protected_kinetic_nominal_v30',jobs=jobs))
    result=dict(status='prepared_not_submitted',run_id=run,jobs_manifest=bind(manifest),state=str(work/'deployment.json'),
        registration=bind(REG),CPU_independent_review=bind(review_path),source_bundle=bind(bundle),
        storage=dict(required_bytes=required,free_before_bytes=free,save_reserve_bytes=512*1024**2,
                     previous_largest_complete_job_bytes=observed,complete_output_upper_bound_bytes=2*per_job_output),
        native_control_paths_planned=160,new_native_image_paths=0,new_human_fits=0,all_previous_costs_retained=True,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,human_fit_accepted=False,protected_best_changed=False,goal_complete=False)
    write_json(work/'preparation.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stamp',required=True);p.add_argument('--quota',type=Path,required=True)
    a=p.parse_args();r=build(a.stamp,a.quota);print(json.dumps(r))
