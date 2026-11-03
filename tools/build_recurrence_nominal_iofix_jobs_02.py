"""Private on/off CUDA and label-free drive canaries after the independent CPU proof."""
from datetime import datetime, timezone
from pathlib import Path
import argparse
import ast
import hashlib
import json
import shutil
import subprocess
import time
import zipfile
from tools.seal_nmda_charge_image_review import read, meta as bind
from tools.kaggle_parallel_vision import write_json
from tools.build_nmda_charge_nominal_jobs_bin01 import BOOT as ORIGINAL_BOOT
from tools.recurrence_argument_repair_sources import worker as derive, materialize

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent / 'work/pooled_human_fit_20261103_v29'


def build(stamp,quota_path):
    tick,cpu=time.monotonic(),time.process_time()
    reg_path=ROOT/'research/TRUE_RECURRENCE_ARGUMENT_REPAIR_20261103_v29_02.json';reg=read(reg_path)
    reference_path=BASE/'true_recurrence_ablation_CPU_01/report.json'
    review_path=BASE/'true_recurrence_ablation_CPU_review_01/review.json'
    ref,review=read(reference_path),read(review_path)
    if (not ref['passed'] or review['status']!='verified_CPU_only' or not review['passed']
            or review['producer']!=bind(reference_path) or reg['CPU_independent_review']!=bind(review_path)):
        raise ValueError('Independently replayed both-task full-neuron CPU proof required')
    for name,h in reg['source_sha256'].items():
        if bind(ROOT/name)['sha256']!=h:raise ValueError('Registered source changed: '+name)
    materialize(ROOT)
    if (ROOT/'behavioral/research/recurrence_nominal_iofix.py').read_bytes()!=derive(ROOT):
        raise ValueError('Undeclared device/replay worker change')
    now=datetime.now(timezone.utc);quota=read(quota_path)
    specs=[('yasharrs','yasharrs',3),('yasharrshahir','personal',4)]
    for account,profile,k in specs:
        q=quota[account]
        if (q['status']!='available' or q['profile']!=profile or q.get('remaining_hours',0)<.75
                or not 0<=(now-datetime.fromisoformat(q['checked_at'])).total_seconds()<600):
            raise ValueError('Fresh exact-account quota >=45min required')
    run='20261031t201300z-recurrence-iofix-'+stamp
    target=ROOT/'dist/kaggle_parallel_vision'/run;work=ROOT.parent/'work/kaggle_parallel_vision'/run
    if target.exists() or work.exists():raise FileExistsError('Do not overwrite a preparation')
    target.mkdir(parents=True);work.mkdir(parents=True);source=work/'source_portable';source.mkdir()
    for folder in ('decision','bridge','behavioral'):
        for path in (ROOT/folder).rglob('*.py'):
            dest=source/path.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(path.read_bytes())
    # Four immutable producer/derivation files are rehashed by the CUDA fixture.
    for name in ref['source_hashes']:
        path=ROOT/name;dest=source/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(path.read_bytes())
    validation=source/'validation_evidence/recurrence'
    shutil.copytree(reference_path.parent,validation)
    shutil.copytree(review_path.parent,validation/'independent_review')
    old_ref=Path(ref['retained_CPU_reference']['path'])
    shutil.copytree(old_ref.parent,validation/'retained')
    old_run=ROOT.parent/'work/kaggle_parallel_vision/20261030t184500z-dual-gpu-check'
    inv=read(old_run/'artifact_inventory/wang-dual-check.json')
    if not inv['backup_complete'] or read(old_run/'verified/comparison.json')['status']!='verified':
        raise ValueError('Old actual full20 default activity anchor must be preserved')
    old_job=read(ROOT/'dist/kaggle_parallel_vision/20261030t184500z-dual-gpu-check/jobs_manifest.json')['jobs'][0]
    anchors={}
    for k in (3,4):
        item=next(v for v in inv['files'] if v['name']==f'human_outputs/K{k}/gpu0/sequential.npz')
        path=Path(item['local_path'])
        if bind(path)['sha256']!=item['sha256']:raise ValueError('Old raw anchor changed')
        rel=f'validation_evidence/old_nominal_anchor_K{k}.npz';shutil.copyfile(path,source/rel)
        anchors[k]=dict(relative_path=rel,sha256=item['sha256'],native_seed=1729,
            ref=old_job['kernel_slug'],version=1,
            role='Original full20 default nominal control, not image/human data')
    files={p.relative_to(source).as_posix():bind(p)['sha256'] for p in source.rglob('*') if p.is_file()}
    if any(not (n.endswith('.py') or n.endswith('.npz') or
                n.startswith('validation_evidence/recurrence/') and n.endswith('.json')) for n in files):
        raise ValueError('Unapproved source payload')
    write_json(source/'source_manifest.json',dict(schema='private_true_recurrence_source_v29',files=files,
        contains_human_data=False,human_outcomes_included=False,contains_vision_weights=False))
    bundle=target/'source.zip'
    with zipfile.ZipFile(bundle,'x',zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for p in sorted(source.rglob('*')):
            if p.is_file():archive.write(p,p.relative_to(source).as_posix())
    required=bundle.stat().st_size*4+2*256*1024**2+512*1024**2;free=shutil.disk_usage(work).free
    if free<required:raise OSError('Source/output/save-reserve forecast failed before upload')
    code="import sys;from pathlib import Path;sys.path.insert(0,sys.argv[1]);import decision.recurrence_ablation_validation_iofix as v;import behavioral.research.recurrence_nominal_iofix as n;assert Path(v.__file__).is_relative_to(Path(sys.argv[1]));assert Path(n.__file__).is_relative_to(Path(sys.argv[1]));print('IMMUTABLE_RECURRENCE_IMPORT_PASS')"
    answer=subprocess.run([str(ROOT.parent/'work/wang_runtime/Scripts/python.exe'),'-I','-c',code,str(source.resolve())],
        capture_output=True,text=True,cwd=source,timeout=90)
    (work/'isolated_import.log').write_text(answer.stdout+answer.stderr,encoding='utf-8')
    if answer.returncode or 'IMMUTABLE_RECURRENCE_IMPORT_PASS' not in answer.stdout:
        raise RuntimeError('Independent portable import failed before upload')
    boot=ORIGINAL_BOOT.replace('import json,hashlib,zipfile,sys,subprocess,time,threading',
        'import json,hashlib,zipfile,sys,subprocess,time,threading,os')
    boot=boot.replace("sys.path.insert(0,str(code))", "sys.path.insert(0,str(code))\nos.environ['PYTHONPATH']=str(code)")
    boot=boot.replace('behavioral.research.nmda_charge_nominal','behavioral.research.recurrence_nominal_iofix')
    boot=boot.replace("'brian2cuda==1.0b1'","'brian2cuda==1.0b1','filelock==3.20.0'")
    boot=boot.replace('validation_evidence/nmda_charge','validation_evidence/recurrence')
    previous=read(ROOT/'dist/kaggle_parallel_vision/20261031t201300z-nmda-fulltrain-20261103t173607z/jobs_manifest.json')['jobs'][0]
    docker=read(Path(previous['directory'])/'kernel-metadata.json')
    jobs=[]
    for account,profile,k in specs:
        name=f'wang-recurio-{k}c';directory=target/name;directory.mkdir()
        digest=bind(bundle)['sha256'];slug=name+'-'+stamp
        spec=dict(ref=account+'/wang-recurio-source-'+digest[:12],file_name='recurrence_source_io.bin',
                  sha256=digest,is_private=True,version=1)
        points=[ref['parameter_cases']['retained_default'][0],ref['parameter_cases']['off100'][0]]
        job=dict(job=name,account=account,profile=profile,n_choices=k,tasks=[f'{k}class'],profiles=['reference'],
            directory=str(directory),kernel_slug=account+'/'+slug,run_id=run,round_id='20261031t201300z',
            stage='research_true_recurrence_IO_repair',operation='true_recurrence_nominal_only',
            family=f'{k}choice full2000-neuron recurrence on/off; CPU-CUDA and label-free drive range',
            bundle_path=str(bundle),bundle_sha256=digest,bundle_input=spec,expected_version_number=1,
            expected_input_versions={spec['ref'].split('/')[1]:dict(owner=account,version=1)},
            gpu_required=True,requested_machine_shape='NvidiaTeslaT4',required_GPU_workers=2,
            current_recurrence_ablation_v29=True,wall_seconds=43200,software_notebook_cap_seconds=None,
            nominal_anchor=anchors[k],CPU_reference_sha256=bind(reference_path)['sha256'],CPU_independent_review=bind(review_path),
            recurrence_points=points,nominal_gains=[1.,4.,16.,64.],native_seed=1729,
            decision_readout=dict(rule='gated_sustained_same_winner',threshold_hz=20.,margin_hz=0.,
                dwell_ms=50.,gate_fraction=.25 if k==3 else 0.),
            snn_training=False,human_fitting=False,human_data_uploaded=False,new_native_image_paths=0,
            native_control_paths=200,scientific_preflight=dict(eligible=True,scope='Technical/nominal only, not a human fit or recurrence necessity result'),
            hardware_quota=bind(quota_path),prior_GPU_costs=reg['prior_GPU_costs'],
            model_registration=bind(reg_path),independent_review_required=True,no_automatic_retry=False,no_automatic_next_stage=True)
        body='JOB_JSON = '+repr(json.dumps(job,separators=(',',':')))+'\n'+boot;compile(body,'recurrence_notebook','exec')
        nb=directory/'recurrence.ipynb'
        write_json(nb,dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3')),
            cells=[dict(cell_type='markdown',metadata={},source='# Full Wang recurrence on/off control\nPrivate technical and nominal checks only; no human records, image fitting or SNN retraining.'),
                   dict(cell_type='code',metadata={},source=body,execution_count=None,outputs=[])]))
        job['notebook_sha256']=bind(nb)['sha256']
        metadata={n:docker[n] for n in ('docker_image','docker_image_pinning_type') if n in docker}
        metadata.update(id=job['kernel_slug'],title=slug,code_file=nb.name,language='python',kernel_type='notebook',
            is_private=True,enable_gpu=True,enable_tpu=False,enable_internet=True,dataset_sources=[spec['ref']],
            kernel_sources=[],competition_sources=[],machine_shape='NvidiaTeslaT4')
        write_json(directory/'kernel-metadata.json',metadata);write_json(directory/'job-spec.json',job);jobs.append(job)
    manifest=target/'jobs_manifest.json';write_json(manifest,dict(schema='parallel_vision_jobs_v1',run_id=run,
        round_id='20261031t201300z',stage='research_true_recurrence_IO_repair',jobs=jobs))
    result=dict(status='prepared_not_submitted',run_id=run,jobs_manifest=bind(manifest),state_path=str(work/'deployment.json'),
        model_registration=bind(reg_path),CPU_independent_review=bind(review_path),source_bundle=bind(bundle),
        source_allowlist=files,contains_raw_humans=False,contains_SNN_weights=False,nominal_control_paths_planned=400,
        new_image_paths=0,required_bytes=required,free_before_bytes=free,save_reserve_bytes=512*1024**2,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,human_fit_accepted=False,goal_complete=False)
    write_json(work/'preparation.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stamp',required=True);p.add_argument('--quota',type=Path,required=True)
    a=p.parse_args();r=build(a.stamp,a.quota)
    print(json.dumps({n:r[n] for n in ('status','run_id','jobs_manifest','state_path','required_bytes','free_before_bytes')}))
