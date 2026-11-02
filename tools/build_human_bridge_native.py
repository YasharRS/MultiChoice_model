"""Prepare one private, paired full-Wang transfer of qualified human heads.

No uploads, fitting, extraction, access grants or submission. The immutable
parent source, equations, numerical fixtures and reference evidence are kept.
"""
from __future__ import annotations
import argparse,ast,base64,copy,hashlib,io,json,shutil,subprocess,sys,zipfile,zlib
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import nbformat
import numpy as np
from behavioral.pilot.common import read,write,sha
from behavioral.research.human_bridge_plan import make_plan,reconstruct_plan,NATIVE_SEED,BACKEND
from bridge.human_bridge_capsule import HumanBridgeEvidenceCapsule,batch_input
from decision.config import WangConfig
from tools.build_shared_variability_jobs import checked_reference,REFERENCE,PHASE
from tools.build_current_noisy_r10 import read_zip_manifest
from tools.build_locked_full_pilot import isolated_check
from tools.build_human_pilot import notebook_code
from tools.prepare_causal_coupling import offline_execute
from tools.prepare_t4_vision_retry import GPU_IMAGE
from tools.human_bridge_source import derive_gpu

ADDITIONS=('bridge/human_bridge_capsule.py','behavioral/research/human_bridge_plan.py',
    'behavioral/research/human_bridge_gpu.py')
CONTEXTS=['source_0','source_2','source_3','subject_4']


def source_bundle(parent,anchor,inputs):
    with zipfile.ZipFile(parent['bundle_path']) as z:
        old=read_zip_manifest(z);files={n:z.read(n) for n in old['files']}
    if sha(parent['bundle_path'])!=parent['bundle_sha256']:raise ValueError('Parent source changed')
    if derive_gpu((ROOT/'behavioral/research/input_compression_gpu.py').read_bytes()).decode().replace('\r\n','\n') != (ROOT/'behavioral/research/human_bridge_gpu.py').read_text():
        raise ValueError('Protected native executor changed')
    for name in ADDITIONS:
        if name in files:raise ValueError('Never replace original runtime')
        files[name]=(ROOT/name).read_bytes()
    for p in sorted((inputs/'human_evidence').rglob('*')):
        if p.is_file():files[p.relative_to(inputs).as_posix()]=p.read_bytes()
    files['input_anchor/activity.npz']=Path(anchor['local_path']).read_bytes()
    source=dict(old,files={n:hashlib.sha256(b).hexdigest() for n,b in sorted(files.items())},
        retained_runtime_sha256=old['files'],
        retained_neuronal_sha256={n:d for n,d in old['files'].items() if n.startswith(('decision/','validation_evidence/'))},
        retained_evidence_sha256={n:d for n,d in old['files'].items() if n.startswith('evidence_inputs/')},
        verified_parent_bundle_sha256=parent['bundle_sha256'],
        contains_human_data=False,human_outcomes_included=False,contains_vision_weights=False,
        raw_human_records_included=False,human_response_targets_included=False,human_supervision_used=True,
        source_overlay_changes_wang_equations=False,source_overlay_changes_evidence=True,
        overlay_scope='Explicit human-TRAIN output heads; original SNN/RFF basis, native Wang and reference evidence preserved')
    memory=io.BytesIO()
    with zipfile.ZipFile(memory,'w',zipfile.ZIP_STORED) as z:
        for n,b in sorted(dict(files,**{'source_manifest.json':json.dumps(source,sort_keys=True,separators=(',',':')).encode()}).items()):
            info=zipfile.ZipInfo(n,(1980,1,1,0,0,0));info.create_system=3;info.external_attr=0o600<<16;z.writestr(info,b)
    return memory.getvalue(),source


def build(stamp,quota_path):
    if len(stamp)!=16 or any(c not in '0123456789tz' for c in stamp):raise ValueError('Explicit UTC stamp required')
    base=ROOT.parent/'work/pooled_human_fit_20261101';inputs=base/'human_bridge_native_inputs_01'
    regpath=ROOT/'research/HUMAN_BRIDGE_NATIVE_3C_20261102.json';reg=read(regpath)
    if reg['contexts']!=CONTEXTS or reg['capsule_preparation']['sha256']!=sha(inputs/'preparation.json'):
        raise ValueError('Registered verified preparation changed')
    quota_path=Path(quota_path).resolve();q=read(quota_path)
    if (q['account']!='yasharrs' or q['status']!='available' or q['remaining_hours']<1
            or not 0<=(datetime.now(timezone.utc)-datetime.fromisoformat(q['checked_at'])).total_seconds()<1800):
        raise ValueError('Fresh GPU allowance required')
    parent,_,candidate,policy,anchor,sizes,lockpath=checked_reference('3class')
    cap=HumanBridgeEvidenceCapsule(inputs/'human_evidence',sha(inputs/'human_evidence/manifest.json'),
        '3class',parent['expected_checkpoint_sha256']['3class'])
    plan=make_plan(cap,'3class',candidate,CONTEXTS);cfg=WangConfig(3,batch_size=20,seed=NATIVE_SEED,stim_on_ms=50,stim_off_ms=1050)
    highest=0.
    for b in plan['batches']:
        e,g,_,_,_,_=batch_input(cap,b,cfg);highest=max(highest,float(e.max()*g))
    raw,source=source_bundle(parent,anchor,inputs)
    published=int(sizes['fixed']+2.5*len(plan['batches'])*sizes['max_batch'])
    reserve=512*1024**2;needed=len(raw)+published+reserve+32*1024**2;free=shutil.disk_usage(ROOT.anchor).free
    if free<needed:raise OSError(f'Need{needed}bytes including source/output/save reserve;available{free}')
    run=PHASE+'-human-bridge-'+stamp;target=ROOT/'dist/kaggle_parallel_vision'/run;work=ROOT.parent/'work/kaggle_parallel_vision'/run
    if target.exists() or work.exists():raise FileExistsError('Never replace a prepared run')
    target.mkdir(parents=True);work.mkdir(parents=True);bundle=target/'source_3class.zip';bundle.write_bytes(raw)
    portable=work/'portable_source';isolated_check(raw,portable)
    command='''import sys,pathlib
p=pathlib.Path(sys.argv[1]).resolve();sys.path.insert(0,str(p))
import behavioral.research.human_bridge_gpu,behavioral.research.human_bridge_plan
from bridge.human_bridge_capsule import HumanBridgeEvidenceCapsule
from behavioral.pilot.common import sha
c=HumanBridgeEvidenceCapsule(p/'human_evidence',sha(p/'human_evidence/manifest.json'),'3class',sys.argv[2])
assert list(c.human_contexts)==['source_0','source_2','source_3','subject_4']
for n,m in list(sys.modules.items()):
 if n.split('.')[0] in ('behavioral','bridge','decision') and getattr(m,'__file__',None):assert pathlib.Path(m.__file__).resolve().is_relative_to(p),n
print('ISOLATED_HUMAN_TRAIN_CAPSULE_PASS')'''
    r=subprocess.run([sys.executable,'-I','-c',command,str(portable),parent['expected_checkpoint_sha256']['3class']],capture_output=True,text=True,timeout=60)
    (work/'human_import_check.log').write_text(r.stdout+r.stderr,encoding='utf-8')
    if r.returncode or 'ISOLATED_HUMAN_TRAIN_CAPSULE_PASS' not in r.stdout:raise RuntimeError(r.stderr)
    name='wang-human-bridge-3c';folder=target/name;folder.mkdir();job=copy.deepcopy(parent)
    for key in ('bundle_assembly','notebook_sha256','evaluation_shard_index','evaluation_shard_count'):
        job.pop(key,None)
    private=dict(ref='yasharrs/wang-human-source-3c-'+sha(bundle)[:12],file_name='wang_source.bin',version=1,sha256=sha(bundle),is_private=True)
    job.update(job=name,account='yasharrs',profile='yasharrs',directory=str(folder),kernel_slug='yasharrs/wang-human-bridge-3c-'+stamp,
        run_id=run,stage='research_human_TRAIN_bridge_native_R1',comparison_stage=plan['stage'],pilot_stage=plan['stage'],
        family='Human-TRAIN causal spike bridge / full2000-neuron Wang',operation='qualified_fold_heads_native_R1',
        bundle_path=str(bundle),bundle_sha256=sha(bundle),bundle_input=private,
        evidence_capsule=dict(relative_directory='human_evidence',manifest_sha256=sha(inputs/'human_evidence/manifest.json')),
        evidence_origin_manifest=str(inputs/'human_evidence/manifest.json'),evidence_origin_manifest_sha256=sha(inputs/'human_evidence/manifest.json'),
        reference_R10_jobs=str(ROOT/'dist/kaggle_parallel_vision'/REFERENCE/'jobs_manifest.json'),
        reference_R10_jobs_sha256=sha(ROOT/'dist/kaggle_parallel_vision'/REFERENCE/'jobs_manifest.json'),
        native_plan=plan,native_seed=NATIVE_SEED,native_execution=BACKEND,required_GPU_workers=2,
        baseline_anchor={k:v for k,v in anchor.items() if k!='local_path'},
        human_bridge_registration=dict(path=str(regpath),sha256=sha(regpath)),human_bridge_design=reg,
        current_trained_R10=False,current_human_bridge_R1=True,wall_seconds=43200,
        expected_input_versions={private['ref'].split('/')[1]:dict(owner='yasharrs',version=1)},
        recurrent_fitting=False,snn_training=False,human_data_uploaded=False,human_fitting=False,
        human_supervised_connector=True,raw_human_records_included=False,
        no_automatic_retry=False,no_automatic_next_stage=True,software_notebook_cap_seconds=None,
        requested_machine_shape='NvidiaTeslaT4',gpu_required=True,stimulus_envelope_ms=1050,
        deployment_lock=str(lockpath),deployment_lock_sha256=sha(lockpath),evaluation_lock_sha256=sha(lockpath),
        scientific_preflight=dict(eligible=True,independent_TRAIN_qualification=True),
        hardware_quota=dict(path=str(quota_path),sha256=sha(quota_path)),
        changed_parameters=['human_TRAIN_connector_head','static_clean_visual_TRAIN_scale95'],
        varied_intrinsic_dimensions=[],varied_sensory_dimensions=[],new_unique_intrinsic_parameter_points=0)
    assert reconstruct_plan(job,cap)==plan
    encoded=base64.b64encode(zlib.compress(json.dumps(job).encode(),9)).decode()
    header='import base64,hashlib,json,zlib\nfrom pathlib import Path\nJOB=json.loads(zlib.decompress(base64.b64decode('+repr(encoded)+')))\n'
    header+="_matches=[p for p in Path('/kaggle/input').rglob('wang_source.bin') if hashlib.sha256(p.read_bytes()).hexdigest()==JOB['bundle_sha256']]\nif len(_matches)!=1:raise ValueError('Exactly one hash-matching private source required')\nBUNDLE_BASE64=base64.b64encode(_matches[0].read_bytes()).decode()\n"
    boot,execute=notebook_code();execute=offline_execute(execute.replace('from behavioral.pilot.gpu import run_stage','from behavioral.research.human_bridge_gpu import run_stage').replace('"validation_evidence/timed"','"validation_evidence/tunable"'))
    nb=nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell('# Human-TRAIN spike bridge → full Wang\nFour qualified fold heads,540noisyimages each,pairedreferenceR1. Frozen SNN/basis and2000neurons/circuit. No human rows/targets uploaded. Actual CUDA gates and old-spike replay; no CPU fallback. Not finalR10 or accepted human fit.'),nbformat.v4.new_code_cell(header+boot),nbformat.v4.new_code_cell(execute)],metadata={'kernelspec':dict(display_name='Python 3',language='python',name='python3')})
    for c in nb.cells:
        if c.cell_type=='code':ast.parse(c.source)
    path=folder/'human_bridge.ipynb';nbformat.write(nb,path)
    if path.stat().st_size>=950000:raise ValueError('Notebook source cap exceeded')
    job['notebook_sha256']=sha(path);write(folder/'job-spec.json',job)
    write(folder/'kernel-metadata.json',dict(id=job['kernel_slug'],title=job['kernel_slug'].split('/')[1],code_file=path.name,
        language='python',kernel_type='notebook',is_private=True,enable_gpu=True,enable_tpu=False,enable_internet=True,
        dataset_sources=[private['ref']],kernel_sources=[],competition_sources=[],machine_shape='NvidiaTeslaT4',docker_image=GPU_IMAGE,docker_image_pinning_type='original'))
    manifest=target/'jobs_manifest.json';write(manifest,dict(schema='parallel_vision_jobs_v1',run_id=run,round_id=PHASE,
        stage=job['stage'],jobs=[job],source_manifests={'3class':source}))
    result=dict(status='prepared_not_submitted',run_id=run,jobs=str(manifest),state=str(work/'deployment.json'),
        canonical_batches=len(plan['batches']),native_data_paths=2160,contexts=CONTEXTS,maximum_rate_hz=highest,
        source_bytes=len(raw),forecast_published_bytes=published,required_bytes=needed,disk_free_before_bytes=free,
        save_reserve_bytes=reserve,isolated_imports=True,protected_parent_files=len(source['retained_runtime_sha256']),
        raw_human_records_included=False,response_targets_included=False,new_SNN_training=False,goal_complete=False)
    write(work/'preparation.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stamp',required=True);p.add_argument('--quota',type=Path,required=True)
    a=p.parse_args();print(json.dumps(build(a.stamp,a.quota)))
