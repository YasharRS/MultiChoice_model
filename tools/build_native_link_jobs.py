"""Prepare two disjoint private full-Wang K4 head shards; no remote mutation."""
from __future__ import annotations
import argparse,ast,base64,copy,hashlib,io,json,shutil,subprocess,sys,zipfile,zlib
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import nbformat
from behavioral.pilot.common import read,write,sha
from behavioral.research.native_link_plan import make_plan,reconstruct_plan,NATIVE_SEED,BACKEND
from bridge.native_link_capsule import NativeLinkEvidenceCapsule,batch_input
from decision.config import WangConfig
from tools.build_shared_variability_jobs import checked_reference,REFERENCE,PHASE
from tools.build_current_noisy_r10 import read_zip_manifest
from tools.build_locked_full_pilot import isolated_check
from tools.build_human_pilot import notebook_code
from tools.prepare_causal_coupling import offline_execute
from tools.prepare_t4_vision_retry import GPU_IMAGE
from tools.native_link_source import derive_gpu

ADDITIONS=('bridge/human_bridge_capsule.py','bridge/native_link_capsule.py',
    'behavioral/research/native_link_plan.py','behavioral/research/native_link_gpu.py')
ASSIGNMENTS=(('source','yasharrshahir','personal'),('subject','ibrainbytes','ibrainbytes'))


def binding(p):return dict(path=str(Path(p).resolve()),sha256=sha(p))


def source_bundle(parent,anchor,inputs):
    with zipfile.ZipFile(parent['bundle_path']) as z:
        old=read_zip_manifest(z);files={n:z.read(n) for n in old['files']}
    if sha(parent['bundle_path'])!=parent['bundle_sha256']:raise ValueError('Parent source changed')
    if derive_gpu((ROOT/'behavioral/research/human_bridge_gpu.py').read_bytes())!=(ROOT/'behavioral/research/native_link_gpu.py').read_bytes():
        raise ValueError('Protected native executor differs')
    for name in ADDITIONS:
        if name in files:raise ValueError('Do not replace any parent runtime file')
        files[name]=(ROOT/name).read_bytes()
    for p in sorted((inputs/'human_evidence').rglob('*')):
        if p.is_file():files[p.relative_to(inputs).as_posix()]=p.read_bytes()
    files['input_anchor/activity.npz']=Path(anchor['local_path']).read_bytes()
    if hashlib.sha256(files['input_anchor/activity.npz']).hexdigest()!=anchor['sha256']:raise ValueError('Old anchor changed')
    source=dict(old,files={n:hashlib.sha256(raw).hexdigest() for n,raw in sorted(files.items())},
        retained_runtime_sha256=old['files'],retained_neuronal_sha256={n:d for n,d in old['files'].items() if n.startswith(('decision/','validation_evidence/'))},
        retained_evidence_sha256={n:d for n,d in old['files'].items() if n.startswith('evidence_inputs/')},
        verified_parent_bundle_sha256=parent['bundle_sha256'],contains_human_data=False,human_outcomes_included=False,contains_vision_weights=False,
        raw_human_records_included=False,human_response_targets_included=False,human_supervision_used=True,
        source_overlay_changes_wang_equations=False,source_overlay_changes_evidence=True,
        overlay_scope='Reviewed native-link-trained causal K4 heads. Original SNN/basis, parent code, numerical fixtures and2000-neuron dynamics unchanged.')
    payload=dict(files,**{'source_manifest.json':json.dumps(source,sort_keys=True,separators=(',',':')).encode()});memory=io.BytesIO()
    with zipfile.ZipFile(memory,'w',zipfile.ZIP_STORED) as z:
        for name,raw in sorted(payload.items()):
            info=zipfile.ZipInfo(name,(1980,1,1,0,0,0));info.create_system=3;info.external_attr=0o600<<16;z.writestr(info,raw)
    return memory.getvalue(),source,sum(len(raw) for raw in payload.values())


def build(stamp,quota_path,inputs):
    if len(stamp)!=16 or any(c not in '0123456789tz' for c in stamp):raise ValueError('Explicit UTC stamp required')
    quota_path,inputs=Path(quota_path).resolve(),Path(inputs).resolve();quotas=read(quota_path)
    regpath=ROOT/'research/HUMAN_NATIVE_LINK_K4_NATIVE_20261102.json';reg=read(regpath);prep=read(inputs/'preparation.json')
    if prep['registration']!=binding(regpath) or prep['contexts']!=reg['contexts']:raise ValueError('Prospective K4 preparation changed')
    for _,account,profile in ASSIGNMENTS:
        q=quotas[account]
        if (q['status']!='available' or q['account']!=account or q['profile']!=profile or q['remaining_hours']<2
                or not 0<=(datetime.now(timezone.utc)-datetime.fromisoformat(q['checked_at'])).total_seconds()<1800):raise ValueError('Fresh account allowance required')
    parent,_,candidate,policy,anchor,sizes,lockpath=checked_reference('4class')
    cap=NativeLinkEvidenceCapsule(inputs/'human_evidence',sha(inputs/'human_evidence/manifest.json'),'4class',parent['expected_checkpoint_sha256']['4class'])
    plans=[make_plan(cap,'4class',candidate,[c for c in reg['contexts'] if c.startswith(group+'_')]) for group,_,_ in ASSIGNMENTS]
    if set(plans[0]['coverage']['contexts'])&set(plans[1]['coverage']['contexts']):raise ValueError('Head shards overlap')
    if set(sum([p['coverage']['contexts'] for p in plans],[]))!=set(reg['contexts']):raise ValueError('A head shard is missing')
    cfg=WangConfig(4,batch_size=20,seed=NATIVE_SEED,stim_on_ms=50,stim_off_ms=1050);highest=0.
    for p in plans:
        for batch in p['batches']:
            e,g,_,_,_,_=batch_input(cap,batch,cfg);highest=max(highest,float(e.max()*g))
    raw,source,unpacked=source_bundle(parent,anchor,inputs)
    published=int(sum(sizes['fixed']+2.5*len(p['batches'])*sizes['max_batch'] for p in plans))
    reserve=512*1024**2;needed=len(raw)+unpacked+published+reserve+100*1024**2;free=shutil.disk_usage(ROOT.anchor).free
    if free<needed:raise OSError(f'Need{needed}bytes including source/import/output/checkpoint/reserve;available{free}')
    run=PHASE+'-native-link-'+stamp;target=ROOT/'dist/kaggle_parallel_vision'/run;work=ROOT.parent/'work/kaggle_parallel_vision'/run
    if target.exists() or work.exists():raise FileExistsError('Never overwrite a prepared/unknown run')
    target.mkdir(parents=True);work.mkdir(parents=True);bundle=target/'source_4class.zip';bundle.write_bytes(raw)
    portable=work/'portable_source';isolated_check(raw,portable)
    command='''import pathlib,sys
p=pathlib.Path(sys.argv[1]).resolve();sys.path.insert(0,str(p))
import behavioral.research.native_link_gpu,behavioral.research.native_link_plan
from bridge.native_link_capsule import NativeLinkEvidenceCapsule
from behavioral.pilot.common import sha
c=NativeLinkEvidenceCapsule(p/'human_evidence',sha(p/'human_evidence/manifest.json'),'4class',sys.argv[2])
assert len(c.human_contexts)==10
for n,m in list(sys.modules.items()):
 if n.split('.')[0] in ('behavioral','bridge','decision') and getattr(m,'__file__',None):assert pathlib.Path(m.__file__).resolve().is_relative_to(p),n
print('ISOLATED_NATIVE_LINK_PASS')'''
    r=subprocess.run([sys.executable,'-I','-c',command,str(portable),parent['expected_checkpoint_sha256']['4class']],capture_output=True,text=True,timeout=60)
    (work/'native_link_import_check.log').write_text(r.stdout+r.stderr,encoding='utf-8')
    if r.returncode or 'ISOLATED_NATIVE_LINK_PASS' not in r.stdout:raise RuntimeError(r.stderr)
    jobs=[]
    for (group,account,profile),plan in zip(ASSIGNMENTS,plans):
        name='wang-native-link-4c-'+group;folder=target/name;folder.mkdir();job=copy.deepcopy(parent)
        for key in ('bundle_assembly','notebook_sha256','evaluation_shard_index','evaluation_shard_count'):job.pop(key,None)
        private=dict(ref=account+'/wang-native-link-4c-'+sha(bundle)[:12],file_name='wang_source.bin',version=1,sha256=sha(bundle),is_private=True)
        job.update(job=name,account=account,profile=profile,directory=str(folder),kernel_slug=account+'/'+name+'-'+stamp,run_id=run,
            stage='research_native_link_K4_R1',comparison_stage=plan['stage'],pilot_stage=plan['stage'],family='Human-TRAIN native-choice link / full2000-neuron Wang',
            operation='qualified_K4_foldhead_R1_shard',bundle_path=str(bundle),bundle_sha256=sha(bundle),bundle_input=private,
            evidence_capsule=dict(relative_directory='human_evidence',manifest_sha256=sha(inputs/'human_evidence/manifest.json')),
            evidence_origin_manifest=str(inputs/'human_evidence/manifest.json'),evidence_origin_manifest_sha256=sha(inputs/'human_evidence/manifest.json'),
            reference_R10_jobs=str(ROOT/'dist/kaggle_parallel_vision'/REFERENCE/'jobs_manifest.json'),reference_R10_jobs_sha256=sha(ROOT/'dist/kaggle_parallel_vision'/REFERENCE/'jobs_manifest.json'),
            native_plan=plan,native_seed=NATIVE_SEED,native_execution=BACKEND,required_GPU_workers=2,baseline_anchor={k:v for k,v in anchor.items() if k!='local_path'},
            native_link_registration=binding(regpath),native_link_design=reg,current_trained_R10=False,current_native_link_R1=True,wall_seconds=43200,
            expected_input_versions={private['ref'].split('/')[1]:dict(owner=account,version=1)},recurrent_fitting=False,snn_training=False,human_data_uploaded=False,human_fitting=False,
            human_supervised_connector=True,raw_human_records_included=False,no_automatic_retry=False,no_automatic_next_stage=True,software_notebook_cap_seconds=None,
            requested_machine_shape='NvidiaTeslaT4',gpu_required=True,stimulus_envelope_ms=1050,deployment_lock=str(lockpath),deployment_lock_sha256=sha(lockpath),evaluation_lock_sha256=sha(lockpath),
            scientific_preflight=dict(eligible=True,independent_TRAIN_qualification=True),hardware_quota=binding(quota_path),
            changed_parameters=['human_TRAIN_connector_head','static_clean_visual_TRAIN_scale95'],varied_intrinsic_dimensions=[],varied_sensory_dimensions=[],new_unique_intrinsic_parameter_points=0)
        if reconstruct_plan(job,cap)!=plan:raise ValueError('Reconstruction differs')
        encoded=base64.b64encode(zlib.compress(json.dumps(job).encode(),9)).decode()
        header='import base64,hashlib,json,zlib\nfrom pathlib import Path\nJOB=json.loads(zlib.decompress(base64.b64decode('+repr(encoded)+')))\n'
        header+="_matches=[p for p in Path('/kaggle/input').rglob('wang_source.bin') if hashlib.sha256(p.read_bytes()).hexdigest()==JOB['bundle_sha256']]\nif len(_matches)!=1:raise ValueError('Exactly one hash-matching private source required')\nBUNDLE_BASE64=base64.b64encode(_matches[0].read_bytes()).decode()\n"
        boot,execute=notebook_code();execute=offline_execute(execute.replace('from behavioral.pilot.gpu import run_stage','from behavioral.research.native_link_gpu import run_stage').replace('"validation_evidence/timed"','"validation_evidence/tunable"'))
        nb=nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell('# K4 native-link → full Wang\nFive disjoint qualified fold heads;720 noisy stimuli each;R1 only. Frozen SNN/basis and full2000neurons/circuit. No raw human rows/targets/probability sensory inputs. Both physical CUDA gates and exact old raw-spike replay are mandatory.'),nbformat.v4.new_code_cell(header+boot),nbformat.v4.new_code_cell(execute)],metadata={'kernelspec':dict(display_name='Python 3',language='python',name='python3')})
        for cell in nb.cells:
            if cell.cell_type=='code':ast.parse(cell.source)
        path=folder/'native_link.ipynb';nbformat.write(nb,path)
        if path.stat().st_size>=950000:raise ValueError('Notebook source cap exceeded')
        job['notebook_sha256']=sha(path);write(folder/'job-spec.json',job)
        write(folder/'kernel-metadata.json',dict(id=job['kernel_slug'],title=job['kernel_slug'].split('/')[1],code_file=path.name,language='python',kernel_type='notebook',
            is_private=True,enable_gpu=True,enable_tpu=False,enable_internet=True,dataset_sources=[private['ref']],kernel_sources=[],competition_sources=[],
            machine_shape='NvidiaTeslaT4',docker_image=GPU_IMAGE,docker_image_pinning_type='original'))
        jobs.append(job)
    manifest=target/'jobs_manifest.json';write(manifest,dict(schema='parallel_vision_jobs_v1',run_id=run,round_id=PHASE,stage='research_native_link_K4_R1',jobs=jobs,source_manifests={'4class':source}))
    result=dict(status='prepared_not_submitted',run_id=run,jobs=str(manifest),state=str(work/'deployment.json'),native_data_paths=7200,
        canonical_batches=sum(len(p['batches']) for p in plans),source_bytes=len(raw),unpacked_import_bytes=unpacked,forecast_published_bytes=published,
        required_bytes=needed,disk_free_before_bytes=free,save_reserve_bytes=reserve,assignments=[dict(group=g,account=a,profile=p) for g,a,p in ASSIGNMENTS],
        contexts=reg['contexts'],maximum_rate_hz=highest,raw_human_records_included=False,response_targets_included=False,new_SNN_training=False,goal_complete=False)
    write(work/'preparation.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stamp',required=True);p.add_argument('--quota',type=Path,required=True);p.add_argument('--inputs',type=Path,required=True);a=p.parse_args()
    print(json.dumps(build(a.stamp,a.quota,a.inputs)))
