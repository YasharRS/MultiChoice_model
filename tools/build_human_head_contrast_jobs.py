"""Prepare three disjoint K3 contrast shards using existing private base data.

Upload only a small reviewed code/head patch per account, not another100MB
dependency bundle. The assembled full source has one exact shared identity.
"""
from __future__ import annotations
import argparse,ast,base64,copy,hashlib,inspect,io,json,lzma,shutil,subprocess,sys,zipfile
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import nbformat
from behavioral.pilot.common import read,write,sha
from behavioral.research.human_head_contrast_plan import make_plan,reconstruct_plan,CONDITIONS,NATIVE_SEED,BACKEND
from bridge.human_bridge_capsule import HumanBridgeEvidenceCapsule
from bridge.human_head_contrast_capsule import batch_input
from decision.config import WangConfig
from tools.build_shared_variability_jobs import checked_reference,REFERENCE,PHASE
from tools.build_current_noisy_r10 import read_zip_manifest
from tools.build_human_pilot import notebook_code
from tools.prepare_causal_coupling import offline_execute
from tools.prepare_t4_vision_retry import GPU_IMAGE
from tools.wang_source_overlay import assemble
from tools.human_head_payload import with_heads_file
from tools.human_head_contrast_source import derive

ADDITIONS=('bridge/input_compression_capsule.py','bridge/human_bridge_capsule.py','bridge/human_head_contrast_capsule.py',
    'behavioral/research/human_head_contrast_plan.py','behavioral/research/human_head_contrast_gpu.py')
ASSIGNMENTS=(('yasharrs','yasharrs',(0,1,2)),('yshahir','yshahir',(3,4,5)),('aahm18766','aahm18766',(6,7)))


def binding(p):return dict(path=str(Path(p).resolve()),sha256=sha(p))


def stored(files):
    stream=io.BytesIO()
    with zipfile.ZipFile(stream,'w',zipfile.ZIP_STORED) as z:
        for name,raw in sorted(files.items()):
            info=zipfile.ZipInfo(name,(1980,1,1,0,0,0));info.create_system=3;info.external_attr=0o600<<16;z.writestr(info,raw)
    return stream.getvalue()


def packages(parent,anchor,human_root):
    with zipfile.ZipFile(parent['bundle_path']) as z:old=read_zip_manifest(z);unpacked=sum(i.file_size for i in z.infolist())
    if sha(parent['bundle_path'])!=parent['bundle_sha256']:raise ValueError('Qualified reference source changed')
    if derive((ROOT/'behavioral/research/input_compression_gpu.py').read_bytes(),'gpu')!=(ROOT/'behavioral/research/human_head_contrast_gpu.py').read_bytes():raise ValueError('Protected executor changed')
    extra={}
    for name in ADDITIONS:
        if name in old['files']:raise ValueError('Do not replace parent runtime')
        extra[name]=(ROOT/name).read_bytes()
    extra['input_anchor/activity.npz']=Path(anchor['local_path']).read_bytes()
    for p in sorted(human_root.rglob('*')):
        if p.is_file():extra['human_evidence/'+p.relative_to(human_root).as_posix()]=p.read_bytes()
    private=Path(parent['pilot_base_bundle_path'])
    if sha(private)!=parent['pilot_base_bundle_sha256']:raise ValueError('Private base source changed')
    with zipfile.ZipFile(private) as z:base=read_zip_manifest(z)
    hashes=dict(old['files']);hashes.update({n:hashlib.sha256(raw).hexdigest() for n,raw in extra.items()})
    source=dict(old,files=hashes,retained_runtime_sha256=old['files'],
        retained_neuronal_sha256={n:d for n,d in old['files'].items() if n.startswith(('decision/','validation_evidence/'))},
        retained_evidence_sha256={n:d for n,d in old['files'].items() if n.startswith('evidence_inputs/')},
        contains_human_data=False,human_outcomes_included=False,contains_vision_weights=False,raw_human_records_included=False,
        human_response_targets_included=False,human_supervision_used=True,source_overlay_changes_wang_equations=False,
        source_overlay_changes_evidence=True,overlay_base_sha256=sha(private),verified_parent_bundle_sha256=parent['bundle_sha256'],
        overlay_scope='Registeredfixed-total-drivecompression0.5/0.25 ofexactfourhumanTRAINheads. No SNN/recurrent/readout changes.')
    with zipfile.ZipFile(parent['bundle_path']) as z:delta={n:z.read(n) for n,d in old['files'].items() if base['files'].get(n)!=d}
    delta.update(extra)
    patch_manifest=dict(schema='qualified_private_code_head_patch_v1',package_role='qualified_code_and_human_heads_overlay_v1',files={n:hashlib.sha256(raw).hexdigest() for n,raw in delta.items()},
        contains_human_data=False,human_outcomes_included=False,contains_vision_weights=False,raw_human_records_included=False,human_response_targets_included=False,human_supervision_used=True)
    patch=stored(dict(delta,**{'source_manifest.json':json.dumps(patch_manifest,sort_keys=True,separators=(',',':')).encode()}))
    overlay=dict(source_manifest=source,replacements_base64={})
    return patch,overlay,private,unpacked+sum(len(v) for v in extra.values())+1024**2


def header(job,overlay,private,patch):
    encoded=lambda value:base64.b64encode(lzma.compress(json.dumps(value,sort_keys=True,separators=(',',':')).encode())).decode()
    text='import base64,hashlib,io,json,lzma,zipfile\nfrom pathlib import Path\n'
    text+='JOB=json.loads(lzma.decompress(base64.b64decode('+repr(encoded(job))+')))\n'
    text+='OVERLAY=json.loads(lzma.decompress(base64.b64decode('+repr(encoded(overlay))+')))\n'
    text+=inspect.getsource(with_heads_file)+'\n'
    namespace={};exec(compile(text,'exact_private_patch_literals','exec'),namespace)
    temporary=(Path(job['directory'])/'header_source_check.zip').resolve()
    if not temporary.is_relative_to((ROOT/'dist').resolve()):raise ValueError('Header verification path escaped dist')
    actual=namespace['with_heads_file'](private,sha(private),namespace['OVERLAY'],patch,sha(patch),temporary)
    if actual!=job['bundle_sha256'] or sha(temporary)!=sha(job['bundle_path']):raise ValueError('Notebook assembly is not byte-identical')
    temporary.unlink()  # Verified duplicate of the retained canonical source ZIP.
    text+="_base=[p for p in Path('/kaggle/input').rglob('wang_source.bin') if hashlib.sha256(p.read_bytes()).hexdigest()==JOB['bundle_assembly']['base_sha256']]\n_patch=[p for p in Path('/kaggle/input').rglob('wang_patch.bin') if hashlib.sha256(p.read_bytes()).hexdigest()==JOB['private_patch_input']['sha256']]\nif len(_base)!=1 or len(_patch)!=1:raise ValueError('Exact privatebase and reviewedpatch required')\n_output=Path('/kaggle/temp')/(JOB['job']+'-assembled.zip')\n_actual=with_heads_file(_base[0],JOB['bundle_assembly']['base_sha256'],OVERLAY,_patch[0],JOB['private_patch_input']['sha256'],_output)\nif _actual!=JOB['bundle_sha256']:raise ValueError('Assembled source identity differs')\nBUNDLE_BASE64=base64.b64encode(_output.read_bytes()).decode()\n"
    return text


def build(stamp,quota_path):
    regpath=ROOT/'research/HUMAN_BRIDGE_NATIVE_CONTRAST_CONTROL_20261102.json';reg=read(regpath)
    prep_path=ROOT/'research/HUMAN_HEAD_CONTRAST_PREPARATION_20261102.json';prep=read(prep_path)
    if prep['scientific_registration']!=binding(regpath) or sha(prep['input_preflight']['path'])!=prep['input_preflight']['sha256']:raise ValueError('Registered input preflight changed')
    for name,digest in prep['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Verified input adapter changed')
    quota_path=Path(quota_path).resolve();quota=read(quota_path)
    for account,profile,_ in ASSIGNMENTS:
        q=quota[account]
        if q['status']!='available' or q['profile']!=profile or q['remaining_hours']<2 or not 0<=(datetime.now(timezone.utc)-datetime.fromisoformat(q['checked_at'])).total_seconds()<1800:raise ValueError('Fresh account allowance required')
    parent,_,candidate,policy,anchor,sizes,lock=checked_reference('3class')
    original_jobs=ROOT/'dist/kaggle_parallel_vision/20261031t201300z-human-bridge-20261102t094400z/jobs_manifest.json';human_job=read(original_jobs)['jobs'][0]
    human_root=Path(human_job['evidence_origin_manifest']).parent
    cap=HumanBridgeEvidenceCapsule(human_root,sha(human_root/'manifest.json'),'3class',parent['expected_checkpoint_sha256']['3class'])
    if any(cap.cases[h]['mapping_sha256']!=v for h,v in reg['head_identity_sha256'].items()):raise ValueError('A frozen humanhead changed')
    plans=[make_plan(cap,'3class',candidate,[CONDITIONS[i] for i in ids]) for _,_,ids in ASSIGNMENTS]
    all_conditions=[c for p in plans for c in p['coverage']['condition_specifications']]
    if sorted((c['head'],c['contrast']) for c in all_conditions)!=sorted((c['head'],c['contrast']) for c in CONDITIONS):raise ValueError('Condition shards missing or duplicated')
    patch,overlay,private,unpacked=packages(parent,anchor,human_root)
    published=int(sum(sizes['fixed']+2.5*len(p['batches'])*sizes['max_batch'] for p in plans))
    K4=ROOT.parent/'work/kaggle_parallel_vision/20261031t201300z-native-link-20261102t115055z';K4prep=read(K4/'preparation.json')
    downloaded=sum(read(p).get('downloaded_bytes',0) for p in (K4/'artifact_inventory').glob('*.json'))
    pending=max(0,K4prep['forecast_published_bytes']-downloaded);reserve=512*1024**2
    needed=3*unpacked+len(patch)+published+pending+reserve+64*1024**2;free=shutil.disk_usage(ROOT.anchor).free
    if free<needed:raise OSError(f'CombinedK3+pendingK4 preservation needs{needed}bytes;available{free}')
    run=PHASE+'-human-head-contrast-'+stamp;target=ROOT/'dist/kaggle_parallel_vision'/run;work=ROOT.parent/'work/kaggle_parallel_vision'/run
    if target.exists() or work.exists():raise FileExistsError('Never overwrite a prepared or unknown run')
    target.mkdir(parents=True);work.mkdir(parents=True);bundle=target/'source_3class.zip';patch_path=target/'wang_patch.bin';patch_path.write_bytes(patch)
    with_heads_file(private,sha(private),overlay,patch_path,sha(patch_path),bundle)
    # Windows wheel filenames can exceed MAX_PATH under the full run directory.
    # Keep the isolated, retained import proof short without changing any source.
    portable=ROOT.parent/'work/portable_hhc'/stamp
    if portable.exists():raise FileExistsError('Never overwrite a portable import proof')
    portable.mkdir(parents=True)
    with zipfile.ZipFile(bundle) as archive:
        for name in archive.namelist():
            path=(portable/name).resolve()
            if not path.is_relative_to(portable.resolve()):raise ValueError('Unsafe source member')
            path.parent.mkdir(parents=True,exist_ok=True)
            with archive.open(name) as src,path.open('xb') as dst:shutil.copyfileobj(src,dst,1024*1024)
            if name!='source_manifest.json' and sha(path)!=overlay['source_manifest']['files'][name]:raise ValueError('Portable member differs')
    script="import sys,pathlib,importlib;p=pathlib.Path(sys.argv[1]).resolve();sys.path.insert(0,str(p));[importlib.import_module(n) for n in ('behavioral.research.human_head_contrast_gpu','behavioral.research.human_head_contrast_plan','bridge.human_head_contrast_capsule')];assert all(pathlib.Path(m.__file__).resolve().is_relative_to(p) for n,m in list(sys.modules.items()) if n.split('.')[0] in ('behavioral','bridge','decision') and getattr(m,'__file__',None));print('HUMAN_CONTRAST_PORTABLE_PASS')"
    check=subprocess.run([sys.executable,'-I','-c',script,str(portable)],capture_output=True,text=True,timeout=60)
    (work/'isolated_import.log').write_text(check.stdout+check.stderr,encoding='utf-8')
    if check.returncode or 'HUMAN_CONTRAST_PORTABLE_PASS' not in check.stdout:raise ValueError(check.stderr)
    jobs=[]
    for n,((account,profile,ids),plan) in enumerate(zip(ASSIGNMENTS,plans)):
        name=f'wang-hhc-3c-{n}';folder=target/name;folder.mkdir();j=copy.deepcopy(parent)
        for key in ('bundle_assembly','notebook_sha256','evaluation_shard_index','evaluation_shard_count'):j.pop(key,None)
        private_patch=dict(ref=account+'/wang-hhc-patch-3c-'+sha(patch_path)[:12],file_name='wang_patch.bin',version=1,sha256=sha(patch_path),is_private=True)
        base_spec=copy.deepcopy(parent['bundle_input']);assert base_spec['sha256']==sha(private)
        j.update(job=name,account=account,profile=profile,kernel_slug=account+'/'+name+'-'+stamp,directory=str(folder),run_id=run,stage='research_human_head_contrast_R1',
            operation='registered_K3_human_head_contrast',family='K3 human-head contrast / full2000-neuron Wang',comparison_stage=plan['stage'],pilot_stage=plan['stage'],
            native_plan=plan,native_seed=NATIVE_SEED,native_execution=BACKEND,required_GPU_workers=2,current_trained_R10=False,current_human_head_contrast_R1=True,
            bundle_path=str(bundle),bundle_sha256=sha(bundle),bundle_input=base_spec,private_patch_path=str(patch_path),private_patch_input=private_patch,
            bundle_assembly=dict(kind='private_base_plus_small_reviewed_patch_v1',base_sha256=sha(private),final_sha256=sha(bundle),patch_sha256=sha(patch_path),
                assembler_sha256=sha(ROOT/'tools/wang_source_overlay.py'),patch_assembler_sha256=sha(ROOT/'tools/human_head_payload.py')),
            evidence_capsule=dict(relative_directory='human_evidence',manifest_sha256=sha(human_root/'manifest.json')),evidence_origin_manifest=str(human_root/'manifest.json'),evidence_origin_manifest_sha256=sha(human_root/'manifest.json'),
            human_bridge_registration=human_job['human_bridge_registration'],human_head_contrast_registration=binding(regpath),human_head_contrast_design=reg,
            reference_R10_jobs=str(ROOT/'dist/kaggle_parallel_vision'/REFERENCE/'jobs_manifest.json'),reference_R10_jobs_sha256=sha(ROOT/'dist/kaggle_parallel_vision'/REFERENCE/'jobs_manifest.json'),
            baseline_anchor={k:v for k,v in anchor.items() if k!='local_path'},human_supervised_connector=True,recurrent_fitting=False,snn_training=False,human_data_uploaded=False,human_fitting=False,
            decision_readout=policy,deployment_lock=str(lock),deployment_lock_sha256=sha(lock),evaluation_lock_sha256=sha(lock),stimulus_envelope_ms=1050,
            expected_input_versions={s['ref'].split('/')[1]:dict(owner=s['ref'].split('/')[0],version=1) for s in (base_spec,private_patch)},
            requested_machine_shape='NvidiaTeslaT4',gpu_required=True,wall_seconds=43200,software_notebook_cap_seconds=None,no_automatic_retry=False,no_automatic_next_stage=True,
            scientific_preflight=dict(eligible=True,meaning='All4320registeredCPUinputpaths verified; actualCUDA/old-spike gates mandatory'),
            varied_intrinsic_dimensions=[],varied_sensory_dimensions=['human_head_contrast_fraction'],changed_parameters=['human_head_contrast_fraction'])
        assert reconstruct_plan(j,cap)==plan
        boot,execute=notebook_code();execute=offline_execute(execute.replace('from behavioral.pilot.gpu import run_stage','from behavioral.research.human_head_contrast_gpu import run_stage').replace('"validation_evidence/timed"','"validation_evidence/tunable"'))
        nb=nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell('# Registered K3 human-head contrast\nDisjoint conditions; same frozen SNN/head/q95 and full2000neurons. Paired R1, no raw humans/probability sensory inputs. Two physical-device gates and exact old-spike replay required.'),nbformat.v4.new_code_cell(header(j,overlay,private,patch_path)+boot),nbformat.v4.new_code_cell(execute)],metadata={'kernelspec':dict(display_name='Python 3',language='python',name='python3')})
        for cell in nb.cells:
            if cell.cell_type=='code':ast.parse(cell.source)
        path=folder/'human_contrast.ipynb';nbformat.write(nb,path)
        if path.stat().st_size>=950000:raise ValueError('Notebook source cap exceeded')
        j['notebook_sha256']=sha(path);write(folder/'job-spec.json',j)
        write(folder/'kernel-metadata.json',dict(id=j['kernel_slug'],title=j['kernel_slug'].split('/')[1],code_file=path.name,language='python',kernel_type='notebook',is_private=True,
            enable_gpu=True,enable_tpu=False,enable_internet=True,dataset_sources=[base_spec['ref'],private_patch['ref']],kernel_sources=[],competition_sources=[],machine_shape='NvidiaTeslaT4',docker_image=GPU_IMAGE,docker_image_pinning_type='original'))
        jobs.append(j)
    manifest=target/'jobs_manifest.json';write(manifest,dict(schema='parallel_vision_jobs_v1',run_id=run,round_id=PHASE,stage='research_human_head_contrast_R1',jobs=jobs))
    proof=dict(status='prepared_not_submitted',run_id=run,jobs=str(manifest),state=str(work/'deployment.json'),canonical_batches=[len(p['batches']) for p in plans],native_data_paths=4320,
        source_bytes=bundle.stat().st_size,portable_source=str(portable),private_patch_bytes=len(patch),forecast_published_bytes=published,pending_K4_forecast_bytes=pending,save_reserve_bytes=reserve,
        required_bytes=needed,free_bytes_before=free,new_raw_human_data=False,new_fits=0,goal_complete=False)
    write(work/'preparation.json',proof);return proof


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stamp',required=True);p.add_argument('--quota',type=Path,required=True);a=p.parse_args();print(json.dumps(build(a.stamp,a.quota)))
