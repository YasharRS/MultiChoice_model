"""Prepare the single registered K4 quarter-gain control on two free accounts."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,ast,copy,hashlib,json,shutil,subprocess,sys,zipfile
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import nbformat
from behavioral.pilot.common import read,write,sha
from behavioral.research.native_gain_plan import make_plan,reconstruct_plan,NATIVE_SEED,BACKEND
from bridge.native_link_capsule import NativeLinkEvidenceCapsule
from tools.build_shared_variability_jobs import checked_reference,PHASE
from tools.build_native_link_jobs import ADDITIONS as OLD_ADDITIONS
from tools.build_human_head_contrast_jobs import stored,header
from tools.human_head_payload import with_heads_file
from tools.build_human_pilot import notebook_code
from tools.prepare_causal_coupling import offline_execute
from tools.prepare_t4_vision_retry import GPU_IMAGE
from tools.native_gain_source import derive

NEW_ADDITIONS=('bridge/input_compression_capsule.py','bridge/native_gain_capsule.py','behavioral/research/native_gain_plan.py','behavioral/research/native_gain_gpu.py')
ADDITIONS=(*OLD_ADDITIONS,*NEW_ADDITIONS)
ASSIGNMENTS=(('source','yasharrshahir','personal'),('subject','ibrainbytes','ibrainbytes'))


def binding(p):return dict(path=str(Path(p).resolve()),sha256=sha(p))


def build(stamp,quota):
    regpath=ROOT/'research/NATIVE_LINK_QUARTER_GAIN_CONTROL_20261102.json';reg=read(regpath);quota=Path(quota).resolve();qs=read(quota)
    if reg['intervention']['gain_fraction']!=.25 or reg['intervention']['contrast_fraction']!=1.:raise ValueError('Single fixed factor only')
    for _,account,profile in ASSIGNMENTS:
        q=qs[account]
        if q['status']!='available' or q['profile']!=profile or q['remaining_hours']<2 or not 0<=(datetime.now(timezone.utc)-datetime.fromisoformat(q['checked_at'])).total_seconds()<1800:raise ValueError('Fresh qualified account quota required')
    if binding(reg['parent_native_jobs']['path'])!=reg['parent_native_jobs'] or binding(reg['TRAIN_trigger']['path'])!=reg['TRAIN_trigger']:raise ValueError('Frozen parent or TRAIN trigger changed')
    prior=read(reg['parent_native_jobs']['path']);parent=prior['jobs'][0];private=Path(parent['bundle_path'])
    if sha(private)!=parent['bundle_sha256']:raise ValueError('Parent private capsule changed')
    reference,_,candidate,policy,anchor,sizes,lock=checked_reference('4class')
    if policy!=reg['old_policy'] or policy!=parent['decision_readout']:raise ValueError('Exact actual task-specific K4 readout must remain fixed')
    cap=NativeLinkEvidenceCapsule(Path(parent['evidence_origin_manifest']).parent,parent['evidence_origin_manifest_sha256'],'4class',parent['expected_checkpoint_sha256']['4class'])
    plans=[make_plan(cap,'4class',candidate,[c for c in reg['contexts'] if c.startswith(group+'_')]) for group,_,_ in ASSIGNMENTS]
    if set(sum([p['coverage']['contexts'] for p in plans],[]))!=set(reg['contexts']):raise ValueError('Every head must occur once')
    trigger=read(reg['TRAIN_trigger']['path']);table={(r['context'],r['arm']):r for r in trigger['contexts']};supports=[]
    for name in reg['contexts']:
        a=table[name,'reference'];b=table[name,'human_head'];ratio=a['total_input_Hz_quantiles'][2]/b['total_input_Hz_quantiles'][2]
        if not 2**-2.5<=ratio<=2**-1.5:raise ValueError('This context ownTRAIN does not support the single quarter-scale control; do not search other fractions')
        supports.append(dict(context=name,TRAIN_signature=b['human_TRAIN_signature'],reference_over_head_median_Hz=ratio))
    with zipfile.ZipFile(private) as z:
        base=json.loads(z.read('source_manifest.json'));unpacked=sum(i.file_size for i in z.infolist())
    with zipfile.ZipFile(reference['bundle_path']) as z:original=json.loads(z.read('source_manifest.json'))
    extra={n:(ROOT/n).read_bytes() for n in NEW_ADDITIONS}
    if set(extra)&set(base['files']):raise ValueError('New intervention must not replace old source files')
    for kind,parentfile,target in (('gpu','behavioral/research/input_compression_gpu.py','behavioral/research/native_gain_gpu.py'),('plan','behavioral/research/native_link_plan.py','behavioral/research/native_gain_plan.py')):
        if derive((ROOT/parentfile).read_bytes(),kind)!=(ROOT/target).read_bytes():raise ValueError('Protected native source differs')
    source=dict(base,files=dict(base['files'],**{n:hashlib.sha256(v).hexdigest() for n,v in extra.items()}),
        retained_runtime_sha256=original['files'],verified_parent_bundle_sha256=reference['bundle_sha256'],
        retained_human_native_parent_sha256=sha(private),retained_human_native_parent_files=base['files'],
        source_overlay_changes_wang_equations=False,source_overlay_changes_evidence=True,
        overlay_scope='One registered task-widequartergain ofexactfixedK4humanheads; actualK4gate0,allneuronalparameters/headweights unchanged.')
    pm=dict(schema='qualified_private_code_head_patch_v1',package_role='qualified_code_and_human_heads_overlay_v1',files={n:hashlib.sha256(v).hexdigest() for n,v in extra.items()},contains_human_data=False,human_outcomes_included=False,contains_vision_weights=False,human_supervision_used=True,raw_human_records_included=False,human_response_targets_included=False)
    patch=stored(dict(extra,**{'source_manifest.json':json.dumps(pm,sort_keys=True,separators=(',',':')).encode()}));overlay=dict(source_manifest=source,replacements_base64={})
    unpacked+=sum(map(len,extra.values()))+1024**2
    published=int(sum(sizes['fixed']+2.5*len(p['batches'])*sizes['max_batch'] for p in plans))
    pending_root=ROOT.parent/'work/kaggle_parallel_vision/20261031t201300z-human-head-contrast-20261102t125721z';prep=read(pending_root/'preparation.json')
    downloaded=sum(read(p).get('downloaded_bytes',0) for p in (pending_root/'artifact_inventory').glob('*.json'));pending=max(0,prep['forecast_published_bytes']-downloaded)
    reserve=512*1024**2;needed=3*unpacked+len(patch)+published+pending+reserve+64*1024**2;free=shutil.disk_usage(ROOT.anchor).free
    if free<needed:raise OSError(f'CombinedpendingK3/newK4/code/import/save reserve needs{needed}bytes;available{free}')
    run=PHASE+'-native-gain-'+stamp;target=ROOT/'dist/kaggle_parallel_vision'/run;work=ROOT.parent/'work/kaggle_parallel_vision'/run
    if target.exists() or work.exists():raise FileExistsError('Never overwrite prepared/ambiguous submissions')
    target.mkdir(parents=True);work.mkdir(parents=True);patch_path=target/'wang_patch.bin';patch_path.write_bytes(patch);bundle=target/'source_4class.zip'
    with_heads_file(private,sha(private),overlay,patch_path,sha(patch_path),bundle)
    portable=ROOT.parent/'work/portable_native_gain'/stamp;portable.mkdir(parents=True,exist_ok=False)
    with zipfile.ZipFile(bundle) as z:
        for n in z.namelist():
            p=(portable/n).resolve()
            if not p.is_relative_to(portable.resolve()):raise ValueError('Unsafe source member')
            p.parent.mkdir(parents=True,exist_ok=True)
            with z.open(n) as src,p.open('xb') as dst:shutil.copyfileobj(src,dst,1024*1024)
            if n!='source_manifest.json' and sha(p)!=source['files'][n]:raise ValueError('Portable source differs')
    script="import sys,pathlib,importlib;p=pathlib.Path(sys.argv[1]).resolve();sys.path.insert(0,str(p));[importlib.import_module(n) for n in ('behavioral.research.native_gain_gpu','behavioral.research.native_gain_plan','bridge.native_gain_capsule')];assert all(pathlib.Path(m.__file__).resolve().is_relative_to(p) for n,m in list(sys.modules.items()) if n.split('.')[0] in ('behavioral','bridge','decision') and getattr(m,'__file__',None));print('NATIVE_GAIN_PORTABLE_PASS')"
    check=subprocess.run([sys.executable,'-I','-c',script,str(portable)],capture_output=True,text=True,timeout=60);(work/'isolated_import.log').write_text(check.stdout+check.stderr,encoding='utf-8')
    if check.returncode or 'NATIVE_GAIN_PORTABLE_PASS' not in check.stdout:raise RuntimeError(check.stderr)
    jobs=[]
    for (group,account,profile),plan,old in zip(ASSIGNMENTS,plans,prior['jobs']):
        j=copy.deepcopy(old);name='wang-ng-4c-'+group;folder=target/name;folder.mkdir();base_spec=copy.deepcopy(old['bundle_input'])
        if base_spec['ref'].split('/')[0]!=account or base_spec['sha256']!=sha(private):raise ValueError('Owned exactexistingprivatebase required')
        patch_spec=dict(ref=account+'/wang-native-gain-patch-4c-'+sha(patch_path)[:12],file_name='wang_patch.bin',version=1,sha256=sha(patch_path),is_private=True)
        j.update(job=name,account=account,profile=profile,kernel_slug=account+'/'+name+'-'+stamp,directory=str(folder),run_id=run,
            stage='research_native_gain_K4_R1',comparison_stage=plan['stage'],pilot_stage=plan['stage'],family='K4fixedhumanheads / quartergain / full2000-neuronWang',operation='registered_K4_quarter_gain',
            current_native_link_R1=False,current_native_gain_R1=True,native_plan=plan,native_execution=BACKEND,
            bundle_path=str(bundle),bundle_sha256=sha(bundle),bundle_input=base_spec,private_patch_path=str(patch_path),private_patch_input=patch_spec,
            bundle_assembly=dict(kind='private_base_plus_small_reviewed_patch_v1',base_sha256=sha(private),final_sha256=sha(bundle),patch_sha256=sha(patch_path),assembler_sha256=sha(ROOT/'tools/wang_source_overlay.py'),patch_assembler_sha256=sha(ROOT/'tools/human_head_payload.py')),
            native_gain_registration=binding(regpath),native_gain_design=reg,expected_input_versions={s['ref'].split('/')[1]:dict(owner=s['ref'].split('/')[0],version=1) for s in (base_spec,patch_spec)},
            changed_parameters=['one_task_wide_human_head_gain_fraction'],varied_sensory_dimensions=['gain_fraction'],hardware_quota=binding(quota))
        j.pop('notebook_sha256',None)
        if reconstruct_plan(j,cap)!=plan:raise ValueError('Planned slots/input/head scope differs')
        boot,execute=notebook_code();execute=offline_execute(execute.replace('from behavioral.pilot.gpu import run_stage','from behavioral.research.native_gain_gpu import run_stage').replace('"validation_evidence/timed"','"validation_evidence/tunable"'))
        nb=nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell('# Single registered K4quartergaincontrol\nExactfixedhumanheads/SNN/circuit/readout. No raw humanrows/targets/probabilityinputs. MandatorybothCUDAgates/exactoldspike replay. R1 only.'),nbformat.v4.new_code_cell(header(j,overlay,private,patch_path)+boot),nbformat.v4.new_code_cell(execute)],metadata={'kernelspec':dict(display_name='Python 3',language='python',name='python3')})
        for c in nb.cells:
            if c.cell_type=='code':ast.parse(c.source)
        p=folder/'native_gain.ipynb';nbformat.write(nb,p)
        if p.stat().st_size>=950000:raise ValueError('Notebook size cap')
        j['notebook_sha256']=sha(p);write(folder/'job-spec.json',j);write(folder/'kernel-metadata.json',dict(id=j['kernel_slug'],title=j['kernel_slug'].split('/')[1],code_file=p.name,language='python',kernel_type='notebook',is_private=True,enable_gpu=True,enable_tpu=False,enable_internet=True,dataset_sources=[base_spec['ref'],patch_spec['ref']],kernel_sources=[],competition_sources=[],machine_shape='NvidiaTeslaT4',docker_image=GPU_IMAGE,docker_image_pinning_type='original'));jobs.append(j)
    manifest=target/'jobs_manifest.json';write(manifest,dict(schema='parallel_vision_jobs_v1',run_id=run,round_id=PHASE,stage='research_native_gain_K4_R1',jobs=jobs))
    result=dict(status='prepared_not_submitted',run_id=run,jobs=str(manifest),state=str(work/'deployment.json'),native_data_paths=7200,canonical_batches=[len(p['batches']) for p in plans],
        source_bytes=bundle.stat().st_size,portable_source=str(portable),private_patch_bytes=len(patch),forecast_published_bytes=published,pending_K3_forecast_bytes=pending,save_reserve_bytes=reserve,
        required_bytes=needed,free_bytes_before=free,ownTRAIN_quarter_support=supports,new_fits=0,new_raw_human_data=False,goal_complete=False)
    write(work/'preparation.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stamp',required=True);p.add_argument('--quota',type=Path,required=True);a=p.parse_args();print(json.dumps(build(a.stamp,a.quota)))
