"""Prepare five private shards of the SAME trained full-noisy Wang reference.

No upload/submission, SNN training, model search or raw human data. A portable
readout-aware two-GPU executor checks each device against CPU fixtures and
replays actual image spikes serially/concurrently before canonical batches.
"""
from __future__ import annotations
import argparse,ast,base64,copy,hashlib,inspect,json,math,shutil,subprocess,sys,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import nbformat
from behavioral.pilot.common import read,write,sha
from behavioral.research.current_noisy_r10 import make_plan,reconstruct_plan,NATIVE_SEED
from behavioral.research.case_parallel_gpu import BACKEND
from tools.build_locked_full_pilot import checked_lock,isolated_check
from tools.build_human_pilot import notebook_code
from tools.prepare_causal_coupling import offline_execute
from tools.prepare_t4_vision_retry import GPU_IMAGE
from tools.wang_source_overlay import assemble

PHASE='20261031t201300z'
ASSIGNMENTS=(('3class',0,2,'yasharrs','yasharrs'),('3class',1,2,'yshahir','yshahir'),
             ('4class',0,3,'yasharrshahir','personal'),('4class',1,3,'aahm18766','aahm18766'),
             ('4class',2,3,'ibrainbytes','ibrainbytes'))
PARENT_RUN=PHASE+'-pool-full-20261101t183114z'
ADDITIONS=('behavioral/research/current_noisy_r10.py','behavioral/research/repeated_plan.py',
    'behavioral/research/repeated_subset_plan.py','behavioral/research/repeated_subset_validation.py',
    'behavioral/research/case_parallel_gpu.py','behavioral/research/dual_gpu.py','behavioral/research/parallel_gpu.py')


def source_overlay(parent):
    """Keep every byte of the verified R1 source; add scheduling helpers only."""
    with zipfile.ZipFile(parent['bundle_path']) as z:
        original=read_zip_manifest(z);files={n:z.read(n) for n in original['files']}
    final=copy.deepcopy(original)
    for name in ADDITIONS:
        raw=(ROOT/name).read_bytes()
        if name in files and files[name]!=raw:
            raise ValueError('Existing verified helper would change: '+name)
        files[name]=raw
    base=Path(parent['pilot_base_bundle_path'])
    if sha(base)!=parent['pilot_base_bundle_sha256']:raise ValueError('Private original source changed')
    with zipfile.ZipFile(base) as z:
        bm=read_zip_manifest(z);base_files={n:z.read(n) for n in bm['files']}
    replacement={n:base64.b64encode(raw).decode() for n,raw in files.items() if n not in base_files or raw!=base_files[n]}
    final.update(files={n:hashlib.sha256(raw).hexdigest() for n,raw in files.items()},
        contains_human_data=False,human_outcomes_included=False,
        retained_runtime_sha256=original['files'],
        retained_neuronal_sha256={n:d for n,d in original['files'].items() if n.startswith(('decision/','validation_evidence/'))},
        retained_evidence_sha256={n:d for n,d in original['files'].items() if n.startswith('evidence_inputs/')},
        overlay_scope='Full540/720 noisy images,R10,exact saved model/readout; readout-aware two-device sampling only',
        source_overlay_changes_wang_equations=False,source_overlay_changes_evidence=False,
        overlay_base_sha256=sha(base),verified_parent_bundle_sha256=parent['bundle_sha256'])
    return dict(source_manifest=final,replacements_base64=replacement)


def read_zip_manifest(z):
    m=json.loads(z.read('source_manifest.json'))
    if len(z.namelist())!=len(set(z.namelist())) or set(z.namelist())!=set(m['files'])|{'source_manifest.json'}:
        raise ValueError('Unbound or duplicate source member')
    if any(hashlib.sha256(z.read(n)).hexdigest()!=d for n,d in m['files'].items()):raise ValueError('Source payload differs')
    return m


def checked_parent(task):
    jobs=ROOT/'dist/kaggle_parallel_vision'/PARENT_RUN/'jobs_manifest.json'
    proof=ROOT.parent/'work/kaggle_parallel_vision'/PARENT_RUN/'verified_01/comparison.json'
    m=read(jobs);bank=read(proof);parent=next(j for j in m['jobs'] if j['tasks']==[task])
    entry=next(e for e in bank['jobs'] if e['task']==task)
    if bank['status']!='verified' or bank['jobs_manifest_sha256']!=sha(jobs) or entry['status']!='verified' or not entry['readout_eligible']:
        raise ValueError('Actual fully verified R1 reference required')
    if sha(entry['endpoint_path'])!=entry['endpoint_sha256'] or sha(parent['bundle_path'])!=parent['bundle_sha256']:
        raise ValueError('Reference actual paths/source changed')
    lockpath=ROOT.parent/'work/iterative_human_fit'/PHASE/f'modal_baseline_{task}_01.json'
    lock,_,capsule,candidate,policy=checked_lock(lockpath)
    if (entry['locked_candidate']!=candidate or entry['decision_readout']!=policy
            or parent['native_plan']['candidates']!=[candidate]
            or entry['snn_case_identity']!=lock['snn_case_identity']):
        raise ValueError('Current model differs from the verified full R1 identity')
    return parent,capsule,candidate,policy,lockpath,proof


def build(stamp):
    if len(stamp)!=16 or any(c not in '0123456789tz' for c in stamp):raise ValueError('Explicit UTC stamp required')
    run=PHASE+'-current-r10-'+stamp;target=ROOT/'dist/kaggle_parallel_vision'/run;work=ROOT.parent/'work/kaggle_parallel_vision'/run
    if target.exists() or work.exists():raise FileExistsError('Never replace a preparation')
    authpath=ROOT/'research/EXECUTION_TIME_AUTHORIZATION_20261101.json';auth=read(authpath)
    if auth.get('software_gpu_account_cap_seconds','missing') is not None or auth.get('software_notebook_cap_seconds','missing') is not None:
        raise ValueError('Explicit user removal of old GPU time caps required')
    # Retain all prior charged versions; removing caps does not erase costs.
    costpath=ROOT.parent/'work/pooled_human_fit_20261101/account_costs_after_timescale_complete_01.json';cost=read(costpath)
    if cost['account_cap_seconds'] is not None:raise ValueError('Current retained cost ledger required')
    parents={t:checked_parent(t) for t in ('3class','4class')};plans={};timing={};fixed_bytes={};max_batch_bytes={}
    for task,(parent,_,_,_,_,_) in parents.items():
        inv=read(ROOT.parent/'work/kaggle_parallel_vision'/PARENT_RUN/'artifact_inventory'/(parent['job']+'.json'))
        if not inv['backup_complete']:raise ValueError('R1 artifacts not fully preserved')
        sizes={};fixed=0;durations=[]
        for e in inv['files']:
            p=Path(e['local_path']);n=e['name'];size=p.stat().st_size
            if '/batches/' in n:
                index=n.split('/batches/')[1].split('/')[0];sizes[index]=sizes.get(index,0)+size
            else:fixed+=size
            if n=='human_outputs/result.json':durations=[b['wall_seconds'] for b in read(p)['batches'] if b['phase']=='locked_noisy_evaluation']
        timing[task]=max(durations);fixed_bytes[task]=fixed;max_batch_bytes[task]=max(sizes.values())
    for task,index,count,account,profile in ASSIGNMENTS:
        _,capsule,candidate,_,_,_=parents[task];plans[task,index]=make_plan(capsule,task,candidate,shard_index=index,shard_count=count)
    published=sum(fixed_bytes[t]+int(len(plans[t,i]['batches'])*max_batch_bytes[t]*1.5)+5*1024**2 for t,i,_,_,_ in ASSIGNMENTS)
    preparation=sum(Path(p[0]['bundle_path']).stat().st_size+32*1024**2 for p in parents.values())
    reserve=512*1024**2;needed=published+preparation+reserve;free=shutil.disk_usage(ROOT.anchor).free
    if free<needed:raise OSError(f'Need{needed}bytes including full output preservation/reserve; available{free}')
    target.mkdir(parents=True);work.mkdir(parents=True);jobs=[];sources={};checks=[]
    design=dict(schema='current_trained_full_noisy_R10_design_v1',created_from='Reviewed staged screen with no robust source-grouped gain',
        native_seed=NATIVE_SEED,repeats_per_image=10,raw_human_upload=False,new_snn_training=False,new_parameter_search=False,
        scope='Full540/720 actually presented noisy stimuli; same current trained SNN/connector/input/circuit/readout as verifiedR1.',
        assignments=[dict(task=t,shard_index=i,shard_count=n,account=a,profile=p) for t,i,n,a,p in ASSIGNMENTS],
        neuron_count=2000,replicas_per_GPU=20,physical_GPUs_per_notebook=2,dt_ms=.1,method='euler',precision='float64',
        mandatory_worker_gates=['actualCUDA/nvcc on both distinct PCI devices','five full-neuron CPU/CUDA fixtures per physical device',
            'exact actual-image serial/concurrent input/count/raster replay','concurrent native overlap','disjoint canonical batch union'],
        technical_acceptance='At most1/20 spontaneous background crossings; preferred40Hz controls require unique_fraction>=.5,preferred_accuracy>1/K and positive recall for all classes (unchanged minimal preferred_response check). Duplicated control streams across shards are not additional independent controls.',
        native_sampling='Ten distinct(seed,replica-slot) streams per image. Different images share streams; uncertainty must preserve this clustering.',
        reporting='R1,R3,R5,R10 sampling convergence is descriptive; never select model/readout/gain by new held-out scores. No fit accepted solely from execution or histogram matching.',
        human_protocol=dict(path=str(ROOT.parent/'work/pooled_human_fit_20261101/protocol_01.json'),sha256=sha(ROOT.parent/'work/pooled_human_fit_20261101/protocol_01.json')),
        parent_native_proofs={t:dict(path=str(p[-1]),sha256=sha(p[-1])) for t,p in parents.items()},
        no_automatic_retry=True,no_automatic_next_stage=True,goal_complete=False,independent_final_test=False)
    write(work/'design.json',design)
    for task,(parent,capsule,candidate,policy,lockpath,proof) in parents.items():
        overlay=source_overlay(parent);base=Path(parent['pilot_base_bundle_path']);raw=assemble(base.read_bytes(),sha(base),overlay)
        bundle=target/f'source_{task}.zip';bundle.write_bytes(raw)
        isolated=work/(task+'_portable');source=isolated_check(raw,isolated)
        code="import sys,pathlib,importlib;p=pathlib.Path(sys.argv[1]).resolve();sys.path.insert(0,str(p));[importlib.import_module(n) for n in ('behavioral.research.case_parallel_gpu','behavioral.research.current_noisy_r10')];assert all(pathlib.Path(m.__file__).resolve().is_relative_to(p) for n,m in list(sys.modules.items()) if n.split('.')[0] in ('behavioral','bridge','decision') and getattr(m,'__file__',None));print('CURRENT_R10_PORTABLE_PASS')"
        q=subprocess.run([sys.executable,'-I','-c',code,str(isolated)],cwd=isolated,capture_output=True,text=True,timeout=60)
        (isolated/'current_R10_import.log').write_text(q.stdout+q.stderr,encoding='utf-8')
        if q.returncode or 'CURRENT_R10_PORTABLE_PASS' not in q.stdout:raise ValueError('Actual assembled portable imports failed: '+q.stderr)
        for t,i,n,account,profile in ASSIGNMENTS:
            if t!=task:continue
            plan=plans[t,i];k=int(task[0]);name=f'wang-r10-{k}c-s{i}';folder=target/name;folder.mkdir()
            job=copy.deepcopy(parent);job.pop('notebook_sha256',None)
            forecast=1200+math.ceil(len(plan['batches'])/2)*timing[task]*1.35+300
            job.update(job=name,account=account,profile=profile,kernel_slug=f'{account}/{name}-{stamp}',directory=str(folder),run_id=run,round_id=PHASE,
                stage='research_current_noisy_R10',operation='fixed_current_full_noisy_R10',family='Current trained full-noisy R10 / exact full Wang / two GPUs',
                native_plan=plan,native_seed=NATIVE_SEED,native_execution=BACKEND,required_GPU_workers=2,
                current_trained_R10=True,full_pilot=False,decision_readout=policy,evaluation_lock_sha256=sha(lockpath),deployment_lock=str(lockpath),deployment_lock_sha256=sha(lockpath),
                recurrent_fitting=False,snn_training=False,human_fitting=False,human_data_uploaded=False,input_search=False,joint_search=False,
                varied_intrinsic_dimensions=[],varied_sensory_dimensions=[],bundle_path=str(bundle),bundle_sha256=sha(bundle),
                bundle_assembly=dict(kind='deterministic_stored_zip_overlay_v1',base_sha256=sha(base),final_sha256=sha(bundle),overlay_sha256=hashlib.sha256(json.dumps(overlay,sort_keys=True).encode()).hexdigest(),assembler_sha256=sha(ROOT/'tools/wang_source_overlay.py')),
                parent_full_R1_jobs=str(ROOT/'dist/kaggle_parallel_vision'/PARENT_RUN/'jobs_manifest.json'),parent_full_R1_jobs_sha256=sha(ROOT/'dist/kaggle_parallel_vision'/PARENT_RUN/'jobs_manifest.json'),
                current_R10_design_path=str(work/'design.json'),current_R10_design_sha256=sha(work/'design.json'),
                no_automatic_retry=True,no_automatic_next_stage=True,wall_seconds=43200,platform_notebook_limit_seconds=43200,
                round_account_budget_seconds=None,software_gpu_account_cap_seconds=None,software_notebook_cap_seconds=None,
                time_limit_origin='Latest user removed contractual GPU caps; twelve-hour requested platform bound only',execution_time_authorization=dict(path=str(authpath),sha256=sha(authpath)),
                prior_gpu_wall_seconds=cost['accounts'][account]['used_seconds'],prior_gpu_attempts=cost['accounts'][account]['attempts'],
                retained_cost_snapshot=dict(path=str(costpath),sha256=sha(costpath)),sampling_forecast_seconds=forecast,
                requested_machine_shape='NvidiaTeslaT4',scientific_preflight=dict(eligible=True,meaning='Prior model/source identity verified; actual per-device gate and image replay still mandatory'),
                parent_native_proof=dict(path=str(proof),sha256=sha(proof)),new_round_reason='Measure actual sampling uncertainty of the same current reference, full presented stimuli, without another parameter search')
            assert reconstruct_plan(job,capsule)==plan
            header='import base64,hashlib,io,json,zipfile\nfrom pathlib import Path\nJOB='+repr(job)+'\nOVERLAY='+repr(overlay)+'\n'+inspect.getsource(assemble)+'\n'
            header+="_inputs=[p for p in Path('/kaggle/input').rglob('wang_source.bin') if hashlib.sha256(p.read_bytes()).hexdigest()==JOB['bundle_assembly']['base_sha256']]\nif len(_inputs)!=1:raise ValueError('Exactly one authorized private source v1 required')\n_assembled=assemble(_inputs[0].read_bytes(),JOB['bundle_assembly']['base_sha256'],OVERLAY)\nif hashlib.sha256(_assembled).hexdigest()!=JOB['bundle_sha256']:raise ValueError('Assembled source hash differs')\nBUNDLE_BASE64=base64.b64encode(_assembled).decode()\n"
            boot,execute=notebook_code();execute=offline_execute(execute.replace('from behavioral.pilot.gpu import run_stage','from behavioral.research.case_parallel_gpu import run_stage').replace('"validation_evidence/timed"','"validation_evidence/tunable"'))
            nb=nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell('# Same current Vision–Wang reference: full noisyR10\nPrivate frozen sensory evidence, no human rows or training. Two independently gated GPUs;20full2000neuron circuits each. Actual serial/concurrent spike replay before canonical batches. This shard alone cannot establishR10 or accepted human fit.'),nbformat.v4.new_code_cell(header+boot),nbformat.v4.new_code_cell(execute)],metadata={'kernelspec':dict(display_name='Python 3',language='python',name='python3')})
            for cell in nb.cells:
                if cell.cell_type=='code':ast.parse(cell.source)
            path=folder/'current_noisy_R10.ipynb';nbformat.write(nb,path);job['notebook_sha256']=sha(path);write(folder/'job-spec.json',job)
            write(folder/'kernel-metadata.json',dict(id=job['kernel_slug'],title=job['kernel_slug'].split('/')[1],code_file=path.name,language='python',kernel_type='notebook',is_private=True,enable_gpu=True,enable_tpu=False,enable_internet=True,
                dataset_sources=[parent['bundle_input']['ref']],kernel_sources=[],competition_sources=[],machine_shape='NvidiaTeslaT4',docker_image=GPU_IMAGE,docker_image_pinning_type='original'))
            jobs.append(job);checks.append(dict(task=task,shard=i,account=account,canonical_batches=len(plan['batches']),native_data_paths=plan['coverage']['shard_native_trials'],forecast_seconds=forecast,protected_native_files=len(source['retained_neuronal_sha256']),protected_evidence_files=len(source['retained_evidence_sha256']),isolated_imports=True))
        sources[task]=source
    path=target/'jobs_manifest.json';write(path,dict(schema='parallel_vision_jobs_v1',run_id=run,round_id=PHASE,stage='research_current_noisy_R10',jobs=jobs,source_manifests=sources))
    result=dict(status='prepared_not_submitted',run_id=run,jobs=str(path),state=str(work/'deployment.json'),checks=checks,
        source_datasets_reused=True,new_source_uploads=0,new_human_fits=0,new_snn_training=False,
        disk_free_before_bytes=free,forecast_all_published_bytes=published,preparation_bytes=preparation,disk_reserve_bytes=reserve,required_bytes=needed,
        no_automatic_retry=True,goal_complete=False)
    write(work/'preparation.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stamp',required=True)
    print(json.dumps(build(p.parse_args().stamp)))
