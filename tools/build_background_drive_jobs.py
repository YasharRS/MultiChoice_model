"""Prepare exactly two private native-background experiments; never submit."""
from __future__ import annotations
import argparse,ast,base64,copy,hashlib,json,math,shutil,subprocess,sys,zipfile
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import nbformat
from behavioral.pilot.common import read,write,sha
from behavioral.research.background_drive_plan import make_plan,reconstruct_plan,NATIVE_SEED,BACKEND,SETTINGS
from bridge.background_drive_capsule import batch_input
from decision.config import WangConfig
from tools.build_shared_variability_jobs import checked_reference,REFERENCE,PHASE
from tools.build_current_noisy_r10 import read_zip_manifest
from tools.build_locked_full_pilot import isolated_check
from tools.build_human_pilot import notebook_code
from tools.build_input_reliability_jobs import literal_header
from tools.prepare_causal_coupling import offline_execute
from tools.prepare_t4_vision_retry import GPU_IMAGE
from tools.wang_source_overlay import assemble
from tools.background_drive_source import derive

ADDITIONS=('behavioral/research/background_drive_plan.py','behavioral/research/background_drive_gpu.py',
           'bridge/background_drive_capsule.py','behavioral/research/background_drive_runtime.py')
ASSIGNMENTS=(('3class','yasharrs','yasharrs'),('4class','yasharrshahir','personal'))


def source_overlay(parent,anchor):
    if sha(parent['bundle_path'])!=parent['bundle_sha256']:raise ValueError('Qualified current source changed')
    with zipfile.ZipFile(parent['bundle_path']) as z:
        original=read_zip_manifest(z);files={n:z.read(n) for n in original['files']}
    for name in ADDITIONS:
        if name in files:raise ValueError('Do not replace a retained runtime helper')
        files[name]=(ROOT/name).read_bytes()
    if files[ADDITIONS[1]]!=derive((ROOT/'behavioral/research/input_reliability_gpu.py').read_bytes(),'gpu'):
        raise ValueError('Native stepping changed outside the declared physical-parameter hooks')
    files['input_anchor/activity.npz']=Path(anchor['local_path']).read_bytes()
    if hashlib.sha256(files['input_anchor/activity.npz']).hexdigest()!=anchor['sha256']:raise ValueError('Old spike anchor changed')
    private=Path(parent['pilot_base_bundle_path'])
    if sha(private)!=parent['pilot_base_bundle_sha256']:raise ValueError('Private dependency changed')
    with zipfile.ZipFile(private) as z:
        bm=read_zip_manifest(z);base={n:z.read(n) for n in bm['files']}
    final=copy.deepcopy(original)
    final.update(files={n:hashlib.sha256(v).hexdigest() for n,v in files.items()},
        retained_runtime_sha256=original['files'],
        retained_neuronal_sha256={n:d for n,d in original['files'].items() if n.startswith(('decision/','validation_evidence/'))},
        retained_evidence_sha256={n:d for n,d in original['files'].items() if n.startswith('evidence_inputs/')},
        contains_human_data=False,human_outcomes_included=False,source_overlay_changes_wang_equations=False,
        source_overlay_changes_evidence=False,overlay_base_sha256=sha(private),verified_parent_bundle_sha256=parent['bundle_sha256'],
        overlay_scope='One declared native E/I background-rate coefficient; sensory input, equation forms, all other parameters, fixtures and readout frozen.')
    return dict(source_manifest=final,replacements_base64={n:base64.b64encode(v).decode()
        for n,v in files.items() if n not in base or v!=base[n]})


def checked_registration(preflight):
    path=ROOT/'research/BACKGROUND_DRIVE_CONTROL_20261102.json';reg=read(path)
    if (reg['candidate_values']!=list(SETTINGS) or reg['parameter_order']!=['background_scale']
            or reg['native_design']['automatic_retry'] or reg['new_SNN_training']):
        raise ValueError('Exact prespecified physical intervention required')
    for name in ('trigger_review','current_identity_coverage','short_CPU_probe'):
        if sha(reg[name]['path'])!=reg[name]['sha256']:raise ValueError('Registered prerequisite changed: '+name)
    check=read(preflight)
    if check['status']!='verified_CPU_inputs_and_parameter_arrays_only' or check['GPU_qualified']:
        raise ValueError('Completed CPU preflight required; do not claim GPU qualification')
    for name,digest in check['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Preflight interpretation changed: '+name)
    budget=reg['human_selection']['local_budget_source']
    if sha(budget['path'])!=budget['sha256'] or read(budget['path'])['status']!='complete':raise ValueError('Latest carried local allowance changed')
    if read(budget['path'])['retained_local_fit_seconds']!=reg['human_selection']['retained_seconds']:
        raise ValueError('No local budget reset')
    auth=ROOT/'research/EXECUTION_TIME_AUTHORIZATION_20261101.json'
    cost=ROOT.parent/'work/pooled_human_fit_20261101/account_costs_after_input_reliability_01.json'
    if read(auth)['software_gpu_account_cap_seconds'] is not None or read(cost)['account_cap_seconds'] is not None:
        raise ValueError('Preserve explicit GPU time authorization and retained charges')
    return path,reg,auth,cost


def isolated_plan_check(folder,job):
    script="""import json,pathlib,sys
p=pathlib.Path(sys.argv[1]).resolve();sys.path.insert(0,str(p));j=json.load(sys.stdin)
from behavioral.research.background_drive_plan import reconstruct_plan
from bridge.evidence_capsule import EvidenceCapsule
from behavioral.research.background_drive_gpu import BACKEND
t=j['tasks'][0];c=EvidenceCapsule(p/j['evidence_capsule']['relative_directory'],j['evidence_capsule']['manifest_sha256'],t,j['expected_checkpoint_sha256'][t])
assert reconstruct_plan(j,c)==j['native_plan'] and BACKEND==j['native_execution']
for n,m in list(sys.modules.items()):
 if n.split('.')[0] in ('behavioral','bridge','decision') and getattr(m,'__file__',None):assert pathlib.Path(m.__file__).resolve().is_relative_to(p),n
print('BACKGROUND_PORTABLE_PLAN_PASS')
"""
    check=subprocess.run([sys.executable,'-I','-c',script,str(folder)],input=json.dumps(job),cwd=folder,
                         capture_output=True,text=True,timeout=60)
    (folder/'background_plan_check.log').write_text(check.stdout+check.stderr,encoding='utf-8')
    if check.returncode or 'BACKGROUND_PORTABLE_PLAN_PASS' not in check.stdout:raise ValueError('Portable actual plan failed: '+check.stderr)


def checked_repair(path):
    """Prepare a reviewed repair; this function grants no retry authorization."""
    if path is None:return None
    path=Path(path).resolve();review=read(path)
    if (review['status']!='reviewed_technical_failure_repair_verified_not_resubmitted'
            or not review['published_payloads_rehashed'] or not review['local_budget_unchanged']
            or review['new_fits'] or not review['no_retry_submitted']):
        raise ValueError('A preserved, independently reviewed serialization failure is required')
    for name in ('jobs_manifest','terminal_state','retained_cost_snapshot'):
        if sha(review[name]['path'])!=review[name]['sha256']:raise ValueError('Repair prerequisite changed: '+name)
    if sorted(r['task'] for r in review['jobs'])!=['3class','4class']:
        raise ValueError('Exactly the two failed scientific tasks are permitted')
    for row in review['jobs']:
        if (not row['real_container_failure_reproduced'] or not row['real_saved_payload_repair_verified']
                or not row['source_repair_is_serialization_only'] or row['complete_bank']
                or sha(ROOT/ADDITIONS[1])!=row['repaired_executor_sha256']):
            raise ValueError('Only the demonstrated output-serialization repair may be prepared')
        if sha(row['inventory']['path'])!=row['inventory']['sha256']:
            raise ValueError('Failed-version backup inventory changed')
    return dict(path=str(path),sha256=sha(path),review=review)


def build(stamp,quota_path,preflight,*,repair_review=None):
    if len(stamp)!=16 or any(c not in '0123456789tz' for c in stamp):raise ValueError('Explicit UTC identity required')
    preflight=Path(preflight).resolve();reg_path,reg,auth_path,cost_path=checked_registration(preflight)
    repair=checked_repair(repair_review)
    if repair is not None:
        cost_path=Path(repair['review']['retained_cost_snapshot']['path'])
    quota_path=Path(quota_path).resolve();quota=read(quota_path)
    if (datetime.now(timezone.utc)-datetime.fromisoformat(quota['measured_at'])).total_seconds()>1800:raise ValueError('Fresh isolated official quota required')
    for task,account,profile in ASSIGNMENTS:
        q=next(v for v in quota['accounts'] if v['account']==account)
        if q['status']!='available' or q['remaining_hours']<1:raise ValueError('Account allowance is insufficient or unknown')
    run=PHASE+('-background-repair-' if repair is not None else '-background-')+stamp
    target=ROOT/'dist/kaggle_parallel_vision'/run;work=ROOT.parent/'work/kaggle_parallel_vision'/run
    if target.exists() or work.exists():raise FileExistsError('Preserve every preparation and do not retry automatically')
    parents={t:checked_reference(t) for t,_,_ in ASSIGNMENTS};plans={}
    for task in parents:plans[task]=make_plan(parents[task][1],task,parents[task][2])
    # The empirical batch maxima come from the actual same-size full model.
    # Include argument/effect files and all published source/dependency outputs.
    published=sum(p[5]['fixed']+math.ceil(2.5*len(plans[t]['batches'])*p[5]['max_batch'])+15*1024**2 for t,p in parents.items())
    preparation=sum(Path(p[0]['bundle_path']).stat().st_size+32*1024**2 for p in parents.values())
    reserve=512*1024**2;free=shutil.disk_usage(ROOT.anchor).free;needed=published+preparation+reserve
    if free<needed:raise OSError(f'All-output forecast requires{needed}bytes; available{free}; preserve unique results')
    target.mkdir(parents=True);work.mkdir(parents=True)
    write(work/'design.json',dict(reg,run_id=run,CPU_preflight=dict(path=str(preflight),sha256=sha(preflight)),
        source_additions=list(ADDITIONS),source_code_sha256=sha(__file__)))
    (work/'registration.json').write_bytes(reg_path.read_bytes())
    jobs=[];proofs={};cost=read(cost_path)
    for task,account,profile in ASSIGNMENTS:
        parent,cap,candidate,policy,anchor,_,lock=parents[task]
        overlay=source_overlay(parent,anchor);private=Path(parent['pilot_base_bundle_path'])
        raw=assemble(private.read_bytes(),sha(private),overlay);bundle=target/f'source_{task}.zip';bundle.write_bytes(raw)
        portable=work/(task+'_portable');sm=isolated_check(raw,portable)
        name=f"wang-{'bgfix' if repair is not None else 'bg'}-{task[0]}c";folder=target/name;folder.mkdir()
        job=copy.deepcopy(parent);job.pop('notebook_sha256',None)
        job.update(job=name,account=account,profile=profile,kernel_slug=f'{account}/{name}-{stamp}',directory=str(folder),
            run_id=run,round_id=PHASE,stage='research_background_drive_R1',operation='native_background_drive',
            family='Actual Wang background operating point / frozen sensory input / paired R1',
            native_plan=plans[task],native_seed=NATIVE_SEED,native_execution=BACKEND,required_GPU_workers=2,
            current_trained_R10=False,full_pilot=False,current_background_R1=True,
            decision_readout=policy,recurrent_fitting=True,snn_training=False,human_fitting=False,human_data_uploaded=False,
            input_search=False,joint_search=False,varied_intrinsic_dimensions=['background_scale'],varied_sensory_dimensions=[],
            baseline_anchor={k:v for k,v in anchor.items() if k!='local_path'},bundle_path=str(bundle),bundle_sha256=sha(bundle),
            bundle_assembly=dict(kind='deterministic_stored_zip_overlay_v1',base_sha256=sha(private),final_sha256=sha(bundle),
                overlay_sha256=hashlib.sha256(json.dumps(overlay,sort_keys=True).encode()).hexdigest(),assembler_sha256=sha(ROOT/'tools/wang_source_overlay.py')),
            background_design=dict(path=str(work/'design.json'),sha256=sha(work/'design.json')),
            background_registration=dict(path=str(work/'registration.json'),sha256=sha(work/'registration.json')),
            reference_R10_jobs=str(ROOT/'dist/kaggle_parallel_vision'/REFERENCE/'jobs_manifest.json'),
            reference_R10_jobs_sha256=sha(ROOT/'dist/kaggle_parallel_vision'/REFERENCE/'jobs_manifest.json'),
            no_automatic_retry=True,no_automatic_next_stage=True,wall_seconds=43200,platform_notebook_limit_seconds=43200,
            prior_gpu_wall_seconds=cost['accounts'][account]['used_seconds'],prior_gpu_attempts=cost['accounts'][account]['attempts'],
            retained_cost_snapshot=dict(path=str(cost_path),sha256=sha(cost_path)),requested_machine_shape='NvidiaTeslaT4',
            scientific_preflight=dict(eligible=True,meaning='CPU input/parameter/source checks only; actual CUDA gates and native effect verification mandatory'),
            execution_time_authorization=dict(path=str(auth_path),sha256=sha(auth_path)),
            new_round_reason='One registered intrinsic background factor after closed weak sensory branches; not a notebook retry')
        if repair is not None:
            failed=next(r for r in repair['review']['jobs'] if r['task']==task)
            old_jobs=read(repair['review']['jobs_manifest']['path'])
            old=next(j for j in old_jobs['jobs'] if j['tasks']==[task])
            with zipfile.ZipFile(old['bundle_path']) as previous,zipfile.ZipFile(bundle) as corrected:
                old_source=json.loads(previous.read('source_manifest.json'))
                new_source=json.loads(corrected.read('source_manifest.json'))
                changes=[n for n in old_source['files'] if old_source['files'][n]!=new_source['files'].get(n)]
                if changes!=[ADDITIONS[1]] or set(old_source['files'])!=set(new_source['files']):
                    raise ValueError('Repair changes more than the demonstrated output-serialization check')
            if plans[task]!=old['native_plan'] or job['native_seed']!=old['native_seed']:
                raise ValueError('A technical repair must preserve the entire original native experiment')
            job.update(technical_repair=dict(review=dict(path=repair['path'],sha256=repair['sha256']),
                failed_ref=failed['ref'],failed_version=1,failed_bundle_sha256=failed['bundle_sha256'],
                changed_source_files=changes,previous_costs_retained=True),
                submission_requires_explicit_retry_approval=True,
                new_round_reason='Correct only nested-versus-flat spike comparison; explicit user retry approval required before submission.')
        if reconstruct_plan(job,cap)!=plans[task]:raise ValueError('Packaged canonical plan changed')
        isolated_plan_check(portable,job)
        header=literal_header(job,overlay,private);boot,execute=notebook_code()
        execute=offline_execute(execute.replace('from behavioral.pilot.gpu import run_stage','from behavioral.research.background_drive_gpu import run_stage').replace('"validation_evidence/timed"','"validation_evidence/tunable"'))
        nb=nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell('# Full Wang: native background-drive control\nTwo registered background coefficients with frozen SNN/connector/input/readout. Full 2000-neuron circuits, private paired R1 on all noisy images. Actual parameter arrays, CPU/CUDA fixtures, old raw-spike and concurrent-device gates mandatory. No raw human data or SNN training.'),
            nbformat.v4.new_code_cell(header+boot),nbformat.v4.new_code_cell(execute)],
            metadata={'kernelspec':dict(display_name='Python 3',language='python',name='python3')})
        for cell in nb.cells:
            if cell.cell_type=='code':ast.parse(cell.source)
        notebook=folder/'background_drive.ipynb';nbformat.write(nb,notebook)
        if notebook.stat().st_size>=950000:raise ValueError('Notebook exceeds safe source size')
        job['notebook_sha256']=sha(notebook);write(folder/'job-spec.json',job)
        write(folder/'kernel-metadata.json',dict(id=job['kernel_slug'],title=job['kernel_slug'].split('/')[1],
            code_file=notebook.name,language='python',kernel_type='notebook',is_private=True,enable_gpu=True,enable_tpu=False,
            enable_internet=True,dataset_sources=[parent['bundle_input']['ref']],kernel_sources=[],competition_sources=[],
            machine_shape='NvidiaTeslaT4',docker_image=GPU_IMAGE,docker_image_pinning_type='original'))
        proofs[task]=dict(bundle_sha256=sha(bundle),isolated_import_and_plan_passed=True,
            retained_neuronal_files=len(sm['retained_neuronal_sha256']),retained_evidence_files=len(sm['retained_evidence_sha256']))
        jobs.append(job)
    manifest=target/'jobs_manifest.json'
    write(manifest,dict(schema='parallel_vision_jobs_v1',run_id=run,round_id=PHASE,stage='research_background_drive_R1',jobs=jobs,source_manifests=proofs))
    result=dict(status='prepared_awaiting_explicit_retry_approval' if repair is not None else 'prepared_not_submitted',run_id=run,jobs=str(manifest),state=str(work/'deployment.json'),
        scientific_conditions=4,new_native_image_paths=2520,new_human_fits=0,new_snn_training=False,new_source_uploads=0,
        raw_human_uploaded=False,source_proofs=proofs,forecast_all_published_bytes=published,preparation_bytes=preparation,
        disk_free_before_bytes=free,required_bytes=needed,disk_reserve_bytes=reserve,no_automatic_retry=True,goal_complete=False)
    write(work/'preparation.json',result);return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('stamp','quota','preflight'):parser.add_argument('--'+key,required=True)
    parser.add_argument('--repair-review',type=Path)
    a=parser.parse_args();print(json.dumps(build(a.stamp,a.quota,a.preflight,repair_review=a.repair_review)))
