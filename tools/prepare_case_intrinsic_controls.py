"""Prepare approved control-only Wang jobs locally; never upload or submit.

Every native runtime, equation, CPU fixture and sensory byte is retained from
the independently verified frozen-case parent. Only a new standalone plan
module is added. The explicit five-hour approval retains all earlier costs.
"""
from __future__ import annotations
import argparse,copy,hashlib,io,json,math,sys,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import nbformat
import numpy as np
from behavioral.pilot.common import read,write,sha
from behavioral.research.case_intrinsic_control_grid import STAGE,candidates,make_plan,point_accounting
from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule
from tools.build_human_pilot import isolated_import_check
from tools.build_kernel_wang_jobs import BUDGET_ROUNDS,scoped_costs
from tools.build_kernel_wang_sampling import qualified_account
from tools.prepare_targeted_wang_stage import replace_job

PHASE='20261031t201300z'
ACCOUNTS=('yasharrs','yasharrshahir','yshahir','aahm18766','ibrainbytes')
ASSIGNMENTS={'3class':('yasharrs','yasharrs','3o','3o'),
             '4class':('yasharrshahir','personal','4o','3p')}
PLAN_MODULE='behavioral/research/case_intrinsic_control_grid.py'


def approved_budget(path,expected_sha256,account,used):
    path=Path(path).resolve()
    if sha(path)!=expected_sha256:raise ValueError('Actual user budget approval changed')
    value=read(path)
    if (value.get('schema')!='research_phase_budget_authorization_v1' or value.get('phase')!=PHASE
            or value.get('user_approved') is not True or set(value.get('accounts',[]))!=set(ACCOUNTS)
            or account not in ACCOUNTS or value.get('account_cap_seconds')!=18000
            or value.get('per_notebook_cap_seconds')!=3600 or value.get('reserved_save_seconds')!=300
            or value.get('related_budget_rounds')!=list(BUDGET_ROUNDS) or value.get('earlier_attempts_remain_charged') is not True
            or value.get('existing_submitted_jobs_unchanged') is not True or not value.get('approval_source')):
        raise ValueError('Explicit five-hour approval retaining all related costs required')
    if not math.isfinite(used) or used<0:raise ValueError('Actual retained phase costs required')
    budget=min(3600,math.floor(18000-used));forecast=450+40*32+300
    if budget<forecast:raise ValueError('No budget for the complete32batch control search and saving')
    return budget,forecast,dict(path=str(path),sha256=expected_sha256,record=value)


def source_bundle(base,expected_sha256,plan_code):
    if hashlib.sha256(base).hexdigest()!=expected_sha256:raise ValueError('Native parent bundle changed')
    with zipfile.ZipFile(io.BytesIO(base)) as archive:
        old=json.loads(archive.read('source_manifest.json'))
        if set(archive.namelist())!=set(old['files'])|{'source_manifest.json'} or len(archive.namelist())!=len(set(archive.namelist())):
            raise ValueError('Uninventoried native parent bytes')
        files={name:archive.read(name) for name in old['files']}
    if any(hashlib.sha256(files[n]).hexdigest()!=d for n,d in old['files'].items()):raise ValueError('Native parent source changed')
    if PLAN_MODULE in files:raise ValueError('Never overwrite a prior plan module')
    files[PLAN_MODULE]=plan_code
    source=dict(old,files={n:hashlib.sha256(b).hexdigest() for n,b in sorted(files.items())},
        control_retained_files_sha256=copy.deepcopy(old['files']),control_parent_bundle_sha256=expected_sha256,
        control_extension='standalone16pointcontrolplan_only',control_neuronal_runtime_changed=False)
    memory=io.BytesIO()
    with zipfile.ZipFile(memory,'w',zipfile.ZIP_DEFLATED) as archive:
        for name,data in sorted(dict(files,**{'source_manifest.json':json.dumps(source,sort_keys=True).encode()}).items()):
            info=zipfile.ZipInfo(name,(1980,1,1,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED;archive.writestr(info,data)
    return memory.getvalue(),source


def prepare(task,approval,approval_sha256):
    if task not in ASSIGNMENTS:raise ValueError('Explicit3class or4class task required')
    account,profile,parent_suffix,qualification_suffix=ASSIGNMENTS[task];k=int(task[0])
    parent_run=PHASE+'-cases-'+parent_suffix+'-r1';parent_jobs=ROOT/'dist/kaggle_parallel_vision'/parent_run/'jobs_manifest.json'
    parent_root=ROOT.parent/'work/kaggle_parallel_vision'/parent_run;proof_path=parent_root/'verified_01/comparison.json'
    proof=read(proof_path);parent=read(parent_jobs);old=parent['jobs'][0];state_path=parent_root/'deployment.json';state=read(state_path)
    if (proof['status']!='verified' or proof['jobs_manifest_sha256']!=sha(parent_jobs)
            or proof['deployment_sha256']!=sha(state_path) or old['tasks']!=[task] or old.get('snn_case')!='original'):
        raise ValueError('Exact independently verified original frozen-case parent required')
    saved=state['jobs'][old['job']];entry=proof['jobs'][0]
    inventory=parent_root/'artifact_inventory'/(old['job']+'.json')
    if (saved['status']!='COMPLETE' or saved['version_number']!=1 or saved['ref']!=old['kernel_slug']
            or entry['status']!='verified' or entry['ref']!=old['kernel_slug'] or entry['inventory_sha256']!=sha(inventory)
            or not read(inventory)['backup_complete'] or sha(old['bundle_path'])!=old['bundle_sha256']):
        raise ValueError('Parent exact-v1 outputs must be completely preserved and unchanged')
    origin=Path(old['evidence_origin_manifest'])
    if sha(origin)!=old['evidence_origin_manifest_sha256']:raise ValueError('Frozen parent capsule changed')
    capsule=FrozenCaseEvidenceCapsule(origin.parent,sha(origin),task,old['expected_checkpoint_sha256'][task]);plan=make_plan(capsule,task)
    qualification=qualified_account(account,PHASE,ROOT.parent/'work/kaggle_parallel_vision'/(PHASE+'-cases-'+qualification_suffix+'-r1')/'verified_01/comparison.json')
    used,attempts=scoped_costs(account);budget,forecast,authorization=approved_budget(approval,approval_sha256,account,used)
    part=f'controls-feasible-{k}c-v2';run_id=PHASE+'-'+part;target=ROOT/'dist/kaggle_parallel_vision'/run_id;work=ROOT.parent/'work/kaggle_parallel_vision'/run_id
    if target.exists() or work.exists():raise FileExistsError('Inspect existing preparation; never overwrite or retry it')
    raw,source=source_bundle(Path(old['bundle_path']).read_bytes(),old['bundle_sha256'],(ROOT/PLAN_MODULE).read_bytes())
    target.mkdir(parents=True);work.mkdir(parents=True);bundle=target/f'source_K{k}.zip';bundle.write_bytes(raw)
    isolated=ROOT.parent/'work'/('ic'+str(k)+'_'+hashlib.sha256(run_id.encode()).hexdigest()[:8])
    isolated_import_check(raw,isolated,extra_modules=('behavioral.research.case_intrinsic_control_grid','bridge.frozen_case_capsule','bridge.evidence_capsule','behavioral.research.connector_gpu','decision.extended_validation'))
    portable=FrozenCaseEvidenceCapsule(isolated/'evidence_inputs',old['evidence_capsule']['manifest_sha256'],task,old['expected_checkpoint_sha256'][task])
    for split in ('test_clean','test_noisy'):np.testing.assert_array_equal(capsule.arrays['causal-kernel'][split],portable.arrays['causal-kernel'][split])
    if make_plan(portable,task)!=plan:raise ValueError('Transported control plan changed')
    name=f'wang-controls-feasible-{k}c-v2';folder=target/name;folder.mkdir();slug=account+'/'+name+'-'+PHASE
    private=dict(ref=account+f'/wang-control-source-{k}c-'+sha(bundle)[:12],file_name='wang_source.bin',version=1,sha256=sha(bundle),is_private=True)
    job=copy.deepcopy(old)
    for key in ('notebook_sha256','bundle_assembly','native_execution','joint_reference','reference_scope','proposal_sha256','search_bounds','parameter_order'):
        job.pop(key,None)
    job.update(job=name,account=account,profile=profile,directory=str(folder.resolve()),kernel_slug=slug,run_id=run_id,round_id=PHASE,
        stage='research_case_intrinsic_controls',operation='case_intrinsic_feasibility_controls',comparison_stage=STAGE,pilot_stage=STAGE,
        family='Full Wang16point w_plus/inhibition technical controls; no image or human fit',native_plan=plan,
        case_intrinsic_controls=True,frozen_case_comparison=False,kernel_comparison=False,controlled_coupling=False,
        recurrent_fitting=True,input_search=False,joint_search=False,varied_intrinsic_dimensions=['w_plus','inhibition_scale'],varied_sensory_dimensions=[],
        sensory_parameters_fitted=False,local_observation_fitting=False,
        new_unique_intrinsic_parameter_points=14,total_current_case_intrinsic_points=17,intrinsic_point_accounting=point_accounting(),
        bundle_path=str(bundle.resolve()),bundle_sha256=sha(bundle),bundle_input=private,
        expected_input_versions={private['ref'].split('/')[1]:dict(owner=account,version=1)},
        native_parent_bundle_path=old['bundle_path'],native_parent_bundle_sha256=old['bundle_sha256'],
        native_parent_jobs_manifest=str(parent_jobs.resolve()),native_parent_jobs_manifest_sha256=sha(parent_jobs),
        native_parent_proof=str(proof_path.resolve()),native_parent_proof_sha256=sha(proof_path),native_parent_ref=old['kernel_slug'],
        wall_seconds=budget,round_account_budget_seconds=18000,phase_budget_authorization=authorization,
        prior_gpu_wall_seconds=used,prior_gpu_attempts=attempts,budget_related_rounds=list(BUDGET_ROUNDS),
        reserved_save_seconds=300,control_forecast_seconds=forecast,comparison_forecast_seconds=forecast,
        stimulus_envelope_ms=1050,native_seed=1729,qualification=qualification,
        requested_machine_shape='NvidiaTeslaT4',gpu_required=True,snn_training=False,human_data_uploaded=False,human_fitting=False,
        full_human_fit_acceptance_met=False,no_automatic_retry=True,no_automatic_next_stage=True,
        scientific_preflight=dict(eligible=True,source_native_independently_verified=True,technical_controls_only=True),
        new_round_reason='Explicit5hour approval; all related earlier costs retained; technical parameter feasibility before image/human screens')
    meta=read(Path(old['directory'])/'kernel-metadata.json');notebook=nbformat.read(Path(old['directory'])/meta['code_file'],as_version=4)
    cells=[c for c in notebook.cells if c.cell_type=='code'];cells[0].source=replace_job(cells[0].source,job)
    for cell in cells:cell.outputs=[];cell.execution_count=None
    notebook.cells[0].source='# Full Wang intrinsic feasibility controls\nSixteen prespecified w_plus/inhibition points;32batches x20full2000-neuron circuits. Original native runtime, dt0.1ms/Euler/float64,1000ms known sensory input. No image trials, human fitting, SNN update or automatic follow-up. Explicit5hour/account authorization retains all earlier costs.'
    path=folder/'wang_controls.ipynb';nbformat.write(notebook,path);job['notebook_sha256']=sha(path)
    meta.update(id=slug,title=slug.split('/')[1],code_file=path.name,is_private=True,enable_gpu=True,machine_shape='NvidiaTeslaT4',dataset_sources=[private['ref']],kernel_sources=[])
    write(folder/'kernel-metadata.json',meta);write(folder/'job-spec.json',job)
    result=dict(parent,run_id=run_id,round_id=PHASE,stage='research_case_intrinsic_controls',jobs=[job],source_manifests={str(k):source})
    write(target/'jobs_manifest.json',result)
    write(work/'preparation.json',dict(status='prepared_not_submitted',task=task,account=account,plan_stage=STAGE,
        native_parent_proof_sha256=sha(proof_path),source_bundle_sha256=sha(bundle),all_parent_source_files_retained=True,
        only_added_source_file=PLAN_MODULE,isolated_imports_passed=True,transported_capsule_arrays_exact=True,transported_plan_exact=True,
        batches=32,native_control_paths=640,image_paths=0,human_fit_evaluated=False,
        phase_budget_authorization=authorization,prior_scoped_seconds=used,wall_cap_seconds=budget,forecast_seconds=forecast))
    return dict(jobs=str((target/'jobs_manifest.json').resolve()),state=str((work/'deployment.json').resolve()))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--task',choices=tuple(ASSIGNMENTS),required=True)
    parser.add_argument('--approval',type=Path,required=True);parser.add_argument('--approval-sha256',required=True)
    a=parser.parse_args();print(json.dumps(prepare(a.task,a.approval,a.approval_sha256)))
