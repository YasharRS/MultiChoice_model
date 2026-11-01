"""Prospective LOCAL preparation of control-qualified intrinsic/image screens.

This tool never uploads, grants access, submits, cancels or trains a model.
Every parent neuronal/runtime/capsule byte is preserved; only one standalone
plan module is added. All earlier phase costs remain charged. No preparation
may proceed from active/unbacked controls, or from an unqualified account.
"""
from __future__ import annotations
import argparse,copy,hashlib,io,json,math,sys,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha,fingerprint
from behavioral.research.case_control_feasible_image_plan import STAGE,make_plan,select_coordinates

PHASE='20261031t201300z'
ACCOUNTS=('yasharrs','yasharrshahir','yshahir','aahm18766','ibrainbytes')
BUDGET_ROUNDS=('20261031t185643z','20261031t195413z','20261031t195654z','20261031t201300z')
PLAN_MODULE='behavioral/research/case_control_feasible_image_plan.py'


def approved_budget(path,expected_sha256,account,used,forecast):
    path=Path(path).resolve()
    if sha(path)!=expected_sha256:raise ValueError('Actual user budget authorization changed')
    record=read(path)
    if (record.get('schema')!='research_phase_budget_authorization_v1' or record.get('phase')!=PHASE
            or record.get('user_approved') is not True or set(record.get('accounts',[]))!=set(ACCOUNTS)
            or account not in ACCOUNTS or record.get('account_cap_seconds')!=18000
            or record.get('per_notebook_cap_seconds')!=3600 or record.get('reserved_save_seconds')!=300
            or record.get('related_budget_rounds')!=list(BUDGET_ROUNDS)
            or record.get('earlier_attempts_remain_charged') is not True
            or record.get('existing_submitted_jobs_unchanged') is not True or not record.get('approval_source')):
        raise ValueError('Explicit retained five-hour/account authorization required')
    if (isinstance(used,bool) or not isinstance(used,(int,float)) or not math.isfinite(used) or used<0
            or isinstance(forecast,bool) or not isinstance(forecast,(int,float)) or not math.isfinite(forecast) or forecast<=300):
        raise ValueError('Actual cumulative costs and complete conservative forecast required')
    budget=min(3600,math.floor(18000-used))
    if forecast>budget:raise ValueError('Complete image search and saves exceed retained account/notebook budget')
    return budget,dict(path=str(path),sha256=expected_sha256,record=record)


def source_bundle(parent,expected_sha256,plan_code):
    if hashlib.sha256(parent).hexdigest()!=expected_sha256:raise ValueError('Native parent bundle changed')
    with zipfile.ZipFile(io.BytesIO(parent)) as archive:
        source=json.loads(archive.read('source_manifest.json'))
        if (len(archive.namelist())!=len(set(archive.namelist()))
                or set(archive.namelist())!=set(source['files'])|{'source_manifest.json'}):
            raise ValueError('Uninventoried parent source bytes')
        if any(Path(n).is_absolute() or '..' in Path(n).parts for n in source['files']):raise ValueError('Unsafe source path')
        files={name:archive.read(name) for name in source['files']}
    if any(hashlib.sha256(files[n]).hexdigest()!=digest for n,digest in source['files'].items()):raise ValueError('Parent payload hash changed')
    if PLAN_MODULE in files:raise ValueError('Never overwrite an earlier image plan')
    files[PLAN_MODULE]=plan_code
    updated=dict(source,files={n:hashlib.sha256(b).hexdigest() for n,b in sorted(files.items())},
        image_retained_files_sha256=copy.deepcopy(source['files']),image_parent_bundle_sha256=expected_sha256,
        image_extension='control_feasible_joint_gain_intrinsic_plan_only_v1',image_neuronal_runtime_changed=False,
        contains_human_data=False,human_outcomes_included=False)
    stream=io.BytesIO()
    with zipfile.ZipFile(stream,'w',zipfile.ZIP_DEFLATED) as archive:
        for name,data in sorted(dict(files,**{'source_manifest.json':json.dumps(updated,sort_keys=True).encode()}).items()):
            item=zipfile.ZipInfo(name,(1980,1,1,0,0,0));item.compress_type=zipfile.ZIP_DEFLATED;archive.writestr(item,data)
    return stream.getvalue(),updated


def verified_source(jobs,state,proof,task,*,case=None,controls=False):
    """Read only an exact terminal, completely preserved independent proof."""
    from tools.collect_kaggle_wang_results import Inventory
    jobs,state,proof=(Path(p).resolve() for p in (jobs,state,proof))
    manifest,deploy,review=read(jobs),read(state),read(proof)
    expected_schema='case_intrinsic_controls_verified_bank_v1' if controls else 'matched_frozen_SNN_wang_verified_bank_v1'
    if (review.get('schema')!=expected_schema or review.get('status')!='verified'
            or review['jobs_manifest_sha256']!=sha(jobs) or review['deployment_sha256']!=sha(state)
            or review['run_id']!=manifest['run_id'] or manifest['run_id']!=deploy['run_id']):
        raise ValueError('Complete matching independently verified native source required')
    candidates=[j for j in manifest['jobs'] if j['tasks']==[task] and (case is None or j.get('snn_case')==case)]
    if len(candidates)!=1:raise ValueError('Exactly one matching task/frozen-case source required')
    job=candidates[0];saved=deploy['jobs'][job['job']]
    entries=[r for r in review['jobs'] if r['ref']==job['kernel_slug']]
    if len(entries)!=1:raise ValueError('Exactly one independently verified native endpoint required')
    entry=entries[0]
    if (saved.get('status')!='COMPLETE' or saved.get('version_number')!=1 or saved.get('ref')!=job['kernel_slug']
            or entry.get('status')!='verified' or entry.get('version')!=1 or entry.get('errors')!=[]
            or entry['verified_batches']!=len(job['native_plan']['batches'])
            or entry['source_bundle_sha256']!=job['bundle_sha256'] or sha(job['bundle_path'])!=job['bundle_sha256']
            or sha(entry['endpoint_path'])!=entry['endpoint_sha256']):
        raise ValueError('Exact-version native completion, source bytes and endpoints required')
    inv=Inventory(state.parent/'artifact_inventory'/(job['job']+'.json'),job,saved,state.parent)
    if not inv.value['backup_complete'] or sha(inv.path)!=entry['inventory_sha256']:
        raise ValueError('Every available source artifact must be preserved before new preparation')
    if controls:
        from tools.collect_case_intrinsic_controls import controls_scope
        controls_scope(job)
    elif (job.get('frozen_case_comparison') is not True or job.get('snn_case') not in ('original','trained')
            or entry.get('snn_case')!=case or entry.get('snn_case_identity')!=job['snn_case_identity']):
        raise ValueError('Exact original/trained case parent required')
    binding=dict(proof=str(proof),proof_sha256=sha(proof),job_manifest=str(jobs),job_manifest_sha256=sha(jobs),
        state=str(state),state_sha256=sha(state),inventory=str(inv.path),inventory_sha256=sha(inv.path),
        endpoint_path=entry['endpoint_path'],endpoint_sha256=entry['endpoint_sha256'],ref=job['kernel_slug'],version=1,task=task)
    return job,saved,entry,inv,binding


def timing_forecast(inv,parent_job,batches):
    """Retain measured setup cost; never lower estimates just to fit a cap."""
    remote=inv.json('remote_job_manifest.json');result=inv.json('human_outputs/result.json')
    rows=result['batches'];times=[b['wall_seconds'] for b in rows]
    wall=remote.get('notebook_wall_seconds')
    if (result.get('status')!='complete' or len(rows)!=len(parent_job['native_plan']['batches'])
            or not times or isinstance(wall,bool) or not isinstance(wall,(int,float)) or not math.isfinite(wall)
            or wall<=0 or any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or v<=0 for v in times)
            or wall+1e-6<sum(times) or type(batches) is not int or batches<1):
        raise ValueError('Complete measured setup/native batch timings required')
    setup=max(500.,wall-sum(times));per_batch=max(40.,max(times)*1.2)
    seconds=math.ceil(setup+per_batch*batches+300)
    return seconds,dict(parent_ref=parent_job['kernel_slug'],prior_notebook_wall_seconds=wall,
        prior_sum_batch_seconds=sum(times),prior_max_batch_seconds=max(times),retained_setup_seconds=setup,
        forecast_batch_seconds=per_batch,forecast_batches=batches,reserved_save_seconds=300,
        complete_forecast_seconds=seconds,
        remote_job_manifest_sha256=sha(inv.get('remote_job_manifest.json')),
        native_result_sha256=sha(inv.get('human_outputs/result.json')),
        formula='ceil(max(500, prior notebook wall minus batch sum) + max(40,1.2*prior max batch)*batches +300save)')


def prepare(*,task,case,account,profile,part,control_jobs,control_state,control_proof,
            parent_jobs,parent_state,parent_proof,qualification_proof,approval,approval_sha256):
    """Create one new PRIVATE local notebook/bundle; never invoke this implicitly."""
    if (task not in ('3class','4class') or case not in ('original','trained') or account not in ACCOUNTS
            or profile!=('personal' if account=='yasharrshahir' else account)
            or not part or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789-' for c in part)):
        raise ValueError('Explicit task, frozen case, isolated account/profile and unique safe part required')
    control,_,summary,_,binding=verified_source(control_jobs,control_state,control_proof,task,controls=True)
    parent,saved,_,inv,lineage=verified_source(parent_jobs,parent_state,parent_proof,task,case=case)
    from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule
    origin=Path(parent['evidence_origin_manifest'])
    if sha(origin)!=parent['evidence_origin_manifest_sha256']:raise ValueError('Parent frozen capsule changed')
    capsule=FrozenCaseEvidenceCapsule(origin.parent,sha(origin),task,parent['expected_checkpoint_sha256'][task])
    if capsule.manifest['case']!=case or capsule.manifest['identity']!=parent['snn_case_identity']:
        raise ValueError('The parent case must retain its own exact sensory capsule')
    registered=control['native_plan']['candidates'];selection=select_coordinates(summary,task,registered)
    plan=make_plan(capsule,task,summary,registered)
    from tools.build_kernel_wang_sampling import qualified_account
    qualification=qualified_account(account,PHASE,qualification_proof)
    if (qualification.get('qualification_phase')!=PHASE or qualification.get('current_phase')!=PHASE
            or qualification.get('requires_fresh_worker_CUDA_gate') is not True):
        raise ValueError('Current-phase verified CUDA qualification and a fresh worker gate required')
    from tools.build_kernel_wang_jobs import scoped_costs,BUDGET_ROUNDS as retained_rounds
    if tuple(retained_rounds)!=BUDGET_ROUNDS:raise ValueError('Related historical budget rounds changed')
    used,attempts=scoped_costs(account) # Active/unknown/unpreserved attempts fail closed.
    forecast,timing=timing_forecast(inv,parent,len(plan['batches']))
    budget,authorization=approved_budget(approval,approval_sha256,account,used,forecast)
    raw,source=source_bundle(Path(parent['bundle_path']).read_bytes(),parent['bundle_sha256'],(ROOT/PLAN_MODULE).read_bytes())
    if len(source['image_retained_files_sha256'])!=91:raise ValueError('The independently verified91-file case parent must be retained exactly')
    run_id=PHASE+'-'+part;target=ROOT/'dist/kaggle_parallel_vision'/run_id;work=ROOT.parent/'work/kaggle_parallel_vision'/run_id
    isolation=ROOT.parent/'work'/('cfi'+task[0]+'_'+hashlib.sha256(run_id.encode()).hexdigest()[:8])
    if any(p.exists() for p in (target,work,isolation)):raise FileExistsError('Never overwrite an existing preparation, output or isolation directory')
    # All safety/provenance/budget gates precede any persistent preparation.
    from tools.build_human_pilot import isolated_import_check
    isolated_import_check(raw,isolation,extra_modules=(PLAN_MODULE[:-3].replace('/','.'),'bridge.frozen_case_capsule',
        'bridge.evidence_capsule','behavioral.research.connector_gpu','decision.extended_validation'))
    portable=FrozenCaseEvidenceCapsule(isolation/'evidence_inputs',parent['evidence_capsule']['manifest_sha256'],task,parent['expected_checkpoint_sha256'][task])
    if make_plan(portable,task,summary,registered)!=plan:raise ValueError('Transport changed exact control selection/source-slot plan')
    target.mkdir(parents=True);work.mkdir(parents=True)
    bundle=target/('source_K'+task[0]+'.zip');bundle.write_bytes(raw)
    name=f'wang-intrinsic-images-{task[0]}c-{case}';folder=target/name;folder.mkdir();slug=account+'/'+name+'-'+part
    private=dict(ref=account+f'/wang-image-source-{task[0]}c-'+sha(bundle)[:12],file_name='wang_source.bin',version=1,sha256=sha(bundle),is_private=True)
    control_binding=dict(binding,selected_coordinates=selection['selected_coordinates'],
        qualifying_policies={r['control_candidate_id']:r['qualifying_thresholds_hz'] for r in selection['selected_coordinates']},
        selection=selection)
    job=copy.deepcopy(parent)
    for key in ('notebook_sha256','bundle_assembly','native_execution','joint_reference','reference_scope','proposal_sha256','search_bounds','parameter_order'):
        job.pop(key,None)
    job.update(job=name,account=account,profile=profile,run_id=run_id,round_id=PHASE,directory=str(folder.resolve()),kernel_slug=slug,
        stage='research_control_feasible_case_images',operation=STAGE,comparison_stage=STAGE,pilot_stage=STAGE,
        native_plan=plan,family='Full Wang control-qualified joint intrinsic/gain image screen; frozen '+case+' SNN',
        case_control_feasible_image_search=True,case_control_selection=control_binding,
        frozen_case_comparison=False,kernel_comparison=False,case_intrinsic_controls=False,controlled_coupling=False,
        recurrent_fitting=True,input_search=True,joint_search=True,varied_intrinsic_dimensions=['w_plus','inhibition_scale'],
        varied_sensory_dimensions=['gain'],sensory_parameters_fitted=True,local_observation_fitting=False,
        new_unique_intrinsic_parameter_points=0,total_global_intrinsic_coordinate_points=17,
        newly_executed_case_coordinates=0 if case=='original' else len(selection['selected_coordinates']),
        total_current_case_intrinsic_points=17 if case=='original' else 3+len(selection['selected_coordinates']),
        native_parent_bundle_path=parent['bundle_path'],native_parent_bundle_sha256=parent['bundle_sha256'],
        native_parent_jobs_manifest=lineage['job_manifest'],native_parent_jobs_manifest_sha256=lineage['job_manifest_sha256'],
        native_parent_proof=lineage['proof'],native_parent_proof_sha256=lineage['proof_sha256'],native_parent_ref=parent['kernel_slug'],
        bundle_path=str(bundle.resolve()),bundle_sha256=sha(bundle),bundle_input=private,
        expected_input_versions={private['ref'].split('/')[1]:dict(owner=account,version=1)},
        wall_seconds=budget,round_account_budget_seconds=18000,phase_budget_authorization=authorization,
        prior_gpu_wall_seconds=used,prior_gpu_attempts=attempts,budget_related_rounds=list(BUDGET_ROUNDS),reserved_save_seconds=300,
        budget_revalidation_required_at_submission=True,
        comparison_forecast_seconds=forecast,forecast_timing_evidence=timing,
        requested_machine_shape='NvidiaTeslaT4',gpu_required=True,stimulus_envelope_ms=1050,native_seed=1729,qualification=qualification,
        snn_training=False,human_data_uploaded=False,human_fitting=False,full_human_fit_acceptance_met=False,
        no_automatic_retry=True,no_automatic_next_stage=True,
        scientific_preflight=dict(eligible=True,verified_control_geometry_selection=True,parent_native_independently_verified=True),
        new_round_reason='Control-feasible intrinsic coordinates crossed with registered gains; all earlier five-hour/account phase costs retained')
    import nbformat
    from tools.prepare_targeted_wang_stage import replace_job
    meta=read(Path(parent['directory'])/'kernel-metadata.json');notebook=nbformat.read(Path(parent['directory'])/meta['code_file'],as_version=4)
    code=[c for c in notebook.cells if c.cell_type=='code'];code[0].source=replace_job(code[0].source,job)
    for cell in code:cell.outputs=[];cell.execution_count=None
    notebook.cells[0].source='# Full Wang control-feasible joint intrinsic/gain screen\nFrozen SNN and exact native solver. Two control-feasible grid coordinates × gains8/16; no raw human data, global human/TEST selection, automatic retry or follow-up. Source-slot streams remain paired.'
    path=folder/'wang_intrinsic_images.ipynb';nbformat.write(notebook,path);job['notebook_sha256']=sha(path)
    meta.update(id=slug,title=slug.split('/')[1],code_file=path.name,is_private=True,enable_gpu=True,machine_shape='NvidiaTeslaT4',dataset_sources=[private['ref']],kernel_sources=[])
    write(folder/'kernel-metadata.json',meta);write(folder/'job-spec.json',job)
    manifest=read(parent_jobs);manifest.update(run_id=run_id,round_id=PHASE,stage='research_control_feasible_case_images',jobs=[job],source_manifests={task[0]:source})
    write(target/'jobs_manifest.json',manifest)
    write(work/'preparation.json',dict(status='prepared_not_submitted',task=task,case=case,account=account,stage=STAGE,
        source_bundle_sha256=sha(bundle),all91_parent_files_preserved=True,only_added_source_file=PLAN_MODULE,
        parent_lineage=lineage,case_control_selection=control_binding,isolated_imports_passed=True,transported_plan_exact=True,
        wall_cap_seconds=budget,prior_scoped_seconds=used,complete_forecast_seconds=forecast,forecast_timing_evidence=timing,
        phase_budget_authorization=authorization,neural_runs_started=0,human_fit_started=False))
    return dict(jobs=str((target/'jobs_manifest.json').resolve()),state=str((work/'deployment.json').resolve()))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('task','case','account','profile','part','approval-sha256'):parser.add_argument('--'+name,required=True)
    for name in ('control-jobs','control-state','control-proof','parent-jobs','parent-state','parent-proof','qualification-proof','approval'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=vars(parser.parse_args());print(json.dumps(prepare(**{k.replace('-','_'):v for k,v in args.items()})))
