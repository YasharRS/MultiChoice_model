"""Prepare a small paired actual-Wang timescale block; never submit or upload."""
from __future__ import annotations
import argparse,ast,base64,copy,hashlib,inspect,json,math,shutil,subprocess,sys,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import nbformat
from behavioral.pilot.common import read,write,sha
from behavioral.research.staged_intrinsic_plan import make_plan,runtime_overlay,PARAMETERS,NATIVE_SEED
from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule
from tools.build_locked_full_pilot import isolated_check
from tools.build_human_pilot import notebook_code
from tools.build_kernel_wang_jobs import scoped_costs,BUDGET_ROUNDS
from tools.prepare_causal_coupling import offline_execute
from tools.prepare_t4_vision_retry import GPU_IMAGE
from tools.wang_source_overlay import assemble

PHASE='20261031t201300z'
PARENT=PHASE+'-pool-full-20261101t183114z'
MODULE='behavioral/research/staged_intrinsic_plan.py'


def timing_forecast(parent_work,job,entry,batches,used):
    inventory_path=parent_work/'artifact_inventory'/(job['job']+'.json')
    if sha(inventory_path)!=entry['inventory_sha256']:raise ValueError('Verified reference inventory changed')
    inventory=read(inventory_path)
    source=next(f for f in inventory['files'] if f['name']=='human_outputs/result.json')
    if sha(source['local_path'])!=source['sha256']:raise ValueError('Measured reference timing changed')
    times=[float(b['wall_seconds']) for b in read(source['local_path'])['batches']]
    per_batch=math.ceil(1.25*max(times));forecast=600+per_batch*batches+300
    # The account reserve also covers header assembly outside the worker clock.
    budget=min(3600,math.floor(18000-used-60))
    return budget,forecast,dict(path=source['local_path'],sha256=source['sha256'],max_batch_seconds=max(times),
        conservative_batch_seconds=per_batch,setup_reserve_seconds=600,saving_reserve_seconds=300,
        extra_account_wrapper_reserve_seconds=60)


def isolated_plan_check(directory,job):
    code='''import json,pathlib,sys
p=pathlib.Path(sys.argv[1]).resolve();sys.path.insert(0,str(p));j=json.load(sys.stdin)
from behavioral.research.staged_intrinsic_plan import reconstruct_plan
from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule
t=j['tasks'][0];c=FrozenCaseEvidenceCapsule(p/'evidence_inputs',j['evidence_capsule']['manifest_sha256'],t,j['expected_checkpoint_sha256'][t])
assert reconstruct_plan(j,c)==j['native_plan']
for n,m in list(sys.modules.items()):
 if n.split('.')[0] in ('behavioral','bridge','decision') and getattr(m,'__file__',None):assert pathlib.Path(m.__file__).resolve().is_relative_to(p),n
print('ISOLATED_STAGED_PLAN_PASS')
'''
    result=subprocess.run([sys.executable,'-I','-c',code,str(directory)],input=json.dumps(job),text=True,
                          capture_output=True,timeout=60,cwd=directory)
    (directory/'staged_plan_check.log').write_text(result.stdout+result.stderr,encoding='utf-8')
    if result.returncode or 'ISOLATED_STAGED_PLAN_PASS' not in result.stdout:raise RuntimeError('Isolated staged plan failed: '+result.stderr)


def assembly_header(job,overlay,input_root='/kaggle/input'):
    """Include every dependency of the literal assembler in notebook globals."""
    header='import base64, hashlib, io, json, zipfile\nfrom pathlib import Path\nJOB='+repr(job)+'\nOVERLAY='+repr(overlay)+'\n'
    header+=inspect.getsource(assemble)+'\n'
    header+="_inputs=[p for p in Path("+repr(str(input_root))+").rglob('wang_source.bin') if hashlib.sha256(p.read_bytes()).hexdigest()==JOB['bundle_assembly']['base_sha256']]\n"
    header+="if len(_inputs)!=1:raise ValueError('Expected one exact authorized private source v1')\n_assembled=assemble(_inputs[0].read_bytes(),JOB['bundle_assembly']['base_sha256'],OVERLAY)\nif hashlib.sha256(_assembled).hexdigest()!=JOB['bundle_sha256']:raise ValueError('Assembled source differs')\nBUNDLE_BASE64=base64.b64encode(_assembled).decode()\n"
    return header


def isolated_assembly_check(header,base_path,directory):
    """Execute the actual header in a fresh interpreter, without repository globals.

    Only the Kaggle input mount path is substituted with a local test fixture.
    The offline Linux dependency installation is deliberately outside this check.
    """
    directory=Path(directory);inputs=directory/'bootstrap_input';inputs.mkdir()
    (inputs/'wang_source.bin').hardlink_to(Path(base_path).resolve())
    marker="Path('/kaggle/input')"
    if header.count(marker)!=1:raise ValueError('Exactly one input mount substitution required')
    tested=header.replace(marker,'Path('+repr(str(inputs.resolve()))+')')
    tested+="\nassert hashlib.sha256(base64.b64decode(BUNDLE_BASE64,validate=True)).hexdigest()==JOB['bundle_sha256']\nprint('ISOLATED_NOTEBOOK_ASSEMBLY_PASS',JOB['bundle_sha256'])\n"
    result=subprocess.run([sys.executable,'-I','-'],input=tested,text=True,capture_output=True,
                          timeout=120,cwd=directory)
    log=directory/'bootstrap_check.log';log.write_text(result.stdout+result.stderr,encoding='utf-8')
    report=dict(status='passed' if result.returncode==0 and 'ISOLATED_NOTEBOOK_ASSEMBLY_PASS' in result.stdout else 'failed',
        notebook_header_sha256=hashlib.sha256(header.encode()).hexdigest(),
        tested_header_sha256=hashlib.sha256(tested.encode()).hexdigest(),
        substitution='Kaggle input mount only; no inherited Python globals or repository imports',
        base_sha256=sha(base_path),log_path=str(log.resolve()),log_sha256=sha(log))
    write(directory/'bootstrap_check.json',report)
    if report['status']!='passed':raise RuntimeError('Isolated notebook assembly failed: '+result.stderr[-1500:])
    return report


def parent_overlay(job):
    path=Path(job['directory'])/'locked_full_pilot.ipynb'
    if sha(path)!=job['notebook_sha256']:raise ValueError('Parent notebook changed')
    matches=[]
    for cell in nbformat.read(path,as_version=4).cells:
        if cell.cell_type!='code':continue
        for node in ast.walk(ast.parse(cell.source)):
            if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='OVERLAY' for t in node.targets):
                matches.append(ast.literal_eval(node.value))
    if len(matches)!=1:raise ValueError('Exactly one explicit parent source overlay required')
    overlay=matches[0]
    if hashlib.sha256(json.dumps(overlay,sort_keys=True).encode()).hexdigest()!=job['bundle_assembly']['overlay_sha256']:
        raise ValueError('Parent source overlay changed')
    return overlay


def extended_overlay(job):
    overlay=copy.deepcopy(parent_overlay(job))
    with zipfile.ZipFile(job['bundle_path']) as z:
        original=json.loads(z.read('source_manifest.json'))
        if hashlib.sha256(Path(job['bundle_path']).read_bytes()).hexdigest()!=job['bundle_sha256']:
            raise ValueError('Verified parent bundle changed')
        a,b=runtime_overlay(z.read('behavioral/research/intrinsic_gpu.py').decode(),z.read('behavioral/research/connector_gpu.py').decode())
        replacements={'behavioral/research/intrinsic_gpu.py':a.encode(),
                      'behavioral/research/connector_gpu.py':b.encode(),MODULE:(ROOT/MODULE).read_bytes()}
    for name,raw in replacements.items():
        overlay['replacements_base64'][name]=base64.b64encode(raw).decode()
        overlay['source_manifest']['files'][name]=hashlib.sha256(raw).hexdigest()
    m=overlay['source_manifest']
    m.update(overlay_scope='Actual w_plus/NMDA coefficient block; frozen evidence and neuronal equation forms; exact existing gated/dwell readout',
        staged_parent_bundle_sha256=job['bundle_sha256'],varied_runtime_intrinsic_parameters=list(PARAMETERS),
        source_overlay_changes_wang_equations=False,source_overlay_changes_evidence=False,
        human_outcomes_included=False,contains_human_data=False)
    for name,value in original['files'].items():
        if name.startswith(('decision/','validation_evidence/','evidence_inputs/')) and m['files'][name]!=value:
            raise ValueError('Neuronal graph, golden fixture or sensory bytes changed')
    return overlay


def resource_assignment(path,design_path):
    """Bind an operational transfer to existing reader access and retained costs."""
    if path is None:return None
    path=Path(path).resolve();value=read(path)
    if (value.get('schema')!='staged_intrinsic_resource_assignment_v1'
            or value.get('status')!='prepared_not_submitted' or value.get('automatic_retry') is not False
            or value.get('model_or_data_changes') is not False
            or value.get('design_sha256')!=sha(design_path)):
        raise ValueError('Reviewed resource assignment without scientific changes required')
    readers=value['reader_access'];costs=value['retained_costs']
    if sha(readers['path'])!=readers['sha256'] or sha(costs['path'])!=costs['sha256']:
        raise ValueError('Reader access or retained cost proof changed')
    access=read(readers['path'])['checks'];charges=read(costs['path'])['accounts']
    roles=value['roles']
    allowed={'yasharrs':'yasharrs','yasharrshahir':'personal','yshahir':'yshahir',
             'aahm18766':'aahm18766','ibrainbytes':'ibrainbytes','barekati77':'barekati77'}
    if set(roles)!={'3class','4class'} or len({r['account'] for r in roles.values()})!=2:
        raise ValueError('Two separate authorized compute accounts required')
    for task,role in roles.items():
        account=role['account']
        if allowed.get(account)!=role.get('profile') or account not in charges:
            raise ValueError('Account/profile or carried cost evidence differs')
        check=[c for c in access if c.get('task')==task and c.get('account')==account and c.get('profile')==role['profile']]
        if len(check)!=1 or not check[0].get('reader_access') or check[0].get('version')!=1 or check[0].get('is_private') is not True:
            raise ValueError('Exact private reader access not verified')
        if not check[0]['private_input'].startswith('yshahir/wang-source-'+task[0]+'c-'):
            raise ValueError('Private source belongs to another task')
    return value


def time_authorization(path,design_path):
    if path is None:return None
    value=read(path)
    if (value.get('schema')!='user_execution_time_authorization_v1'
            or value.get('status')!='explicitly_authorized' or value.get('design_sha256')!=sha(design_path)
            or value.get('software_gpu_account_cap_seconds') is not None
            or value.get('software_notebook_cap_seconds') is not None
            or value.get('platform_notebook_limit_seconds')!=43200
            or value.get('one_time_corrected_resubmission_authorized') is not True
            or value.get('all_prior_costs_retained') is not True):
        raise ValueError('Explicit user authorization removing software time caps required')
    return value


def build(stamp,design_path,resource_plan=None,time_authorization_path=None):
    if not stamp.isalnum() or stamp.lower()!=stamp:raise ValueError('Safe new run timestamp required')
    design_path=Path(design_path).resolve();design=read(design_path)
    if design.get('schema')!='staged_native_timescale_design_v1' or design.get('status')!='registered_before_native_execution':
        raise ValueError('Registered native experiment design required')
    if design.get('plan_module_sha256')!=sha(ROOT/MODULE) or design.get('parameter_order')!=list(PARAMETERS):
        raise ValueError('Registered point-generation implementation changed')
    resources=resource_assignment(resource_plan,design_path)
    time_permission=time_authorization(time_authorization_path,design_path)
    protocol_path=Path(design['protocol']['path']);protocol=read(protocol_path)
    if sha(protocol_path)!=design['protocol']['sha256']:raise ValueError('Human CV protocol changed')
    approval_path=ROOT.parent/'work/iterative_human_fit'/PHASE/'account_budget_approval_v2.json'
    approval=read(approval_path)
    if sha(approval_path)!=design['budget_approval_sha256'] or not approval['user_approved'] or approval['account_cap_seconds']!=18000:
        raise ValueError('Carried five-hour budget approval required')
    parent_manifest=ROOT/'dist/kaggle_parallel_vision'/PARENT/'jobs_manifest.json'
    parent=read(parent_manifest);parent_work=ROOT.parent/'work/kaggle_parallel_vision'/PARENT
    proof_path=parent_work/'verified_01/comparison.json';proof=read(proof_path)
    if proof['status']!='verified' or proof['jobs_manifest_sha256']!=sha(parent_manifest) or proof['deployment_sha256']!=sha(parent_work/'deployment.json'):
        raise ValueError('Immutable independently verified full parent required')
    run=PHASE+'-native-timescale-'+stamp;target=ROOT/'dist/kaggle_parallel_vision'/run;work=ROOT.parent/'work/kaggle_parallel_vision'/run
    if target.exists() or work.exists():raise FileExistsError('Preserve all preparation attempts')
    roles=[]
    for task in ('3class','4class'):
        old=next(j for j in parent['jobs'] if j['tasks']==[task]);entry=next(j for j in proof['jobs'] if j['task']==task)
        if entry['status']!='verified' or not entry['readout_eligible']:raise ValueError('Exact task reference failed technical review')
        if old['cohort_sha256']!=protocol['dataset']['cohort_sha256']:raise ValueError('Human cohort changed')
        origin=Path(old['evidence_origin_manifest'])
        if sha(origin)!=old['evidence_origin_manifest_sha256']:raise ValueError('Frozen capsule changed')
        cap=FrozenCaseEvidenceCapsule(origin.parent,sha(origin),task,old['expected_checkpoint_sha256'][task])
        baseline=old['native_plan']['candidates'][0];folds=protocol['tasks'][task]['fold_maps']['source']
        plan=make_plan(cap,task,baseline,folds)
        assignment=resources['roles'][task] if resources else dict(account=old['account'],profile=old['profile'])
        used,attempts=scoped_costs(assignment['account'])
        if resources and abs(read(resources['retained_costs']['path'])['accounts'][assignment['account']]['used_seconds']-used)>1e-8:
            raise ValueError('Carried account costs changed since resource preparation')
        budget,forecast,timing=timing_forecast(parent_work,old,entry,len(plan['batches']),used)
        if time_permission:budget=time_permission['platform_notebook_limit_seconds']-60
        if forecast>budget:raise ValueError('Carried account budget cannot cover native points and saving')
        roles.append((task,old,entry,baseline,folds,plan,used,attempts,budget,forecast,timing,assignment))
    required=sum(Path(r[1]['bundle_path']).stat().st_size for r in roles)+600*1024**2
    free=shutil.disk_usage(ROOT.anchor).free
    if free<required:raise OSError('Insufficient space for sources, full raw outputs and saving reserve')
    target.mkdir(parents=True);work.mkdir(parents=True);jobs=[];manifests={};checks=[]
    for task,old,entry,baseline,folds,plan,used,attempts,budget,forecast,timing,assignment in roles:
        k=int(task[0]);overlay=extended_overlay(old);base=Path(old['pilot_base_bundle_path'])
        if sha(base)!=old['bundle_assembly']['base_sha256']:raise ValueError('Exact private input base changed')
        raw=assemble(base.read_bytes(),old['bundle_assembly']['base_sha256'],overlay)
        bundle=target/f'source_K{k}.zip';bundle.write_bytes(raw)
        scratch=ROOT.parent/'work'/('stg'+str(k)+'_'+stamp)
        source=isolated_check(raw,scratch);manifests[str(k)]=source
        cap=FrozenCaseEvidenceCapsule(scratch/'evidence_inputs',old['evidence_capsule']['manifest_sha256'],task,old['expected_checkpoint_sha256'][task])
        if make_plan(cap,task,baseline,folds)!=plan:raise ValueError('Transported source/image/slot plan differs')
        job=copy.deepcopy(old);job.pop('notebook_sha256',None);job.pop('controlled_coupling_design',None)
        name=f'wang-time-{k}c';folder=target/name;folder.mkdir();dataset=old['bundle_input'];owner,slug=dataset['ref'].split('/')
        job.update(job=name,run_id=run,round_id=PHASE,stage='research_staged_intrinsic',operation='staged_native_timescale',
            account=assignment['account'],profile=assignment['profile'],
            directory=str(folder),kernel_slug=assignment['account']+'/'+name+'-'+stamp,native_plan=plan,native_seed=NATIVE_SEED,
            family='Actual Wang w_plus / NMDA timescale block; frozen SNN/input/readout; balanced original source folds',
            full_pilot=False,staged_intrinsic=True,recurrent_fitting=True,snn_training=False,human_data_uploaded=False,
            comparison_stage='staged_intrinsic',pilot_stage='staged_intrinsic',human_fitting=False,local_observation_fitting=False,
            input_search=False,joint_search=False,controlled_coupling=False,kernel_comparison=False,
            frozen_case_comparison=False,controlled_intrinsic=False,native_execution='single_gpu_staged_intrinsic_v1',
            varied_intrinsic_dimensions=list(PARAMETERS),varied_sensory_dimensions=[],
            staged_baseline_setting=baseline,source_fold_map=folds,decision_readout=old['decision_readout'],
            bundle_path=str(bundle),bundle_sha256=hashlib.sha256(raw).hexdigest(),
            prior_gpu_wall_seconds=used,prior_gpu_attempts=attempts,wall_seconds=budget,
            round_account_budget_seconds=None if time_permission else 18000,
            budget_related_rounds=list(BUDGET_ROUNDS),budget_approval_sha256=sha(approval_path),
            design={'path':str(design_path),'sha256':sha(design_path)},parent_full_reference={'path':str(proof_path),'sha256':sha(proof_path)},
            measured_reference_timing=timing,comparison_forecast_seconds=forecast,
            protocol_sha256=sha(protocol_path),new_unique_intrinsic_parameter_points=4,
            expected_input_versions={slug:{'owner':owner,'version':1}},
            bundle_assembly=dict(kind='deterministic_stored_zip_overlay_v1',base_sha256=sha(base),
                final_sha256=hashlib.sha256(raw).hexdigest(),overlay_sha256=hashlib.sha256(json.dumps(overlay,sort_keys=True).encode()).hexdigest(),assembler_sha256=sha(ROOT/'tools/wang_source_overlay.py')),
            no_automatic_retry=True,no_automatic_next_stage=True)
        if resources:job['resource_assignment']=dict(path=str(Path(resource_plan).resolve()),sha256=sha(resource_plan))
        if time_permission:
            require_bundle=time_permission['approved_model_bundle_sha256'][task]
            if require_bundle!=job['bundle_sha256']:raise ValueError('User-approved scientific source changed')
            job.update(execution_time_authorization=dict(path=str(Path(time_authorization_path).resolve()),sha256=sha(time_authorization_path)),
                software_gpu_account_cap_seconds=None,software_notebook_cap_seconds=None,
                time_limit_origin='kaggle_platform',platform_notebook_limit_seconds=43200)
        isolated_plan_check(scratch,job)
        header=assembly_header(job,overlay)
        bootstrap_check=isolated_assembly_check(header,base,scratch)
        boot,execute=notebook_code()
        execute=execute.replace('from behavioral.pilot.gpu import run_stage','from behavioral.research.intrinsic_gpu import run_stage').replace('"validation_evidence/timed"','"validation_evidence/tunable"');execute=offline_execute(execute)
        nb=nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell('# Full Wang temporal-integration sensitivity\nFive registered recurrence/NMDA settings; frozen trained Conv3 and connector, fixed input/readout.20independent2000-neuron circuits;0.1ms Euler float64. Balanced10sources/class across original5folds; all5noise levels. No raw human observations or SNN retraining; R1screen is not finalR10.'),nbformat.v4.new_code_cell(header+boot),nbformat.v4.new_code_cell(execute)],metadata={'kernelspec':dict(display_name='Python 3',language='python',name='python3')})
        for cell in nb.cells:
            if cell.cell_type=='code':ast.parse(cell.source)
        path=folder/'staged_intrinsic.ipynb';nbformat.write(nb,path);job['notebook_sha256']=sha(path)
        write(folder/'job-spec.json',job)
        write(folder/'kernel-metadata.json',dict(id=job['kernel_slug'],title=job['kernel_slug'].split('/')[1],code_file=path.name,
            language='python',kernel_type='notebook',is_private=True,enable_gpu=True,enable_tpu=False,enable_internet=True,
            dataset_sources=[dataset['ref']],kernel_sources=[],competition_sources=[],machine_shape='NvidiaTeslaT4',docker_image=GPU_IMAGE,docker_image_pinning_type='original'))
        jobs.append(job);checks.append(dict(task=task,account=assignment['account'],forecast_seconds=forecast,wall_cap_seconds=budget,
            prior_charged_seconds=used,batches=len(plan['batches']),native_data_paths=plan['coverage']['native_data_paths'],
            source_fold_class_counts=2,isolated_imports=True,notebook_bootstrap=bootstrap_check,
            neuronal_equations_unchanged=True,evidence_unchanged=True))
    path=target/'jobs_manifest.json';write(path,dict(schema='parallel_vision_jobs_v1',run_id=run,round_id=PHASE,stage='research_staged_intrinsic',jobs=jobs,source_manifests=manifests))
    report=dict(status='prepared_not_submitted',jobs=str(path),state=str(work/'deployment.json'),checks=checks,
        disk_free_before_bytes=free,required_disk_bytes=required,new_source_uploads=0,new_human_fits=0,no_automatic_retry=True,goal_complete=False)
    write(work/'preparation.json',report);return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stamp',required=True);p.add_argument('--design',type=Path,required=True)
    p.add_argument('--resource-plan',type=Path)
    p.add_argument('--time-authorization',type=Path)
    a=p.parse_args();print(json.dumps(build(a.stamp,a.design,a.resource_plan,a.time_authorization)))
