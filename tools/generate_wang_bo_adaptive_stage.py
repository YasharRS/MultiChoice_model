"""Derive explicit adaptive stage routing from the fully verified initial stage.

Never edit submitted sources. Save generated sources in Git, preserving all
native raw-spike/CPU-CUDA/parallel gates; only scope/ownership/coverage changes.
"""
from pathlib import Path
import ast,json
ROOT=Path(__file__).resolve().parents[1]

def replace(text,old,new):
    if old not in text:raise ValueError('Expected parent source fragment missing: '+old[:80])
    return text.replace(old,new)

def function(text,name,body):
    n=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name==name)
    lines=text.splitlines(keepends=True);return ''.join(lines[:n.lineno-1])+body.rstrip()+'\n'+''.join(lines[n.end_lineno:])

def common(text):
    for old,new in (
        ('tools.wang_bo_inventory_v2','tools.wang_bo_adaptive_inventory'),('tools.wang_bo_source_v2','tools.wang_bo_adaptive_source'),
        ('behavioral.research.wang_bo_validation_v2','behavioral.research.wang_bo_adaptive_validation'),
        ('behavioral.research.wang_bo_plan','behavioral.research.wang_bo_adaptive_plan'),
        ('behavioral.research.wang_bo_gpu_v2','behavioral.research.wang_bo_adaptive_gpu'),
        ('tools/wang_bo_inventory_v2.py','tools/wang_bo_adaptive_inventory.py'),('tools/wang_bo_source_v2.py','tools/wang_bo_adaptive_source.py'),
        ('behavioral/research/wang_bo_validation_v2.py','behavioral/research/wang_bo_adaptive_validation.py'),
        ('behavioral/research/wang_bo_plan.py','behavioral/research/wang_bo_adaptive_plan.py'),
        ('behavioral/research/wang_bo_gpu_v2.py','behavioral/research/wang_bo_adaptive_gpu.py'),
        ('tools/collect_wang_bo_initial_v2.py','tools/collect_wang_bo_adaptive.py'),
        ('tools/monitor_wang_bo_initial_v2.py','tools/monitor_wang_bo_adaptive.py'),
        ('tools/run_wang_bo_initial_stage_v2.py','tools/run_wang_bo_adaptive_stage.py'),
        ('current_Wang_BO_initial_v29','current_Wang_BO_adaptive_v29'),
        ('two_gpu_native_Wang_BO_v29','two_gpu_native_Wang_factored_GP_v29')):
        text=text.replace(old,new)
    return text

def generate():
    files={}
    builder=common((ROOT/'tools/build_wang_bo_jobs_v2.py').read_text())
    builder=replace(builder,'from tools.build_native_precision_jobs import owned_base_spec,quote_required_seconds','from tools.wang_bo_adaptive_util import owned_base_spec,quote_required_seconds')
    builder=replace(builder,"derive_gpu((ROOT/'behavioral/research/human_bridge_gpu.py').read_bytes())","derive_gpu((ROOT/'behavioral/research/wang_bo_gpu_v2.py').read_bytes())")
    builder=replace(builder,'initial_inputs_01/preparation.json','adaptive_inputs_01/preparation.json')
    builder=replace(builder,'WANG_BO_INITIAL_DESIGN_20261103_v29.json','WANG_BO_FACTORED_NATIVE_DESIGN_20261103_v29.json')
    builder=replace(builder,"repair_path=ROOT/'research/WANG_BO_TECHNICAL_REPAIR_20261103.json';repair=read(repair_path);cost_binding=repair['prior_GPU_costs'];ledger=read(cost_binding['path'])","cost_binding=reg['prior_GPU_costs'];ledger=read(cost_binding['path'])")
    builder=replace(builder,"PHASE+'-wang-bo-init-'","PHASE+'-wang-gp-f1-'")
    builder=replace(builder,"'wang-bo-'+task[0]+'c-s'","'wang-gp-'+task[0]+'c-s'")
    builder=replace(builder,'research_native_Wang_BO_initial','research_native_Wang_context_GP')
    builder=replace(builder,'native_Wang_BO_initial_R3','native_Wang_context_GP_R3')
    builder=replace(builder,"current_Wang_BO_adaptive_v29=True,base_input_clone_required=clone","current_Wang_BO_initial_v29=False,current_Wang_BO_adaptive_v29=True,base_input_clone_required=clone")
    builder=replace(builder,"retained_cost_snapshot=cost_binding,bo_technical_repair=binding(repair_path),input_program_version=2,technical_parent_run_id='20261031t201300z-wang-bo-init-20261103t004009z'","retained_cost_snapshot=cost_binding,input_program_version=2,behavioral_parameter_supervision=True,proposal_bank=reg['proposals'],scientific_search_model_revision=2")
    builder=replace(builder,'Native Wang Sobol initialization with a fixed visual-TRAIN-only sensory connector; gain/contrast/w_plus/inhibition only. No human outcomes or targets in input.','Native Wang ownTRAIN GP parameters with a frozen visual-only connector; raw human outcomes/targets and GP loss values are not uploaded. Identical independently proposed physics is shared without adding repetitions.')
    builder=builder.replace('initial paired R3 points','ownTRAIN Bayesian paired R3 proposals').replace('initial paired R3 points','ownTRAIN Bayesian paired R3 proposals').replace('wang_bo_initial.ipynb','wang_gp_ownTRAIN.ipynb')
    builder=builder.replace('Full Wang parameter optimization: initial paired R3 points','Full Wang parameter optimization: ownTRAIN Bayesian paired R3 proposals')
    files['tools/build_wang_bo_adaptive_jobs.py']=builder
    preflight=common((ROOT/'tools/preflight_wang_bo_initial_v2.py').read_text())
    preflight=replace(preflight,"derive_gpu(z.read('behavioral/research/human_bridge_gpu.py'))","derive_gpu(z.read('behavioral/research/wang_bo_gpu_v2.py'))")
    preflight=replace(preflight,"require(len(allpoints)==16 and total==10080,'All16 task/point pairs and10080actual data paths required')","design=manifest['jobs'][0]['bo_design'];expected={(task,g['id']) for task,groups in design['physical_groups'].items() for g in groups}\n    require(allpoints==expected and total==design['physical_native_paths'],'Every registered physical group/path required')")
    preflight=preflight.replace('independent_native_Wang_BO_initial_preflight_v29','independent_native_Wang_context_GP_preflight_v29')
    files['tools/preflight_wang_bo_adaptive.py']=preflight
    collector=common((ROOT/'tools/collect_wang_bo_initial_v2.py').read_text())
    collector=collector.replace('Wang_BO_initial_coverage','Wang_context_GP_coverage').replace('adaptive_proposals_started=False','adaptive_proposals_started=True')
    collector=function(collector,'controlled_coupling_scope','''def controlled_coupling_scope(job):
    require(job.get('current_Wang_BO_adaptive_v29') is True and job.get('current_Wang_BO_initial_v29') is False and job.get('native_execution')=='two_gpu_native_Wang_factored_GP_v29' and job.get('required_GPU_workers')==2 and job.get('native_seed')==NATIVE_SEED and job.get('recurrent_fitting') is True and all(job.get(n) is False for n in ('snn_training','human_data_uploaded','human_supervised_connector')),'Truthful full-native ownTRAIN parameter scope required')
    parent=parent_job(job)
    for name in ('expected_checkpoint_sha256','snn_case_identity','decision_readout'):
        require(job[name]==parent[name],'Frozen identity changed: '+name)
    require(job['native_plan']['reference_candidate']==parent['native_plan']['candidates'][0],'Reference changed')
    reg=job['bo_registration'];require(sha(reg['path'])==reg['sha256'] and read(reg['path'])==job['bo_design'],'Native design changed')
    design=job['bo_design'];p=design['proposals'];require(sha(p['path'])==p['sha256'],'OwnTRAIN proposal bank changed')
    proposals=read(p['path']);task=job['tasks'][0]
    logical=[dict(context=e['context'],candidate=e['new_proposals'][0]['candidate'],original_ownTRAIN_signature=e['new_proposals'][0]['original_ownTRAIN_signature'],pilot_TRAIN_signature=e['new_proposals'][0]['pilot_TRAIN_signature']) for e in proposals['proposals'] if e['task']==task]
    from behavioral.research.wang_bo_adaptive_plan import physical_groups
    require(physical_groups(task,logical)==design['physical_groups'][task],'Physical sharing changed logical ownership')
    a=[a for a in design['allocation'] if a['account']==job['account']]
    require(len(a)==1 and a[0]['task']==task and a[0]['profile']==job['profile'] and a[0]['shard_index']==job['native_plan']['coverage']['shard_index'],'Registered account/shard differs')
    require(sha(job['deployment_lock'])==job['deployment_lock_sha256']==job['evaluation_lock_sha256'],'Original readout/source lock changed')
    return dict(scope='Full native own-context factored GP; visual-only SNN/connector fixed; raw humans/targets not uploaded',human_supervised_connector=False,local_behavioral_parameter_supervision=True,physical_settings=len(job['native_plan']['candidates']),shared_paths_are_not_extra_repetitions=True,goal_complete=False)
''')
    collector=function(collector,'collect','''def collect(jobs,state,output):
    jobs,state,output=map(lambda p:Path(p).resolve(),(jobs,state,output))
    if output.exists():raise FileExistsError('Retain every independent adaptive review')
    manifest=read(jobs);deployment=read(state);design=manifest['jobs'][0]['bo_design']
    require(manifest['run_id']==deployment['run_id'] and len(manifest['jobs'])==6 and len({j['kernel_slug'] for j in manifest['jobs']})==6,'Six exact distinct native jobs required')
    output.mkdir(parents=True);entries=[];physical=[];logical=[];seen=set()
    for job in manifest['jobs']:
        require(job['bo_design']==design,'Mixed native wave registrations')
        e=verify(job,deployment['jobs'][job['job']],state.parent,output);entries.append(e)
        if e['status']!='verified':continue
        rows=[json.loads(line) for line in Path(e['endpoint_path']).read_text().splitlines() if line.strip()]
        task=job['tasks'][0];ids=job['native_plan']['coverage']['image_indices'];h=str(job['decision_readout']['threshold_hz'])
        for c in job['native_plan']['candidates']:
            key=task,c['id'];require(key not in seen,'Duplicated physical simulation across shards');seen.add(key)
            selected=sorted([r for r in rows if r['phase']==DATA_PHASE and r['candidate']==c['id']],key=lambda r:(r['index'],r['repeat']))
            require({(r['index'],r['repeat']) for r in selected}=={(i,r) for i in ids for r in (0,1,2)} and len(selected)==3*len(ids),'Incomplete actual adaptive R3')
            path=output/(task+'_'+c['id']+'_endpoints.jsonl')
            with path.open('x',encoding='utf-8') as f:
                for r in selected:f.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\\n')
            bg=e['background_crossings'][c['id']][h];pref=e['preferred_controls'][c['id']][h];owners=job['native_plan']['coverage']['candidate_owners'][c['id']]
            member=dict(task=task,candidate=c,endpoint_path=str(path),endpoint_sha256=sha(path),readout_eligible=bg<=1 and pref['eligible'],background_crossings=bg,preferred_control=pref,native_paths=len(selected),image_indices=ids,native_repeats_per_image=3,owners=owners,full_presented_stimulus_coverage=False,final_R10_confirmation=False)
            physical.append(member)
            for owner in owners:logical.append(dict(task=task,**owner,physical_group_id=c['id'],candidate=c,endpoint_path=str(path),endpoint_sha256=sha(path),readout_eligible=member['readout_eligible'],native_repeats_per_image=3,shared_physical_paths_not_extra_repetitions=True))
    expected={(task,g['id']) for task,groups in design['physical_groups'].items() for g in groups}
    physical_paths=sum(p['native_paths'] for p in physical);views=sum(len(p['image_indices'])*3*len(p['owners']) for p in physical)
    valid=all(e['status']=='verified' for e in entries) and seen==expected and physical_paths==design['physical_native_paths'] and views==design['logical_context_path_views'] and len(logical)==20
    result=dict(schema='native_Wang_context_GP_bank_v29',run_id=manifest['run_id'],jobs_manifest=str(jobs),jobs_manifest_sha256=sha(jobs),deployment_sha256=sha(state),collector_sha256=sha(__file__),jobs=entries,physical_candidates=physical,logical_context_views=logical,status='verified' if valid else 'incomplete_or_invalid',native_data_paths=physical_paths,logical_context_path_views=views,human_fit_accepted=False,full_presented_noisy_coverage=False,final_R10_confirmation=False,adaptive_proposals_started=True,goal_complete=False,independent_final_test=False)
    write(output/'comparison.json',result);return result
''')
    files['tools/collect_wang_bo_adaptive.py']=collector
    monitor=common((ROOT/'tools/monitor_wang_bo_initial_v2.py').read_text()).replace('native_Wang_BO_initial','native_Wang_context_GP')
    files['tools/monitor_wang_bo_adaptive.py']=monitor
    controller=common((ROOT/'tools/run_wang_bo_initial_stage_v2.py').read_text()).replace('native_Wang_BO_initial','native_Wang_context_GP')
    files['tools/run_wang_bo_adaptive_stage.py']=controller
    for name,text in files.items():
        if (ROOT/name).exists():raise FileExistsError('Keep generated source: '+name)
        ast.parse(text)
    for name,text in files.items():(ROOT/name).write_text(text,encoding='utf-8')
    return list(files)

if __name__=='__main__':print(json.dumps(generate()))
