"""Retain every physical/readout check and declare intrinsic sensitivity scope."""
import ast
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.bounded_time_scale_source import ROUTES

SCOPE='''def controlled_coupling_scope(job):
    from behavioral.research.bounded_time_scale_plan import candidate,HEAD,POINTS
    require(job.get('current_Wang_time_scale_v29') is True
        and job.get('recurrent_fitting') is True and job.get('human_supervised_connector') is True
        and all(job.get(n) is False for n in ('current_native_aware_coupling_v29','current_incumbent_Wang_transfer_v29',
            'current_native_critic_Wang_GP_v29','current_Wang_BO_initial_v29','current_Wang_BO_adaptive_v29','snn_training','human_data_uploaded'))
        and job.get('native_execution')==BACKEND and job.get('required_GPU_workers')==2
        and job.get('native_seed')==NATIVE_SEED,'Explicit fixed-head intrinsic time-scale scope required')
    parent=parent_job(job)
    for name in ('expected_checkpoint_sha256','snn_case_identity','decision_readout'):
        require(job[name]==parent[name],'Frozen original identity/readout changed: '+name)
    require(job['native_plan']['reference_candidate']==parent['native_plan']['candidates'][0],'Original raw anchor setting changed')
    spec=job['time_scale_registration'];require(sha(spec['path'])==spec['sha256'],'Immutable time-scale design changed')
    design=read(spec['path']);declared=design['jobs'][job['job']]
    require(declared==job['time_scale_design'] and job['account']==declared['account'] and job['profile']==declared['profile'],
        'Declared account/point ownership differs')
    proposal=design['proposal'];require(sha(proposal['path'])==proposal['sha256'],'Prospective sensitivity proposal changed')
    registered=read(proposal['path'])
    require({p['id']:(p['excitatory_tau_ms'],p['tau_nmda_ms']) for p in registered['points']}==POINTS,
        'Registered membrane/NMDA points differ')
    old=design['qualified_native_jobs'];require(sha(old['path'])==old['sha256'],'Qualified parent jobs changed')
    qualified=next(j for j in read(old['path'])['jobs'] if j['native_plan']['candidates'][0]['evidence_case']=='coupling_positive')
    require(declared['fixed_link_candidate']==qualified['native_plan']['candidates'][0]
        and declared['image_indices']==qualified['native_plan']['coverage']['image_indices']
        and job['qualified_parent_input_design']==qualified['native_aware_design']
        and job['coupling_capsule']['actual_head_sha256']==HEAD,
        'Qualified fixed input, head or original paired support changed')
    require(job['native_plan']['candidates']==[candidate(declared['fixed_link_candidate'],p) for p in declared['point_ids']],
        'Undeclared circuit, sensory or head change')
    require(sha(job['deployment_lock'])==job['deployment_lock_sha256']==job['evaluation_lock_sha256'],'Output lock changed')
    return dict(scope='Fixed qualified K3 source0 input; prospective actual full-Wang membrane/NMDA sensitivity R3',
        human_supervised_connector=True,new_human_training=False,SNN_and_connector_frozen=True,
        changed_circuit_parameters=['excitatory_tau_ms','tau_nmda_ms'],absolute_factorial_established=False,
        raw_human_targets_uploaded=False,goal_complete=False)
'''

COLLECT='''def collect(jobs,state,output):
    jobs,state,output=map(lambda p:Path(p).resolve(),(jobs,state,output))
    if output.exists():raise FileExistsError('Preserve every independent intrinsic review')
    manifest,deployment=read(jobs),read(state)
    require(manifest['run_id']==deployment['run_id'] and len(manifest['jobs'])==3
        and all(j['tasks']==['3class'] for j in manifest['jobs']),'Three separately owned K3 time-scale notebooks required')
    output.mkdir(parents=True);entries=[];candidates=[];points=set()
    for job in manifest['jobs']:
        entry=verify(job,deployment['jobs'][job['job']],state.parent,output);entries.append(entry)
        if entry['status']!='verified':continue
        rows=[json.loads(s) for s in Path(entry['endpoint_path']).read_text().splitlines() if s.strip()]
        for candidate in job['native_plan']['candidates']:
            selected=sorted([r for r in rows if r['phase']==DATA_PHASE and r['candidate']==candidate['id']],key=lambda r:(r['index'],r['repeat']))
            ids=job['native_plan']['coverage']['image_indices'];point=candidate['id'].split('-')[-1]
            require(point not in points and len(selected)==405
                and {(r['index'],r['repeat']) for r in selected}=={(i,r) for i in ids for r in (0,1,2)},
                'Each intrinsic point needs exactly complete actualR3')
            points.add(point);path=output/(candidate['id']+'_endpoints.jsonl')
            with path.open('x',encoding='utf-8') as stream:
                for row in selected:stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\\n')
            h=str(job['decision_readout']['threshold_hz']);background=entry['background_crossings'][candidate['id']][h]
            preferred=entry['preferred_controls'][candidate['id']][h]
            candidates.append(dict(task='3class',context='source_0',candidate=candidate,point=point,endpoint_path=str(path.resolve()),endpoint_sha256=sha(path),
                readout_eligible=background<=1 and preferred['eligible'],background_crossings=background,preferred_control=preferred,
                native_paths=len(selected),image_indices=ids,native_repeats_per_image=3,human_supervised_connector=True,
                Wang_parameters_changed=True,connector_weights_changed=False,full_presented_stimulus_coverage=False,final_R10_confirmation=False))
    paths=sum(c['native_paths'] for c in candidates)
    complete=all(e['status']=='verified' for e in entries) and paths==1620 and points=={'E15','E30','N75','N150'}
    result=dict(schema='qualified_K3_Wang_time_scale_R3_bank_v29',status='verified' if complete else 'incomplete_or_invalid',
        run_id=manifest['run_id'],jobs_manifest_sha256=sha(jobs),deployment_sha256=sha(state),collector_sha256=sha(__file__),jobs=entries,candidates=candidates,
        native_data_paths=paths,human_supervised_connector=True,absolute_factorial_established=False,physical_validation_is_not_human_fit=True,
        human_fit_accepted=False,goal_complete=False,full_presented_stimulus_coverage=False,final_R10_confirmation=False)
    write(output/'comparison.json',result);return result
'''


def derive(root):
    root=Path(root)
    raw=(root/'tools/collect_native_aware_coupling_repair01.py').read_text(encoding='utf-8-sig')
    for a,b in ROUTES.items():raw=raw.replace(a,b)
    raw=raw.replace('tools.native_aware_inventory','tools.bounded_time_scale_inventory')
    nodes={n.name:n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef)}
    original=ast.get_source_segment(raw,nodes['verify'])
    verify=original
    edits=(("report['recurrent_fitting'] is False","report['recurrent_fitting'] is True"),
           ("report['optimized_circuit_parameters']==[]","report['optimized_circuit_parameters']==['excitatory_tau_ms','tau_nmda_ms']"))
    for a,b in edits:
        if verify.count(a)!=1:raise ValueError('Unknown physical verification source: '+a)
        verify=verify.replace(a,b)
    reverse=verify
    for a,b in reversed(edits):reverse=reverse.replace(b,a)
    if ast.dump(ast.parse(reverse),include_attributes=False)!=ast.dump(ast.parse(original),include_attributes=False):
        raise ValueError('A numerical, native replay or acceptance check changed')
    raw=raw.replace(original,verify)
    for name,source in (('controlled_coupling_scope',SCOPE),('collect',COLLECT)):
        node=next(n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name==name)
        raw=raw.replace(ast.get_source_segment(raw,node),source.rstrip())
    raw=raw.replace("'native_aware_coupling_coverage'","'bounded_time_scale_coverage'")
    ast.parse(raw)
    return raw.encode('utf-8')


if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]
    with (root/'tools/collect_bounded_time_scale.py').open('xb') as stream:stream.write(derive(root))
    print('collect_bounded_time_scale.py')
