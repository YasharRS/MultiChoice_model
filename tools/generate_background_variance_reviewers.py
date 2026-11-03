"""Materialize new typed reviewers; never edit retained completed interpreters."""
from pathlib import Path
from tools.background_drive_source import replace_function
ROOT=Path(__file__).resolve().parents[1]


def new(path,text):
    import ast
    ast.parse(text)
    path=ROOT/path
    if path.exists():raise FileExistsError(path)
    path.write_text(text,encoding='utf-8',newline='\n')


def generate():
    text=(ROOT/'behavioral/research/wang_bo_validation_v2.py').read_text(encoding='utf-8')
    text=text.replace('behavioral.research.wang_bo_gpu_v2','behavioral.research.background_variance_gpu')
    text=text.replace('behavioral.research.wang_bo_plan','behavioral.research.background_variance_plan')
    text=text.replace("'behavioral/research/human_bridge_gpu.py'","'behavioral/research/background_variance_gpu.py'")
    text=text.replace("('default','mixed_ab','mixed_ba','excitation_only','membrane_only')","('reference','mixed_12','mixed_21','middle')")
    text=text.replace('validation_evidence/tunable/','validation_evidence/background_variance/')
    text=text.replace("'human_bridge.json'","'background_variance.json'")
    text+='\n\n'+ARGUMENTS
    new('behavioral/research/background_variance_validation.py',text)
    text=(ROOT/'tools/collect_wang_bo_initial_v2.py').read_text(encoding='utf-8')
    text=text.replace('tools.wang_bo_inventory_v2','tools.background_variance_inventory')
    text=text.replace('import ADDITIONS,PrivateSourceInventory,verify_evidence','import ADDITIONS,PrivateSourceInventory,verify_evidence,fixture_members')
    text=text.replace('behavioral.research.wang_bo_plan','behavioral.research.background_variance_plan')
    text=text.replace('behavioral.research.wang_bo_validation_v2','behavioral.research.background_variance_validation')
    text=text.replace('Wang_BO_initial_coverage','background_variance_coverage')
    text=text.replace("STAGES={STAGE:","from decision.background_variance import BackgroundVarianceCircuit as ExtendedCircuit\nSTAGES={STAGE:")
    text=text.replace("'extended_runtime_v2'","'background_variance_runtime_v1'")
    text=text.replace("['w_plus','inhibition_scale']","['background_jump_scale']")
    text=text.replace("set(ADDITIONS)|{'input_anchor/activity.npz'}","set(ADDITIONS)|set(fixture_members())|{'input_anchor/activity.npz'}")
    text=text.replace('validation_evidence/tunable/','validation_evidence/background_variance/')
    text=text.replace("('default','mixed_ab','mixed_ba','excitation_only','membrane_only')","('reference','mixed_12','mixed_21','middle')")
    text=text.replace("'human_bridge.json'","'background_variance.json'").replace("meta['human_bridge_sha256']","meta['background_variance_sha256']")
    text=text.replace("input_audit['spec']==dict(evidence_case=name,mapping_sha256=case['mapping_sha256'])","input_audit['spec']==setting['background_variance']")
    text=text.replace("[batch['phase']]=hashlib.sha256(counts.tobytes()).hexdigest()","[setting['id']+'/'+batch['phase']]=hashlib.sha256(counts.tobytes()).hexdigest()")
    text=text.replace("'behavioral/research/wang_bo_gpu_v2.py'","'behavioral/research/background_variance_gpu.py'")
    text=text.replace("'behavioral/research/wang_bo_plan.py'","'behavioral/research/background_variance_plan.py'")
    marker="            require([r['slot'] for r in input_audit['trials']]==valid, 'Input audit slots differ')"
    if text.count(marker)!=1:raise ValueError('Collector parameter proof insertion differs')
    text=text.replace(marker,marker+"\n            from behavioral.research.background_variance_validation import verify_background_arguments,verify_parameter_effect\n            verify_background_arguments(inv,path,cfg,setting,meta)\n            if batch['phase']=='parameter_effect_anchor':verify_parameter_effect(inv,path,job,code)")
    text=replace_function(text,'controlled_coupling_scope',SCOPE)
    text=replace_function(text,'collect',COLLECT)
    new('tools/collect_background_variance.py',text)


ARGUMENTS='''def verify_background_arguments(inv,path,cfg,setting,meta):
    file=inv.get(path+'background_arguments.npz')
    require(sha(file)==meta['actual_background_arguments_sha256'],'Executed background array binding differs')
    with np.load(file,allow_pickle=False) as a:arrays={n:a[n] for n in a.files}
    eta=setting['background_variance']['eta']
    require(eta in (1.,1.5,2.) and set(arrays)=={'background_e_hz','background_i_hz','background_e_jump','background_i_jump'},'Native jump/rate audit incomplete')
    for label,n,jump in [('background_e',1600,2.1/25),('background_i',400,1.62/20)]:
        base=np.where(np.arange(n)<cfg.n_choices*240,2392.,2400.) if label=='background_e' else np.full(n,2400.)
        rates=np.tile(base,20)/eta;weights=np.full(n*20,jump*eta)
        for suffix,expected in [('hz',rates),('jump',weights)]:
            actual=arrays[label+'_'+suffix]
            require(actual.dtype==np.float64 and actual.shape==expected.shape and np.array_equal(actual,expected),'Actual native array differs from mean-preserving formula')
        require(np.allclose(rates*weights,np.tile(base,20)*jump,rtol=1e-15,atol=0),'Mean native input changed')


def verify_parameter_effect(inv,path,job,code):
    with np.load(inv.get(code+job['baseline_anchor']['relative_path']),allow_pickle=False) as a:old={n:a[n] for n in a.files}
    with np.load(inv.get(path+'activity.npz'),allow_pickle=False) as a:new={n:a[n] for n in a.files}
    require(np.array_equal(old['input_evidence'],new['input_evidence']) and np.array_equal(old['gain_hz'],new['gain_hz']),'Background intervention altered sensory input')
    check=native_equal(old,new);saved=inv.json(path+'background_effect.json')
    require(not check['passed'] and not check['checks']['pool_counts'] and check['checks']['time_ms']
        and saved['native_comparison']==check and saved['status']=='verified_same_input_parameter_response'
        and saved['reference_anchor_sha256']==job['baseline_anchor']['sha256']
        and saved['technical_not_an_extra_human_trial'],'No verified native background response sensitivity')
'''

SCOPE='''def controlled_coupling_scope(job):
    require(job.get('current_background_variance_v29') is True and job.get('current_trained_R10') is False
        and job.get('native_execution')=='two_gpu_background_variance_v29' and job.get('required_GPU_workers')==2
        and job.get('native_seed')==NATIVE_SEED and job.get('recurrent_fitting') is True
        and all(job.get(n) is False for n in ('snn_training','human_data_uploaded','human_supervised_connector')),'Explicit native mean-preserving variance scope required')
    parent=parent_job(job)
    for name in ('expected_checkpoint_sha256','snn_case_identity','decision_readout','evidence_capsule','evidence_origin_manifest_sha256'):
        require(job[name]==parent[name],'Frozen sensory/readout identity changed: '+name)
    require(job['native_plan']['reference_candidate']==parent['native_plan']['candidates'][0],'Frozen reference changed')
    reg=job['variance_registration'];require(sha(reg['path'])==reg['sha256'] and read(reg['path'])==job['variance_design'],'Prospective design changed')
    allocation=[a for a in job['variance_design']['allocation'] if a['account']==job['account']]
    require(len(allocation)==1 and allocation[0]['task']==job['tasks'][0] and allocation[0]['profile']==job['profile'] and allocation[0]['shard_index']==job['native_plan']['coverage']['shard_index'],'Source-shard account allocation differs')
    require(sha(job['deployment_lock'])==job['deployment_lock_sha256']==job['evaluation_lock_sha256'],'Original source/readout lock changed')
    return dict(scope='Frozen visual W0; only mean-preserving native E/I jump/rate variance',human_supervision_used=False,snn_training=False,goal_complete=False)
'''

COLLECT='''def collect(jobs,state,output):
    jobs,state,output=map(lambda p:Path(p).resolve(),(jobs,state,output))
    if output.exists():raise FileExistsError('Retain every independent native review')
    manifest=read(jobs);deployment=read(state)
    require(manifest['run_id']==deployment['run_id'] and len(manifest['jobs'])==6 and len({j['kernel_slug'] for j in manifest['jobs']})==6,'Six distinct exact source-shard notebooks required')
    output.mkdir(parents=True);entries=[];groups={};candidates=[]
    for job in manifest['jobs']:
        e=verify(job,deployment['jobs'][job['job']],state.parent,output);entries.append(e)
        if e['status']!='verified':continue
        rows=[json.loads(line) for line in Path(e['endpoint_path']).read_text().splitlines() if line.strip()]
        task=job['tasks'][0];shard=job['native_plan']['coverage']['shard_index'];h=str(job['decision_readout']['threshold_hz'])
        for c in job['native_plan']['candidates']:
            group=groups.setdefault((task,c['id']),[])
            require(not any(a['shard']==shard for a in group),'Repeated source shard')
            selected=[r for r in rows if r['phase']==DATA_PHASE and r['candidate']==c['id']]
            expected={(i,r) for i in job['native_plan']['coverage']['image_indices'] for r in (0,1,2)}
            require({(r['index'],r['repeat']) for r in selected}==expected and len(selected)==len(expected),'Missing native R3 paths')
            sig={p:e['control_stream_signatures'][c['id']+'/'+p] for p in ('background_control','rotating_control')}
            group.append(dict(shard=shard,candidate=c,rows=selected,background=e['background_crossings'][c['id']][h],preferred=e['preferred_controls'][c['id']][h],control_signatures=sig))
    for (task,name),parts in groups.items():
        require({p['shard'] for p in parts}=={0,1,2},'All source shards required')
        first=parts[0]
        for p in parts:require(all(p[n]==first[n] for n in ('candidate','background','preferred','control_signatures')),'Repeated common controls must be byte-equivalent, not additional observations')
        rows=sorted([r for p in parts for r in p['rows']],key=lambda r:(r['index'],r['repeat']))
        keys=[(r['index'],r['repeat']) for r in rows];ids=sorted({r['index'] for r in rows})
        require(len(keys)==len(set(keys))==60*int(task[0])*3 and len(ids)==60*int(task[0]),'Balanced original R3 source union incomplete')
        path=output/(task+'_'+name+'_endpoints.jsonl')
        with path.open('x',encoding='utf-8') as stream:
            for row in rows:stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\\n')
        candidates.append(dict(task=task,candidate=first['candidate'],endpoint_path=str(path),endpoint_sha256=sha(path),readout_eligible=first['background']<=1 and first['preferred']['eligible'],background_crossings=first['background'],preferred_control=first['preferred'],native_paths=len(rows),image_indices=ids,native_repeats_per_image=3,full_presented_stimulus_coverage=False,final_R10_confirmation=False))
    valid=all(e['status']=='verified' for e in entries) and len(candidates)==4 and sum(c['native_paths'] for c in candidates)==2520
    result=dict(schema='native_background_variance_R3_bank_v29',run_id=manifest['run_id'],jobs_manifest=str(jobs),jobs_manifest_sha256=sha(jobs),deployment_sha256=sha(state),collector_sha256=sha(__file__),jobs=entries,candidates=candidates,status='verified' if valid else 'incomplete_or_invalid',native_data_paths=sum(c['native_paths'] for c in candidates),human_fit_accepted=False,full_presented_noisy_coverage=False,final_R10_confirmation=False,goal_complete=False,independent_final_test=False)
    write(output/'comparison.json',result);return result
'''


if __name__=='__main__':generate()
