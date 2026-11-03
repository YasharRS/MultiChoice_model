"""Prospective scope fork; retain raw-neural and physical-device proof logic."""
from pathlib import Path
import ast,hashlib,json

ROWS='''def validate_rows(rows,plan,policy):
    from behavioral.research.case_locked_readout import require_row_policy
    expected={(b['setting']['id'],i['index'],i['repeat']):(b,slot,i) for b in plan['batches'] if b['phase']==DATA_PHASE for slot,i in enumerate(b['items']) if i is not None}
    seen=set();paths=set();streams={}
    for r in rows:
        if r['phase']!=DATA_PHASE:continue
        key=r['candidate'],r['index'],r['repeat'];require(key in expected and key not in seen,'Duplicated or unregistered initial-point path')
        b,slot,item=expected[key];require_row_policy(r,policy)
        require(r['setting']==b['setting'] and r['batch']==b['index'] and r['slot']==slot==item['expected_slot'] and r['split']=='test_noisy' and all(r[n]==item[n] for n in ('source_id','noise_level','label')),'Actual input/slot/model alignment changed')
        p=r['physical_native_path'];physical=tuple(p[n] for n in ('ref','version','batch','slot','seed'));stream=p['seed'],slot
        group=r['candidate'],r['index'];streams.setdefault(group,set())
        require(p['version']==1 and p['seed']==NATIVE_SEED==r['native_seed'] and p['slot']==slot and p['batch']==b['index'] and physical not in paths and stream not in streams[group],'Physical native path/stream reused')
        streams[group].add(stream);paths.add(physical);seen.add(key)
    require(seen==set(expected) and len(paths)==plan['coverage']['native_data_paths'] and all(len(v)==3 for v in streams.values()),'All three distinct actual streams per initial point/image required')
    return dict(status='verified',native_data_paths=len(paths),candidate_ids=plan['coverage']['candidate_ids'],image_indices=plan['coverage']['image_indices'],native_repeats_per_image=3,full_presented_stimulus_coverage=False,final_R10_confirmation=False,goal_complete=False)
'''

SCOPE='''def controlled_coupling_scope(job):
    require(job.get('current_Wang_BO_initial_v29') is True and job.get('current_trained_R10') is False and job.get('native_execution')=='two_gpu_native_Wang_BO_v29' and job.get('required_GPU_workers')==2 and job.get('native_seed')==NATIVE_SEED and job.get('recurrent_fitting') is True and all(job.get(n) is False for n in ('snn_training','human_data_uploaded','human_supervised_connector')),'Explicit visual-only native parameter-search scope required')
    parent=parent_job(job)
    for name in ('expected_checkpoint_sha256','snn_case_identity','decision_readout'):
        require(job[name]==parent[name],'Frozen native identity changed: '+name)
    require(job['native_plan']['reference_candidate']==parent['native_plan']['candidates'][0],'Reference changed')
    reg=job['bo_registration'];require(sha(reg['path'])==reg['sha256'] and read(reg['path'])==job['bo_design'],'Preregistered native design changed')
    allocation=[a for a in job['bo_design']['allocation'] if a['account']==job['account']]
    require(len(allocation)==1 and allocation[0]['task']==job['tasks'][0] and allocation[0]['profile']==job['profile'] and allocation[0]['shard_index']==job['native_plan']['coverage']['shard_index'],'Registered point allocation differs')
    require(sha(job['deployment_lock'])==job['deployment_lock_sha256']==job['evaluation_lock_sha256'],'Original source/readout lock changed')
    return dict(scope='Fixed visual-only sensory mapping; full-native gain/contrast/w_plus/inhibition initial points',human_supervision_used=False,new_parameter_points=len(job['native_plan']['candidates']),snn_training=False,goal_complete=False)
'''

COLLECT='''def collect(jobs,state,output):
    jobs,state,output=map(lambda p:Path(p).resolve(),(jobs,state,output))
    if output.exists():raise FileExistsError('Retain every independent native review')
    manifest=read(jobs);deployment=read(state)
    require(manifest['run_id']==deployment['run_id'] and len(manifest['jobs'])==6 and len({j['kernel_slug'] for j in manifest['jobs']})==6,'Six exact distinct native notebooks required')
    output.mkdir(parents=True);entries=[];candidates=[];seen=set()
    for job in manifest['jobs']:
        e=verify(job,deployment['jobs'][job['job']],state.parent,output);entries.append(e)
        if e['status']!='verified':continue
        rows=[json.loads(line) for line in Path(e['endpoint_path']).read_text().splitlines() if line.strip()]
        task=job['tasks'][0];ids=job['native_plan']['coverage']['image_indices'];h=str(job['decision_readout']['threshold_hz'])
        for c in job['native_plan']['candidates']:
            key=task,c['id'];require(key not in seen,'Duplicated initial point across shards');seen.add(key)
            selected=sorted([r for r in rows if r['phase']==DATA_PHASE and r['candidate']==c['id']],key=lambda r:(r['index'],r['repeat']))
            require({(r['index'],r['repeat']) for r in selected}=={(i,r) for i in ids for r in (0,1,2)} and len(selected)==3*len(ids),'Incomplete initial-point R3')
            path=output/(task+'_'+c['id']+'_endpoints.jsonl')
            with path.open('x',encoding='utf-8') as stream:
                for r in selected:stream.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\\n')
            background=e['background_crossings'][c['id']][h];preferred=e['preferred_controls'][c['id']][h]
            candidates.append(dict(task=task,candidate=c,endpoint_path=str(path),endpoint_sha256=sha(path),readout_eligible=background<=1 and preferred['eligible'],background_crossings=background,preferred_control=preferred,native_paths=len(selected),image_indices=ids,native_repeats_per_image=3,full_presented_stimulus_coverage=False,final_R10_confirmation=False))
    expected={(t,f'bo-init-{i:02d}') for t in ('3class','4class') for i in range(8)}
    valid=all(e['status']=='verified' for e in entries) and seen==expected and sum(c['native_paths'] for c in candidates)==10080
    result=dict(schema='native_Wang_BO_initial_bank_v29',run_id=manifest['run_id'],jobs_manifest=str(jobs),jobs_manifest_sha256=sha(jobs),deployment_sha256=sha(state),collector_sha256=sha(__file__),jobs=entries,candidates=candidates,status='verified' if valid else 'incomplete_or_invalid',native_data_paths=sum(c['native_paths'] for c in candidates),human_fit_accepted=False,full_presented_noisy_coverage=False,final_R10_confirmation=False,adaptive_proposals_started=False,goal_complete=False,independent_final_test=False)
    write(output/'comparison.json',result);return result
'''

def function(source,name):
    node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name==name)
    return ast.get_source_segment(source,node)

def exactly(source,old,new):
    if source.count(old)!=1:raise ValueError('Expected exactly one scoped transformation: '+old)
    return source.replace(old,new)

def generate(root):
    root=Path(root);old=(root/'tools/collect_native_precision.py').read_text();verify=function(old,'verify')
    pairs=[
      ("report['recurrent_fitting'] is (not repeated)","report['recurrent_fitting'] is True"),
      ("([] if repeated else ['w_plus','inhibition_scale','tau_nmda_ms','background_scale','selective_recurrence_scale','excitatory_tau_ms'])","['w_plus','inhibition_scale']"),
      ("|{n for n in source['files'] if n.startswith('human_evidence/')}",""),
      ("portable/'human_evidence'","portable/'evidence_inputs'"),
      ("len(eligibility)==1","len(eligibility)==len(plan['candidates'])+1"),
      ("from behavioral.research.native_precision_validation import verify_parallel","from behavioral.research.wang_bo_validation import verify_parallel"),
      ("'behavioral/research/native_precision_gpu.py'","'behavioral/research/wang_bo_gpu.py'"),
      ("'behavioral/research/native_precision_plan.py'","'behavioral/research/wang_bo_plan.py'"),
      ("report['fixed_circuit_parameters']","report['reference_circuit_parameters']"),
      ("locked_candidate=plan['batches'][0]['setting']","reference_candidate=plan['batches'][0]['setting']"),
      ("search_performed=False","search_performed=True,adaptive_proposals_started=False"),
      ("summary['native_precision_TRAIN_coverage']","summary['Wang_BO_initial_coverage']")]
    for a,b in pairs:verify=exactly(verify,a,b)
    imports='''"""Independently collect actual native initial points, never human fitting."""
import argparse,hashlib,json,sys,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.collect_locked_full_pilot import *
from tools.wang_bo_inventory import ADDITIONS,PrivateSourceInventory,verify_evidence
from behavioral.research.wang_bo_plan import reconstruct_plan,STAGE,DATA_PHASE,NATIVE_SEED
from behavioral.research.wang_bo_validation import validate_rows,verify_old_anchor
from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule as EvidenceCapsule
from tools.vision_artifacts import _io_path
STAGES={STAGE:('Wang_BO_initial_coverage',None)}
'''
    main='''if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('jobs','state','output'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();r=collect(a.jobs,a.state,a.output)
    print(json.dumps(dict(status=r['status'],jobs=[dict(ref=e['ref'],status=e['status'],errors=e['errors']) for e in r['jobs']])))
    raise SystemExit(0 if r['status']=='verified' else 2)
'''
    collector='\n\n'.join((imports,function(old,'parent_job'),SCOPE,verify,COLLECT,main))
    validation=(root/'behavioral/research/native_precision_validation.py').read_text()
    validation=validation.replace('behavioral.research.native_precision_gpu','behavioral.research.wang_bo_gpu').replace('behavioral.research.native_precision_plan','behavioral.research.wang_bo_plan')
    validation=exactly(validation,function(validation,'validate_rows'),ROWS.strip())
    for name in ('verify_old_anchor','verify_parallel'):
        original=(root/'behavioral/research/native_precision_validation.py').read_text()
        if ast.dump(ast.parse(function(original,name)),include_attributes=False)!=ast.dump(ast.parse(function(validation,name)),include_attributes=False):raise ValueError('Protected actual GPU verification changed')
    monitor=(root/'tools/monitor_native_precision.py').read_text().replace('current_native_precision_R3','current_Wang_BO_initial_v29').replace('tools/monitor_native_precision.py','tools/monitor_wang_bo_initial.py').replace('tools/collect_native_precision.py','tools/collect_wang_bo_initial.py').replace('behavioral/research/native_precision_validation.py','behavioral/research/wang_bo_validation.py').replace('tools/native_precision_inventory.py','tools/wang_bo_inventory.py').replace('tools/native_precision_source.py','tools/wang_bo_source.py').replace('behavioral/research/native_precision_plan.py','behavioral/research/wang_bo_plan.py')
    audit=(root/'tools/verify_native_precision_submission.py').read_text().replace('current_native_precision_R3','current_Wang_BO_initial_v29')
    files={'tools/collect_wang_bo_initial.py':collector,'behavioral/research/wang_bo_validation.py':validation,'tools/monitor_wang_bo_initial.py':monitor,'tools/verify_wang_bo_submission.py':audit}
    for name,text in files.items():
        if (root/name).exists():raise FileExistsError('Preserve generated control sources')
        ast.parse(text)
    for name,text in files.items():(root/name).write_text(text+'\n',encoding='utf-8')
    return {n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in files}

if __name__=='__main__':print(json.dumps(generate(Path(__file__).resolve().parents[1])))
