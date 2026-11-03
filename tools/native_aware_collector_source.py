"""Keep every physical/readout check; declare the new bounded-link scope."""
import ast
from pathlib import Path

SCOPE='''def controlled_coupling_scope(job):
    require(job.get('current_native_aware_coupling_v29') is True
        and all(job.get(n) is False for n in ('current_incumbent_Wang_transfer_v29','current_native_critic_Wang_GP_v29','current_Wang_BO_initial_v29','current_Wang_BO_adaptive_v29'))
        and job.get('native_execution')==BACKEND and job.get('required_GPU_workers')==2
        and job.get('native_seed')==NATIVE_SEED and job.get('recurrent_fitting') is False
        and job.get('human_supervised_connector') is True and job.get('snn_training') is False
        and job.get('human_data_uploaded') is False,'Explicit new-link/fixed-Wang scope required')
    parent=parent_job(job)
    for name in ('expected_checkpoint_sha256','snn_case_identity','decision_readout'):
        require(job[name]==parent[name],'Frozen original identity changed: '+name)
    require(job['native_plan']['reference_candidate']==parent['native_plan']['candidates'][0],'Old visual raw anchor changed')
    binding=job['native_aware_registration'];require(sha(binding['path'])==binding['sha256'],'Registered native coupling design changed')
    design=read(binding['path']);case=job['native_plan']['candidates'][0]
    declared=design['jobs'][case['id']]
    require(declared==job['native_aware_design'],'Per-job coupling declaration differs')
    spec=declared['directions_registration'];require(sha(spec['path'])==spec['sha256'],'Preregistered directions changed')
    registered=read(spec['path']);point=next(p for p in registered['points'] if p['id']==case['id'])
    require(case['evidence_case']==point['evidence_case'] and declared['image_indices']==registered['native_image_indices']
        and declared['owner']['context']=='source_0' and job['account']==declared['account'] and job['profile']==declared['profile'],
        'Model, ownership, paired membership or account changed')
    require(job['evidence_capsule']['relative_directory']=='human_evidence'
        and job['coupling_capsule']['manifest_sha256']==EXTRA_MANIFEST_SHA256,
        'Separate human-prior and new coupling schema required')
    require(sha(job['deployment_lock'])==job['deployment_lock_sha256']==job['evaluation_lock_sha256'],'Output lock changed')
    return dict(scope='One bounded source0 coupling direction; frozen protected human prior and full Wang; actualR3',
        human_supervised_connector=True,new_human_training=False,context='source_0',absolute_factorial_established=False,
        SNN_and_Wang_parameters_frozen=True,raw_human_targets_uploaded=False,goal_complete=False)
'''

COLLECT='''def collect(jobs,state,output):
    jobs,state,output=map(lambda p:Path(p).resolve(),(jobs,state,output))
    if output.exists():raise FileExistsError('Preserve every independent native coupling review')
    manifest,deployment=read(jobs),read(state)
    require(manifest['run_id']==deployment['run_id'] and len(manifest['jobs'])==2
        and all(j['tasks']==['3class'] for j in manifest['jobs']),'Two separately submitted bounded K3 directions required')
    output.mkdir(parents=True);entries=[];candidates=[]
    for job in manifest['jobs']:
        entry=verify(job,deployment['jobs'][job['job']],state.parent,output);entries.append(entry)
        if entry['status']!='verified':continue
        rows=[json.loads(s) for s in Path(entry['endpoint_path']).read_text().splitlines() if s.strip()]
        for candidate in job['native_plan']['candidates']:
            selected=sorted([r for r in rows if r['phase']==DATA_PHASE and r['candidate']==candidate['id']],key=lambda r:(r['index'],r['repeat']))
            ids=job['native_plan']['coverage']['image_indices']
            require(len(selected)==3*len(ids)==405 and {(r['index'],r['repeat']) for r in selected}=={(i,r) for i in ids for r in (0,1,2)},'Exactly complete actualR3 required')
            path=output/(candidate['id']+'_endpoints.jsonl')
            with path.open('x',encoding='utf-8') as stream:
                for row in selected:stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\\n')
            h=str(job['decision_readout']['threshold_hz']);background=entry['background_crossings'][candidate['id']][h]
            preferred=entry['preferred_controls'][candidate['id']][h]
            candidates.append(dict(task='3class',context='source_0',candidate=candidate,endpoint_path=str(path.resolve()),endpoint_sha256=sha(path),
                readout_eligible=background<=1 and preferred['eligible'],background_crossings=background,preferred_control=preferred,
                native_paths=len(selected),image_indices=ids,native_repeats_per_image=3,human_supervised_connector=True,
                Wang_parameters_changed=False,full_presented_stimulus_coverage=False,final_R10_confirmation=False))
    paths=sum(c['native_paths'] for c in candidates)
    result=dict(schema='bounded_K3_native_aware_coupling_R3_bank_v29',status='verified' if all(e['status']=='verified' for e in entries) and paths==810 else 'incomplete_or_invalid',
        run_id=manifest['run_id'],jobs_manifest_sha256=sha(jobs),deployment_sha256=sha(state),collector_sha256=sha(__file__),jobs=entries,candidates=candidates,
        native_data_paths=paths,human_supervised_connector=True,absolute_factorial_established=False,physical_validation_is_not_human_fit=True,
        human_fit_accepted=False,goal_complete=False,full_presented_stimulus_coverage=False,final_R10_confirmation=False)
    write(output/'comparison.json',result);return result
'''


def derive(root):
    root=Path(root);raw=(root/'tools/collect_incumbent_wang_repair02.py').read_text()
    nodes={n.name:n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef)}
    parent=ast.get_source_segment(raw,nodes['parent_job']);original=ast.get_source_segment(raw,nodes['verify'])
    edits=(
        ("report['recurrent_fitting'] is True","report['recurrent_fitting'] is False"),
        ("report['optimized_circuit_parameters']==['w_plus','inhibition_scale']","report['optimized_circuit_parameters']==[]"),
        ("name in HEAD_ADDITIONS","name in DATA_ADDITIONS"),
        ("(Path(job['evidence_origin_manifest']).parent/name.removeprefix('human_evidence/'))","(Path(job['evidence_origin_manifest']).parent.parent/name)"),
        ("('evidence_inputs/','human_evidence/')","('evidence_inputs/','human_evidence/','coupling_evidence/')"),
        ("'Wang_context_GP_coverage'","'native_aware_coupling_coverage'"),
        ("adaptive_proposals_started=True","adaptive_proposals_started=False"),
    )
    verify=original
    for old,new in edits:
        if old not in verify:raise ValueError('Unknown independent verifier shape: '+old)
        verify=verify.replace(old,new)
    reverse=verify
    for old,new in reversed(edits):reverse=reverse.replace(new,old)
    if ast.dump(ast.parse(reverse),include_attributes=False)!=ast.dump(ast.parse(original),include_attributes=False):
        raise ValueError('A native numerical/CUDA/readout/coverage check changed')
    header='''"""Independent full-Wang collector: bounded human-prior input-link controls."""
import os
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[_name]='1'
import argparse,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.collect_locked_full_pilot import *
from tools.windows_artifact_inventory import WindowsArtifactInventory as Inventory
from tools.native_aware_inventory import ADDITIONS,CODE_ADDITIONS,DATA_ADDITIONS,PrivateSourceInventory,verify_evidence
from behavioral.research.native_aware_plan import reconstruct_plan,STAGE,DATA_PHASE,NATIVE_SEED,BACKEND
from behavioral.research.native_aware_validation import validate_rows,verify_old_anchor
from bridge.native_aware_capsule import EvidenceCapsule,EXTRA_MANIFEST_SHA256
from tools.vision_artifacts import _io_path
STAGES={STAGE:('native_aware_coupling_coverage',None)}
'''
    tail='''if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('jobs','state','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();r=collect(a.jobs,a.state,a.output)
    print(json.dumps(dict(status=r['status'],native_data_paths=r['native_data_paths'],errors=[e['errors'] for e in r['jobs']])))
    raise SystemExit(0 if r['status']=='verified' else 2)
'''
    out='\n\n'.join((header,parent,SCOPE,verify,COLLECT,tail))+'\n';ast.parse(out);return out.encode()
