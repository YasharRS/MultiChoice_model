"""Generate explicit-scope native reviewers, retaining qualified spike checks.

Run only during development, never against a running collector. Generation
fails if a documented source fragment no longer exists exactly once.
"""
from pathlib import Path
import ast
ROOT=Path(__file__).resolve().parents[1]


def replace_once(text,old,new):
    if text.count(old)!=1:raise ValueError('Review source fragment changed: '+old[:90])
    return text.replace(old,new)


def generate():
    text=(ROOT/'behavioral/research/input_compression_validation.py').read_text()
    text=text.replace('input_compression_gpu','human_bridge_gpu').replace('input_compression_plan','human_bridge_plan')
    start=text.index('def evidence(');end=text.index('def verify_old_anchor(',start)
    text=text[:start]+'''def validate_rows(rows,plan,policy):
    from behavioral.research.case_locked_readout import require_row_policy
    expected={(b['setting']['id'],i['index']):(b,s,i)
        for b in plan['batches'][3:] for s,i in enumerate(b['items']) if i is not None}
    seen=set();paths=set()
    for row in rows:
        if row['phase']!=DATA_PHASE:continue
        key=row['candidate'],row['index'];require(key in expected and key not in seen,'Unexpected or duplicate human-head path')
        b,slot,item=expected[key];require_row_policy(row,policy);p=row['physical_native_path']
        require(row['setting']==b['setting'] and row['batch']==b['index'] and row['slot']==slot==item['expected_slot']
            and row['repeat']==0 and row['split']=='test_noisy'
            and all(row[n]==item[n] for n in ('source_id','label','noise_level')),'Image/head/label/noise/slot differs')
        require(p['version']==1 and p['seed']==NATIVE_SEED==row['native_seed'] and p['batch']==b['index'] and p['slot']==slot,'Native stream differs')
        path=p['ref'],p['version'],p['batch'],p['slot'],p['seed']
        require(path not in paths,'Native path reused');paths.add(path);seen.add(key)
    require(seen==set(expected),'All qualified heads must cover all540images')
    return dict(status='verified',native_data_paths=len(paths),contexts=plan['coverage']['contexts'],
        noisy_images=540,native_repeats_per_image_per_head=1,full_presented_stimulus_coverage=True,
        final_R10_confirmation=False,fold_specific_pipeline=True,goal_complete=False)


'''+text[end:]
    text=text.replace('input_compression.json','human_bridge.json')
    text=text.replace('"""Independent deterministic input replay, exact slots and actual native-device proofs.',
        '"""Independent human-head path alignment and retained native-device proofs.')
    ast.parse(text);(ROOT/'behavioral/research/human_bridge_validation.py').write_text(text,encoding='utf-8')
    text=(ROOT/'tools/collect_input_compression.py').read_text()
    text=text.replace('from tools.build_input_compression_jobs import ADDITIONS','from tools.build_human_bridge_native import ADDITIONS')
    text=text.replace('from behavioral.research.input_compression_plan','from behavioral.research.human_bridge_plan')
    text=text.replace('from behavioral.research.input_compression_validation import evidence as independent_evidence,validate_rows,verify_old_anchor',
        'from behavioral.research.human_bridge_validation import validate_rows,verify_old_anchor\nfrom bridge.human_bridge_capsule import HumanBridgeEvidenceCapsule as EvidenceCapsule\nfrom tools.review_human_native_evidence import verify_evidence')
    start=text.index('def controlled_coupling_scope(');end=text.index('def verify(',start)
    text=text[:start]+'''def controlled_coupling_scope(job):
    require(job.get('current_human_bridge_R1') is True and job.get('current_trained_R10') is False
        and job.get('native_execution')=='two_gpu_human_bridge_v1' and job.get('required_GPU_workers')==2
        and job.get('native_seed')==NATIVE_SEED and job.get('recurrent_fitting') is False
        and job.get('snn_training') is False and job.get('human_data_uploaded') is False
        and job.get('human_supervised_connector') is True,'Explicit human-TRAIN full-Wang transfer required')
    parent=parent_job(job)
    for name in ('expected_checkpoint_sha256','snn_case_identity','decision_readout'):
        require(job[name]==parent[name],'Frozen native identity changed: '+name)
    require(job['native_plan']['reference_candidate']==parent['native_plan']['candidates'][0],'Reference changed')
    reg=job['human_bridge_registration'];require(sha(reg['path'])==reg['sha256'],'Preregistered transfer changed')
    require(read(reg['path'])==job['human_bridge_design'],'Transferred head/fallback design differs')
    require(sha(job['deployment_lock'])==job['deployment_lock_sha256']==job['evaluation_lock_sha256'],'Reference lock changed')
    return dict(scope='Human-TRAIN supervised, fold-specific full-Wang R1; no raw human upload',
        human_supervision_used=True,only_output_heads_changed=True,snn_training=False,goal_complete=False)


'''+text[end:]
    text=replace_once(text,"sha(base)==job['pilot_base_bundle_sha256']==job['bundle_assembly']['base_sha256']","sha(base)==job['pilot_base_bundle_sha256']")
    text=replace_once(text,"set(source['files'])==set(pm['files'])|set(ADDITIONS)|{'input_anchor/activity.npz'}",
        "set(source['files'])==set(pm['files'])|set(ADDITIONS)|{'input_anchor/activity.npz'}|{n for n in source['files'] if n.startswith('human_evidence/')}")
    text=replace_once(text,"if name.startswith('evidence_inputs/'):\n                    p=(portable/Path(name).relative_to('evidence_inputs')).resolve()",
        "if name.startswith(('evidence_inputs/','human_evidence/')):\n                    p=(portable/Path(name)).resolve()")
    text=replace_once(text,"capsule=EvidenceCapsule(portable,", "capsule=EvidenceCapsule(portable/'human_evidence',")
    text=replace_once(text,"summary['sensory_reconstruction']=sensory_reconstruction(job,capsule)",
        "summary['sensory_reconstruction']=verify_evidence(job,capsule)")
    text=replace_once(text,"independent_evidence(capsule.evidence(name,item),setting['input_compression'],item,task,capsule.classes)","capsule.evidence(name,item)")
    text=text.replace('input_compression.json','human_bridge.json').replace('input_compression_sha256','human_bridge_sha256')
    text=replace_once(text,"input_audit['spec']==setting['input_compression']", "input_audit['spec']==dict(evidence_case=name,mapping_sha256=case['mapping_sha256'])")
    text=text.replace('from behavioral.research.input_compression_validation import verify_parallel','from behavioral.research.human_bridge_validation import verify_parallel')
    text=text.replace("'behavioral/research/input_compression_gpu.py'","'behavioral/research/human_bridge_gpu.py'").replace("'behavioral/research/input_compression_plan.py'","'behavioral/research/human_bridge_plan.py'")
    start=text.index('def collect(')
    text=text[:start]+'''def collect(jobs,state,output):
    jobs,state,output=map(lambda p:Path(p).resolve(),(jobs,state,output))
    if output.exists():raise FileExistsError('Retain every independent review attempt')
    manifest=read(jobs);deployment=read(state)
    require(manifest['run_id']==deployment['run_id'] and len(manifest['jobs'])==1,'Exact single qualified transfer required')
    job=manifest['jobs'][0];output.mkdir(parents=True)
    entry=verify(job,deployment['jobs'][job['job']],state.parent,output)
    result=dict(schema='human_TRAIN_bridge_native_R1_bank_v1',run_id=manifest['run_id'],jobs_manifest=str(jobs),
        jobs_manifest_sha256=sha(jobs),deployment_sha256=sha(state),collector_sha256=sha(__file__),
        jobs=[entry],candidates=[],status='incomplete_or_invalid',goal_complete=False,independent_final_test=False)
    if entry['status']=='verified':
        rows=[json.loads(line) for line in Path(entry['endpoint_path']).read_text().splitlines() if line.strip()]
        for c in job['native_plan']['candidates']:
            selected=sorted([r for r in rows if r['phase']==DATA_PHASE and r['candidate']==c['id']],key=lambda r:r['index'])
            require(len(selected)==540 and {r['index'] for r in selected}==set(range(540)),'Missing qualified head images')
            path=output/(c['evidence_case']+'_endpoints.jsonl')
            with path.open('x',encoding='utf-8') as f:
                for r in selected:f.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\\n')
            reference=job['native_plan']['reference_candidate']['id'];h=str(job['decision_readout']['threshold_hz'])
            pref=entry['preferred_controls'][reference][h];bg=entry['background_crossings'][reference][h]
            result['candidates'].append(dict(task='3class',context=c['evidence_case'],candidate=c,endpoint_path=str(path),
                endpoint_sha256=sha(path),readout_eligible=bg<=1 and pref['eligible'],native_paths=540,
                native_repeats_per_image=1,final_R10_confirmation=False,fold_specific_head=True))
        result['status']='verified'
    write(output/'comparison.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('jobs','state','output'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();r=collect(a.jobs,a.state,a.output)
    print(json.dumps(dict(status=r['status'],jobs=[dict(ref=e['ref'],status=e['status'],errors=e['errors']) for e in r['jobs']])))
    raise SystemExit(0 if r['status']=='verified' else 2)
'''
    text=text.replace('"""Verify controlled sensory input with preserved full-native spike checks.',
        '"""Verify human-TRAIN supervised sensory heads with full-native spike checks.')
    ast.parse(text);(ROOT/'tools/collect_human_bridge_native.py').write_text(text,encoding='utf-8')


if __name__=='__main__':generate()
