"""Derive paired-input repeat worker/validator without changing native child."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.class_shared_coupling_source import replace_once
from tools.incumbent_repeat_sources import verify as verify_static
from tools.joint_intrinsic_source import _function


def worker(root):
    s=(Path(root)/'behavioral/research/incumbent_repeat_gpu.py').read_text(encoding='utf-8')
    for suffix in ('input','plan'):
        s=s.replace('behavioral.research.incumbent_repeat_'+suffix,'behavioral.research.incumbent_repeat_compare_'+suffix)
    s=s.replace('two_gpu_incumbent_repeat_confirmation_v34','two_gpu_incumbent_repeat_compare_v34')
    s=s.replace('fixed_incumbent_additional_repeat_v34','fixed_incumbent_paired_precision_repeat_v34')
    s=replace_once(s,'from behavioral.research.incumbent_repeat_compare_input import verify_current_anchor',
        'from behavioral.research.incumbent_repeat_compare_input import verify_current_anchor,verify_variance_anchor\n'
        'from behavioral.research.incumbent_repeat_compare_plan import VARIANCE_ANCHOR_PHASE')
    s=replace_once(s,"    write(Path(folder)/'batch.json',metadata);return metadata",
        "    if batch['phase']==VARIANCE_ANCHOR_PHASE:\n"
        "        proof=verify_variance_anchor(raw,e,gain,job)\n"
        "        path=Path(folder)/'variance_R0_verification.json';write(path,proof)\n"
        "        metadata['artifacts'][path.name]=dict(bytes=path.stat().st_size,sha256=sha(path))\n"
        "    write(Path(folder)/'batch.json',metadata);return metadata")
    return s.encode()


def validation(root):
    s=(Path(root)/'behavioral/research/incumbent_repeat_validation.py').read_text(encoding='utf-8')
    for suffix in ('gpu','plan'):
        s=s.replace('behavioral.research.incumbent_repeat_'+suffix,'behavioral.research.incumbent_repeat_compare_'+suffix)
    s=replace_once(s,"len(streams)==plan['coverage']['noisy_images']",
        "len(streams)==plan['coverage']['noisy_images']*len(plan['candidates'])")
    s=replace_once(s,'native_repeats_per_image=1,','native_repeats_per_image_per_condition=1,native_conditions_per_image=2,')
    return s.encode()


def collector(root):
    s=(Path(root)/'tools/collect_incumbent_repeat.py').read_text(encoding='utf-8')
    for suffix in ('input','plan','validation','contract'):
        s=s.replace('behavioral.research.incumbent_repeat_'+suffix,'behavioral.research.incumbent_repeat_compare_'+suffix)
    s=s.replace('DATA_PHASE,PARENT_PHASE,CURRENT_PHASE','DATA_PHASE,PARENT_PHASE,CURRENT_PHASE,VARIANCE_ANCHOR_PHASE')
    s=s.replace("job['incumbent_repeat_design']","job['incumbent_repeat_compare_design']")
    s=s.replace('from tools.kaggle_parallel_vision import write_json',
        'from tools.kaggle_parallel_vision import write_json\n'
        'from behavioral.research.goal32_native_objective import bound\n'
        'from tools.review_incumbent_repeat_compare_nominal import verify_prior_nominal')
    s=replace_once(s,"    output.mkdir(parents=True);results=[];entries=[]",
        "    require(len(manifest['jobs'])==2 and {j['incumbent_repeat_compare_design']['static_design']['repeat'] for j in manifest['jobs']}=={1,2},'Exactly two registered paired repeat jobs required')\n"
        "    registration=bound(design['registration']);nominal=verify_prior_nominal(registration)\n"
        "    output.mkdir(parents=True);results=[];entries=[]\n"
        "    nominal_path=output/'prior_a1p5_nominal_controls.json';write_json(nominal_path,nominal);nominal_binding=bind(nominal_path)")
    s=replace_once(s,'        plan=reconstruct_plan(job,capsule)',
        "        plan=reconstruct_plan(job,capsule)\n"
        "        require(plan['candidates'][1]==nominal['candidate'] and job['decision_readout']==nominal['decision_readout'],'Reused a1.5 controls differ from executed condition/readout')")
    s=replace_once(s,'rows=[];controls={};parent_proof=None;current_proof=None',
        'rows=[];controls={};parent_proof=None;current_proof=None;variance_proof=None')
    s=replace_once(s,'        parallel=verify_parallel(inv,job,plan,cfg,reference,code)',
        "        require(all(any(p==candidate['circuit'] for parameters in reference['parameter_cases'].values() for p in parameters) for candidate in plan['candidates']),'Each fixed a1/a1.5 physical circuit needs an exact CPU fixture case')\n"
        '        parallel=verify_parallel(inv,job,plan,cfg,reference,code)')
    marker='                rates=causal_rates(counts,dt_ms=.1,pool_size=240,window_ms=50.)'
    s=replace_once(s,marker,
        "                if batch['phase']==VARIANCE_ANCHOR_PHASE:\n"
        "                    ps=job['repeat_compare_variance_anchor']\n"
        "                    require(sha(inv.get(code+ps['relative_path']))==ps['sha256'],'Measured a1.5 R0 anchor bytes changed')\n"
        "                    with np.load(inv.get(code+ps['relative_path']),allow_pickle=False) as z: fixed={n:z[n] for n in z.files}\n"
        "                    variance_proof=dict(status='verified',anchor_sha256=ps['sha256'],checks=compare_fixed_parent(fixed,raw,e,gain),source_ref=ps['ref'],source_version=1,source_batch=ps['batch'],technical_anchor_not_a_scored_new_trial=True,precision_condition=1.5)\n"
        "                    require(inv.json(path+'variance_R0_verification.json')==variance_proof,'Measured a1.5 R0 input/count/raster replay differs')\n"+marker)
    start=s.index("        paths=validate_rows(rows,plan,job['decision_readout'])")
    stop=s.index('    expected=sum(',start)
    replacement='''        paths=validate_rows(rows,plan,job['decision_readout'])
        require(parent_proof is not None and current_proof is not None and variance_proof is not None,
            'Original fixed-parent/currenta1/currenta1.5 native replays are all required')
        for condition,point in zip(('a1','a1p5'),plan['candidates']):
            selected=[r for r in rows if r['phase']==DATA_PHASE and r['candidate']==point['id']]
            require(len(selected)==720 and {r['index'] for r in selected}==set(range(720)),
                'Every locked condition needs all720 actual additional paths')
            path=output/(job['job']+'_'+condition+'_endpoints.jsonl')
            with path.open('x',encoding='utf-8') as stream:
                for row in selected:stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\\n')
            if condition=='a1':
                background=controls['background_crossings'];preferred=controls['preferred']
                provenance=dict(scope='current_job_replay_of_same_nominal_streams',job=job['job'],
                    actual_control_executions=40,new_independent_controls=0)
            else:
                background=nominal['background_crossings'];preferred=nominal['preferred_control']
                provenance=dict(scope='reused_verified_prior_a1p5_R0_nominal_controls',proof=nominal_binding,
                    reused_control_paths=40,new_independent_controls=0,new_native_paths=0)
            eligible=background<=1 and preferred['eligible']
            results.append(dict(task=task,context='source_0',job=job['job'],condition=condition,candidate=point,
                actual_model_identity=point['id'],endpoint_path=str(path),endpoint_sha256=sha(path),
                native_paths=720,image_indices=list(range(720)),native_repeats_per_image_per_condition=1,
                registered_additional_repeat=plan['additional_repeat'],native_conditions_in_job=2,
                readout_eligible=eligible,background_crossings=background,preferred_control=preferred,
                nominal_control_provenance=provenance,human_supervised_connector=True,
                sensory_event_scale=point['circuit']['sensory_event_scale'],connector_weights_changed=False,
                intrinsic_parameters_changed=False,full_presented_stimulus_coverage=True,final_R10_confirmation=False))
        entries.append(dict(job=job['job'],fixed_parent_anchor=parent_proof,current_input_anchor=current_proof,
            variance_input_anchor=variance_proof,status='verified',inventory=bind(inv.path),parallel=parallel,
            old_anchor=old_anchor,published_files=len(inv.files),native_data_paths=paths['native_data_paths']))
'''
    s=s[:start]+replacement+s[stop:]
    s=s.replace('verified_incumbent_additional_repeat_bank_v34','verified_incumbent_paired_precision_additional_repeat_bank_v34')
    s=replace_once(s,'native_data_paths=expected,new_human_fits=0,',
        'native_data_paths=expected,prior_a1p5_nominal_controls=nominal_binding,new_independent_reused_controls=0,new_human_fits=0,')
    return s.encode()


def verify(root):
    root=Path(root);verify_static(root)
    for name,fn in (
        ('behavioral/research/incumbent_repeat_compare_gpu.py',worker),
        ('behavioral/research/incumbent_repeat_compare_validation.py',validation),
        ('tools/collect_incumbent_repeat_compare.py',collector)):
        if (root/name).read_bytes()!=fn(root):raise ValueError('Undeclared comparative adapter change: '+name)
    old=(root/'behavioral/research/incumbent_repeat_gpu.py').read_text(encoding='utf-8');new=worker(root).decode()
    for name in ('worker_environment','validate_counts','verify_old_anchor','merge_worker_results','physical_device','child'):
        if _function(old,name)!=_function(new,name):raise ValueError('Frozen numerical child changed: '+name)
    return dict(status='verified_paired_precision_repeat_input_hooks_only',numerical_child_AST_unchanged=True,
        scientific_collector_available=True,source_adapters_complete=True,execution_ready=False,
        remaining='Independent comparative preflight/storage/source registration still required before any submission')


def materialize(root):
    root=Path(root)
    for name,fn in (
        ('behavioral/research/incumbent_repeat_compare_gpu.py',worker),
        ('behavioral/research/incumbent_repeat_compare_validation.py',validation),
        ('tools/collect_incumbent_repeat_compare.py',collector)):
        path=root/name;raw=fn(root)
        if path.exists() and path.read_bytes()!=raw:raise ValueError('Preserve existing different comparative adapter')
        if not path.exists():path.write_bytes(raw)
    return verify(root)


if __name__=='__main__':print(materialize(ROOT))
