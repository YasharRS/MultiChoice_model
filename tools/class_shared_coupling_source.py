"""Auditable new input hooks; retain the proven full native numerical executor."""
from pathlib import Path
from tools.joint_intrinsic_source import verify_retained_implementation as verify_parent, _function


def replace_once(text,old,new):
    if text.count(old)!=1:raise ValueError('Unexpected retained source hook: '+old[:100])
    return text.replace(old,new)


def derive_worker(root):
    root=Path(root);verify_parent(root)
    s=(root/'behavioral/research/joint_intrinsic_image_gpu.py').read_text(encoding='utf-8')
    s=s.replace('behavioral.research.joint_intrinsic_image_plan','behavioral.research.class_shared_coupling_plan')
    s=replace_once(s,'from bridge.synaptic_image_capsule import batch_input',
        'from behavioral.research.class_shared_coupling_input import batch_input,metadata_capsule,verify_fixed_parent\nfrom behavioral.research.class_shared_coupling_plan import PARENT_PHASE')
    s=s.replace('two_gpu_six_intrinsic_full_noisy_v30','two_gpu_class_shared_coupling_v33')
    s=s.replace('six_intrinsic_native_runtime_v30','class_shared_transfer_fixed_intrinsic_v33')
    s=replace_once(s,"job.get('recurrent_fitting') is not True", "job.get('recurrent_fitting') is not False or job.get('coupling_fitting') is not True")
    s=replace_once(s,'recurrent_fitting=True,human_fitting=False',
        'recurrent_fitting=False,coupling_fitting=True,human_fitting=False')
    s=replace_once(s,'varied_sensory_parameters=[]',"varied_sensory_parameters=['mix','gain','temporal_tilt']")
    s=replace_once(s,'metadata=preserved_save(folder,batch,raw,e,gain,valid,parameters,capsule,cfg,job)',
        'metadata=preserved_save(folder,batch,raw,e,gain,valid,parameters,metadata_capsule(capsule,batch),cfg,job)')
    s=replace_once(s,"    write(Path(folder)/'batch.json',metadata);return metadata",
        "    if batch['phase']==PARENT_PHASE:\n"
        "        proof=verify_fixed_parent(raw,e,gain,job)\n"
        "        parent_path=Path(folder)/'fixed_parent_verification.json';write(parent_path,proof)\n"
        "        metadata['artifacts'][parent_path.name]=dict(bytes=parent_path.stat().st_size,sha256=sha(parent_path))\n"
        "    write(Path(folder)/'batch.json',metadata);return metadata")
    return s.encode('utf-8')


def derive_validation(root):
    s=(Path(root)/'behavioral/research/joint_intrinsic_image_validation.py').read_text(encoding='utf-8')
    return s.replace('behavioral.research.joint_intrinsic_image_gpu','behavioral.research.class_shared_coupling_gpu').replace(
        'behavioral.research.joint_intrinsic_image_plan','behavioral.research.class_shared_coupling_plan').encode('utf-8')


def derive_collector(root):
    s=(Path(root)/'tools/collect_joint_intrinsic_images.py').read_text(encoding='utf-8')
    s=s.replace('from bridge.synaptic_image_capsule import batch_input',
        'from behavioral.research.class_shared_coupling_input import batch_input,metadata_capsule,compare_fixed_parent')
    s=s.replace('behavioral.research.joint_intrinsic_image_plan','behavioral.research.class_shared_coupling_plan')
    s=s.replace('behavioral.research.joint_intrinsic_image_validation','behavioral.research.class_shared_coupling_validation')
    s=s.replace('from behavioral.research.class_shared_coupling_plan import load_capsule,reconstruct_plan,DATA_PHASE',
        'from behavioral.research.class_shared_coupling_plan import load_capsule,reconstruct_plan,DATA_PHASE,PARENT_PHASE')
    s=s.replace('from behavioral.research.goal32_native_objective import NATIVE_SOURCES',
        'from behavioral.research.class_shared_coupling_contract import SOURCE_CONTRACT as NATIVE_SOURCES')
    s=s.replace("job['joint_intrinsic_design']","job['class_shared_coupling_design']")
    old="""        if task=='3class':
            base_directory=read(caproot/'manifest.json')['reference_directory']
            local_roots[base_directory+'/']=caproot.parent/base_directory
"""
    new="""        parent_directory=read(caproot/'manifest.json')['parent']['directory']
        local_roots[parent_directory+'/']=caproot.parent/parent_directory
        if task=='3class':
            base_directory=read(caproot.parent/parent_directory/'manifest.json')['reference_directory']
            local_roots[base_directory+'/']=caproot.parent/base_directory
"""
    s=replace_once(s,old,new)
    s=s.replace("('evidence_inputs/','human_evidence/','coupling_evidence/')",
        "('evidence_inputs/','human_evidence/','coupling_evidence/','class_shared_evidence/')")
    s=replace_once(s,"rows=[];controls={}","rows=[];controls={};parent_proof=None")
    s=replace_once(s,"capsule.cases[batch['setting']['evidence_case']]['mapping_sha256']",
        "metadata_capsule(capsule,batch).cases[batch['setting']['evidence_case']]['mapping_sha256']")
    marker="                rates=causal_rates(counts,dt_ms=.1,pool_size=240,window_ms=50.)"
    extra="""                if batch['phase']==PARENT_PHASE:
                    ps=job['parent_anchor']
                    require(ps==plan['parent']['anchor'] and sha(inv.get(code+ps['relative_path']))==ps['sha256'],
                        'Fixed parent fixture ownership differs')
                    with np.load(inv.get(code+ps['relative_path']),allow_pickle=False) as z:
                        fixed={n:z[n] for n in z.files}
                    check=compare_fixed_parent(fixed,raw,e,gain)
                    parent_proof=dict(status='verified',anchor_sha256=ps['sha256'],checks=check,
                        source_ref=ps['ref'],source_version=1,source_batch=ps['batch'],
                        technical_anchor_not_a_scored_new_trial=True)
                    require(inv.json(path+'fixed_parent_verification.json')==parent_proof,
                        'Worker fixed-parent raw input/count/raster proof differs')
"""
    s=replace_once(s,marker,extra+marker)
    s=replace_once(s,"kinetic_point=plan['point']", "coupling_point=plan['point']")
    s=replace_once(s,"unit_point=plan['point']['unit_point']", "parameters=plan['point']['parameters']")
    s=replace_once(s,"connector_weights_changed=False,full_presented_stimulus_coverage=True",
        "connector_weights_changed=True,intrinsic_parameters_changed=False,full_presented_stimulus_coverage=True")
    s=replace_once(s,"results.append(entry);entries.append(dict(job=job['job']",
        "require(parent_proof is not None,'Actual fixed-parent replay missing')\n        results.append(entry);entries.append(dict(job=job['job'],fixed_parent_anchor=parent_proof")
    s=s.replace("schema='verified_six_intrinsic_full_noisy_R1_v30'", "schema='verified_class_shared_coupling_full_noisy_R1_v33'")
    return s.encode('utf-8')


def verify(root):
    root=Path(root);verify_parent(root)
    new=(root/'behavioral/research/class_shared_coupling_gpu.py').read_bytes()
    if new!=derive_worker(root):raise ValueError('Undeclared shared-transfer executor modification')
    old=(root/'behavioral/research/joint_intrinsic_image_gpu.py').read_text(encoding='utf-8')
    for name in ('worker_environment','validate_counts','verify_old_anchor','merge_worker_results','physical_device','child'):
        if _function(new.decode(),name)!=_function(old,name):
            raise ValueError('Retained physical stepping/replay changed: '+name)
    validation=(root/'behavioral/research/class_shared_coupling_validation.py').read_bytes()
    if validation!=derive_validation(root):raise ValueError('Undeclared parallel/spike verifier modification')
    if (root/'tools/collect_class_shared_coupling.py').read_bytes()!=derive_collector(root):
        raise ValueError('Undeclared new capsule/identity collection change')
    return dict(status='verified_separate_shared_transfer_hooks_only',native_child_AST='exact_unchanged',
        CPU_CUDA_old_anchor_two_device_concurrency_proofs='exact_unchanged',
        extra_gate='actual fixed parent input/count/raster replay',
        unit_tests_are_not_actual_CUDA_qualification=True)
