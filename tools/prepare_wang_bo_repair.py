"""Create fresh corrective sources, retaining submitted v1 source bytes."""
from pathlib import Path
import ast,hashlib,json

def generate(root):
    root=Path(root);files={}
    source='''"""Input-program repair only; every neuron function unchanged."""
import ast
from tools.wang_bo_source import derive_gpu as original_derive
def derive_gpu(raw):
    old=original_derive(raw);new=old.replace(b'bridge.wang_bo_capsule',b'bridge.wang_bo_capsule_v2')
    f=lambda text:{n.name:ast.dump(n,include_attributes=False) for n in ast.parse(text).body if isinstance(n,ast.FunctionDef)}
    if f(old)!=f(new):raise ValueError('Input repair changed a protected native function')
    return new
'''
    files['tools/wang_bo_source_v2.py']=source
    namespace={};exec(compile(source,'registered_input_program_repair','exec'),namespace)
    files['behavioral/research/wang_bo_gpu_v2.py']=namespace['derive_gpu']((root/'behavioral/research/human_bridge_gpu.py').read_bytes()).decode()
    inventory=(root/'tools/wang_bo_inventory.py').read_text().replace('behavioral/research/wang_bo_gpu.py','behavioral/research/wang_bo_gpu_v2.py').replace('bridge/wang_bo_capsule.py','bridge/wang_bo_capsule_v2.py')
    files['tools/wang_bo_inventory_v2.py']=inventory
    builder=(root/'tools/build_wang_bo_jobs.py').read_text().replace('tools.wang_bo_inventory','tools.wang_bo_inventory_v2').replace('tools.wang_bo_source','tools.wang_bo_source_v2').replace('behavioral/research/wang_bo_gpu.py','behavioral/research/wang_bo_gpu_v2.py').replace('behavioral.research.wang_bo_gpu','behavioral.research.wang_bo_gpu_v2').replace('bridge.wang_bo_capsule','bridge.wang_bo_capsule_v2')
    builder=builder.replace("ledger=read(reg['prior_GPU_costs']['path'])", "repair_path=ROOT/'research/WANG_BO_TECHNICAL_REPAIR_20261103.json';repair=read(repair_path);cost_binding=repair['prior_GPU_costs'];ledger=read(cost_binding['path'])")
    builder=builder.replace("binding(reg['prior_GPU_costs']['path'])!=reg['prior_GPU_costs']", "binding(cost_binding['path'])!=cost_binding")
    builder=builder.replace("retained_cost_snapshot=reg['prior_GPU_costs']", "retained_cost_snapshot=cost_binding,bo_technical_repair=binding(repair_path),input_program_version=2,technical_parent_run_id='20261031t201300z-wang-bo-init-20261103t004009z'")
    files['tools/build_wang_bo_jobs_v2.py']=builder
    preflight=(root/'tools/preflight_wang_bo_initial.py').read_text().replace('tools.wang_bo_source','tools.wang_bo_source_v2').replace('tools.wang_bo_inventory','tools.wang_bo_inventory_v2').replace('bridge.wang_bo_capsule','bridge.wang_bo_capsule_v2').replace('behavioral/research/wang_bo_gpu.py','behavioral/research/wang_bo_gpu_v2.py')
    old="        for b in p['batches']:\n            if b['phase']!=DATA_PHASE:continue"
    new="""        for b in p['batches']:
            # Execute every actual packaged input program, including every
            # candidate/control/padded combination, not only the reference.
            ae,ag,av,ap,actual_schedule,aa=batch_input(cap,b,cfg)
            require(actual_schedule.shape==(30000,20,j['n_choices']) and np.all(actual_schedule[:500]==0) and np.all(actual_schedule[10500:]==0),'Actual candidate input clock/geometry differs')
            if b['phase']!=DATA_PHASE:continue
            expected_e=np.zeros_like(ae)
            for slot,item in enumerate(b['items']):
                if item is not None:expected_e[slot]=cap.evidence(b['setting']['evidence_case'],item)
            fraction=b['setting']['contrast']
            expected_e=fraction*expected_e+(1-fraction)*expected_e.mean(axis=2,keepdims=True)
            require(np.allclose(ae,expected_e,atol=1e-12,rtol=1e-12),'Actual candidate program differs from the registered mean-preserving formula')"""
    if preflight.count(old)!=1:raise ValueError('Expected input-program loop missing')
    preflight=preflight.replace(old,new).replace("new_fit_scores=0,new_remote_jobs=0,", "all_canonical_input_programs_executed=True,input_program_version=2,new_fit_scores=0,new_remote_jobs=0,")
    files['tools/preflight_wang_bo_initial_v2.py']=preflight
    validation=(root/'behavioral/research/wang_bo_validation.py').read_text().replace('behavioral.research.wang_bo_gpu','behavioral.research.wang_bo_gpu_v2')
    files['behavioral/research/wang_bo_validation_v2.py']=validation
    collector=(root/'tools/collect_wang_bo_initial.py').read_text().replace('tools.wang_bo_inventory','tools.wang_bo_inventory_v2').replace('behavioral.research.wang_bo_validation','behavioral.research.wang_bo_validation_v2').replace('behavioral/research/wang_bo_gpu.py','behavioral/research/wang_bo_gpu_v2.py')
    old="if not control:e=contrast(e,setting['contrast'])"
    new="if not control and setting['contrast']!=1.:e=setting['contrast']*e+(1-setting['contrast'])*e.mean(axis=2,keepdims=True)"
    if collector.count(old)!=1:raise ValueError('Expected legacy collector contrast call missing')
    collector=collector.replace(old,new)
    files['tools/collect_wang_bo_initial_v2.py']=collector
    monitor=(root/'tools/monitor_wang_bo_initial.py').read_text().replace('tools/monitor_wang_bo_initial.py','tools/monitor_wang_bo_initial_v2.py').replace('tools/collect_wang_bo_initial.py','tools/collect_wang_bo_initial_v2.py').replace('tools/wang_bo_inventory.py','tools/wang_bo_inventory_v2.py').replace('tools/wang_bo_source.py','tools/wang_bo_source_v2.py').replace('behavioral/research/wang_bo_validation.py','behavioral/research/wang_bo_validation_v2.py')
    files['tools/monitor_wang_bo_initial_v2.py']=monitor
    controller=(root/'tools/run_wang_bo_initial_stage.py').read_text()
    for a,b in (('tools/run_wang_bo_initial_stage.py','tools/run_wang_bo_initial_stage_v2.py'),('tools/monitor_wang_bo_initial.py','tools/monitor_wang_bo_initial_v2.py'),('tools/collect_wang_bo_initial.py','tools/collect_wang_bo_initial_v2.py'),('tools/wang_bo_inventory.py','tools/wang_bo_inventory_v2.py'),('tools/wang_bo_source.py','tools/wang_bo_source_v2.py'),('behavioral/research/wang_bo_validation.py','behavioral/research/wang_bo_validation_v2.py'),('behavioral/research/wang_bo_gpu.py','behavioral/research/wang_bo_gpu_v2.py'),('bridge/wang_bo_capsule.py','bridge/wang_bo_capsule_v2.py')):controller=controller.replace(a,b)
    files['tools/run_wang_bo_initial_stage_v2.py']=controller
    for n,s in files.items():
        if (root/n).exists():raise FileExistsError('Preserve corrective source')
        ast.parse(s)
    for n,s in files.items():
        if n=='behavioral/research/wang_bo_gpu_v2.py':
            # Preserve the qualified template's byte-level newline encoding;
            # text-mode Windows newline conversion is not an executor edit.
            (root/n).write_bytes(namespace['derive_gpu']((root/'behavioral/research/human_bridge_gpu.py').read_bytes()))
        else:(root/n).write_text(s+'\n',encoding='utf-8')
    return {n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in files}

if __name__=='__main__':print(json.dumps(generate(Path(__file__).resolve().parents[1])))
