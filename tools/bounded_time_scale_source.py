"""Explicit transport/scope changes; retained neural stepping is AST checked."""
import ast
from pathlib import Path

ROUTES={
 'behavioral.research.native_aware_plan':'behavioral.research.bounded_time_scale_plan',
 'behavioral.research.native_aware_gpu':'behavioral.research.bounded_time_scale_gpu',
 'behavioral.research.native_aware_validation':'behavioral.research.bounded_time_scale_native_validation',
}
EDITS=(
 ("BACKEND='two_gpu_bounded_native_aware_link_v29'","BACKEND='two_gpu_qualified_head_Wang_time_scale_v29'"),
 ("job.get('recurrent_fitting') is not False","job.get('recurrent_fitting') is not True"),
 ('recurrent_fitting=False,human_fitting=False','recurrent_fitting=True,human_fitting=False'),
 ('optimized_circuit_parameters=[]',"optimized_circuit_parameters=['excitatory_tau_ms','tau_nmda_ms']"),
 ("varied_sensory_parameters=['gain','contrast']","varied_sensory_parameters=[]"),
 ("'decision.extended_validation'","'behavioral.research.bounded_time_scale_validation'"),
)


def functions(raw):
    return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef)}


def derive_gpu(root):
    raw=(Path(root)/'behavioral/research/native_aware_gpu.py').read_text(encoding='utf-8-sig')
    result=raw
    for a,b in ROUTES.items():result=result.replace(a,b)
    for a,b in EDITS:
        if a not in result:raise ValueError('Unknown retained GPU source shape: '+a)
        result=result.replace(a,b)
    reverse=result
    for a,b in reversed(EDITS):reverse=reverse.replace(b,a)
    for a,b in reversed(list(ROUTES.items())):reverse=reverse.replace(b,a)
    if functions(reverse)!=functions(raw):raise ValueError('A neural/save/replay function changed')
    end=result.index('"""',3)+3
    result='"""Full Wang intrinsic time-scale controls on a frozen qualified human-TRAIN input.\n\nOnly declared runtime parameter values, validation coverage and scope hooks\nchange; neuronal stepping, input evidence, precision and physical replay stay fixed.\n"""'+result[end:]
    return result.encode('utf-8')


EXTRA_VALIDATION='''

def verify_parallel(inv,job,plan,cfg,cpu,code):
    retained=_verify_parallel_retained(inv,job,plan,cfg,cpu,code)
    from behavioral.research.bounded_time_scale_validation import parameter_cases
    relative=job['time_scale_CPU_reference']['relative_directory']+'/'
    source_report=inv.get(code+relative+'report.json')
    require(sha(source_report)==job['time_scale_CPU_reference']['manifest_sha256'],'New-value CPU proof changed')
    reference=inv.json(code+relative+'report.json')
    params={n:[p.to_dict() for p in values] for n,values in parameter_cases().items()}
    require(reference['parameter_cases']==params and reference['source_hashes']==cpu['source_hashes'],'Declared physical cases differ')
    checks={}
    for gpu in (0,1):
        worker=inv.json('human_outputs/parallel_workers/gpu'+str(gpu)+'/result.json')
        gate_path='human_outputs/'+worker['gate_path']+'/'
        gate=inv.json(gate_path+'report.json')
        require(gate['schema']=='registered_time_scale_full_neuron_gpu_v29'
            and gate['CPU_reference_sha256']==sha(source_report)
            and gate['validation_driver_sha256']==sha(inv.get(code+'behavioral/research/bounded_time_scale_validation.py'))
            and gate['parameter_cases']==params and set(gate['cases'])==set(params),
            'Exact original-plus-new per-device CUDA proof required')
        checked={}
        for name in params:
            spec=reference['cases']['3']['files'][name+'.npz']
            fixture=inv.get(code+relative+spec['path'])
            require(sha(fixture)==spec['sha256'],'New CPU snapshot changed')
            with np.load(fixture,allow_pickle=False) as a:left={n:a[n] for n in a.files}
            with np.load(inv.get(gate_path+name+'.npz'),allow_pickle=False) as a:right={n:a[n] for n in a.files}
            checked[name]=compare_snapshots(left,right)
            require(checked[name]['passed'] and gate['cases'][name]['passed'],'Independent new-value CPU/CUDA comparison failed')
        checks[str(gpu)]=checked
    retained['original_and_registered_time_scale_cpu_cuda']=checks
    retained['new_value_cases_per_device']=8
    return retained
'''


def derive_validation(root):
    raw=(Path(root)/'behavioral/research/native_aware_validation.py').read_text(encoding='utf-8-sig')
    result=raw
    for a,b in ROUTES.items():result=result.replace(a,b)
    if result.count('def verify_parallel(')!=1:raise ValueError('Unexpected retained parallel verifier')
    result=result.replace('def verify_parallel(','def _verify_parallel_retained(')
    reverse=result.replace('def _verify_parallel_retained(','def verify_parallel(')
    for a,b in reversed(list(ROUTES.items())):reverse=reverse.replace(b,a)
    if functions(reverse)!=functions(raw):raise ValueError('A retained physical or alignment check changed')
    result+=EXTRA_VALIDATION
    ast.parse(result)
    return result.encode('utf-8')


if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]
    for filename,derive in (('bounded_time_scale_gpu.py',derive_gpu),('bounded_time_scale_native_validation.py',derive_validation)):
        with (root/'behavioral/research'/filename).open('xb') as stream:stream.write(derive(root))
        print(filename)
