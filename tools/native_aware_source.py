"""Transport only: input capsule, plan and backend, never native equations."""
import ast

ROUTES={
    'bridge.incumbent_wang_capsule':'bridge.native_aware_capsule',
    'behavioral.research.incumbent_wang_plan':'behavioral.research.native_aware_plan',
    'behavioral.research.incumbent_wang_gpu':'behavioral.research.native_aware_gpu',
    'behavioral.research.incumbent_wang_validation':'behavioral.research.native_aware_validation',
}
SCOPE_METADATA=(
    (b"job.get('recurrent_fitting') is not True",b"job.get('recurrent_fitting') is not False"),
    (b'recurrent_fitting=True,human_fitting=False',b'recurrent_fitting=False,human_fitting=False'),
    (b"optimized_circuit_parameters=['w_plus','inhibition_scale']",b'optimized_circuit_parameters=[]'),
)


def functions(raw):
    return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef)}


def derive(raw):
    output=raw
    for a,b in ROUTES.items():output=output.replace(a.encode(),b.encode())
    output=output.replace(b"BACKEND='two_gpu_protected_incumbent_Wang_transfer_v29'",b"BACKEND='two_gpu_bounded_native_aware_link_v29'")
    for a,b in SCOPE_METADATA:output=output.replace(a,b)
    reverse=output.replace(b"BACKEND='two_gpu_bounded_native_aware_link_v29'",b"BACKEND='two_gpu_protected_incumbent_Wang_transfer_v29'")
    for a,b in reversed(SCOPE_METADATA):reverse=reverse.replace(b,a)
    for a,b in reversed(list(ROUTES.items())):reverse=reverse.replace(b.encode(),a.encode())
    if functions(reverse)!=functions(raw):raise ValueError('A numerical/native stepping/replay/validation function changed')
    return output
