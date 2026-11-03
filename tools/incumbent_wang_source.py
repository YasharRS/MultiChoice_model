"""Derive only input/plan/backend imports; all numerical functions unchanged."""
from pathlib import Path
import ast

ROUTES={
 'bridge.wang_bo_capsule_v2':'bridge.incumbent_wang_capsule',
 'behavioral.research.native_critic_wang_plan':'behavioral.research.incumbent_wang_plan',
 'behavioral.research.native_critic_wang_gpu':'behavioral.research.incumbent_wang_gpu',
 'behavioral.research.native_critic_wang_validation':'behavioral.research.incumbent_wang_validation',
}


def functions(raw):
    return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef)}


def derive(raw):
    new=raw
    for a,b in ROUTES.items():new=new.replace(a.encode(),b.encode())
    new=new.replace(b"BACKEND='two_gpu_native_Wang_critic_guided_GP_v29'",b"BACKEND='two_gpu_protected_incumbent_Wang_transfer_v29'")
    if functions(raw)!=functions(new):raise ValueError('A neuronal/stepping/save/replay/GPU/validation function changed')
    return new


if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]
    for kind in ('gpu','validation'):
        p=root/('behavioral/research/incumbent_wang_'+kind+'.py')
        if p.exists():raise FileExistsError('Preserve immutable generated source')
        p.write_bytes(derive((root/('behavioral/research/native_critic_wang_'+kind+'.py')).read_bytes()))
