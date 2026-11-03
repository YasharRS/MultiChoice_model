"""Input-program repair only; every neuron function unchanged."""
import ast
from tools.wang_bo_source import derive_gpu as original_derive
def derive_gpu(raw):
    old=original_derive(raw);new=old.replace(b'bridge.wang_bo_capsule',b'bridge.wang_bo_capsule_v2')
    f=lambda text:{n.name:ast.dump(n,include_attributes=False) for n in ast.parse(text).body if isinstance(n,ast.FunctionDef)}
    if f(old)!=f(new):raise ValueError('Input repair changed a protected native function')
    return new

