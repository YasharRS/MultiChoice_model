"""Change native routing/metadata only; every qualified neuron function stays."""
import ast,hashlib
from pathlib import Path
PARENT_SHA256='421148a21de2e66d78e30ae149eab7d4b790e6495734a66e8711e125ecfbe67e'

def derive_gpu(raw):
    if hashlib.sha256(raw).hexdigest()!=PARENT_SHA256:raise ValueError('Verified initial native executor changed')
    new=raw
    for old,replacement in ((b'behavioral.research.wang_bo_plan',b'behavioral.research.wang_bo_adaptive_plan'),
        (b"BACKEND='two_gpu_native_Wang_BO_v29'",b"BACKEND='two_gpu_native_Wang_factored_GP_v29'"),
        (b'Full2000-neuron Wang; explicit human-TRAIN-supervised sensory capsule.',b'Full2000-neuron Wang; ownTRAIN GP parameters and frozen visual-only evidence.')):
        if new.count(old)!=1:raise ValueError('Expected qualified native routing missing')
        new=new.replace(old,replacement)
    functions=lambda text:{n.name:ast.dump(n,include_attributes=False) for n in ast.parse(text).body if isinstance(n,ast.FunctionDef)}
    if functions(raw)!=functions(new):raise ValueError('Protected neuron/step/save/replay/parallel function changed')
    return new

def generate(root):
    root=Path(root);worker=root/'behavioral/research/wang_bo_adaptive_gpu.py';validation=root/'behavioral/research/wang_bo_adaptive_validation.py'
    if worker.exists() or validation.exists():raise FileExistsError('Keep immutable derived adaptive sources')
    raw=derive_gpu((root/'behavioral/research/wang_bo_gpu_v2.py').read_bytes())
    checks=(root/'behavioral/research/wang_bo_validation_v2.py').read_bytes().replace(b'behavioral.research.wang_bo_gpu_v2',b'behavioral.research.wang_bo_adaptive_gpu').replace(b'behavioral.research.wang_bo_plan',b'behavioral.research.wang_bo_adaptive_plan')
    ast.parse(checks);worker.write_bytes(raw);validation.write_bytes(checks)
    return [str(worker),str(validation)]

if __name__=='__main__':print(generate(Path(__file__).resolve().parents[1]))
