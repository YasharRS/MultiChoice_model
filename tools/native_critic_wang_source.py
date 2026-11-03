"""Generate explicit pilot routing; qualified numerical/validation ASTs stay."""
import ast
from pathlib import Path
from behavioral.pilot.common import sha

ROUTES = {'behavioral.research.wang_bo_adaptive_plan': 'behavioral.research.native_critic_wang_plan',
          'behavioral.research.wang_bo_adaptive_gpu': 'behavioral.research.native_critic_wang_gpu',
          'behavioral.research.wang_bo_adaptive_validation': 'behavioral.research.native_critic_wang_validation'}


def functions(raw):
    return {n.name: ast.dump(n, include_attributes=False) for n in ast.parse(raw).body if isinstance(n, ast.FunctionDef)}


def derive(raw):
    new = raw
    for old, replacement in ROUTES.items():
        new = new.replace(old.encode(), replacement.encode())
    new = new.replace(b"BACKEND='two_gpu_native_Wang_factored_GP_v29'", b"BACKEND='two_gpu_native_Wang_critic_guided_GP_v29'")
    if functions(raw) != functions(new):
        raise ValueError('A qualified stepping, replay, saving, GPU or validation function changed')
    return new


def generate(root):
    root = Path(root)
    results = []
    for kind in ('gpu', 'validation'):
        source = root/('behavioral/research/wang_bo_adaptive_'+kind+'.py')
        target = root/('behavioral/research/native_critic_wang_'+kind+'.py')
        if target.exists():
            raise FileExistsError('Preserve every generated native source')
        target.write_bytes(derive(source.read_bytes()))
        results.append(dict(parent=str(source), parent_sha256=sha(source), derived=str(target), derived_sha256=sha(target)))
    return results


if __name__ == '__main__':
    import json
    print(json.dumps(generate(Path(__file__).resolve().parents[1])))
