"""Change only declared circuit/input dispatch; retain native stepping/replay ASTs."""
import ast
from pathlib import Path

EDITS = (
    ('from bridge.native_aware_capsule import batch_input',
     'from bridge.nmda_charge_capsule import batch_input'),
    ('from bridge.native_aware_capsule import EvidenceCapsule',
     'from behavioral.research.nmda_charge_image_plan import load_capsule as EvidenceCapsule'),
    ('behavioral.research.bounded_time_scale_plan', 'behavioral.research.nmda_charge_image_plan'),
    ('behavioral.research.bounded_time_scale_gpu', 'behavioral.research.nmda_charge_image_gpu'),
    ('behavioral.research.bounded_time_scale_validation', 'decision.nmda_charge_validation'),
    ('from decision.extended import build_extended_network',
     'from decision.nmda_charge import build_extended_network'),
    ("BACKEND='two_gpu_qualified_head_Wang_time_scale_v29'",
     "BACKEND='two_gpu_NMDA_area75_frozen_input_v29'"),
    ("'extended_runtime_v2'", "'nmda_conductance_runtime_v29'"),
    ("optimized_circuit_parameters=['excitatory_tau_ms','tau_nmda_ms']",
     "optimized_circuit_parameters=job['changed_parameters']"),
)


def functions(raw):
    return {n.name: ast.dump(n, include_attributes=False) for n in ast.parse(raw).body
            if isinstance(n, ast.FunctionDef)}


def derive(root):
    raw = (Path(root)/'behavioral/research/bounded_time_scale_gpu.py').read_text(encoding='utf-8-sig')
    result = raw
    applied = []
    for old, new in EDITS:
        if old not in result:
            # The self-module name occurs only as __name__ in retained workers.
            if old.endswith('bounded_time_scale_gpu'):
                continue
            raise ValueError('Retained executor shape changed: '+old)
        result = result.replace(old, new)
        applied.append((old, new))
    reverse = result
    for old, new in reversed(applied):
        reverse = reverse.replace(new, old)
    if functions(reverse) != functions(raw):
        raise ValueError('Undeclared neuronal stepping/save/replay change')
    end = result.index('"""', 3)+3
    result = ('"""Full2000-neuron area-matched NMDA test on frozen current image evidence.\n'
              'The declared circuit/input interfaces differ; stepping, precision,\n'
              'raw-image anchor, physical isolation and saving logic are retained.\n"""'+result[end:])
    return result.encode('utf-8')


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    with (root/'behavioral/research/nmda_charge_image_gpu.py').open('xb') as stream:
        stream.write(derive(root))
