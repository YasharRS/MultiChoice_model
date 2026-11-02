"""Derive only the capsule/plan hooks from a qualified full-Wang executor."""
import ast
import hashlib

PARENT = '753fb0daaa554245875cf61165e1796adca564ee36ed39dc0fc54938d642212e'


def derive_gpu(raw):
    if hashlib.sha256(raw).hexdigest() != PARENT:
        raise ValueError('Exact qualified input-control executor required')
    text = raw.decode('utf-8').replace('input_compression', 'human_bridge')
    marker = 'from bridge.evidence_capsule import EvidenceCapsule'
    if text.count(marker) != 1:
        raise ValueError('Expected one explicit capsule import')
    text = text.replace(marker, 'from bridge.human_bridge_capsule import HumanBridgeEvidenceCapsule as EvidenceCapsule')
    start, end = text.index('"""'), text.index('"""', 3)+3
    text = text[:start] + '"""Full2000-neuron Wang; explicit human-TRAIN-supervised sensory capsule.\n\nOnly capsule/plan hooks and input audit names differ from the qualified\ninput-control executor. Neuronal stepping, precision, old-input raw replay,\nper-device CPU/CUDA gates and concurrent execution checks are retained.\n"""' + text[end:]
    before, after = ast.parse(raw), ast.parse(text)
    for name in ('worker_environment','validate_counts','verify_old_anchor','merge_worker_results',
                 'physical_device','child','run_stage'):
        a = next(n for n in before.body if isinstance(n,ast.FunctionDef) and n.name == name)
        b = next(n for n in after.body if isinstance(n,ast.FunctionDef) and n.name == name)
        if ast.dump(a, include_attributes=False) != ast.dump(b, include_attributes=False):
            raise ValueError('Protected native executor function changed: '+name)
    return text.encode('utf-8')
