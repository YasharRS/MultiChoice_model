"""Derive input-only hooks from the exact qualified variability executor.

The native build, neuron equations, per-device gates, actual-image spike replay,
concurrent-device checks and main execution flow stay text-identical. Only
sensory-hook imports and explicitly named input audit artifacts differ. The
independent input reconstruction uses the algebraic sum form of compression.
"""
from __future__ import annotations
import ast
import hashlib

PARENT_SHA256 = {
    'gpu': '39631a9076d74cb3b5f5f43d8fa542926c2a20b88cfabadf14a9e72d521405d9',
    'validation': 'bb6100ccfb7bd35117d8b4a919230a9ebb5b30dd4cc3d1001c50abbcb72e4733',
    'collector': 'ab308e9ee1e40cba08c7529beafbb68a2d438814867759394d9fc59d331dc880',
}


def derive(parent, kind):
    if kind not in PARENT_SHA256 or hashlib.sha256(parent).hexdigest() != PARENT_SHA256[kind]:
        raise ValueError('Exact qualified parent source required; no implicit native rewrite')
    text = parent.decode('utf-8')
    if kind == 'validation':
        tree = ast.parse(text); function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'evidence')
        replacement = '''def evidence(original,spec,item,task,classes):
    """Independent linear-algebra replay; no call to the producer transform."""
    mu=np.asarray(original,dtype=np.float64)
    if (set(spec)!={'contrast_fraction','gain_fraction'} or mu.shape!=(30,len(classes))
            or task not in ('3class','4class') or not np.isfinite(mu).all() or np.any(mu<0)):
        raise ValueError('Independent compression input identity differs')
    c,g=float(spec['contrast_fraction']),float(spec['gain_fraction'])
    if not 0<c<=1 or not 0<g<=1:raise ValueError('Independent compression domain differs')
    if c==1 and g==1:return mu.copy()
    common=(1-c)/len(classes)*np.sum(mu,axis=1,keepdims=True)
    return g*c*mu+g*common
'''
        lines = text.splitlines(keepends=True)
        text = ''.join(lines[:function.lineno-1]) + replacement + ''.join(lines[function.end_lineno:])
    for old, new in (('shared_variability', 'input_compression'),
                     ('sensory_variability.json', 'input_compression.json'),
                     ('input_variability_sha256', 'input_compression_sha256'),
                     ('input_variability_spec', 'input_compression_spec')):
        if old not in text and (kind == 'gpu' or old in ('shared_variability', 'sensory_variability.json')):
            raise ValueError('Qualified sensory hook marker disappeared: ' + old)
        text = text.replace(old, new)
    if kind == 'collector':
        for old, new in (('current_variability_R1', 'current_compression_R1'),
                         ("'sensory_variability'", "'input_compression'"),
                         ('variability_design', 'compression_design'),
                         ('variability_registration', 'compression_registration'),
                         ('input_variability_coverage', 'input_compression_coverage')):
            if old not in text:
                raise ValueError('Qualified collector scope marker disappeared: ' + old)
            text = text.replace(old, new)
    if kind == 'gpu':
        text = text.replace('Full native Wang with explicitly declared input-variability hooks.',
                            'Full native Wang with declared deterministic input-compression hooks.')
    elif kind == 'validation':
        start, end = text.index('"""'), text.index('"""', 3) + 3
        text = text[:start] + '"""Independent deterministic input replay, exact slots and actual native-device proofs.\n\nDerived from the qualified input-variability verifier; all spike, physical\nclock, CPU/CUDA and concurrent-device checks are retained. Only the sensory\nreconstruction and explicit input audit artifact names change.\n"""' + text[end:]
    ast.parse(text)
    return text.encode('utf-8')
