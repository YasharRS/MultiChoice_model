"""Derive sensory hooks from the exact qualified input-control infrastructure.

Native neuron build, precision, fixtures, old-spike replay and concurrent GPU
gates stay unchanged. Changes are explicit new plan/input hooks and scope.
"""
import ast
import hashlib

PARENTS = {
    'gpu': ('behavioral/research/input_compression_gpu.py', '753fb0daaa554245875cf61165e1796adca564ee36ed39dc0fc54938d642212e'),
    'plan': ('behavioral/research/input_compression_plan.py', '90f52f20d77bf6532d865fe973705cb8da1c09d9a29f98c3340daaeec4e48146'),
    'validation': ('behavioral/research/input_compression_validation.py', 'a07a0fa5070aba9e3bbc6f0de82e63c103e656a322a9cb88e474e4367000e031'),
    'collector': ('tools/collect_input_compression.py', 'f53cade4d1787459e9809aaf98d4987b745804f5a34b31b4c2a564601fdae879'),
    'builder': ('tools/build_input_compression_jobs.py', 'bb6827570b8bda823df27bd26a088a3e555fdbb0322e4f4862107626632f01de'),
}


def replace_function(text, name, replacement):
    node = next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == name)
    lines = text.splitlines(keepends=True)
    return ''.join(lines[:node.lineno-1]) + replacement.rstrip() + '\n' + ''.join(lines[node.end_lineno:])


def swap(text, old, new):
    if old not in text:
        raise ValueError('Qualified source marker missing: ' + old[:100])
    return text.replace(old, new)


def derive(raw, kind):
    if hashlib.sha256(raw).hexdigest() != PARENTS[kind][1]:
        raise ValueError('Exact qualified parent required')
    text = raw.decode('utf-8')
    for old, new in [('input_compression', 'input_reliability'), ('InputCompression', 'InputReliability'),
                     ('compression_', 'reliability_'), ('INPUT_COMPRESSION', 'INPUT_RELIABILITY')]:
        text = text.replace(old, new)
    if kind == 'plan':
        start = text.index('IDENTITY = '); end = text.index('\n\ndef input_setting', start)
        text = text[:start] + "IDENTITY = dict(condition='unchanged', absolute_sigma=0.)\nSETTINGS = {\n    '3class': [dict(condition=c, absolute_sigma=0.) for c in ('cumulative', 'ramp')],\n    '4class': [dict(condition=c, absolute_sigma=1.) for c in ('absolute_trial', 'absolute_mean')],\n}\n" + text[end:]
        text = replace_function(text, 'input_setting', '''def input_setting(candidate, spec):
    spec = checked_spec(spec); result = deepcopy(candidate)
    if any(n in result for n in ('input_reliability','input_compression','sensory_variability')):
        raise ValueError('Do not nest sensory families')
    result.update(id='ir-' + spec['condition'], input_reliability=spec)
    return result
''')
        text = text.replace('deterministic_input_reliability', 'causal_input_reliability')
        text = text.replace('No new sensory randomness.', 'Absolute per-trial noise uses source/class/repeat semantic streams, paired with prior relative-noise draws; deterministic controls add no draws.')
    if kind == 'validation':
        text = replace_function(text, 'evidence', INDEPENDENT_EVIDENCE)
    if kind == 'collector':
        text = swap(text, 'len(manifest[\'jobs\'])==5', "len(manifest['jobs'])==4")
        text = text.replace('Exact five-job controlled pilot required', 'Exact four-job sensory-reliability pilot required')
        text = swap(text, 'require(len(seen)==3,', 'require(len(seen)==2,')
        text = text.replace('All three preregistered new input conditions required', 'Both preregistered task-specific conditions required')
        text = swap(text, 'independent_evidence(capsule.evidence(name,item),setting[\'input_reliability\'],item,task,capsule.classes)',
            "independent_evidence(capsule.evidence(name,item),setting['input_reliability'],item,task,capsule.classes,case['positive_scale95'])")
    if kind == 'builder':
        text = swap(text, 'from tools.input_reliability_source import derive', 'from tools.input_reliability_source import derive')
        start = text.index('ADDITIONS = '); end = text.index('\n\ndef source_overlay', start)
        text = text[:start] + "ADDITIONS = ('behavioral/research/input_reliability_plan.py', 'behavioral/research/input_reliability_gpu.py',\n             'bridge/input_reliability_capsule.py', 'behavioral/research/sensory_variability.py')\nASSIGNMENTS = (('3class', (0,), 'yasharrs', 'yasharrs'), ('3class', (1,), 'yshahir', 'yshahir'),\n    ('4class', (0,), 'yasharrshahir', 'personal'), ('4class', (1,), 'aahm18766', 'aahm18766'))\n" + text[end:]
        text = swap(text, "derive((ROOT/'behavioral/research/shared_variability_gpu.py').read_bytes(), 'gpu')", "derive((ROOT/'behavioral/research/input_compression_gpu.py').read_bytes(), 'gpu')")
        text = swap(text, "derive((ROOT/'tools/collect_shared_variability.py').read_bytes(), 'collector')", "derive((ROOT/'tools/collect_input_compression.py').read_bytes(), 'collector')")
        text = swap(text, "derive((ROOT/'behavioral/research/shared_variability_validation.py').read_bytes(), 'validation')", "derive((ROOT/'behavioral/research/input_compression_validation.py').read_bytes(), 'validation')")
        text = replace_function(text, 'checked_registration', CHECKED_REGISTRATION)
        text = text.replace("'-input-cmp-'", "'-input-rel-'").replace("f'wang-cmp-", "f'wang-rel-")
        text = text.replace('scientific_conditions=6', 'scientific_conditions=4')
        text = text.replace("varied_sensory_dimensions=['contrast_fraction', 'gain_fraction']", "varied_sensory_dimensions=['causal_evidence_integration_or_TRAIN_scaled_population_noise']")
        text = text.replace('Deterministic input compression / full Wang / paired R1', 'Causal accumulation or absolute population noise / full Wang / paired R1')
        text = text.replace('Registered small deterministic contrast/gain compression control after the weak/rejected shared-input-variability branch', 'Registered task-specific causal-evidence and absolute-noise controls after frozen-evidence localization and conservative smoothing falsification')
        text = text.replace('Explicit deterministic class-symmetric sensory contrast/gain compression only;', 'Explicit causal evidence integration or absolute TRAIN-scaled population noise only;')
        text = text.replace('Deterministic input-contrast control', 'Causal integration and input-reliability controls')
        text = text.replace('Deterministic input-compression controls', 'Task-specific sensory-reliability controls')
        text = text.replace("operation='deterministic_input_reliability'", "operation='causal_input_reliability'")
    ast.parse(text)
    return text.encode('utf-8')


INDEPENDENT_EVIDENCE = '''def evidence(original,spec,item,task,classes,train_scale):
    """Independent matrix integration, scipy quantiles and density quadrature."""
    mu=np.asarray(original,dtype=np.float64);condition=spec['condition']
    if mu.shape!=(30,len(classes)) or not np.isfinite(mu).all() or np.any(mu<0) or not np.isfinite(train_scale) or train_scale<=0:
        raise ValueError('Invalid immutable input/scale')
    if condition=='unchanged':return mu.copy()
    if condition in ('cumulative','ramp'):
        edges=np.array([int(round(j*10000/30)) for j in range(31)])
        lengths=(edges[1:]-edges[:-1])/10000.
        if condition=='cumulative':return np.tril(np.ones((30,30)))@(lengths[:,None]*mu)
        return mu*np.array([edges[j+1]/10000. for j in range(30)])[:,None]
    sigma=float(spec['absolute_sigma'])*train_scale*(mu.sum(axis=1,keepdims=True)>0)
    if condition=='absolute_mean':
        out=mu.copy();scale=np.broadcast_to(sigma,mu.shape);active=(scale>0)&(mu<3*scale)
        nodes,weights=np.polynomial.legendre.leggauss(96)
        if np.any(active):
            m=mu[active];s=scale[active];lower=-m/s
            z=lower[:,None]+(nodes[None]+1)*(3-lower[:,None])/2
            out[active]=((m[:,None]+s[:,None]*z)*truncnorm.pdf(z,-3,3)*weights).sum(axis=1)*(3-lower)/2
        return out
    if condition!='absolute_trial':raise ValueError('Unknown registered condition')
    identity=dict(schema='population_shared_sensory_stream_v1',task=task,source_id=item['source_id'],noise_level=format(item['noise_level'],'.12g'),repeat=item['repeat'],seed=0)
    draws=[]
    for name in classes:
        raw=json.dumps(dict(identity,class_pool=name),sort_keys=True,separators=(',',':'),allow_nan=False).encode()
        u=np.random.Generator(np.random.PCG64(int(hashlib.sha256(raw).hexdigest(),16))).random(30)
        draws.append(truncnorm.ppf(u,-3,3)[0])
    return np.maximum(mu+sigma*np.array(draws)[None,:],0.)
'''

CHECKED_REGISTRATION = '''def checked_registration():
    base=ROOT.parent/'work/pooled_human_fit_20261101'
    path=ROOT/'research/INPUT_RELIABILITY_20261102.json';registration=read(path)
    if registration['candidate_specifications']!=SETTINGS or registration['automatic_retry'] or registration['SNN_retraining']:
        raise ValueError('Registered task-specific sensory intervention differs')
    check=registration['CPU_input_preflight']
    if sha(check['path'])!=check['sha256']:raise ValueError('Actual input preflight changed')
    checks=read(check['path'])
    if checks['status']!='verified_CPU_inputs_only' or checks['GPU_qualified']:raise ValueError('No CPU-only GPU qualification')
    for name,digest in checks['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Actual new input source changed')
    prior_path=Path(registration['local_fit']['budget_source']);prior=read(prior_path)
    if sha(prior_path)!=registration['local_fit']['budget_source_sha256'] or prior['status']!='complete':raise ValueError('Latest carried local fit ledger required')
    if prior['retained_local_fit_seconds']!=registration['local_fit']['retained_before'] or any(v<60. for v in prior['retained_local_fit_seconds'].values()):raise ValueError('Retain25sworker+35sfinalreserve')
    cost_path=base/'account_costs_after_input_compression_01.json';cost=read(cost_path)
    auth_path=ROOT/'research/EXECUTION_TIME_AUTHORIZATION_20261101.json';auth=read(auth_path)
    if cost['account_cap_seconds'] is not None or auth['software_gpu_account_cap_seconds'] is not None:raise ValueError('Preserve user removal of old GPU caps and all charges')
    if (ROOT/'tools/collect_input_reliability.py').read_bytes()!=derive((ROOT/'tools/collect_input_compression.py').read_bytes(),'collector'):raise ValueError('Independent collector changed beyond scoped hooks')
    if (ROOT/'behavioral/research/input_reliability_validation.py').read_bytes()!=derive((ROOT/'behavioral/research/input_compression_validation.py').read_bytes(),'validation'):raise ValueError('Independent full-native verifier changed beyond scoped hooks')
    return path,registration,prior_path,cost_path,cost,auth_path
'''
