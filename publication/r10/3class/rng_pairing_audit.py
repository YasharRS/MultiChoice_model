"""Read-only launch provenance; imports no simulator and changes no RNG state.

Equal receipts establish the recorded conditions for expected common-random-
number coupling. They do not observe or prove identical sensory spike events.
The ordered RNG layout matters: Brian2CUDA uses memory-dependent host buffers.
"""
from dataclasses import asdict, is_dataclass
from hashlib import sha256
from pathlib import Path
import json
import math
import re

SOURCE_CODEOBJECTS = (
    'wang_input_background_e_spike_thresholder_codeobject',
    'wang_input_background_i_spike_thresholder_codeobject',
    'wang_input_stimulus_e_spike_thresholder_codeobject',
)
INTRINSIC_AXES = ('w_plus', 'inhibition_scale', 'excitatory_tau_ms', 'tau_nmda_ms')
DERIVED_FIELDS = ('w_minus', 'effective_w_plus', 'effective_w_minus')
PARAMETER_FIELDS = INTRINSIC_AXES + (
    'background_scale', 'selective_recurrence_scale', 'nmda_conductance_scale',
    'inhibitory_tau_ms', 'ampa_decay_ms', 'gaba_decay_ms', 'sensory_event_scale',
)
_GEN = re.compile(r'^\s*INFO generating (\d+) (\w+) every (\d+) clock cycles for (\S+)\s*$')
_SEED = re.compile(r'^\s*NATIVE_RNG_SEED (\d+)\s*$', re.MULTILINE)
_STOP = re.compile(r'^\s*NATIVE_STOP_AFTER_TICKS (\d+)\s*$', re.MULTILINE)


def _plain(value):
    if hasattr(value, 'to_dict'):
        value = value.to_dict()
    elif is_dataclass(value):
        value = asdict(value)
    # JSON conversion rejects nonfinite numbers; no numerical values are clipped.
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


def canonical_bytes(value):
    return json.dumps(_plain(value), sort_keys=True, separators=(',', ':'),
                      ensure_ascii=False, allow_nan=False).encode('utf-8')


def identity_sha(value):
    return sha256(canonical_bytes(value)).hexdigest()


def _hash(value, name, optional=False):
    if value is None and optional:
        return None
    if not isinstance(value, str) or re.fullmatch(r'[a-fA-F0-9]{64}', value) is None:
        raise ValueError(name + ' must be a SHA256 hex digest')
    return value.lower()


def parse_launch_stdout(stdout):
    """Preserve ordered RNG generation and memory-reduction lines.

    Missing/duplicate/unrecognized layouts are recorded as uncertified rather
    than silently accepted. Seed/stop marker validation belongs to the builder.
    Timing and progress lines are retained in stdout, not the layout digest.
    """
    if not isinstance(stdout, str):
        raise TypeError('stdout must be text')
    layout = []
    memory = []
    unparsed = []
    for line in stdout.splitlines():
        match = _GEN.fullmatch(line)
        if match:
            count, distribution, interval, obj = match.groups()
            layout.append(dict(generation_order=len(layout), codeobject=obj,
                               distribution=distribution, numbers_per_generation=int(count),
                               clock_cycles_per_generation=int(interval)))
        elif 'INFO generating ' in line:
            unparsed.append(line)
        if 'not enough memory' in line.lower() or 'reducing the buffer size' in line.lower():
            memory.append(line.strip())
    problems = []
    for obj in SOURCE_CODEOBJECTS:
        entries = [item for item in layout if item['codeobject'] == obj]
        if len(entries) != 1:
            problems.append('source_layout_occurrence_count:' + obj + ':' + str(len(entries)))
        elif entries[0]['distribution'] != 'rand':
            problems.append('source_distribution_not_uniform:' + obj)
    if len(layout) != 3:
        problems.append('expected_exactly_three_rng_generation_records')
    if any(item['numbers_per_generation'] <= 0 or item['clock_cycles_per_generation'] <= 0 for item in layout):
        problems.append('nonpositive_rng_layout')
    if unparsed:
        problems.append('unparsed_rng_generation_lines')
    # Warnings can affect a subsequently reinitialized layout. Require review.
    if memory:
        problems.append('memory_dependent_buffer_reduction_requires_review')
    return dict(actual_seed_markers=[int(s) for s in _SEED.findall(stdout)],
                actual_stop_tick_markers=[int(s) for s in _STOP.findall(stdout)],
                ordered_rng_layout=layout, rng_layout_sha256=identity_sha(layout),
                rng_layout_valid=not problems, rng_layout_issues=problems,
                memory_reduction_lines=memory, unparsed_rng_generation_lines=unparsed)


def _physical_parameters(parameters):
    p = _plain(parameters)
    if not isinstance(p, dict) or any(k not in p for k in PARAMETER_FIELDS):
        raise ValueError('all eleven explicit physical circuit fields are required')
    if any(isinstance(p[k], bool) or not isinstance(p[k], (int, float)) or not math.isfinite(p[k]) for k in PARAMETER_FIELDS):
        raise ValueError('physical circuit fields must be finite numbers')
    derived = dict(w_minus=1 - .15 * (p['w_plus'] - 1) / .85,
                   effective_w_plus=p['w_plus'] * p['selective_recurrence_scale'])
    derived['effective_w_minus'] = derived['w_minus'] * p['selective_recurrence_scale']
    for key, value in derived.items():
        if key in p and not math.isclose(p[key], value, rel_tol=0, abs_tol=1e-12):
            raise ValueError('inconsistent derived field:' + key)
        p[key] = value
    return p


def build_launch_rng_record(stdout, *, seed, stop_ticks, executable_sha256,
                            schedule_sha256, parameters, geometry, worker_id=None,
                            mu0=None, input_capsule_sha256=None, codeobjects_sha256=None):
    parsed = parse_launch_stdout(stdout)
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError('seed must be uint32')
    if isinstance(stop_ticks, bool) or not isinstance(stop_ticks, int) or stop_ticks not in (0, 6000):
        raise ValueError('this study permits stop_ticks0(full3s) or6000')
    if parsed['actual_seed_markers'] != [seed]:
        raise ValueError('missing, duplicated, or mismatched actual native seed marker')
    if parsed['actual_stop_tick_markers'] != [stop_ticks]:
        raise ValueError('missing, duplicated, or mismatched actual native stop marker')
    if mu0 is not None and (isinstance(mu0, bool) or not isinstance(mu0, (int, float)) or not math.isfinite(mu0) or mu0 <= 0):
        raise ValueError('mu0 must be positive and finite')
    geom = _plain(geometry)
    record = dict(schema='wang_native_launch_rng_provenance_v1',
                  seed=seed, stop_ticks=stop_ticks, worker_id=_plain(worker_id),
                  mu0=mu0, parameters=_physical_parameters(parameters), geometry=geom,
                  geometry_sha256=identity_sha(geom),
                  executable_sha256=_hash(executable_sha256, 'executable_sha256'),
                  schedule_sha256=_hash(schedule_sha256, 'schedule_sha256'),
                  input_capsule_sha256=_hash(input_capsule_sha256, 'input_capsule_sha256', True),
                  codeobjects_sha256=_hash(codeobjects_sha256, 'codeobjects_sha256', True),
                  stdout_sha256=sha256(stdout.encode('utf-8')).hexdigest(),
                  exact_source_events_verified=False,
                  scope='Recorded rates, actual seeds and ordered RNG-buffer layout; realized sensory spikes are not directly monitored.',
                  **parsed)
    return record


def _write_once(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise FileExistsError('refusing to overwrite different provenance:' + str(path))
    else:
        with path.open('xb') as stream:
            stream.write(data)


def write_launch_rng_record(directory, record, stdout):
    """Write immutable stdout and JSON, returning absolute paths and hashes."""
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    data = stdout.encode('utf-8')
    if sha256(data).hexdigest() != record['stdout_sha256']:
        raise ValueError('stdout changed after record construction')
    # A crashed launch may have saved provenance before saving raw activity.
    # Preserve each retry/compile generation instead of overwriting the first
    # receipt or preventing a legitimate resume because timings changed.
    version = identity_sha(record)[:16]
    stdout_path = directory / ('stdout_' + version + '.txt')
    receipt_path = directory / ('rng_' + version + '.json')
    receipt = dict(record, stdout_filename=stdout_path.name)
    _write_once(stdout_path, data)
    payload = json.dumps(receipt, indent=2, sort_keys=True, ensure_ascii=False,
                         allow_nan=False).encode('utf-8') + b'\n'
    _write_once(receipt_path, payload)
    return dict(receipt_path=str(receipt_path), receipt_sha256=sha256(payload).hexdigest(),
                stdout_path=str(stdout_path), stdout_sha256=sha256(data).hexdigest(),
                rng_layout_sha256=record['rng_layout_sha256'])


def compare_launch_pairing(recordA, recordB):
    """Audit necessary recorded conditions; never assert unobserved event CRN."""
    failed = []
    for label, record in [('A', recordA), ('B', recordB)]:
        if record.get('rng_layout_valid') is not True:
            failed.append('invalid_or_missing_rng_layout_' + label)
        if identity_sha(record.get('ordered_rng_layout')) != record.get('rng_layout_sha256'):
            failed.append('rng_layout_digest_mismatch_' + label)
        if identity_sha(record.get('geometry')) != record.get('geometry_sha256'):
            failed.append('geometry_digest_mismatch_' + label)
        if record.get('actual_seed_markers') != [record.get('seed')]:
            failed.append('actual_seed_marker_mismatch_' + label)
        if record.get('actual_stop_tick_markers') != [record.get('stop_ticks')]:
            failed.append('actual_stop_marker_mismatch_' + label)
    keys = ('seed', 'stop_ticks', 'worker_id', 'mu0', 'geometry_sha256',
            'schedule_sha256', 'input_capsule_sha256', 'executable_sha256',
            'codeobjects_sha256', 'rng_layout_sha256')
    for key in keys:
        if recordA.get(key) is None or recordB.get(key) is None:
            failed.append('missing_pairing_identity:' + key)
        elif recordA[key] != recordB[key]:
            failed.append('different_pairing_identity:' + key)
    a, b = recordA.get('parameters', {}), recordB.get('parameters', {})
    changed = {key: [a.get(key), b.get(key)] for key in sorted(set(a) | set(b)) if a.get(key) != b.get(key)}
    unexpected = sorted(set(changed) - set(INTRINSIC_AXES) - set(DERIVED_FIELDS))
    if unexpected:
        failed.append('fixed_parameters_changed:' + ','.join(unexpected))
    for label, p in [('A', a), ('B', b)]:
        try:
            _physical_parameters(p)
        except (TypeError, ValueError) as exc:
            failed.append('invalid_parameters_' + label + ':' + str(exc))
    return dict(expected_CRN_conditions_met=not failed,
                changed_parameters=changed, failed_requirements=failed,
                exact_source_events_verified=False,
                scope='Expected coupling under recorded identities; identical realized sensory spike events remain unobserved.')
