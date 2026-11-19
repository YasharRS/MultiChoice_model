"""Bounded cached metadata audit for a new shared lower-dose K3 hypothesis."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

GEOMETRY = 'a44ec5559471c35110c5d8715968687f153f611e418ba1e747af6df9d2a1794a'
PROTOCOL = '5acc69aa48f031a2f8601f5b62a827df1e32d609c15324c80e22a8ff8450b65f'
HEAD = '584fe0554e74815aa493f34ed3079ec05b5772e2f2a8afcd3be0d0ea18578010'
SCALARS = {'global_gain', 'gain_hz', 'global_sensory_gain', 'input_gain_scale',
           'sensory_rate_multiplier', 'sensory_event_scale', 'rate_gain_multiplier'}
ROLE_MAPS = {'global_sensory_gain_by_role', 'sensory_gain_by_role', 'input_gain_by_role'}


def pin(path):
    path = Path(path).resolve(); raw = path.read_bytes()
    return dict(path=str(path), sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw))


def factors(node, trail=''):
    if isinstance(node, dict):
        for key, value in node.items():
            if key in SCALARS and type(value) in (float, int):
                yield dict(pointer=trail+'/'+key, key=key, value=value)
            elif key in ROLE_MAPS:
                yield dict(pointer=trail+'/'+key, key=key, value=value)
            yield from factors(value, trail+'/'+key)
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from factors(value, trail+'/'+str(index))


def run(regpath):
    reg = json.loads(regpath.read_bytes())
    assert pin(__file__)['sha256'] == reg['source']['sha256']
    sys.path.insert(0, reg['repo'])
    from tools.monitor_intrinsic_filtered_wang import numerical_slot
    from tools.kaggle_parallel_vision import state_lock
    cpu, wall = time.process_time(), time.monotonic()
    out = Path(reg['output']); assert not out.exists()
    patterns = ['*bank*.json', 'deployment.json', '*request*.json', 'history.json',
                '*registration*.json', '*comparison*.json', '*study*.json']
    with numerical_slot(state_lock, Path(reg['coordination_root'])):
        cmd = ['rg', '--files', *reg['roots']]
        for pattern in patterns: cmd += ['-g', pattern]
        names = sorted(set(subprocess.check_output(cmd).decode('utf8').splitlines()))
        matched, exclusions = [], []
        for name in names:
            path = Path(name)
            if any('synthetic' in x or 'mock' in x or x.startswith('test_') or '_test_tmp_' in x for x in path.parts):
                continue
            if path.stat().st_size > 4*1024*1024:
                exclusions.append(dict(path=str(path), reason='metadata_over_4MiB')); continue
            raw = path.read_bytes()
            if not all(x.encode() in raw for x in (HEAD, GEOMETRY, PROTOCOL)):
                continue
            try: value = json.loads(raw)
            except (ValueError, UnicodeDecodeError):
                exclusions.append(dict(path=str(path), reason='JSON_decode_failed')); continue
            found = list(factors(value))
            matched.append(dict(file=pin(path), factors=found,
                submitted_version=value.get('submission', {}).get('version_number') if isinstance(value, dict) else None,
                token_match_does_not_prove_same_arm_or_actual_native_measurement=True))
    result = dict(schema='bounded_K3_halfhead_global_gain_cached_scope_audit_v1', status='passed',
        recorded_at=datetime.now(timezone.utc).isoformat(), source=pin(__file__), registration=pin(regpath),
        search_roots=reg['roots'], filename_patterns=patterns, candidate_metadata_paths=len(names),
        required_head_sha256=HEAD, required_geometry_sha256=GEOMETRY, required_protocol_sha256=PROTOCOL,
        matching_metadata=matched, metadata_exclusions=exclusions,
        scope_caveat='Bounded metadata token audit, not an exhaustive assertion that input gain has never been studied. Prepared/history/context nodes are not measured results.',
        no_archive_recomputation_authorized=True, no_new_fits=True, no_API=True, no_new_native_run=True,
        accepted=False, process_CPU_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-wall)
    out.mkdir()
    with (out/'report.json').open('x', encoding='utf8', newline='\n') as stream:
        json.dump(result, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps(dict(report=pin(out/'report.json'), matching_metadata=len(matched),
        process_CPU_seconds=result['process_CPU_seconds'], wall_seconds=result['wall_seconds'])))


if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('--registration', type=Path, required=True)
    run(p.parse_args().registration)
