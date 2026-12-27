"""Load the final two-stage independent R10 results. NumPy only."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
R10 = HERE.parent / 'r10'


def digest(path):
    h = sha256()
    with path.open('rb') as fp:
        for block in iter(lambda: fp.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def checked(path, expected):
    if digest(path) != expected:
        raise ValueError(f'Unexpected SHA-256 for {path.name}')
    return path


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def load_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {key: z[key] for key in z.files}


def artifact(task, key):
    index = read_json(HERE / 'current.json')
    name = index['tasks'][task][key]
    return checked(HERE / name, index['sha256'][name])


def load_expected(task):
    """Return a new dict with that task's historical R10 key conventions."""
    return load_npz(artifact(task, 'expected'))


def load_protocol(task):
    return read_json(artifact(task, 'protocol'))


def load_paths(task):
    """Return aligned data-trial vectors, including a common repeat/seed schema."""
    a = load_expected(task)
    protocol = load_protocol(task)
    im = a['image_indices_0']
    reference = checked(R10 / 'reference/aggregate_reference.npz', protocol['reference_sha256'])
    with np.load(reference, allow_pickle=False) as z:
        meta = {key: z[task + '__' + key][im]
                for key in ('labels', 'noise', 'source_id', 'confidence_C1_mask')}
        meta['category'] = z[task + '__classes'][meta['labels']]
    meta['C1_mask'] = meta.pop('confidence_C1_mask')
    meta['repeat'] = a['repeat' if task == '3class' else 'repeat_ids']
    meta['seed'] = a['seed' if task == '3class' else 'actual_seeds']
    meta['DT_s'] = a['neural_latency_ms'] / 1000 + protocol['fixed_DT_offset_s']
    meta['confidence_C1'] = np.where(a['confidence_valid_C1'], a['confidence_fixed50'], np.nan)
    for key in ('image_indices_0', 'choice', 'timeout', 'tie', 'neural_latency_ms',
                'crossing_time_ms', 'dwell_window_start_ms', 'pre_stimulus_crossing',
                'confidence_rate_gap_hz', 'confidence_fixed50', 'confidence_valid_C1'):
        meta[key] = a[key]
    return meta
