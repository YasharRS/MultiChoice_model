"""Independently replay isolated replicas of the saved exact t11 CPU control."""
import os
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
import hashlib, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from decision.synaptic_precision import SynapticCircuit
from decision.synaptic_precision_validation import fixture, single_inputs, snapshot
from decision.validation import compare_snapshots, _trial_snapshot

root = (ROOT/'../work/pooled_human_fit_20261105_v35/exact_t11_cpu_control_02').resolve()
out = root.parent/'exact_t11_cpu_review_01.json'
if out.exists(): raise FileExistsError(out)
circuit = json.loads((root/'parameters.json').read_text())
parameters = SynapticCircuit(**{name: circuit[name] for name in SynapticCircuit.__dataclass_fields__})
cfg, schedule, replay, e, i = fixture(3)
with np.load(root/'fixture.npz', allow_pickle=False) as saved:
    assert np.array_equal(saved['rates'], schedule.rates_hz)
    assert np.array_equal(saved['initial_e'], e) and np.array_equal(saved['initial_i'], i)
    for name, value in replay.items():
        if value is not None:
            assert np.array_equal(saved[name+'_indices'], value[0])
            assert np.array_equal(saved[name+'_times_ms'], value[1])
with np.load(root/'snapshot.npz', allow_pickle=False) as source:
    full = {name: source[name].copy() for name in source.files}
checks = []
for slot in (0, 1):
    one = snapshot(*single_inputs(cfg, schedule, replay, e, i, slot), [parameters])
    check = compare_snapshots(one, _trial_snapshot(full, slot, cfg))
    checks.append(check)
    if not check['passed']: raise ValueError('CPU replica isolation failed')
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
out.write_text(json.dumps({'status':'cpu_isolation_verified_cuda_pending', 'checks':checks,
    'fixture_sha256':sha(root/'fixture.npz'), 'snapshot_sha256':sha(root/'snapshot.npz'),
    'parameters_sha256':sha(root/'parameters.json')}, indent=2), encoding='utf-8')
print(out)
