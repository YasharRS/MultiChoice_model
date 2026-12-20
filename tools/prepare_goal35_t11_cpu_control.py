"""Save an exact K3 t11 CPU fixture for the Goal35 technical control."""
import os
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from decision.synaptic_precision import SynapticCircuit
from decision.synaptic_precision_validation import fixture, snapshot

jobs = json.loads((ROOT/'dist/kaggle_parallel_vision/goal35-class-column-20261105t113200z/jobs_manifest.json').read_text())['jobs']
circuit = jobs[0]['native_plan']['candidates'][0]['circuit']
assert all(candidate['circuit'] == circuit for job in jobs for candidate in job['native_plan']['candidates'])
parameter_names = SynapticCircuit.__dataclass_fields__
parameters = SynapticCircuit(**{name: circuit[name] for name in parameter_names})
output = (ROOT/'../work/pooled_human_fit_20261105_v35/exact_t11_cpu_control_02').resolve()
output.mkdir(exist_ok=False)
cfg, schedule, replay, e, i = fixture(3)
arrays = {'initial_e': e, 'initial_i': i, 'rates': schedule.rates_hz}
for name, value in replay.items():
    if value is not None:
        arrays[name+'_indices'], arrays[name+'_times_ms'] = value
np.savez_compressed(output/'fixture.npz', **arrays)
print('Running exact t11 CPU two-replica snapshot', flush=True)
result = snapshot(cfg, schedule, replay, e, i, [parameters, parameters])
np.savez_compressed(output/'snapshot.npz', **result)
(output/'parameters.json').write_text(json.dumps(circuit, indent=2), encoding='utf-8')
print('CPU control saved; independent CUDA comparison remains required', flush=True)
