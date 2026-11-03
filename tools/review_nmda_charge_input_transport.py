"""Replay frozen visual/human input interfaces without fitting or neural runs."""
import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[_name] = '1'
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
from bridge import nmda_charge_capsule as adapter
from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule
from bridge.native_aware_capsule import EvidenceCapsule as BoundedHumanCapsule
from decision.config import WangConfig
from decision.extended import ExtendedCircuit as RetainedCircuit
from decision.nmda_charge import ExtendedCircuit as ChargeCircuit


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def bind(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def array_identity(value):
    value = np.ascontiguousarray(value)
    return dict(shape=list(value.shape), dtype=str(value.dtype),
                sha256=hashlib.sha256(value.tobytes()).hexdigest())


def review(registration, output):
    tick, cpu = time.monotonic(), time.process_time()
    registration, output = Path(registration).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError('Preserve each real input transport proof')
    contract = read(registration)
    if contract['status'] != 'registered_before_actual_input_replay':
        raise ValueError('Prospective input-only registration required')
    for name, digest in contract['source_sha256'].items():
        if bind(ROOT / name)['sha256'] != digest:
            raise ValueError('Registered input transport code changed: ' + name)
    nominal = read(contract['nominal_result']['path'])
    if bind(contract['nominal_result']['path']) != contract['nominal_result']:
        raise ValueError('Independently qualified nominal bank changed')
    eligible = {(v['task'], v['tau_nmda_ms'], v['nmda_conductance_scale'])
                for v in nominal['cases'] if v['eligible']}
    records = []
    for spec in contract['interfaces']:
        if bind(spec['jobs_manifest']['path']) != spec['jobs_manifest']:
            raise ValueError('Original immutable input plan changed')
        job = next(j for j in read(spec['jobs_manifest']['path'])['jobs']
                   if j['job'] == spec['job'])
        caproot = Path(spec['capsule_root'])
        manifest = job['evidence_capsule']['manifest_sha256']
        task = spec['task']
        capsule_type = {'bounded_human_TRAIN': BoundedHumanCapsule,
                        'visual_TRAIN_only': FrozenCaseEvidenceCapsule}[spec['interface']]
        capsule = capsule_type(caproot, manifest, task, job['expected_checkpoint_sha256'][task])
        cfg = WangConfig(int(task[0]), stim_off_ms=1050.)
        physical = ChargeCircuit(**spec['new_parameters'])
        if (task, physical.tau_nmda_ms, physical.nmda_conductance_scale) not in eligible:
            raise ValueError('Unqualified physical point cannot enter image transport')
        retained = RetainedCircuit(**{name: getattr(physical, name)
                                      for name in RetainedCircuit.__dataclass_fields__})
        helper, scope = adapter.input_backend(capsule)
        for index in spec['batch_indices']:
            batch = deepcopy(job['native_plan']['batches'][index])
            original_identity = deepcopy(batch)
            old = deepcopy(batch)
            old['setting']['circuit'] = retained.to_dict()
            expected = helper(capsule, old, cfg)
            batch['setting']['circuit'] = physical.to_dict()
            actual = adapter.batch_input(capsule, batch, cfg)
            if (not np.array_equal(actual[0], expected[0])
                    or actual[1:3] != expected[1:3]
                    or not np.array_equal(actual[4], expected[4])
                    or actual[3] != physical):
                raise ValueError('Actual evidence/rate/slot/clock transport differs')
            audit = deepcopy(actual[5])
            extension = audit.pop('circuit_extension')
            if audit != expected[5] or extension['input_interface'] != scope:
                raise ValueError('Actual input provenance changed')
            for value in (actual[0], actual[4]):
                if not np.isfinite(value).all() or np.any(value < 0):
                    raise ValueError('Invalid Poisson evidence/rates')
            if np.max(actual[4]) * cfg.dt_ms / 1000. > 1.:
                raise ValueError('Actual Poisson probability exceeds its valid domain')
            if not np.any(actual[0]) and np.any(actual[4]):
                raise ValueError('Zero evidence created additional sensory input')
            restored = deepcopy(batch)
            restored['setting']['circuit'] = original_identity['setting']['circuit']
            if restored != original_identity:
                raise ValueError('Image/class/noise/stream/slot plan changed')
            records.append(dict(task=task, source_job=spec['job'], batch_index=index,
                phase=batch['phase'], n_actual_items=len(actual[2]),
                interface=scope, actual_training_scope=extension['upstream_training_scope'],
                evidence=array_identity(actual[0]), schedule_hz=array_identity(actual[4]),
                gain=actual[1], slots=actual[2], parameters=physical.to_dict(),
                unchanged_source_plan_sha256=hashlib.sha256(json.dumps(original_identity,
                    sort_keys=True, separators=(',', ':')).encode()).hexdigest()))
    result = dict(schema='real_frozen_NMDA_image_input_transport_proof_v29',
        status='verified_input_only_neural_transport_pending', registration=bind(registration),
        records=records, new_human_fits=0, new_neural_paths=0,
        held_human_outcomes_read=False, no_parameters_or_scale_refit=True,
        actual_process_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-tick,
        original_default_actual_image_GPU_replay_still_required=True,
        best_replaced=False, human_fit_accepted=False, goal_complete=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registration', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = review(args.registration, args.output)
    print(json.dumps(dict(status=result['status'], actual_input_batches=len(result['records']))))
