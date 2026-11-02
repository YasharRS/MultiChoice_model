"""Check registered deterministic input candidates on the real frozen caches.

This does not fit human data, build a native binary, submit jobs or qualify a
GPU. The actual new rates and reference slots are tested before packaging.
"""
from __future__ import annotations
import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_name] = '1'
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
from behavioral.pilot.common import read, write, sha
from behavioral.research.input_compression_plan import SETTINGS, make_plan, NATIVE_SEED, DATA_PHASE
from bridge.input_compression_capsule import transform, batch_input
from decision.config import WangConfig
from tools.build_shared_variability_jobs import checked_reference


def audit(output):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError('Preserve the actual input check')
    started = time.monotonic(); tasks = {}
    for task in ('3class', '4class'):
        parent, cap, candidate, policy, anchor, _, lock = checked_reference(task)
        plan = make_plan(cap, task, candidate, SETTINGS[task])
        cfg = WangConfig(int(task[0]), batch_size=20, seed=NATIVE_SEED, stim_on_ms=50, stim_off_ms=1050)
        before = hashlib.sha256(cap.arrays['causal-kernel']['test_noisy'].tobytes()).hexdigest()
        summaries = []
        for spec in SETTINGS[task]:
            maximum = 0.; error = 0.; mismatches = 0
            for index, item in enumerate(cap.samples['test_noisy']):
                original = cap.evidence('causal-kernel', dict(item, index=index)); changed = transform(original, spec)
                maximum = max(maximum, float(changed.max() * cap.gain_hz('causal-kernel', candidate['gain'])))
                error = max(error, float(np.max(np.abs(changed.sum(1) - spec['gain_fraction'] * original.sum(1)))))
                # Compare all pairwise class differences, so zero/tied prefixes
                # are checked without an arbitrary argmax class-index winner.
                for n in (5, 10, 15, 20, 25, 30):
                    a, b = original[:n].sum(0), changed[:n].sum(0)
                    if not np.allclose(b[:, None] - b[None, :],
                        spec['gain_fraction'] * spec['contrast_fraction'] * (a[:, None] - a[None, :]),
                        rtol=1e-10, atol=1e-10):
                        mismatches += 1
            if maximum * .0001 > 1 or mismatches:
                raise ValueError('Actual compressed input domain or ordered class contrasts differ')
            summaries.append(dict(specification=spec, images_checked=len(cap.samples['test_noisy']),
                effective_gain=candidate['gain'] * spec['gain_fraction'], maximum_actual_rate_hz=maximum,
                per_bin_total_max_absolute_error=error, prefix_pairwise_contrast_failures=mismatches))
        checks = []
        indices = [0, 1, 2] + [next(b['index'] for b in plan['batches'] if b['phase'] == DATA_PHASE and b['setting'] == s)
                              for s in plan['candidates']]
        for index in indices:
            batch = plan['batches'][index]; e, gain, valid, params, schedule, proof = batch_input(cap, batch, cfg)
            if schedule.shape != (30000, 20, int(task[0])) or np.any(schedule[:500]) or np.any(schedule[10500:]):
                raise ValueError('Full physical input clock differs')
            if any(np.any(e[s]) for s, item in enumerate(batch['items']) if item is None):
                raise ValueError('Padding produced sensory input')
            checks.append(dict(batch=index, phase=batch['phase'], valid_slots=valid,
                maximum_actual_rate_hz=float(schedule.max()), exact_native_grid=True,
                padding_remains_zero=True, circuit_parameters=params.to_dict(), input_audit=proof))
        if before != hashlib.sha256(cap.arrays['causal-kernel']['test_noisy'].tobytes()).hexdigest():
            raise ValueError('Frozen source cache was modified')
        tasks[task] = dict(status='verified_CPU_inputs_only', frozen_checkpoint=parent['expected_checkpoint_sha256'][task],
            mapping_sha256=candidate['mapping_sha256'], frozen_lock=dict(path=str(lock), sha256=sha(lock)),
            reference_native_anchor=anchor, decision_readout=policy, candidates=summaries,
            native_data_paths=plan['coverage']['native_data_paths'], native_plan_sha256=plan['plan_sha256'],
            actual_batch_schedule_checks=checks, frozen_evidence_unchanged=True)
        print('COMPRESSION_INPUT_CHECK ' + task + ' verified', flush=True)
    result = dict(schema='real_frozen_input_compression_preflight_v1', status='verified_CPU_inputs_only', tasks=tasks,
        GPU_qualified=False, jobs_submitted=0, human_outcomes_read=False, model_fitted=False,
        changed_SNN_or_circuit=False, code_sha256=sha(__file__),
        source_sha256={n: sha(ROOT/n) for n in ('bridge/input_compression_capsule.py', 'behavioral/research/input_compression_plan.py')},
        wall_seconds=time.monotonic() - started, goal_complete=False)
    output.parent.mkdir(parents=True, exist_ok=True); write(output, result)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(); r = audit(a.output)
    print(json.dumps(dict(status=r['status'], actual_native_paths_planned=sum(t['native_data_paths'] for t in r['tasks'].values()))))
