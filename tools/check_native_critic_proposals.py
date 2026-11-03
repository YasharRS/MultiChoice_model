"""Independent ownership/hull/rate preflight; not native GPU qualification."""
import os
for n in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[n] = '1'
from pathlib import Path
from datetime import datetime, timezone
import argparse
import json
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
from behavioral.pilot.common import read, sha
from behavioral.research.wang_bo_plan import BOUNDS
from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule
from tools.review_native_conditional_critic import matrices


def bind(p):
    return dict(path=str(Path(p).resolve()), sha256=sha(p))


def bound(spec):
    if bind(spec['path']) != spec:
        raise ValueError('Registered proposal preflight input changed')
    return read(spec['path'])


def run(proposals, output):
    cpu, tick = time.process_time(), time.monotonic()
    report = read(proposals)
    reg = bound(report['registration'])
    for name, digest in reg['source_sha256'].items():
        if sha(ROOT/name) != digest:
            raise ValueError('Completed proposal source changed')
    review = bound(reg['critic_TRAIN_review'])
    ledger = bound(review['producer_ledger'])
    prepared = bound(ledger['prepared'])
    execution = bound(ledger['registration'])
    goal = bound(bound(execution['proposal'])['goal'])
    initial = bound(reg['initial_GP_proposals'])
    if review['status'] != 'verified' or report['new_native_paths'] != 0 or report['held_evaluation_performed']:
        raise ValueError('Qualified ownTRAIN proposal scope required')
    verified = []
    for row in report['proposals']:
        task, context = row['task'], row['context']
        spec = prepared['tasks'][task]
        if context != spec['context'] or row['TRAIN_proof'] != spec['TRAIN_proof']:
            raise ValueError('Proposal changed context ownership')
        history = row['actual_history']
        if any(h['task'] != task or h['context'] != context or h['proposal_origin'] not in
               ('fixed_reference', 'common_outcome_independent_initial', context) for h in history):
            raise ValueError('Foreign adaptive context entered history')
        old = {h['id']: h for h in initial['histories'] if h['task'] == task and h['context'] == context}
        if any(h != old[h['id']] for h in history if h['id'] in old):
            raise ValueError('Original actual common J history changed')
        for h in history:
            if h['eligible']:
                fitted = bound(h['source_TRAIN_result'])
                np.testing.assert_allclose(h['joint'], fitted['v29_objective']['total'], rtol=0, atol=1e-12)
        proposal = row['proposal']
        if proposal is None:
            verified.append(dict(task=task, status='no_proposal_no_dispatch'))
            continue
        if bind(row['candidate_pool']['path']) != row['candidate_pool']:
            raise ValueError('Proposal pool changed')
        with np.load(row['candidate_pool']['path'], allow_pickle=False) as archive:
            pool = {n: archive[n].copy() for n in archive.files}
        vertices = np.array([h['unit_point'] for h in history if h['native_control_eligible']])
        weights = pool['hull_mixing_weights']
        np.testing.assert_allclose(weights.sum(axis=1), 1., rtol=0, atol=1e-12)
        if (weights < 0).any():
            raise ValueError('Parameter hull expanded')
        expected = weights@vertices
        reference = np.array(next(h['unit_point'] for h in history if h['id'] == 'reference'))
        expected[:len(expected)//2] = .75*reference+.25*expected[:len(expected)//2]
        np.testing.assert_allclose(expected, pool['unit_points'], rtol=0, atol=1e-12)
        index = proposal['pool_index']
        if index != int(np.argmax(pool['acquisition'])) or not pool['screened'][index] or not pool['support_mask'][index] or not pool['physical_domain'][index]:
            raise ValueError('Unsupported or misselected proposal')
        unit = pool['unit_points'][index]
        old_points = np.array([h['unit_point'] for h in history])
        if np.linalg.norm(old_points-unit, axis=1).min() < 1e-3:
            raise ValueError('Already measured point proposed again')
        candidate = proposal['candidate']
        reference_gain = goal['tasks'][task]['reference_candidate']['gain']
        values = np.array([np.log2(candidate['gain']/reference_gain), candidate['contrast'],
                           candidate['circuit']['w_plus'], candidate['circuit']['inhibition_scale']])
        bounds = np.asarray(BOUNDS)
        np.testing.assert_allclose(values, bounds[:, 0]+unit*np.diff(bounds).ravel(), rtol=0, atol=1e-12)
        if not np.all((unit >= 0)&(unit <= 1)) or proposal['proposal_origin'] != context:
            raise ValueError('Wrong physical domain or proposal owner')
        capspec = goal['tasks'][task]['capsule_manifest']
        cap = FrozenCaseEvidenceCapsule(Path(capspec['path']).parent, capspec['sha256'], task,
                                       goal['tasks'][task]['identity']['checkpoint_sha256'])
        raw = cap.arrays['causal-kernel']['test_noisy']
        q95 = cap.cases['causal-kernel']['positive_scale95']
        c = candidate['contrast']
        rates = (c*raw+(1-c)*raw.mean(axis=-1, keepdims=True))*40*candidate['gain']/q95
        maximum = float(rates.max()*.0001)
        if rates.min() < 0 or maximum > 1 or candidate['mapping_sha256'] != cap.cases['causal-kernel']['mapping_sha256']:
            raise ValueError('Frozen mapping, Hz or no-clipping contract changed')
        if bind(spec['inputs']['path']) != spec['inputs']:
            raise ValueError('Emulator input support changed')
        with np.load(spec['inputs']['path'], allow_pickle=False) as archive:
            data = {n: archive[n].copy() for n in archive.files}
        design = matrices(data)['conditional']
        own_ids = list(data['sample_indices'][data['point_ids'] == 'reference'])
        pars = [values[0], values[1]-1, values[2]-1.6, values[3]-1]
        new = matrices(dict(rates=rates[own_ids], parameters=np.tile(pars, (len(own_ids), 1))))['conditional']
        if not np.all((new >= design.min(axis=(0, 1))-1e-12)&(new <= design.max(axis=(0, 1))+1e-12)):
            raise ValueError('Forecast extrapolates past registered input trust box')
        verified.append(dict(task=task, context=context, status='owned_input_preflight_passed_not_submitted',
                             candidate=candidate, maximum_Bernoulli_probability=maximum,
                             original_ownTRAIN_signature=spec['TRAIN_proof']['original_ownTRAIN_signature'],
                             pilot_TRAIN_signature=spec['TRAIN_proof']['pilot_TRAIN_signature'],
                             required_native_image_indices=[int(i) for i in own_ids], required_repeats=[0, 1, 2],
                             requires_fresh_quota_source_native_controls_and_backup=True))
    result = dict(schema='independent_native_critic_proposal_input_preflight_v29', status='verified_not_submitted',
                  recorded_at=datetime.now(timezone.utc).isoformat(), proposals=bind(proposals), source=bind(__file__),
                  records=verified, held_human_outcomes_read=False, new_native_paths=0,
                  process_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-tick,
                  human_fit_accepted=False, goal_complete=False)
    if output.exists():
        raise FileExistsError('Preserve every input preflight')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--proposals', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    value = run(a.proposals, a.output.resolve())
    print(json.dumps(dict(status=value['status'], owned_points=len(value['records']), process_seconds=value['process_seconds'])))
